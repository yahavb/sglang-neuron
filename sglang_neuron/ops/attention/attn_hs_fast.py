"""QWEN3_VL_MOE_ATTN_HS_FAST=1 (with QWEN3_VL_MOE_ATTN_HEADSPLIT, 1-row decode): shorter dependent chains inside the
headsplit attention kernel (one core, one query head, one KV head, one row), each computing the same values as nkilib.

Why: in the 1-stream profile one attention layer is ~26 us against a ~4 us ceiling, and after the input norm most of it
is a chain of small dependent instructions (~0.2-0.3 us each, including the semaphore hop), not data movement:
  - qk:    the q/k RMSNorm and RoPE run per head group (Q, then K): transpose, copy, square, ones matmul, rsqrt,
           multiply, gamma load and multiply, cast, then RoPE's copy and six multiplies/adds, ~3.3 us from the QKV
           casts to Q. Here Q and K go together, the rotate-half partner comes from two more half transposes, and the
           gamma and RoPE tables are built off the path: square, ones matmul, rsqrt, x * rsqrt, * gamma (bf16 out),
           * [cos | -+sin] (bf16 out), one add. Every rounding is nkilib's (bf16 after the norm, after each RoPE
           product and after the add), so Q and K are the same bits.
  - max:   the softmax max of the one row goes [128, 1] -> transpose -> reduce -> clamp -> transpose-broadcast ->
           copy; here clamp, one transpose of the column broadcast along the free dim, and one reduce that leaves the
           max on every partition (max is exact in any order; clamp is monotonic).
  - recip: 1 / sum goes to all partitions by a Vector transpose and four stream shuffles (~1.2 us after PV is done);
           here one tensor-engine transpose of the broadcast value and one copy.
  - oproj: the output projection's four [1, 512] PSUM evictions run two after two on Scalar and Vector (~1.2 us);
           here the projection is 16 column tiles of 128 over four 32-row bands of one PSUM tile, evicted by two
           copies at once, and stored as four strided rows (the same fp32 sums, the same bf16 rounding).
QWEN3_VL_MOE_ATTN_HS_FAST_PARTS (default all of qk,max,recip,oproj) picks the parts, for the bench."""

import contextlib
import os
import sys


def enabled() -> bool:
    return os.environ.get("QWEN3_VL_MOE_ATTN_HS_FAST", "0") == "1"


def _parts():
    return set(os.environ.get("QWEN3_VL_MOE_ATTN_HS_FAST_PARTS", "qk,max,recip,oproj").split(","))


def _log(msg):
    print(f"KMM attention hs-fast {msg}", file=sys.stderr, flush=True)


def _hw_load(nisa, dst, src, i):
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge,
                  engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar)


@contextlib.contextmanager
def _qk(mod):
    import nki.isa as nisa
    import nki.language as nl

    orig = mod._QKV_processing

    def proc(QKV, q_heads, kv_heads, B, S_tkg, d_head, n_bxs_tiles, bxs_tile, rmsnorm_pre_enabled, rmsnorm_pre_eps,
             rmsnorm_pre_W_Q, rmsnorm_pre_W_K, cos, sin, rope_contiguous_layout, rmsnorm_post_enabled,
             rmsnorm_post_eps, rmsnorm_post_W_Q, rmsnorm_post_W_K, kv_quant, kv_quant_dtype, k_scale, v_scale,
             io_dtype, sbm):
        ok = (q_heads == 1 and kv_heads == 1 and B * S_tkg == 1 and n_bxs_tiles == 1 and QKV.buffer == nl.sbuf
              and d_head == nl.tile_size.pmax and rmsnorm_pre_enabled and rmsnorm_pre_W_Q is not None
              and rmsnorm_pre_W_K is not None and cos is not None and sin is not None and cos.buffer != nl.sbuf
              and cos.shape[0] * 2 == d_head and rope_contiguous_layout and not rmsnorm_post_enabled and not kv_quant)
        if not ok:
            _log(f"qk skipped (q {q_heads} kv {kv_heads} rows {B * S_tkg})")
            return orig(QKV, q_heads, kv_heads, B, S_tkg, d_head, n_bxs_tiles, bxs_tile, rmsnorm_pre_enabled,
                        rmsnorm_pre_eps, rmsnorm_pre_W_Q, rmsnorm_pre_W_K, cos, sin, rope_contiguous_layout,
                        rmsnorm_post_enabled, rmsnorm_post_eps, rmsnorm_post_W_Q, rmsnorm_post_W_K, kv_quant,
                        kv_quant_dtype, k_scale, v_scale, io_dtype, sbm)
        d, h, f32 = d_head, d_head // 2, nl.float32
        # off the path (no dependency on x): gamma columns [gQ, gK, gQ swapped, gK swapped] in fp32, the RoPE table
        # [cos | cos, -sin | sin] on both partition halves, the ones matrix and eps
        Gl = sbm.alloc_stack((d, 4), dtype=rmsnorm_pre_W_Q.dtype, buffer=nl.sbuf)
        n = 0
        for j, w in enumerate((rmsnorm_pre_W_Q, rmsnorm_pre_W_K)):
            w2 = w.reshape((d, 1))
            _hw_load(nisa, Gl[:, j:j + 1], w2, n)
            _hw_load(nisa, Gl[0:h, 2 + j:3 + j], w2[h:d, :], n + 1)
            _hw_load(nisa, Gl[h:d, 2 + j:3 + j], w2[0:h, :], n)
            n += 1
        G = sbm.alloc_stack((d, 4), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=G, src=Gl)
        T = sbm.alloc_stack((d, 2), dtype=cos.dtype, buffer=nl.sbuf)
        for j, t in enumerate((cos, sin)):
            t2 = t.reshape((h, 1))
            _hw_load(nisa, T[0:h, j:j + 1], t2, j)
            _hw_load(nisa, T[h:d, j:j + 1], t2, j + 1)
        # low half: out_lo = e*cos - o*sin = round(e*cos) + round(o*(-sin)) (RNE is sign-symmetric)
        nisa.tensor_scalar(dst=T[0:h, 1:2], data=T[0:h, 1:2], op0=nl.multiply, operand0=-1.0)
        ones = sbm.alloc_stack((d, d), dtype=f32, buffer=nl.sbuf)
        nisa.memset(ones, 1.0)
        eps = sbm.alloc_stack((d, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(eps, float(rmsnorm_pre_eps))

        # X: [d, (Q, K, Q partner, K partner)]: transposes as K=1 matmuls against a [1, 1] identity, exact in fp32
        ident = nl.shared_identity_matrix(1, dtype=io_dtype)
        X = nl.ndarray((d, 4), dtype=f32, buffer=nl.psum)
        for c in range(2):
            off = c * d
            nisa.nc_matmul(X[:, c:c + 1], stationary=QKV[:, nl.ds(off, d)], moving=ident)
            nisa.nc_matmul(X[0:h, 2 + c:3 + c], stationary=QKV[:, nl.ds(off + h, h)], moving=ident)
            nisa.nc_matmul(X[h:d, 2 + c:3 + c], stationary=QKV[:, nl.ds(off, h)], moving=ident)
        # nkilib: x^2 (exact: a bf16 squared fits fp32), sum over d by a ones matmul, rsqrt(sum / d + eps)
        sq = sbm.alloc_stack((d, 2), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=X[:, 0:2])
        ss = nl.ndarray((d, 2), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(ss, stationary=ones, moving=sq)
        rs = sbm.alloc_stack((d, 2), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=ss, bias=eps, scale=1.0 / d)
        # x * rsqrt (fp32), * gamma (fp32, stored as bf16 = nkilib's copy back), each partner with its own column's rsqrt
        m = sbm.alloc_stack((d, 2, 2), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m, data1=X.reshape((d, 2, 2)), data2=rs.expand_dim(1).broadcast(1, 2), op=nl.multiply)
        N = sbm.alloc_stack((d, 2, 2), dtype=io_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=N, data1=m, data2=G.reshape((d, 2, 2)), op=nl.multiply)
        # RoPE: [x*cos, partner*(-+sin)] in bf16, then their sum in bf16
        P = sbm.alloc_stack((d, 2, 2), dtype=io_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=P, data1=N, data2=T.expand_dim(2).broadcast(2, 2), op=nl.multiply)
        QK = sbm.alloc_stack((d, 2), dtype=io_dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=QK, data1=P[:, 0, :], data2=P[:, 1, :], op=nl.add)
        Q_sb, K_sb = QK[:, 0:1], QK[:, 1:2]

        V_hbm = nl.ndarray((B, kv_heads, S_tkg, d), dtype=io_dtype, buffer=nl.shared_hbm,
                           name=f"{sbm.get_name_prefix()}v_attention_hbm")
        V_sb = sbm.alloc_stack((1, d), dtype=io_dtype, buffer=nl.sbuf)
        nisa.tensor_copy(V_sb, QKV[:, nl.ds(2 * d, d)])
        nisa.dma_copy(V_hbm.reshape((1, d)), V_sb)
        _log("qk: Q and K norm + RoPE together")
        return Q_sb, K_sb, V_hbm, V_sb

    mod._QKV_processing = proc
    try:
        yield
    finally:
        mod._QKV_processing = orig


@contextlib.contextmanager
def _max(am):
    import nki.isa as nisa
    import nki.language as nl

    orig_tp, orig_clamp, orig_bc = am._transpose_max_psum, am._clamp_max_to_finite, am._transpose_broadcast_max
    state = {"skip": False}

    def tp(index, tile_size, atp, TC, bufs, sbm):
        if not (atp.s_active_bqh == 1 and index == 0 and tile_size == 1 and not atp.use_online_softmax
                and atp.softmax_final_reduction_length == 1):
            return orig_tp(index, tile_size, atp, TC, bufs, sbm)
        col = bufs.qk_max[:, 0:1]
        orig_clamp(dst=col, src=col, max_negated=False)
        t = nl.ndarray((TC.p_max, TC.p_max), dtype=atp.inter_type, buffer=nl.psum)
        nisa.nc_transpose(t, col.broadcast(1, TC.p_max))
        nisa.tensor_reduce(dst=col, op=nl.maximum, data=t, axis=1, keepdims=True)
        state["skip"] = True
        _log("max: one transpose and reduce")

    def clamp(dst, src, max_negated=False):
        if state["skip"]:
            return None
        return orig_clamp(dst=dst, src=src, max_negated=max_negated)

    def bc(index, tile_size, atp, TC, sbm, bufs):
        if state["skip"]:
            state["skip"] = False
            return None
        return orig_bc(index, tile_size, atp, TC, sbm, bufs)

    am._transpose_max_psum, am._clamp_max_to_finite, am._transpose_broadcast_max = tp, clamp, bc
    try:
        yield
    finally:
        am._transpose_max_psum, am._clamp_max_to_finite, am._transpose_broadcast_max = orig_tp, orig_clamp, orig_bc


@contextlib.contextmanager
def _recip(am):
    import nki.isa as nisa
    import nki.language as nl

    orig = am._s_active_bqh_tile_transpose_broadcast

    def bc(src, dst, atp, TC):
        if not (atp.s_active_bqh == 1 and atp.n_bsq_full_tiles + (atp.s_active_bqh_remainder > 0) == 1):
            return orig(src, dst, atp, TC)
        t = nl.ndarray((TC.p_max, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(t, src[0:1, 0:1].broadcast(1, TC.p_max))
        nisa.tensor_copy(dst[:, 0:1], t)
        _log("recip: one transpose and copy")

    am._s_active_bqh_tile_transpose_broadcast = bc
    try:
        yield
    finally:
        am._s_active_bqh_tile_transpose_broadcast = orig


@contextlib.contextmanager
def _oproj(mod, dst_row):
    """dst_row: the [1, H] HBM row this core's projection goes to; the projection is stored there and returns None."""
    import nki.isa as nisa
    import nki.language as nl

    orig = mod.output_projection_tkg
    state = {"used": 0}

    def proj(attention, weight, bias=None, quantization_type=None, weight_scale=None, input_scale=None,
             TRANSPOSE_OUT=False, OUT_IN_SB=False, sbm=None, dtype_mode=None, **kw):
        from nkilib.core.utils.common_types import QuantizationType

        d = attention.shape[0]
        nd, H = weight.shape
        rows = 1
        for s in attention.shape[1:]:
            rows *= s
        qt = quantization_type if quantization_type is not None else QuantizationType.NONE
        ok = (rows == 1 and nd == d and d == nl.tile_size.pmax and bias is None and qt == QuantizationType.NONE
              and not TRANSPOSE_OUT and OUT_IN_SB and attention.buffer == nl.sbuf and H % 2048 == 0 and not kw)
        if not ok:
            _log(f"oproj skipped (rows {rows} d {d} H {H})")
            return orig(attention=attention, weight=weight, bias=bias, quantization_type=quantization_type,
                        weight_scale=weight_scale, input_scale=input_scale, TRANSPOSE_OUT=TRANSPOSE_OUT,
                        OUT_IN_SB=OUT_IN_SB, sbm=sbm, dtype_mode=dtype_mode, **kw)
        a = attention.reshape((d, 1))
        dt = dst_row.dtype
        n_groups = H // 2048
        w = nl.ndarray((d, H), dtype=weight.dtype, buffer=nl.sbuf)
        q = H // 4
        for i in range(4):
            _hw_load(nisa, w[:, i * q:(i + 1) * q], weight[:, i * q:(i + 1) * q], i)
        for g in range(n_groups):
            # column tile t = 4 * b + r (128 columns each) -> PSUM row 32 * r, columns 128 * b
            ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            for b in range(4):
                for r in range(4):
                    col = g * 2048 + (4 * b + r) * 128
                    nisa.nc_matmul(ps[32 * r:32 * r + 1, 128 * b:128 * (b + 1)], stationary=a,
                                   moving=w[:, col:col + 128], tile_position=(0, 32 * r), tile_size=(d, 32))
            o = nl.ndarray((97, 512), dtype=dt, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o[:, 0:256], src=ps[0:97, 0:256], engine=nisa.scalar_engine)
            nisa.tensor_copy(dst=o[:, 256:512], src=ps[0:97, 256:512], engine=nisa.vector_engine)
            seg = dst_row[:, g * 2048:(g + 1) * 2048].reshape((1, 4, 4, 128))
            for r in range(4):
                _hw_load(nisa, seg.select(dim=2, index=r), o[32 * r:32 * r + 1, :].reshape((1, 4, 128)), r)
        state["used"] += 1
        _log("oproj: 16 column tiles over four PSUM bands, two evictions")
        return None

    mod.output_projection_tkg = proj
    try:
        yield state
    finally:
        mod.output_projection_tkg = orig


@contextlib.contextmanager
def hs_fast(dst_row=None):
    """While the headsplit attention_block_tkg traces. Yields the oproj state ({"used": n}) or None."""
    import importlib

    mod = importlib.import_module("nkilib.experimental.transformer.attention_block_tkg")
    am = importlib.import_module("nkilib.core.attention.attention_tkg")
    parts = _parts()
    stack = contextlib.ExitStack()
    with stack:
        if "qk" in parts:
            stack.enter_context(_qk(mod))
        if "max" in parts:
            stack.enter_context(_max(am))
        if "recip" in parts:
            stack.enter_context(_recip(am))
        st = stack.enter_context(_oproj(mod, dst_row)) if "oproj" in parts and dst_row is not None else None
        yield st
