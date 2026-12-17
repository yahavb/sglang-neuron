"""Opt-in QWEN3_VL_MOE_QK_GAMMA_PREFETCH=1: in attention_block_tkg's in-place QK RMSNorm the [d_head] gamma is DMA'd
from HBM (on the GpSimd software queue) only after the sum-of-squares matmul, so the gamma multiply waits on it
(TP16 profile: the tensor_scalar at attention_block_tkg.py:2068 sits ~1.5 us behind the matmul at :2047). Here the
helper is swapped, while the kernel traces, for one that issues the gamma load first, on a hardware DMA queue, so it
overlaps the x^2 / matmul / rsqrt. The math and dtypes are the same as nkilib's. Only the d_head <= 128 case is
swapped; anything else calls nkilib's helper. The helper is found by its docstring, so a rename fails loudly."""

import contextlib
import inspect
import os
import sys

ENV = "QWEN3_VL_MOE_QK_GAMMA_PREFETCH"


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _find_norm(mod):
    hits = [(n, f) for n, f in vars(mod).items()
            if inspect.isfunction(f) and (f.__doc__ or "").lstrip().startswith("RMS normalization in-place")]
    if len(hits) != 1:
        raise RuntimeError(f"{ENV}=1: expected one in-place RMS norm helper in {mod.__name__}, found {[n for n, _ in hits]}")
    return hits[0]


@contextlib.contextmanager
def prefetch():
    if not enabled():
        yield
        return
    import importlib

    import nki.isa as nisa
    import nki.language as nl

    mod = importlib.import_module("nkilib.experimental.transformer.attention_block_tkg")
    name, orig = _find_norm(mod)
    used = []

    def norm(x, eps, n_d_tiles=1, w=None, sbm=None):
        if w is None or n_d_tiles != 1:
            return orig(x, eps, n_d_tiles=n_d_tiles, w=w, sbm=sbm)
        pmax = nl.tile_size.pmax
        p_dim, BnS = x.shape
        if p_dim != pmax:
            return orig(x, eps, n_d_tiles=n_d_tiles, w=w, sbm=sbm)
        # gamma first, on a hardware queue
        w_sb = sbm.alloc_stack((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(w_sb, w.reshape((pmax, 1)), dge_mode=nisa.dge_mode.hwdge)
        ones_sb = sbm.alloc_stack((pmax, pmax), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(ones_sb, 1.0)
        eps_sb = sbm.alloc_stack((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(eps_sb, eps)
        fmax = nl.tile_size.gemm_moving_fmax
        x_squared = sbm.alloc_stack((pmax, BnS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(x_squared, x, x, nl.multiply)
        rsqrt_sb = sbm.alloc_stack((pmax, BnS), dtype=nl.float32, buffer=nl.sbuf)
        for t_start in range(0, BnS, fmax):
            t_size = min(fmax, BnS - t_start)
            psum_sb = nl.ndarray((pmax, t_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(psum_sb, stationary=ones_sb, moving=x_squared[:, nl.ds(t_start, t_size)])
            nisa.activation(dst=rsqrt_sb[:, nl.ds(t_start, t_size)], op=nl.rsqrt, data=psum_sb, bias=eps_sb,
                            scale=1.0 / pmax)
        out_sb = sbm.alloc_stack((pmax, BnS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(out_sb, x, rsqrt_sb, nl.multiply)
        nisa.tensor_scalar(dst=out_sb, data=out_sb, op0=nl.multiply, operand0=w_sb)
        nisa.tensor_copy(dst=x, src=out_sb)
        used.append((p_dim, BnS))

    setattr(mod, name, norm)
    try:
        yield
    finally:
        setattr(mod, name, orig)
        print(f"KMM qk gamma prefetch traced: {name} gamma loaded first on hwdge {len(used)}x {sorted(set(used))}",
              file=sys.stderr, flush=True)
