"""Decode experts deduplicated across the tokens of one core (QWEN3_VL_MOE_DEDUPE=1, T per core >= 2).

The batched path loads each token's own K experts, so an expert two tokens share is loaded twice. Here a core's Tl
tokens share one list of slots: S = Tl * K static slots (the most distinct experts Tl tokens can pick, so nothing can
overflow and there is no run-time control flow), filled on device with the distinct experts in id order and padded
with an out-of-bounds index. A padded slot's weight loads carry oob_mode skip, so the DMA moves no bytes.

Per layer, on device:
- M [Tl, E]: how many of token t's K picks are expert e (0 or 1); presence [1, E] = column sums (one matmul)
- nonzero_with_count on the presence row: the distinct ids in order, padded, and their count U. Two lists: padded
  with -1 for the weight loads (skipped), padded with E for the affinity gather (column E of the table is 0)
- A [Tl, S]: token t's routing weight for slot s (0 if t did not pick it), one in-partition gather from the
  [Tl, E + 1] table M * affinities
- slots stream in chunks of 8 through two load buffers: gate/up has the Tl tokens' H tile stationary and each slot's
  [128 H, 2I] weights moving, so a slot's gate/up lands as [Tl, 2I]
- a padded slot's gate/up PSUM columns hold whatever its stale weights gave, so after the PSUM copy a predicated copy
  writes 0 over them (a select, not a multiply: 0 * NaN is NaN)
- down: two slots stacked on the contraction partitions, act [2I, Tl] stationary, [2I, 512] weight columns moving,
  all slots summed into one [Tl, H] PSUM accumulator. A padded slot's activation is exactly 0, but its stale down rows
  still enter the matmul, so they must be finite: chunk 0 is always full (one token alone has K distinct experts),
  the second buffer is zeroed once before its first load, and later chunks reuse buffers that hold loaded weights."""

import os

import nki.isa as nisa
import nki.language as nl
from nkilib.core.moe.moe_tkg.mlp_tkg_gate_up_projection import _clamp_lower_upper_limit
from nkilib.core.utils.kernel_assert import kernel_assert

DEDUPE_ENV = "QWEN3_VL_MOE_DEDUPE"
DEDUPE_WS_ENV = "QWEN3_VL_MOE_DEDUPE_WS"
CH = 8  # slots a chunk (one load buffer)


def dedupe_experts_tkg(
    input_sb, t0, Tl, idx_src, aff_src, gate_up_all, down_all, out_view, H0, H1, I, K, E, act_fn, sbm,
    dn_engine=None, gate_clamp=(None, None), up_clamp=(None, None), ws=False,
):
    """input_sb [H0, T, H1] (h = h0 * H1 + h1); this core's tokens are t0 .. t0 + Tl.
    idx_src [T, K] int32 and aff_src [T, E] (dense routing weights) in HBM or SBUF.
    gate_up_all [E, H, 2, I], down_all [E, I, H] in HBM. out_view [H0, H1, Tl] (SBUF) gets the weighted expert sum.
    ws (QWEN3_VL_MOE_DEDUPE_WS=1): the weights are the stationary operand and the Tl tokens move, so a matmul streams Tl
    columns instead of 2I (gate/up) or 512 (down). gate/up lands as [2I, Tl] a slot and one PE transpose a slot puts it
    back to [Tl, 2I]; down takes [2I, 128] weight columns h = h0 * H1 + h1 for one h1 and lands as [H0, Tl] in the
    output layout, so the final transposes go too."""
    W = 2 * I
    Hs = H0 * H1
    n = 512
    S = Tl * K
    NCH = S // CH
    NB = Hs // n
    kernel_assert(S % CH == 0 and K <= CH, f"dedupe needs Tl * K a multiple of {CH}, got {Tl} x {K}")
    kernel_assert(W <= 128 and Tl <= 128 and Hs % n == 0, "dedupe shape limits")
    kernel_assert(sbm.is_auto_alloc(), "dedupe expects the auto SBUF/PSUM allocation of the fused decode")
    f32, bf16 = nl.float32, nl.bfloat16
    wdt = gate_up_all.dtype

    prefix = sbm.get_name_prefix()

    def psum(shape, name):
        return nl.ndarray(shape, dtype=f32, buffer=nl.psum, name=f"{prefix}{name}")

    def sb(shape, dtype, name):
        return sbm.alloc_stack(shape, dtype=dtype, name=name, buffer=nl.sbuf)

    # ---- routing: ids, weights, distinct list ----
    ids_i = sb((Tl, K), nl.int32, "dd_ids_i")
    nisa.dma_copy(dst=ids_i, src=idx_src[t0 : t0 + Tl, 0:K])
    ids_f = sb((Tl, K), f32, "dd_ids_f")
    nisa.tensor_copy(dst=ids_f, src=ids_i)
    aff = sb((Tl, E), f32, "dd_aff")
    nisa.dma_copy(dst=aff, src=aff_src[t0 : t0 + Tl, 0:E])
    iota_e = sb((Tl, E), f32, "dd_iota")
    nisa.iota(iota_e, pattern=[[1, E]], offset=0, channel_multiplier=0)

    M = sb((Tl, E), f32, "dd_m")
    nisa.tensor_scalar(dst=M, data=iota_e, op0=nl.equal, operand0=ids_f[0:Tl, 0:1])
    for k in range(1, K):
        nisa.scalar_tensor_tensor(
            dst=M, data=iota_e, op0=nl.equal, operand0=ids_f[0:Tl, k : k + 1], op1=nl.add, operand1=M
        )
    wtab = sb((Tl, E + 1), f32, "dd_wtab")  # column E stays 0: the padded slots' gather target
    nisa.memset(wtab[0:Tl, E : E + 1], value=0.0)
    nisa.tensor_tensor(dst=wtab[0:Tl, 0:E], data1=M, data2=aff, op=nl.multiply)

    m_bf = sb((Tl, E), bf16, "dd_m_bf")
    nisa.tensor_copy(dst=m_bf, src=M)
    ones_c = sb((Tl, 1), bf16, "dd_ones_c")
    nisa.memset(ones_c, value=1.0)
    pres_ps = psum((1, E), "dd_pres_ps")
    nisa.nc_matmul(pres_ps, ones_c, m_bf)
    pres = sb((1, E), f32, "dd_pres")
    nisa.tensor_copy(dst=pres, src=pres_ps)
    u_dma = sb((1, E + 1), nl.int32, "dd_u_dma")  # distinct ids, then -1 (skipped loads), then U
    # debug QWEN3_VL_MOE_DEDUPE_NOSKIP=1: pad with expert 0 (a real load) instead of an out-of-bounds skip
    noskip = os.environ.get("QWEN3_VL_MOE_DEDUPE_NOSKIP", "0") == "1"
    nisa.nonzero_with_count(dst=u_dma, src=pres, index_offset=0, padding_val=0 if noskip else -1)
    u_g = sb((1, E + 1), nl.int32, "dd_u_g")  # distinct ids, then E (the zero column), then U
    nisa.nonzero_with_count(dst=u_g, src=pres, index_offset=0, padding_val=E)

    # every token's partition gets the slot list and U
    u_row = sb((1, S + 1), bf16, "dd_u_row")  # ids <= E and U <= S are exact in bf16
    nisa.tensor_copy(dst=u_row[0:1, 0:S], src=u_g[0:1, 0:S])
    nisa.tensor_copy(dst=u_row[0:1, S : S + 1], src=u_g[0:1, E : E + 1])
    ones_r = sb((1, Tl), bf16, "dd_ones_r")
    nisa.memset(ones_r, value=1.0)
    ub_ps = psum((Tl, S + 1), "dd_ub_ps")
    nisa.nc_matmul(ub_ps, ones_r, u_row)
    ub_i = sb((Tl, S), nl.uint32, "dd_ub_i")
    nisa.tensor_copy(dst=ub_i, src=ub_ps[0:Tl, 0:S])
    A = sb((Tl, S), f32, "dd_a")
    nisa.nc_n_gather(dst=A, data=wtab, indices=ub_i)
    pad = sb((Tl, S), nl.uint8, "dd_pad")  # 1 where the slot is padding (its gather index is E)
    nisa.tensor_scalar(dst=pad, data=ub_ps[0:Tl, 0:S], op0=nl.equal, operand0=float(E))

    # ---- weights: two load buffers of CH slots ----
    gu_buf = [[sb((H0, H1, 2, I), wdt, f"dd_gu{b}_{j}") for j in range(CH)] for b in range(2)]
    dn_buf = [[sb((W, Hs), wdt, f"dd_dn{b}_{p}") for p in range(CH // 2)] for b in range(2)]
    dn_kw = {"engine": dn_engine} if dn_engine is not None else {}
    skip = nisa.oob_mode.error if noskip else nisa.oob_mode.skip
    hw = nisa.dge_mode.hwdge

    # debug QWEN3_VL_MOE_DEDUPE_STAGE (crash bisect, wrong outputs below "full"): "slots" builds the slot lists but
    # issues no weight loads; "loads" adds the skipped loads but not the padded-slot mask; "full" (default) is everything
    stage = os.environ.get("QWEN3_VL_MOE_DEDUPE_STAGE", "full")

    def load(c):
        if stage == "slots":
            return
        b = c % 2
        for j in range(CH):
            off = u_dma.ap(pattern=[[E + 1, 1], [1, 1]], offset=c * CH + j)
            nisa.dma_copy(
                dst=gu_buf[b][j], src=gate_up_all.select(dim=0, index=off).reshape_dim(dim=0, shape=(H0, H1)),
                dge_mode=hw, oob_mode=skip,
            )
            r = (j % 2) * I
            nisa.dma_copy(
                dst=dn_buf[b][j // 2].slice(dim=0, start=r, end=r + I), src=down_all.select(dim=0, index=off),
                dge_mode=hw, oob_mode=skip, **dn_kw,
            )

    dn_ct = os.environ.get("QWEN3_VL_MOE_DN_COLTILE", "0") == "1" and not ws and Tl <= 32 and NB <= 4
    if dn_ct:  # H block cc on partitions 32 * cc of one bank, computed in column tile cc
        acc_t = psum((128, n), "dd_acc_ct")
        acc = [acc_t[32 * cc : 32 * (cc + 1), 0:n] for cc in range(NB)]
    else:
        acc = None if ws else [psum((Tl, n), f"dd_acc{cc}") for cc in range(NB)]
    acc_ws = psum((H0, H1, Tl), "dd_acc_ws") if ws else None
    load(0)
    if NCH > 1:
        for p in range(CH // 2):  # finite stale rows for the second buffer's first (possibly partial) chunk
            nisa.memset(dn_buf[1][p], value=0.0, engine=nisa.gpsimd_engine)
        load(1)
    per_bank = n // W  # slots a gate/up PSUM bank
    nbank = (CH + per_bank - 1) // per_bank
    for c in range(NCH):
        b = c % 2
        coltile = os.environ.get("QWEN3_VL_MOE_GU_COLTILE", "0") == "1" and not ws and Tl <= 32
        if coltile:
            gct = psum((128, n), f"dd_gct{c}")  # slot j on partitions 32 * (j % 4), columns (j // 4) * 2I
        gu_ps = [psum((Tl, n), f"dd_gu_ps{c}_{q}") for q in range(nbank)]
        if ws:
            gT = psum((W, CH * Tl), f"dd_gT{c}")
        for h1 in range(H1):
            x = input_sb.slice(dim=1, start=t0, end=t0 + Tl).select(dim=2, index=h1)  # [H0, Tl]
            for j in range(CH):
                wj = gu_buf[b][j].flatten_dims(2, 3).select(dim=1, index=h1)  # [H0, 2I]
                if ws:
                    nisa.nc_matmul(gT[0:W, j * Tl : (j + 1) * Tl], wj, x, accumulate=(h1 > 0))
                elif coltile:
                    g, col = j % 4, (j // 4) * W
                    nisa.nc_matmul(gct[32 * g : 32 * g + Tl, col : col + W], x, wj, accumulate=(h1 > 0),
                                   tile_position=(0, 32 * g), tile_size=(128, 32))
                else:
                    q, col = j // per_bank, (j % per_bank) * W
                    nisa.nc_matmul(gu_ps[q][0:Tl, col : col + W], x, wj, accumulate=(h1 > 0))
        if ws:
            gTs = sb((W, CH * Tl), f32, f"dd_gTs{c}")
            nisa.tensor_copy(dst=gTs, src=gT)
            for j in range(CH):
                q, col = j // per_bank, (j % per_bank) * W
                nisa.nc_transpose(dst=gu_ps[q][0:Tl, col : col + W], data=gTs[0:W, j * Tl : (j + 1) * Tl])
        gu = sb((Tl, CH * W), f32, f"dd_gu_sb{c}")
        if coltile:
            for j in range(CH):
                g, col = j % 4, (j // 4) * W
                nisa.tensor_copy(dst=gu[0:Tl, j * W : (j + 1) * W], src=gct[32 * g : 32 * g + Tl, col : col + W])
        else:
            for q in range(nbank):
                j0, j1 = q * per_bank, min(CH, (q + 1) * per_bank)
                nisa.tensor_copy(dst=gu[0:Tl, j0 * W : j1 * W], src=gu_ps[q][0:Tl, 0 : (j1 - j0) * W])
        # padded slots: 0 written over whatever their stale weights gave (a select: 0 * NaN would be NaN)
        if stage == "full":
            nisa.tensor_copy_predicated(
                dst=gu.reshape_dim(dim=1, shape=(CH, W)), src=0.0,
                predicate=pad.ap(pattern=[[S, Tl], [1, CH], [0, W]], offset=c * CH),
            )
        g4 = gu.reshape_dim(dim=1, shape=(CH, 2, I))
        gate_v, up_v = g4.select(dim=2, index=0), g4.select(dim=2, index=1)  # [Tl, CH, I]
        _clamp_lower_upper_limit(gate_v, gate_clamp[0], gate_clamp[1])
        nisa.activation(dst=gate_v, op=act_fn, data=gate_v, scale=1.0)
        _clamp_lower_upper_limit(up_v, up_clamp[0], up_clamp[1])
        act = sb((Tl, CH * I), f32, f"dd_act{c}")
        act3 = act.reshape_dim(dim=1, shape=(CH, I))
        nisa.tensor_tensor(dst=act3, data1=gate_v, data2=up_v, op=nl.multiply)
        aff_b = A.ap(pattern=[[S, Tl], [1, CH], [0, I]], offset=c * CH)  # A[t, slot] over I
        nisa.tensor_tensor(dst=act3, data1=act3, data2=aff_b, op=nl.multiply)

        tp = psum((W, (CH // 2) * Tl), f"dd_tp{c}")
        for p in range(CH // 2):
            nisa.nc_transpose(dst=tp[0:W, p * Tl : (p + 1) * Tl], data=act[0:Tl, p * W : (p + 1) * W])
        act_t = sb((W, (CH // 2) * Tl), wdt, f"dd_act_t{c}")
        nisa.tensor_copy(dst=act_t, src=tp)
        for p in range(CH // 2):
            if ws:
                dn_v = dn_buf[b][p].reshape_dim(dim=1, shape=(H0, H1))  # [2I, H0, H1]
                for h1 in range(H1):
                    nisa.nc_matmul(
                        acc_ws.select(dim=1, index=h1), dn_v.select(dim=2, index=h1),
                        act_t[0:W, p * Tl : (p + 1) * Tl], accumulate=not (c == 0 and p == 0),
                    )
                continue
            for cc in range(NB):
                nisa.nc_matmul(
                    acc[cc][0:Tl, 0:n], act_t[0:W, p * Tl : (p + 1) * Tl],
                    dn_buf[b][p].slice(dim=1, start=cc * n, end=(cc + 1) * n),
                    accumulate=not (c == 0 and p == 0),
                    **(dict(tile_position=(0, 32 * cc), tile_size=(128, 32)) if dn_ct else {}),
                )
        if c + 2 < NCH:
            load(c + 2)

    if ws:
        nisa.tensor_copy(dst=out_view, src=acc_ws)
        return
    # [Tl, H] (h = h0 * H1 + h1) -> out_view [H0, H1, Tl]
    stage = sb((Tl, Hs), f32, "dd_stage")
    for cc in range(NB):
        nisa.tensor_copy(dst=stage[0:Tl, cc * n : (cc + 1) * n], src=acc[cc][0:Tl, 0:n])
    stage_v = stage.reshape_dim(dim=1, shape=(H0, H1))
    tpo = psum((H0, H1, Tl), "dd_tpo")
    for h1 in range(H1):
        nisa.nc_transpose(dst=tpo.select(dim=1, index=h1), data=stage_v.select(dim=2, index=h1))
    nisa.tensor_copy(dst=out_view, src=tpo)
