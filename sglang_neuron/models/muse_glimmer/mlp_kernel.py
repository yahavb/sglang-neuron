"""Muse-Glimmer decode MLP as one NKI kernel over the two physical cores of an LNC=2 rank (MUSE_GLIMMER_MY_MLP).

Layout (both graphs use it, so prefill and decode share the parameters): this rank's I / tp intermediate columns are
split in two halves, one per physical core, each padded with zero columns to a multiple of 128 (IPH):

    gate_up [2, H, 2 * IPH]: [q] = [gate half q | up half q]
    down    [2, IPH, H]:     [q] = down rows of half q

The padding is exact: silu(0) * 0 = 0 and zero rows of down add nothing.

Kernel (one token, B = 1), program p of 2: weights stationary, x moving as one column per 128 rows, so the
gate_up output lands as columns [128, tiles] (the layout the down projection consumes, no transposes); p computes
its half of I and its partial down projection; one sendrecv sums the two partials. Weight copies go through the
GpSimd software DGE only (copies issued from the Scalar engine cost it time it needs for the activations).
Measured at TP=16 shapes, 26 layers: 64.8 us a layer against 69.3 for the torch matmuls (rel err 0.0023 vs fp32).
"""

import functools

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
MCH = 512  # gate_up columns per weight copy


def padded_half(rows: int) -> int:
    """Each core's half of ``rows`` intermediate columns, padded to a multiple of 128."""
    half = rows // 2
    return (half + P - 1) // P * P


def _wdma(dst, src):
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.swdge)


@nki.jit
def mlp_decode_lnc2(x, gate_up, down):
    """x [1, H] bf16, gate_up [2, H, 2 * IPH], down [2, IPH, H] -> [1, H] bf16 (this rank's partial, pre all-reduce)."""
    H = x.shape[1]
    IPH = gate_up.shape[2] // 2
    H1, I1 = H // P, IPH // P
    W2 = 2 * IPH  # one core's gate_up columns
    p = nl.program_id(0)
    n_gu = (W2 + MCH - 1) // MCH
    # this core's gate_up weights first: they depend on nothing
    pre = []
    for c in range(n_gu):
        cn = min(MCH, W2 - c * MCH)
        t = nl.ndarray((P, H1, MCH), dtype=nl.bfloat16, buffer=nl.sbuf)
        _wdma(t[:, :, 0:cn], gate_up.ap(pattern=[[W2, P], [P * W2, H1], [1, cn]], offset=p * H * W2 + c * MCH))
        pre.append(t)
    # x as columns: rows of 128 contiguous elements, one PE transpose
    xr = nl.ndarray((H1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=x.ap(pattern=[[P, H1], [1, P]], offset=0))
    xps = nl.ndarray((P, H1), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=xps, data=xr)
    xT = nl.ndarray((P, H1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xT, src=xps)
    NT = W2 // P
    guc = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(n_gu):
        w = pre[c]
        cn = min(MCH, W2 - c * MCH)
        for j in range(cn // P):
            ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            for k in range(H1):
                nisa.nc_matmul(ps, w[:, k, j * P:(j + 1) * P], xT[:, k:k + 1])
            col = c * (MCH // P) + j
            nisa.tensor_copy(dst=guc[:, col:col + 1], src=ps)
    # silu(gate) * up in fp32, rounded to bf16 once
    sg = nl.ndarray((P, I1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=guc[:, 0:I1])
    g1 = nl.ndarray((P, I1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=g1, data1=sg, data2=guc[:, 0:I1], op=nl.multiply)
    hT = nl.ndarray((P, I1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hT, data1=g1, data2=guc[:, I1:2 * I1], op=nl.multiply)
    oc = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.sbuf)
    for c0 in range(0, H, MCH):
        cn = min(MCH, H - c0)
        wd = nl.ndarray((P, I1, MCH), dtype=nl.bfloat16, buffer=nl.sbuf)
        _wdma(wd[:, :, 0:cn], down.ap(pattern=[[H, P], [P * H, I1], [1, cn]], offset=p * IPH * H + c0))
        for j in range(cn // P):
            ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            for t in range(I1):
                nisa.nc_matmul(ps, wd[:, t, j * P:(j + 1) * P], hT[:, t:t + 1])
            col = c0 // P + j
            nisa.tensor_copy(dst=oc[:, col:col + 1], src=ps)
    other = nl.ndarray((P, H1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.sendrecv(src=oc, dst=other, send_to_rank=(1 - p), recv_from_rank=(1 - p), pipe_id=0)
    tot = nl.ndarray((P, H1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=tot, data1=oc, data2=other, op=nl.add)
    tps = nl.ndarray((H1, P), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=tps, data=tot)
    orow = nl.ndarray((H1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=orow, src=tps)
    out = nl.ndarray((1, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    # both cores hold the same sum; both write it
    nisa.dma_copy(dst=out.ap(pattern=[[P, H1], [1, P]], offset=0), src=orow)
    return out


@functools.cache
def wrapped_mlp_decode_lnc2():
    """``wrap_nki(mlp_decode_lnc2)``, built on first use (inside the worker, after it claims its cores)."""
    from torch_neuronx.nki_hop import wrap_nki

    return wrap_nki(mlp_decode_lnc2)
