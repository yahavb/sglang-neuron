"""In-trace swap for nkilib attention_block_tkg (QWEN3_VL_MOE_ATTN_HWDGE=1): its QKV and O-projection weight loads on the
hardware DMA queues instead of the software (GpSimd-driven) ones.

Why: the single-core profile of the fused kernel at the TP2 shapes (H=2048, 16 q / 2 kv heads) shows 466 of 479 MB
read per graph going through software DGE (143k packets, ~3.2 KB each), the GpSimd engine 60% busy driving it, and
hardware DGE ~1%. nkilib's qkv_tkg / output_projection_tkg call nisa.dma_copy without a dge_mode. The experts kernel
got its loads near the HBM floor once they were on hwdge (the video track, qwen3-vl video branch b41d5c0).

How: while the kernel traces, the `nisa` name inside those two modules points at a proxy whose dma_copy defaults
dge_mode to hwdge (an explicit dge_mode is kept). Everything else in the kernel (K/V cache reads and the in-kernel
cache write, attention) is unchanged.
"""

import contextlib
import os
import sys


def enabled() -> bool:
    return os.environ.get("QWEN3_VL_MOE_ATTN_HWDGE", "0") == "1"


class _NisaHwdge:
    def __init__(self, nisa, tag):
        self._nisa, self._tag, self.calls = nisa, tag, 0

    def __getattr__(self, name):
        return getattr(self._nisa, name)

    def dma_copy(self, *args, **kwargs):
        if kwargs.get("dge_mode") is None:
            kwargs["dge_mode"] = self._nisa.dge_mode.hwdge
            self.calls += 1
        return self._nisa.dma_copy(*args, **kwargs)


@contextlib.contextmanager
def hwdge_weight_loads():
    import importlib

    import nki.isa as nisa

    # by module path: the packages also export functions of the same names
    qkv_mod = importlib.import_module("nkilib.core.qkv.qkv_tkg")
    op_mod = importlib.import_module("nkilib.core.output_projection.output_projection_tkg")

    proxies = {m: _NisaHwdge(nisa, m.__name__.rsplit(".", 1)[-1]) for m in (qkv_mod, op_mod)}
    for m, p in proxies.items():
        m.nisa = p
    try:
        yield
    finally:
        for m in proxies:
            m.nisa = nisa
        print("KMM attention hwdge traced: " + ", ".join(f"{p._tag} {p.calls} dma_copy -> hwdge" for p in proxies.values()),
              file=sys.stderr, flush=True)


def maybe():
    return hwdge_weight_loads() if enabled() else contextlib.nullcontext()
