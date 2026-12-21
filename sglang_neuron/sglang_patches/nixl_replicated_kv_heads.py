# SPDX-License-Identifier: Apache-2.0
"""Opt-in (SGLANG_NEURON_PD_REPLICATED_KV_HEADS=1, prefill): a NIXL prefill serves a decode of a larger TP when both
replicate the KV heads (total KV heads <= prefill TP < decode TP), e.g. Qwen3-VL-30B-A3B's 4 KV heads on a TP16 prefill
and a TP32 decode.

Each rank of either server then holds exactly one KV head, so a decode rank's pages are a whole-slot copy of one
prefill rank's (decode rank r pairs with prefill rank r // (decode TP / prefill TP), which holds the same head).
Upstream's ``_init_hetero_tp_prep_handle`` counts the head groups one prefill rank feeds as
``decode_tp // prefill_tp // (decode_tp // total_kv_heads)``, which is 0 here (32 // 16 // 8), and its tiling assert
refuses every decode peer at registration. With the total head count read as the prefill TP for that call, every
number it derives is the one-head-a-rank layout's: one group, group index 0, one head a token, source head 0.

Upstream: the group count should be ``max(1, ...)``."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

ENV = "SGLANG_NEURON_PD_REPLICATED_KV_HEADS"
_NIXL = "sglang.srt.disaggregation.nixl.conn"
_TARGETS_MD5 = {
    (_NIXL, "NixlKVManager._init_hetero_tp_prep_handle"): "85727ce66c9512bc9be63136dc52db2f",
}


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def init_hetero_tp_prep_handle(original_fn, self, peer_name, decode_kv_args, *args, **kwargs):
    """AROUND NixlKVManager._init_hetero_tp_prep_handle: a replicated-heads pairing is prepared as one head a rank."""
    prefill_tp, decode_tp = int(self.attn_tp_size), int(decode_kv_args.decode_tp_size)
    kv_args = self.kv_args
    total = int(getattr(kv_args, "total_kv_head_num", 0) or 0) or int(kv_args.kv_head_num) * prefill_tp
    if not (total <= prefill_tp < decode_tp and decode_tp % prefill_tp == 0 and int(kv_args.kv_head_num) == 1):
        return original_fn(self, peer_name, decode_kv_args, *args, **kwargs)
    had = hasattr(kv_args, "total_kv_head_num")
    saved = getattr(kv_args, "total_kv_head_num", None)
    kv_args.total_kv_head_num = prefill_tp
    try:
        result = original_fn(self, peer_name, decode_kv_args, *args, **kwargs)
    finally:
        if had:
            kv_args.total_kv_head_num = saved
        else:
            del kv_args.total_kv_head_num
    logger.info("prefill rank %s: decode peer %s (TP %s, rank %s) prepared as one replicated KV head a rank (%s KV "
                "heads, prefill TP %s)", kv_args.engine_rank, peer_name, decode_tp, decode_kv_args.decode_tp_rank,
                total, prefill_tp)
    return result


def register(registry, around) -> None:
    from sglang_neuron.sglang_patches import source_guard

    source_guard.check_targets(_TARGETS_MD5, __name__)
    registry.register(f"{_NIXL}.NixlKVManager._init_hetero_tp_prep_handle", init_hetero_tp_prep_handle, around)
