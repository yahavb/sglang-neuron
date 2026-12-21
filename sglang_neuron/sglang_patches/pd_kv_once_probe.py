# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_PD_KV_ONCE_PROBE=1 on a PD prefill (measurement only, wrong answers): each KV head's bytes cross once.

With more attention-TP ranks than KV heads (Qwen3-VL-30B-A3B at TP16: 4 KV heads, each held by 4 ranks), every rank of
a head sends the head's whole KV to its decode peer, so 3/4 of the KV bytes on the wire are copies. A transfer that
sends each head once would have each of a head's R ranks send 1/R of the layers, and the decode fan the others out over
the device fabric. This probe is the wire half only: prefill rank r sends to its decode peer only the K and V entries
of the layers l with l % R == r % R (R = attn TP / KV heads), so the wire carries each head once, spread over all
ranks, and the decode's other layers keep whatever they held. The decode's answers are wrong; the transfer's time, its
status and the decode's pickup are what it measures. It wraps upstream's prepped KV send (send_kvcache) with the
layer entries filtered; everything else, the aux row and the status, is upstream's."""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

ENV = "SGLANG_NEURON_PD_KV_ONCE_PROBE"
_CONN = "sglang.srt.disaggregation.nixl.conn"
TARGET = (_CONN, "NixlKVManager.send_kvcache")


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _replicas(manager) -> int:
    from sglang.srt.disaggregation.common.conn import resolve_total_kv_heads

    heads = int(resolve_total_kv_heads(manager.kv_args, manager.attn_tp_size))
    return max(1, int(manager.attn_tp_size) // max(1, heads))


def send_kvcache(original, self, peer_name, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, dst_gpu_id,
                 dst_mem_kind="VRAM"):
    """AROUND NixlKVManager.send_kvcache: the prepped WRITE of this rank's share of the layers only."""
    reps = _replicas(self)
    if reps <= 1 or "" not in self.prep_handles or peer_name not in self.prep_handles:
        return original(self, peer_name, prefill_kv_indices, dst_kv_ptrs, dst_kv_indices, dst_gpu_id,
                        dst_mem_kind=dst_mem_kind)
    from sglang.srt.disaggregation.nixl.conn import repeat_indices_over_layers

    info = self.decode_kv_args_table[peer_name]
    num_slots_dst = info.dst_num_slots if info.dst_num_slots is not None else self._num_slots_src
    entries = len(self.kv_args.kv_item_lens)
    layers = entries // 2
    share = int(self.attn_tp_rank) % reps
    keep = np.array([e for e in range(entries) if (e % layers) % reps == share], dtype=np.int32)
    src = repeat_indices_over_layers(np.asarray(prefill_kv_indices, dtype=np.int32), entries, self._num_slots_src)
    dst = repeat_indices_over_layers(np.asarray(dst_kv_indices, dtype=np.int32), entries, num_slots_dst)
    n = len(prefill_kv_indices)
    rows = (keep[:, None] * n + np.arange(n, dtype=np.int32)[None, :]).ravel()
    handle = self.agent.make_prepped_xfer("WRITE", self.prep_handles[""], src[rows], self.prep_handles[peer_name],
                                          dst[rows])
    if not handle:
        raise RuntimeError("KV once probe: failed to create the prepped transfer")
    self._post_xfer(handle, "KV once probe: failed to post the prepped transfer")
    if not getattr(self, "_kv_once_logged", False):
        self._kv_once_logged = True
        logger.warning("[neuron] %s: rank %d sends %d of %d KV entries (share %d of %d); the decode's answers are "
                       "wrong", ENV, self.attn_tp_rank, len(keep), entries, share, reps)
    return handle


def register(registry, around) -> None:
    """On a PD prefill with SGLANG_NEURON_PD_KV_ONCE_PROBE=1."""
    registry.register(f"{TARGET[0]}.{TARGET[1]}", send_kvcache, around)
