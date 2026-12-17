# SPDX-License-Identifier: Apache-2.0
"""Decode experts in nkilib moe_tkg's selective-expert mode: each token reads only the top-k experts it was routed to.

The all-expert mode (ops/moe/moe_tkg_bf16) reads every local expert's weights on every decode step and masks the
unselected ones, so at batch 1 a step streams all E experts (128 for Qwen3-VL-30B-A3B) where the token uses K (8).
Selective mode indexes the experts by expert_index, so every expert must be local: no EP, each expert's intermediate
dimension split over the attention TP ranks instead."""

import nki
import torch
from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
from torch import Tensor

from sglang_neuron.backend.stack import wrap_nki
from sglang_neuron.ops.moe.moe_tkg_bf16 import MAX_TOKENS, moe_experts
from sglang_neuron.utils.hardware_config import get_logical_nc_config
from sglang_neuron.utils.neuron_utils import can_run_kernel


@nki.jit
def _moe_tkg_selective(hidden, gate_up, down, affinities, index):
    return moe_tkg(
        hidden, gate_up, down, affinities, index,
        is_all_expert=False,
        activation_fn=ActFnType.SiLU,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
    )


def selective_moe_experts(hidden: Tensor, *, gate_up: Tensor, down: Tensor, affinities: Tensor, index: Tensor,
                          rank_id: Tensor) -> Tensor:
    """moe_experts' contract (gate_up [E, H, 2, I], down [E, I, H], affinities [T, E] fp32, index [T, K] int32) with
    every expert local; on a CPU the all-expert torch path, which computes the same sum."""
    if not can_run_kernel(hidden):
        return moe_experts(hidden, gate_up=gate_up, down=down, affinities=affinities, index=index, rank_id=rank_id)
    kernel = wrap_nki(_moe_tkg_selective)[get_logical_nc_config()]
    tiles = [kernel(hidden[s:s + MAX_TOKENS], gate_up, down, affinities[s:s + MAX_TOKENS], index[s:s + MAX_TOKENS])
             for s in range(0, hidden.shape[0], MAX_TOKENS)]
    return tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=0)
