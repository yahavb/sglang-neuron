# SPDX-License-Identifier: Apache-2.0
"""nkilib's shard-on-block moe_cte leaves the last block's weight-reuse flag unwritten; this patch zeroes it.

bwmm_shard_on_block.compute_same_weights_block_parallel_hbm builds, per core, a flag for each of the core's blocks:
1 when the block's expert is the one of the core's previous block, so the kernel skips the block's weight load and
reuses the weights already in SBUF. It compares block j with block j + 1 for j < (N - shard_id - 2) // 2, capped at
n_blocks_per_shard - 1, and stores entry j + 1, with entry 0 set to 0. The core that owns block N - 1 (core 0 when N is
odd, core 1 when it is even) therefore never writes that block's entry. The entries are private HBM, so the
block reads whatever the memory held: when it is nonzero, the block skips its weight load and runs on the previous
block's expert weights. Its tokens then get the wrong expert's output for that one of their top-k experts.

The served kernel avoids it only because its block count is the worst case for the chunk, so block N - 1 is almost
always an empty padding block, where the flag changes nothing. A routing that fills every block, or a call over just
the filled blocks, hits it. Repro (one rank, trn3, LNC2: scripts/moe_prefill_bench diagnostics): 512 tokens, 100 real,
top-8 of 128 experts, 128 filled blocks; the kernel over exactly those 128 blocks returns 7 of the 100 tokens wrong,
every one routed to expert 127, the expert of block 127 = N - 1, and the same call over 130 blocks is exact.

The patch wraps the function and writes 0 into every entry it did not compute (j + 1 > the last j it compared, up to
n_blocks_per_shard - 1). A 0 means "load the weights", which is always correct, so the patch can only add a weight
load the kernel would otherwise have skipped."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_PATCHED = False


def apply() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import nki.isa as nisa
    import nki.language as nl
    from nkilib.core.moe.moe_cte import bwmm_shard_on_block as mod

    original = mod.compute_same_weights_block_parallel_hbm

    def compute_same_weights_block_parallel_hbm(N, block_to_expert, num_shards, shard_id, shard_strat):
        flags = original(N, block_to_expert, num_shards, shard_id, shard_strat)
        n_blocks_per_shard = -(-N // num_shards)
        compared = min((N - shard_id - 2) // 2, n_blocks_per_shard - 1)
        first_unset = max(compared, 0) + 1
        unset = n_blocks_per_shard - first_unset
        if unset > 0:
            # a uint8 memset over a free size that is a multiple of 4 (the kernel's own alignment workaround)
            zeros = nl.ndarray((1, -(-unset // 4) * 4), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.memset(dst=zeros, value=0)
            nisa.dma_copy(dst=flags.ap(pattern=[[n_blocks_per_shard, 1], [1, unset]], offset=first_unset),
                          src=zeros[0:1, 0:unset])
        return flags

    mod.compute_same_weights_block_parallel_hbm = compute_same_weights_block_parallel_hbm
    _PATCHED = True
    logger.info("[neuron] moe_cte shard-on-block: the last block's weight-reuse flag is zeroed (moe_cte_reuse_flag)")
