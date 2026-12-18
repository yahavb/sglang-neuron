# SPDX-License-Identifier: Apache-2.0
"""SGLang's own NGRAM speculative decoding on Neuron, opt-in with SGLANG_NEURON_SPEC_VERIFY_TOKENS=<k + 1>.

SGLang's NGRAMWorker drafts (its host n-gram corpus), verifies and accepts; the plugin adds only what Neuron needs:

- the verify forward (ForwardMode.TARGET_VERIFY) runs on the decode graphs, which take k + 1 query tokens per request
  when this is set: the decode attention kernel (nkilib attention_block_tkg) runs S_tkg = k + 1 active tokens per row,
  the prior from the cache and the active tokens causally among themselves; every other op of the decode graph runs
  on its token rows as it does for a decode batch (attention/backend.build_metadata, graph_runner.plan_step and
  models/transformer/model.py);
- the target's greedy token of every verify row comes from the graph's device sampler, which returns token ids and
  no logits: the verify's logits are a carrier whose argmax is those ids (ArgmaxCarrier), so SGLang's eagle_sample
  runs its own greedy tree verification on them;
- host (torch) forms of the device ops the NGRAM worker calls that have only CUDA/HIP/MUSA/NPU/XPU or SGLang-CPU-build
  paths, with no out-of-tree platform seam: reconstruct_indices_from_tree_mask_func, verify_tree_greedy_func,
  fill_front_out_cache_loc_func and fill_accept_out_cache_loc_func (assign_extend_cache_locs has a seam:
  Platform.get_speculative_cache_locs_fn).

Served: --speculative-algorithm NGRAM --speculative-num-draft-tokens <k + 1> --speculative-ngram-max-bfs-breadth 1
--disable-overlap-schedule, greedy requests. The draft tree must be a chain whose padding rows hang off the root
(what the corpus builds at breadth 1), so a verify row's ancestors are the earlier rows at smaller depth; the verify's
metadata refuses any other tree."""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENV = "SGLANG_NEURON_SPEC_VERIFY_TOKENS"
ALGORITHM = "NGRAM"


def verify_tokens() -> int:
    """k + 1, the query tokens a verify row runs (0: off)."""
    value = int(os.environ.get(ENV, "0") or 0)
    if value < 0 or value == 1 or value > 8:
        raise ValueError(f"{ENV}={value}: the verify runs 2 to 8 tokens per request (nkilib attention_block_tkg's "
                         "S_tkg <= 8), or 0 for off")
    return value


def enabled() -> bool:
    return verify_tokens() > 0


def serves(algorithm) -> bool:
    name = getattr(algorithm, "name", algorithm)
    return enabled() and isinstance(name, str) and name.upper() == ALGORITHM


def launch_problems(server_args) -> list:
    if not serves(getattr(server_args, "speculative_algorithm", None)):
        return []
    s = verify_tokens()
    problems = []
    given = getattr(server_args, "speculative_num_draft_tokens", None)
    if given is not None and int(given) != s:
        problems.append(f"--speculative-num-draft-tokens {given} (the verify graphs run {ENV}={s})")
    breadth = getattr(server_args, "speculative_ngram_max_bfs_breadth", None)
    if breadth is not None and int(breadth) != 1:
        problems.append(f"--speculative-ngram-max-bfs-breadth {breadth} (the verify attends a chain: set 1)")
    if not getattr(server_args, "disable_overlap_schedule", False):
        problems.append("the overlap schedule (the verify reads its target tokens on the host: "
                        "--disable-overlap-schedule)")
    return problems


# --- the verify's target tokens as logits ---------------------------------------------------------------------------

class ArgmaxCarrier(torch.Tensor):
    """[rows, 1] zeros that stand in for a verify's [rows, vocab] logits: argmax over the last dim returns the
    target's greedy token of each row, which the device sampler already computed. Every other op sees a plain
    tensor (SGLang's NaN probes on the logits)."""

    @staticmethod
    def __new__(cls, tokens: torch.Tensor):
        base = torch.zeros((tokens.shape[0], 1), dtype=torch.float32)
        obj = torch.Tensor._make_subclass(cls, base)
        obj._tokens = tokens.reshape(-1).to(torch.int64)
        return obj

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.argmax, torch.Tensor.argmax) and args and isinstance(args[0], ArgmaxCarrier):
            dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
            if dim not in (-1, 1):
                raise RuntimeError(f"ArgmaxCarrier: argmax over dim {dim}; the carrier holds a row's argmax only")
            return args[0]._tokens.clone()
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)


def verify_logits(tokens: torch.Tensor) -> torch.Tensor:
    return ArgmaxCarrier(tokens)


# --- host forms of the NGRAM worker's device ops ---------------------------------------------------------------------

def reconstruct_indices_from_tree_mask_func(tree_mask, verified_seq_len, positions, retrieve_index,
                                            retrieve_next_token, retrieve_next_sibling, batch_size: int,
                                            draft_token_num: int) -> None:
    """REPLACE: the torch form of SGLang's kernel (reconstruct_tree._reconstruct_tree_mask_kernel), in place."""
    if batch_size == 0:
        return
    n = draft_token_num
    m = tree_mask.reshape(batch_size, n, n).to(torch.bool)
    idx = torch.arange(n)
    ancestors = m & (idx[None, None, :] < idx[None, :, None])  # [b, i, j]: j < i
    depth = ancestors.sum(-1)
    positions.view(batch_size, n).copy_(depth.to(torch.int64) + verified_seq_len.reshape(-1, 1)[:batch_size].long())
    retrieve_index.view(batch_size, n).copy_(torch.arange(batch_size * n).view(batch_size, n))
    parent = torch.where(ancestors, idx[None, None, :].expand_as(ancestors), torch.full_like(ancestors, -1,
                                                                                            dtype=torch.long)).amax(-1)
    # first child of column t: the smallest row k > t with ancestors[k, t]
    rows = idx[None, :, None].expand(batch_size, n, n)
    first_child = torch.where(ancestors, rows, torch.full_like(rows, n)).amin(1)
    retrieve_next_token.view(batch_size, n).copy_(torch.where(first_child < n, first_child, -1))
    same = (parent[:, :, None] == parent[:, None, :]) & (idx[None, :, None] > idx[None, None, :])  # [b, k, t]
    first_sibling = torch.where(same, rows, torch.full_like(rows, n)).amin(1)
    retrieve_next_sibling.view(batch_size, n).copy_(torch.where((parent >= 0) & (first_sibling < n), first_sibling, -1))


def verify_tree_greedy_func(predicts, accept_index, accept_token_num, candidates, retrieve_index, retrieve_next_token,
                            retrieve_next_sibling, target_predict, topk: int = -1):
    """REPLACE: SGLang's greedy tree verification (spec_tree.verify_tree_greedy_kernel_triton) on host tensors."""
    bs, n = candidates.shape
    depth = accept_index.shape[1]
    cand = candidates.tolist()
    rindex = retrieve_index.reshape(bs, n).tolist()
    nxt = retrieve_next_token.reshape(bs, n).tolist()
    sib = retrieve_next_sibling.reshape(bs, n).tolist()
    target = target_predict.reshape(-1).tolist()
    pred = predicts.reshape(-1)
    acc = accept_index
    for b in range(bs):
        last = rindex[b][0]
        acc[b, 0] = last
        num, cur = 0, 0
        for j in range(1, depth):
            cur = nxt[b][cur]
            tok = target[last]
            found = False
            while cur != -1:
                if cand[b][cur] == tok:
                    pred[last] = tok
                    num += 1
                    acc[b, num] = rindex[b][cur]
                    last = rindex[b][cur]
                    found = True
                    break
                cur = sib[b][cur]
            if not found:
                break
        accept_token_num[b] = num
        pred[last] = target[last]
    return predicts, accept_index, accept_token_num


def assign_extend_cache_locs(req_pool_indices, req_to_token, start_offset, end_offset, batch_size: int,
                             draft_token_num: int, device) -> torch.Tensor:
    """Platform.get_speculative_cache_locs_fn: request i's req_to_token slots [start_i, end_i), in batch order."""
    rows = req_pool_indices.reshape(-1)[:batch_size].long()
    starts = start_offset.reshape(-1)[:batch_size].long()
    lens = end_offset.reshape(-1)[:batch_size].long() - starts
    total = int(lens.sum())
    first = torch.cumsum(lens, 0) - lens
    cols = starts.repeat_interleave(lens) + torch.arange(total) - first.repeat_interleave(lens)
    return req_to_token[rows.repeat_interleave(lens), cols].to(torch.int64)


def fill_front_out_cache_loc_func(num_front, out_cache_loc, front_out_cache_loc):
    """REPLACE: the first num_front[i] slots of request i's verify window, packed."""
    bs = num_front.numel()
    window = out_cache_loc.view(bs, -1)
    keep = torch.arange(window.shape[1])[None, :] < num_front.reshape(-1, 1).long()
    picked = window[keep]
    front_out_cache_loc[: picked.numel()] = picked.to(front_out_cache_loc.dtype)


def fill_accept_out_cache_loc_func(accept_index, out_cache_loc, accept_out_cache_loc, size: int):
    """REPLACE: out_cache_loc of every accepted row (accept_index != -1), packed in order."""
    flat = accept_index.reshape(-1)[:size].long()
    picked = out_cache_loc[flat[flat != -1]]
    accept_out_cache_loc[: picked.numel()] = picked.to(accept_out_cache_loc.dtype)


def chain_rule_mask(positions_by_row: torch.Tensor) -> torch.Tensor:
    """[B, S, S] bool: row r attends row c iff c == r or (c < r and its depth is smaller) - the graphs' active mask."""
    s = positions_by_row.shape[-1]
    idx = torch.arange(s, device=positions_by_row.device)
    earlier = idx[None, :] < idx[:, None]
    shallower = positions_by_row[:, None, :] < positions_by_row[:, :, None]
    return (earlier[None] & shallower) | torch.eye(s, dtype=torch.bool, device=positions_by_row.device)[None]


def check_tree(custom_mask, positions: torch.Tensor, bs: int, s: int) -> None:
    """Refuse a draft tree the graphs' active mask does not attend exactly (check_tree's chain rule)."""
    if custom_mask is None or custom_mask.numel() != bs * s * s:
        return
    want = chain_rule_mask(positions.reshape(bs, s).long())
    got = custom_mask.reshape(bs, s, s).to(torch.bool)
    if not torch.equal(want, got):
        raise RuntimeError(f"{ENV}: a draft tree the verify graphs do not attend (each row must attend exactly the "
                           "earlier rows at smaller depth: launch with --speculative-ngram-max-bfs-breadth 1)")


# --- registration ----------------------------------------------------------------------------------------------------

def _import_reconstruct_tree():
    """SGLang's reconstruct_tree imports sgl_kernel at module load on any engine but CUDA, HIP and XPU, and the Neuron
    image has no sgl_kernel: import it as on XPU (its Triton path, never called: the REPLACE below)."""
    import sys

    name = "sglang.kernels.ops.speculative.reconstruct_tree"
    if name in sys.modules:
        return
    import sglang.srt.utils as utils

    real = utils.is_xpu
    utils.is_xpu = lambda: True
    try:
        import importlib

        module = importlib.import_module(name)
    finally:
        utils.is_xpu = real
    module._is_xpu = False


def register(registry, replace) -> None:
    if not enabled():
        return
    _import_reconstruct_tree()
    for target in ("sglang.kernels.ops.speculative.reconstruct_tree.reconstruct_indices_from_tree_mask_func",
                   "sglang.srt.speculative.ngram_worker.reconstruct_indices_from_tree_mask_func"):
        registry.register(target, reconstruct_indices_from_tree_mask_func, replace)
    for target in ("sglang.kernels.ops.speculative.spec_tree.verify_tree_greedy_func",
                   "sglang.srt.speculative.eagle_utils.verify_tree_greedy_func"):
        registry.register(target, verify_tree_greedy_func, replace)
    for target in ("sglang.kernels.ops.speculative.cache_locs.fill_front_out_cache_loc_func",
                   "sglang.srt.speculative.spec_utils.fill_front_out_cache_loc_func"):
        registry.register(target, fill_front_out_cache_loc_func, replace)
    for target in ("sglang.kernels.ops.speculative.eagle.fill_accept_out_cache_loc_func",
                   "sglang.srt.speculative.spec_utils.fill_accept_out_cache_loc_func"):
        registry.register(target, fill_accept_out_cache_loc_func, replace)
    import sglang.srt.speculative.ngram_worker as ngram_worker

    # the verify's tree mask as the corpus builds it ([bs * S * S]), not prefixed per request with a row of ones per
    # prior token, which the graphs do not read (they mask the prior by position)
    ngram_worker.USE_FULL_MASK = False
    logger.info("[neuron] NGRAM speculative decoding: %s=%d, SGLang's NGRAM worker on the decode graphs",
                ENV, verify_tokens())
