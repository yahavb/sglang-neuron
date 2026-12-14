# SPDX-License-Identifier: Apache-2.0
"""The profile and trace switches more than one module reads, one accessor each."""

from __future__ import annotations

import os


def profile_dir(environ=os.environ) -> str:
    """SGLANG_NEURON_PROFILE_DIR: where the device profiles go."""
    return environ.get("SGLANG_NEURON_PROFILE_DIR") or "/tmp/neuron_profile"


def ranks(name: str, kind: str, environ=os.environ):
    """``name`` as a set of ``kind`` ranks (a comma list of ints >= 0), or None when it is unset or empty; a malformed
    value raises naming the variable."""
    raw = environ.get(name, "")
    if not raw.strip():
        return None
    try:
        parsed = {int(r) for r in raw.split(",") if r.strip()}
    except ValueError:
        parsed = set()
    if not parsed or min(parsed) < 0:
        raise ValueError(f"{name}={raw!r}: give comma-separated {kind} ranks >= 0, e.g. 0 or 0,64")
    return parsed


def profile_ranks(environ=os.environ) -> set:
    """SGLANG_NEURON_PROFILE_RANKS: the local ranks whose runtime device and system profile runs from process start
    (none when unset)."""
    return ranks("SGLANG_NEURON_PROFILE_RANKS", "local", environ) or set()


def profile_device_mode(environ=os.environ) -> str:
    """SGLANG_NEURON_PROFILE_DEVICE_MODE, the device mode of the SGLANG_NEURON_PROFILE_RANKS profile: model (the
    default) profiles one execution of each program, session every execution while the profile is on."""
    value = environ.get("SGLANG_NEURON_PROFILE_DEVICE_MODE") or "model"
    if value not in ("model", "session"):
        raise ValueError(f"SGLANG_NEURON_PROFILE_DEVICE_MODE={value!r}: set it to model or session, or leave it unset")
    return value


def host_trace_dir(environ=os.environ) -> str:
    """SGLANG_NEURON_HOST_TRACE: the directory of the scheduler loop's per-rank timelines; empty when the trace is
    off."""
    return environ.get("SGLANG_NEURON_HOST_TRACE", "")


def host_trace_spans(environ=os.environ) -> list:
    """SGLANG_NEURON_HOST_TRACE_SPANS: dotted names of extra functions the host trace times, each on its own row."""
    return [name.strip() for name in environ.get("SGLANG_NEURON_HOST_TRACE_SPANS", "").split(",") if name.strip()]


def weight_hash_dir(environ=os.environ) -> str:
    """SGLANG_NEURON_WEIGHT_HASH_DIR: where each rank writes the md5 of its loaded weights; empty when off."""
    return environ.get("SGLANG_NEURON_WEIGHT_HASH_DIR", "")


MLA_POOL_LAYOUTS = ("rows", "paged")


def mla_pool_layout(environ=os.environ) -> str:
    """SGLANG_NEURON_MLA_POOL: the pool the platform answers for SGLang's MLA kind. ``rows`` (the default) is
    SGLang's MLA pool on the NeuronCore (mem_cache/memory_pool.NeuronMLATokenToKVPool, one row per token slot);
    ``paged`` is the paged latent pool (mem_cache/mla_pool.NeuronMLATokenToKVPoolKind: zero-on-free pages, HiCache
    host copies). At one block a page and no context parallelism the two hold the same rows byte for byte."""
    value = (environ.get("SGLANG_NEURON_MLA_POOL") or "rows").strip()
    if value not in MLA_POOL_LAYOUTS:
        raise ValueError(f"SGLANG_NEURON_MLA_POOL={value!r}: set it to one of {', '.join(MLA_POOL_LAYOUTS)}, or leave "
                         "it unset")
    return value


def deepseek_v2_max_context(default: int, environ=os.environ) -> int:
    """SGLANG_NEURON_DSV2_MAX_CONTEXT: the longest --context-length a DeepSeek-V2 launch is let through (default
    ``default``, the longest compiled on hardware). A longer one is a probe: its prefill window must still fit in
    SBUF, which the compiler decides."""
    raw = environ.get("SGLANG_NEURON_DSV2_MAX_CONTEXT")
    if raw is None or not raw.strip():
        return default
    if not raw.strip().isdigit() or int(raw) <= 0:
        raise ValueError(f"SGLANG_NEURON_DSV2_MAX_CONTEXT={raw!r}: set a positive token count, or leave it unset")
    return int(raw)


def multi_req_prefill_rows(environ=os.environ) -> int:
    """SGLANG_NEURON_MULTI_REQ_PREFILL=1: a prefill forward carries up to SGLANG_NEURON_MULTI_REQ_PREFILL_ROWS (default
    16) whole fresh prompts (no cached prefix, none chunked) packed back to back into the chunk's token bucket, each
    attending only to its own tokens (models that declare ``multi_request_prefill``). Returns the row count, 0 when off
    (the default: one request per prefill forward)."""
    raw = (environ.get("SGLANG_NEURON_MULTI_REQ_PREFILL") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"SGLANG_NEURON_MULTI_REQ_PREFILL={raw!r}: set 1 or 0, or leave it unset")
    if raw == "0":
        return 0
    rows = (environ.get("SGLANG_NEURON_MULTI_REQ_PREFILL_ROWS") or "16").strip()
    if not rows.isdigit() or int(rows) < 1:
        raise ValueError(f"SGLANG_NEURON_MULTI_REQ_PREFILL_ROWS={rows!r}: set a positive row count, or leave it unset")
    return int(rows)


def warm_skip(environ=os.environ) -> list:
    """SGLANG_NEURON_WARM_SKIP (a comma list of graph shapes as kind:bucket[:context], e.g. "decode:40:4096,prefill:1024"):
    shapes the start-up warm-up leaves out. Serving runs under fail_on_recompile, so a skipped shape a step later needs
    fails that step loudly instead of compiling; list only shapes the workload never reaches (a decode context above
    every request's length, the non-fresh prefill when no prompt is ever split across chunks). Unset: warm every shape."""
    raw = (environ.get("SGLANG_NEURON_WARM_SKIP") or "").strip()
    out = []
    for part in filter(None, (p.strip() for p in raw.split(","))):
        bits = part.split(":")
        if len(bits) not in (2, 3) or not all(b.isdigit() for b in bits[1:]):
            raise ValueError(f"SGLANG_NEURON_WARM_SKIP={raw!r}: set a comma list of kind:bucket[:context], or leave it "
                             "unset")
        out.append((bits[0], int(bits[1]), int(bits[2]) if len(bits) == 3 else None))
    return out


def decode_contexts(environ=os.environ) -> list:
    """SGLANG_NEURON_DECODE_CONTEXTS (a comma list of token counts, e.g. "512,1024"): decode graphs over these shorter
    contexts beside the whole one (--context-length), each rounded up to whole LNC x P_MAX tiles; a decode step takes
    the smallest that holds its longest row, so a batch of short rows reads (and masks) a short table instead of the
    whole context. Every listed context costs one more decode graph per batch bucket. Unset: the model's own rule (the
    whole context, or its quarter and half for models with decode_context_ladder)."""
    raw = (environ.get("SGLANG_NEURON_DECODE_CONTEXTS") or "").strip()
    if not raw:
        return []
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part.isdigit() or int(part) <= 0:
            raise ValueError(f"SGLANG_NEURON_DECODE_CONTEXTS={raw!r}: set a comma list of positive token counts, or "
                             f"leave it unset")
        out.append(int(part))
    return out


def fresh_prefill_table(environ=os.environ) -> bool:
    """SGLANG_NEURON_FRESH_PREFILL_TABLE=1: a prefill forward with no cached prefix (every packed forward under
    SGLANG_NEURON_MULTI_REQ_PREFILL, and a prompt's first chunk) runs a graph whose block table is one page instead of the
    whole context's: its attention gathers and masks no empty prior. A prefill with a cached prefix
    keeps the whole table. One more prefill graph per token bucket. Models that declare multi_request_prefill only."""
    raw = (environ.get("SGLANG_NEURON_FRESH_PREFILL_TABLE") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"SGLANG_NEURON_FRESH_PREFILL_TABLE={raw!r}: set 1 or 0, or leave it unset")
    return raw == "1"


def fresh_prefill_pages(environ=os.environ) -> int:
    """SGLANG_NEURON_FRESH_PREFILL_PAGES (default 1): the table width, in pages, of SGLANG_NEURON_FRESH_PREFILL_TABLE's
    graph. A wider table only adds masked prior slots; the attention's summation order follows the width."""
    raw = (environ.get("SGLANG_NEURON_FRESH_PREFILL_PAGES") or "1").strip()
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"SGLANG_NEURON_FRESH_PREFILL_PAGES={raw!r}: set a positive page count, or leave it unset")
    return int(raw)
