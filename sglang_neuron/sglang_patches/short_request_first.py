# SPDX-License-Identifier: Apache-2.0
"""Short requests first in the scheduler (opt-in): SGLANG_NEURON_SHORT_FIRST=<N> (0 or unset: off) marks a request
whose max_new_tokens is at most N (a moderation call: ~500 tokens in, 20 out) as short.

1. Queue order: after the schedule policy has ordered the waiting queue, short requests move to its front (a stable
   sort, so each group keeps the policy's order). With one request per prefill forward, a short request that arrives
   behind waiting long prompts has its prefill next.
2. SGLANG_NEURON_SHORT_HOLD_MS=<ms> (0 or unset: no hold; needs SHORT_FIRST): while a short request is decoding, the
   scheduler holds back the prefill of a waiting long request, for at most <ms> from the first step it held, so the
   short request's last steps are not interrupted by a whole long prefill (~55-65 ms on the normal server). A short
   request waiting in the queue is never held. No hold while a chunked prefill is in progress, and none on a PD server
   (its prefill runs no decode, its decode no prefill).

Both change only the order of work, never what a request computes. Upstream: generic; upstream has priority
scheduling with a request-supplied priority, but no length-derived class and no decode-protecting hold."""

from __future__ import annotations

import time

FIRST_ENV = "SGLANG_NEURON_SHORT_FIRST"
HOLD_ENV = "SGLANG_NEURON_SHORT_HOLD_MS"
_SCHED = "sglang.srt.managers.scheduler.Scheduler"
_POLICY = "sglang.srt.managers.schedule_policy.SchedulePolicy"


def _int_env(name: str) -> int:
    import os

    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {raw!r}")
    return value


def short_max() -> int:
    return _int_env(FIRST_ENV)


def hold_ms() -> int:
    return _int_env(HOLD_ENV)


def _is_short(req, limit: int) -> bool:
    sp = getattr(req, "sampling_params", None)
    n = getattr(sp, "max_new_tokens", None)
    return n is not None and n <= limit


def register(registry, around) -> bool:
    """Install the hooks when SGLANG_NEURON_SHORT_FIRST is set; returns whether it did."""
    limit = short_max()
    hold_s = hold_ms() / 1000.0
    if not limit:
        if hold_s:
            raise ValueError(f"{HOLD_ENV} needs {FIRST_ENV}")
        return False

    def calc_priority(original, policy, waiting_queue, *args, **kwargs):
        out = original(policy, waiting_queue, *args, **kwargs)
        if len(waiting_queue) > 1:
            waiting_queue.sort(key=lambda r: not _is_short(r, limit))
        return out

    registry.register(f"{_POLICY}.calc_priority", calc_priority, around)
    if not hold_s:
        return True

    def should_defer_prefill(original, scheduler, running_batch, *args, **kwargs):
        if original(scheduler, running_batch, *args, **kwargs):
            return True
        held = False
        mode = getattr(scheduler, "disaggregation_mode", None)
        if mode is not None and getattr(mode, "value", mode) != "null":
            return False
        waiting = scheduler.waiting_queue
        if (waiting and scheduler.chunked_req is None and running_batch is not None
                and not any(_is_short(r, limit) for r in waiting)
                and any(_is_short(r, limit) and not r.finished() for r in running_batch.reqs)):
            # the clock starts at the first held step and runs until the hold's condition ends, so one stretch of
            # short decoding holds the waiting prefills for at most hold_s in all
            now = time.monotonic()
            t0 = getattr(scheduler, "_neuron_short_hold_t0", None)
            if t0 is None:
                scheduler._neuron_short_hold_t0 = t0 = now
            held = now - t0 < hold_s
            if held:
                scheduler._neuron_short_holds = getattr(scheduler, "_neuron_short_holds", 0) + 1
        else:
            scheduler._neuron_short_hold_t0 = None
        return held

    registry.register(f"{_SCHED}._should_defer_prefill", should_defer_prefill, around)
    return True
