# SPDX-License-Identifier: Apache-2.0
"""SGLANG_NEURON_DEVICE_GRAMMAR_STREAM_AFTER_LAUNCH=1: under device grammar, stream a grammar batch's tokens after
the next step's deferred launch instead of before it.

A batch with a grammar row launches its decode at its sample (graph_runner._grammar_defers), which SGLang's overlap
loop calls after processing the previous result. That processing streams the previous step's tokens to the
detokenizer, about 0.15 ms at 13 rows, while the device waits for the launch. With this flag, the output streamer's
calls made while a grammar batch's result is processed are held, and sent in order right after
Scheduler.launch_batch_sample_if_needed returns. Anything still held is sent before the next result, the next
run_batch or an idle pass, so no output waits more than one loop pass."""

from __future__ import annotations

import os

_held = []
_state = {"defer": False}


def enabled() -> bool:
    return os.environ.get("SGLANG_NEURON_DEVICE_GRAMMAR_STREAM_AFTER_LAUNCH", "0") == "1"


def flush() -> None:
    while _held:
        original, args, kwargs = _held.pop(0)
        original(*args, **kwargs)


def stream_output(original, *args, **kwargs):
    if _state["defer"]:
        _held.append((original, args, kwargs))
        return None
    flush()
    return original(*args, **kwargs)


def process_batch_result(original, scheduler, batch, *args, **kwargs):
    flush()
    si = getattr(batch, "sampling_info", None)
    _state["defer"] = bool(getattr(batch, "has_grammar", False) or getattr(si, "grammars", None))
    try:
        return original(scheduler, batch, *args, **kwargs)
    finally:
        _state["defer"] = False


def flush_after(original, *args, **kwargs):
    try:
        return original(*args, **kwargs)
    finally:
        flush()


def flush_before(original, *args, **kwargs):
    flush()
    return original(*args, **kwargs)


def register_hooks(registry, around) -> None:
    if not enabled():
        return
    S = "sglang.srt.managers.scheduler.Scheduler"
    registry.register("sglang.srt.managers.scheduler_components.output_streamer.SchedulerOutputStreamer.stream_output",
                      stream_output, around)
    registry.register(f"{S}.process_batch_result", process_batch_result, around)
    registry.register(f"{S}.launch_batch_sample_if_needed", flush_after, around)
    registry.register(f"{S}.run_batch", flush_before, around)
    registry.register(f"{S}.on_idle", flush_before, around)
