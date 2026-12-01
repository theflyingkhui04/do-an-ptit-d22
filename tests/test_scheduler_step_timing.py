"""The scheduler times each step when its output arrives (openspec r6-online-cost-correction, design §6.1).

With async scheduling, step n+1 is planned before step n's output is processed, so the interval between two
plans belongs to the previous step. Timing at update_from_output and keying the step's (B, K, prefill tokens)
by its scheduler_output attributes every duration to the step that produced it.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_adaptive_scheduler_glue import (  # noqa: F401 (pytest fixture)
    add_running,
    build,
    make_request,
    retire,
    run_step,
    scheduler_module,
)


def _clock(*times):
    values = iter(times)
    return lambda: next(values)


def _capture(sched):
    calls = []
    sched._planner.record_step_done = lambda *args: calls.append(args) or True
    return calls


def test_prefill_tokens_formula(scheduler_module):
    out = SimpleNamespace(num_scheduled_tokens={"a": 4, "b": 120, "c": 1},
                          scheduled_spec_decode_tokens={"a": [-1, -1, -1]})
    assert scheduler_module.scheduled_prefill_tokens(out) == 119


def test_prefill_tokens_without_spec_field(scheduler_module):
    out = SimpleNamespace(num_scheduled_tokens={"a": 1, "b": 33})
    assert scheduler_module.scheduled_prefill_tokens(out) == 32


def test_pipelined_outputs_attribute_their_own_k(scheduler_module, monkeypatch, tmp_path):
    sched = build(scheduler_module, monkeypatch, tmp_path)
    add_running(sched, make_request("r1"), make_request("r2"))
    calls = _capture(sched)
    sched._clock = _clock(1.000, 1.025)
    out1 = run_step(sched)
    out2 = run_step(sched)  # step 2 is planned before step 1's output arrives
    retire(sched, out1, [])
    retire(sched, out2, [])
    assert len(calls) == 1  # the first output has no previous output to time against
    k, batch_size, duration_ms, prefill = calls[0]
    assert (k, batch_size, prefill) == (out2.num_spec_tokens_to_schedule, 2, 0)
    assert duration_ms == pytest.approx(25.0)


def test_step_meta_is_pruned(scheduler_module, monkeypatch, tmp_path):
    sched = build(scheduler_module, monkeypatch, tmp_path)
    add_running(sched, make_request("r1"))
    for _ in range(20):
        run_step(sched)
    assert len(sched._step_meta) <= 9


def test_record_step_done_error_is_contained(scheduler_module, monkeypatch, tmp_path):
    sched = build(scheduler_module, monkeypatch, tmp_path)
    add_running(sched, make_request("r1"))

    def boom(*args):
        raise RuntimeError("sample failed")

    sched._planner.record_step_done = boom
    sched._clock = _clock(1.0, 1.02)
    first, second = run_step(sched), run_step(sched)
    assert retire(sched, first, []) == "upstream-result"
    assert retire(sched, second, []) == "upstream-result"


def test_record_step_done_error_raises_when_strict(scheduler_module, monkeypatch, tmp_path):
    sched = build(scheduler_module, monkeypatch, tmp_path, ADAPTIVE_STRICT="1")
    add_running(sched, make_request("r1"))

    def boom(*args):
        raise RuntimeError("sample failed")

    sched._planner.record_step_done = boom
    sched._clock = _clock(1.0, 1.02)
    first, second = run_step(sched), run_step(sched)
    retire(sched, first, [])
    with pytest.raises(RuntimeError, match="sample failed"):
        retire(sched, second, [])
