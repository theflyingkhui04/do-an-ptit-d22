"""Per-step and per-request lineage events are opt-in (openspec r6-online-cost-correction, design §5).

`draft_produced` (one record per step) and `request_cleanup` (one per finished request) are written only when
ADAPTIVE_LINEAGE_STEP_EVENTS is set: opening and closing the file on the Modal Volume every step cost about
2.6 % TPOT on A10. Start-up events and the in-memory lineage (`generation`, `prepared()`) are unchanged.
"""
from __future__ import annotations

import json

import pytest

from src.server.lineage_diagnostics import observe, step_events_enabled
from tests.test_adaptive_scheduler_glue import (  # noqa: F401 (pytest fixture)
    add_running,
    build,
    make_request,
    run_step,
    scheduler_module,
)


@pytest.fixture(autouse=True)
def _fresh_flag_cache(monkeypatch):
    monkeypatch.delenv("ADAPTIVE_LINEAGE_STEP_EVENTS", raising=False)
    step_events_enabled.cache_clear()
    yield
    step_events_enabled.cache_clear()


def _events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _two_drafting_requests(sched):
    for rid in ("r1", "r2"):
        add_running(sched, make_request(rid))
        sched._planner.adapter.start_request(rid, initial_alpha=0.7)


@pytest.mark.parametrize("raw,expected", [("1", True), (" TRUE ", True), ("yes", True),
                                          ("0", False), ("", False), ("no", False)])
def test_flag_values(monkeypatch, raw, expected):
    monkeypatch.setenv("ADAPTIVE_LINEAGE_STEP_EVENTS", raw)
    assert step_events_enabled() is expected


def test_flag_off_when_unset():
    assert step_events_enabled() is False


def test_draft_produced_not_written_by_default(scheduler_module, monkeypatch, tmp_path):
    path = tmp_path / "lineage.jsonl"
    sched = build(scheduler_module, monkeypatch, tmp_path, ADAPTIVE_STARTUP_TELEMETRY_PATH=str(path))
    _two_drafting_requests(sched)
    first = run_step(sched)
    run_step(sched)
    assert first.num_spec_tokens_to_schedule > 0
    assert [e for e in _events(path) if e["event"] == "draft_produced"] == []
    assert sched._lineage.generation is not None  # the in-memory lineage still advances


def test_draft_produced_written_when_enabled(scheduler_module, monkeypatch, tmp_path):
    path = tmp_path / "lineage.jsonl"
    sched = build(scheduler_module, monkeypatch, tmp_path, ADAPTIVE_STARTUP_TELEMETRY_PATH=str(path),
                  ADAPTIVE_LINEAGE_STEP_EVENTS="1")
    _two_drafting_requests(sched)
    run_step(sched)
    produced = [e for e in _events(path) if e["event"] == "draft_produced"]
    assert len(produced) == 1
    assert {row["request_id"] for row in produced[0]["rows"]} == {"r1", "r2"}


def test_request_cleanup_not_written_by_default(scheduler_module, monkeypatch, tmp_path):
    path = tmp_path / "lineage.jsonl"
    sched = build(scheduler_module, monkeypatch, tmp_path, ADAPTIVE_STARTUP_TELEMETRY_PATH=str(path))
    req = make_request("r1")
    add_running(sched, req)
    run_step(sched)
    sched._free_request(req)
    assert [e for e in _events(path) if e["event"] == "request_cleanup"] == []
    assert sched.freed == ["r1"]  # the request itself is still freed


def test_request_cleanup_written_when_enabled(scheduler_module, monkeypatch, tmp_path):
    path = tmp_path / "lineage.jsonl"
    sched = build(scheduler_module, monkeypatch, tmp_path, ADAPTIVE_STARTUP_TELEMETRY_PATH=str(path),
                  ADAPTIVE_LINEAGE_STEP_EVENTS="1")
    req = make_request("r1")
    add_running(sched, req)
    run_step(sched)
    sched._free_request(req)
    cleanup = [e for e in _events(path) if e["event"] == "request_cleanup"]
    assert len(cleanup) == 1 and cleanup[0]["request_id"] == "r1"


def test_startup_events_written_when_disabled(monkeypatch, tmp_path):
    path = tmp_path / "startup.jsonl"
    monkeypatch.setenv("ADAPTIVE_STARTUP_TELEMETRY_PATH", str(path))
    observe("hook_installed", vllm_version="x")
    assert [e["event"] for e in _events(path)] == ["hook_installed"]
