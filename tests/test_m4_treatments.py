"""CPU configuration tests; no engine or cloud resources."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


# Reuse only the CPU vLLM module fixture; it does not create a GPU engine.
from test_adaptive_scheduler_glue import scheduler_module


def test_strict_adaptive_rejects_missing_budget_plumbing(scheduler_module, monkeypatch):
    from test_adaptive_scheduler_glue import paired_cpu_scheduler
    monkeypatch.setenv("ADAPTIVE_STRICT", "1")
    with pytest.raises(RuntimeError, match="dynamic speculative"):
        paired_cpu_scheduler(scheduler_module, dynamic=False)


def test_strict_adaptive_does_not_fall_back_on_planner_failure(scheduler_module, monkeypatch, tmp_path):
    from test_adaptive_scheduler_glue import build
    sched = build(scheduler_module, monkeypatch, tmp_path, ADAPTIVE_STRICT="1")
    def failed(*args, **kwargs):
        raise ValueError("injected planning failure")
    sched._planner.plan_step = failed
    with pytest.raises(ValueError, match="injected"):
        sched.schedule()
