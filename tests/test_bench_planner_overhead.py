"""experiments/bench_planner_overhead.py: the --out file must stay inside the repository."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import bench_planner_overhead as bench

ROOT = Path(__file__).resolve().parents[1]


def test_out_outside_the_repository_is_refused_before_measuring(tmp_path, capsys):
    if tmp_path.resolve().is_relative_to(ROOT):
        pytest.skip("pytest's temporary folder is inside the repository here")
    out = tmp_path / "overhead.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--steps", "1", "--repeats", "1", "--out", str(out)])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "--out" in captured.err and "us/step" not in captured.out
    assert not out.exists()


def test_out_inside_the_base_is_written(tmp_path):
    out = tmp_path / "results" / "overhead.json"
    assert bench.main(["--steps", "1", "--repeats", "1", "--out", str(out)], base=tmp_path) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["steps"] == 1 and len(data["rows"]) == 12
