"""M3 PM lock, packaging and fail-closed validation without GPU execution."""
import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from types import SimpleNamespace

import pytest

from experiments import benchmark_harness as harness, modal_lanes as lanes
from experiments.bench_source import snapshot
from experiments.workload_adapter import load_workload_rows, verify_workload_integrity

ROOT = Path(__file__).resolve().parents[1]


def test_committed_snapshot_ignores_checkout_bytes_and_has_canonical_workloads():
    packed, sha = snapshot(ROOT)
    try:
        assert len(sha) == 40
        for artifact in lanes.BENCH_WORKLOADS.values():
            path = Path(packed.name) / artifact
            assert b"\r\n" not in path.read_bytes()
            assert verify_workload_integrity(path).actual_sha256
        assert not (Path(packed.name) / "experiments/runs").exists()
    finally:
        packed.cleanup()


@pytest.mark.parametrize("concurrency", [1, 2, 4, 8, 16, 32])
def test_m3_exact_three_warmups_are_recorded(tmp_path, concurrency):
    args = argparse.Namespace(warmup_policy="m3-fixed3", warmup_requests=3, raw_out=tmp_path / "raw.jsonl")
    requests = AsyncMock(return_value=[{"success": True, "phase": "warmup"} for _ in range(3)])
    with patch.object(harness, "run_requests", requests):
        assert asyncio.run(harness.warm_up_cell(
            session=None, args=args, env={}, workload_rows=[], workload_integrity=None,
            sample_policy="cycle-rotate", experiment_id="cpu-test", cell_id="test", concurrency=concurrency)) == 0
    assert requests.call_args.kwargs["count"] == 3
    assert len((tmp_path / "warmup.jsonl").read_text().splitlines()) == 3
    assert not (tmp_path / "raw.jsonl").exists()


def test_failed_warmup_does_not_enter_measurement(tmp_path):
    args = argparse.Namespace(lane="eagle", workload="W1", repeats=5,
                              warmup_policy="m3-fixed3", warmup_requests=3, raw_out=tmp_path / "raw.jsonl")
    warm = [{"success": False, "request_id": str(i), "sample_id": str(i),
             "error_type": "timeout", "error_message": "CPU fixture"} for i in range(3)]
    with patch.object(harness, "run_requests", AsyncMock(return_value=warm)), \
            patch.object(harness, "run_repeat", AsyncMock()) as measured:
        assert asyncio.run(harness.run_cell(
            session=None, args=args, env={}, workload_rows=[], workload_integrity=None,
            sample_policy="cycle-rotate", experiment_id="cpu-test", concurrency=32,
            gpu_handle=None, raw_writer=None)) == 4
        measured.assert_not_called()


@pytest.fixture
def evidence(tmp_path):
    packed, sha = snapshot(ROOT)
    try:
        path = Path(packed.name) / lanes.BENCH_WORKLOADS["W1"]
        integrity = verify_workload_integrity(path)
        corpus = load_workload_rows(path)
    finally:
        packed.cleanup()
    receipt = {"lane": "eagle", "server_run_id": "cpu-server", "bench_run_id": "cpu-cell",
               "call_id": "fc-cpufixture", "commit": sha,
               "cell": {"workload": "W1", "concurrency": 1, "repeats": 5, "num_requests": 32}}
    server = lanes.build_server_env(gpu="NVIDIA L4", driver_version="fixture", gpu_memory_total_mb=23034,
                                   torch_version="fixture", torch_cuda_version="13.0", vllm_version="0.30.0",
                                   lane="eagle", run_id="cpu-server", profile="l4-bf16")
    server.update(source_commit=sha, instance_id="cpu-boot", vllm_args=lanes.build_vllm_args("eagle"))
    raw, warm = [], []
    for repeat in range(6):
        phase = "warmup" if repeat == 0 else "measured"
        offset = ((repeat - 1) * (32 % len(corpus))) % len(corpus) if repeat else 0
        for index in range(3 if repeat == 0 else 32):
            sample_index = (index + offset) % len(corpus)
            request = corpus[sample_index]["request"]
            row = {"experiment_id": "cpu-cell", "cell_id": "eagle__W1__c1", "lane": "eagle", "workload": "W1",
                   "concurrency": 1, "phase": phase, "repeat_id": f"r{repeat:03}" if repeat else None,
                   "request_id": f"cpu-{repeat}-{index}", "request_index": index, "commit": sha,
                   "server_run_id": "cpu-server", "server_instance_id": "cpu-boot", "sample_policy": "cycle-rotate",
                   "sample_id": corpus[sample_index]["sample_id"], "sample_index": sample_index,
                   "sample_offset": offset, "canonical_sample_count": len(corpus), "success": True,
                   "workload_file_sha256": integrity.actual_sha256, "metrics_complete": True, "http_status": 200,
                   "target_revision": lanes.TARGET_REVISION, "draft_revision": lanes.EAGLE_REVISION,
                   "model": lanes.EAGLE_SERVED_MODEL, "temperature": request["temperature"], "seed": request["seed"],
                   "max_completion_tokens": request["max_tokens"], "response_format": request.get("response_format"),
                   "timestamp_utc": f"2026-11-03T00:0{repeat}:00+00:00", "e2e_ms": 1000,
                   "ttft_ms": 10, "tpot_ms": 20, "output_tokens": 50, "gpu": "NVIDIA L4",
                   "run_id": f"cpu-run-{repeat}", "run_duration_s": 32,
                   "server_metrics": {"speculative_decoding": {"num_spec_steps": 5, "num_draft_tokens": 15,
                                       "num_accepted_draft_tokens": 5, "num_spec_tokens": 3}}}
            (raw if repeat else warm).append(row)
    def write(name, value):
        (tmp_path / name).write_bytes((json.dumps(value) + "\n").encode())
    write("submission.json", receipt)
    write("bench.json", {**receipt, "returncode": 0, "server_instance_unchanged": True,
                         "endpoint_model_ids": [lanes.EAGLE_SERVED_MODEL]})
    write("server_env.json", server)
    (tmp_path / "raw.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in raw).encode())
    (tmp_path / "warmup.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in warm).encode())
    return tmp_path


