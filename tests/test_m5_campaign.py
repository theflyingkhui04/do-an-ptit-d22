"""[M5-01] W1_V2 benchmark campaign tooling: CPU-only, no Modal app/network/GPU is started."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments import modal_lanes as lanes
from experiments import vllm_runtime_patch as patch
from experiments.bench_source import snapshot
from experiments.workload_adapter import load_workload_rows, verify_workload_integrity

ROOT = Path(__file__).resolve().parents[1]

# Same shape as the aggregate branch of vLLM 0.30.0 RequestOutput.add (vllm/outputs.py).
SNIPPET = (
    "                    if aggregate:\n"
    "                        completion.text += next_completion.text\n"
    "                        if next_completion.logprobs:\n"
    "                            completion.logprobs.extend(next_completion.logprobs)\n"
    "                        completion.cumulative_logprob = (\n"
    "                            next_completion.cumulative_logprob\n"
    "                        )\n"
    "                        completion.finish_reason = next_completion.finish_reason\n"
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# vLLM #55708 backport (same bytes as the M3-05 Colab runtime)
# --------------------------------------------------------------------------
def test_runtime_identity_matches_m305_colab_evidence():
    assert patch.RUNTIME_LABEL == "vllm-0.30.0-plus-backport-55708"
    assert lanes.VLLM_RUNTIME_LABELS == {"stock": patch.STOCK_RUNTIME_LABEL, "backport-55708": patch.RUNTIME_LABEL}
    assert patch.STOCK_OUTPUTS_SHA256 == "346d1f9204a441867efc3af7c5a99d8a70ef0f69fe607dfa8a4a2557a82ca425"
    assert patch.PATCHED_OUTPUTS_SHA256 == "8f58684245f17007863382ffa9de115d371738ae28731b0c876196eb3b3fea47"


def test_backport_preserves_spec_metrics_before_cumulative_logprob():
    out = patch.apply_backport_55708(SNIPPET)
    assert out.count("completion.spec_decode_metrics = (") == 1
    assert out.index("if next_completion.spec_decode_metrics is not None:") < out.index(
        "completion.cumulative_logprob = (")
    assert out.replace(patch.BACKPORT_BLOCK, "") == SNIPPET


@pytest.mark.parametrize("source", ["no anchor here\n", SNIPPET + SNIPPET])
def test_backport_refuses_unknown_source(source):
    with pytest.raises(ValueError, match="anchor"):
        patch.apply_backport_55708(source)


def test_patch_file_is_hash_gated_and_idempotent(tmp_path):
    target = tmp_path / "outputs.py"
    target.write_bytes(SNIPPET.encode())
    patched = patch.apply_backport_55708(SNIPPET)
    hashes = {"stock_sha256": sha(SNIPPET), "patched_sha256": sha(patched)}

    assert patch.patch_file(target, **hashes) == "patched"
    assert hashlib.sha256(target.read_bytes()).hexdigest() == sha(patched)
    assert patch.patch_file(target, **hashes) == "already-patched"

    target.write_bytes(b"something else\n")
    with pytest.raises(ValueError, match="sha256"):
        patch.patch_file(target, **hashes)


def test_wrong_expected_patched_hash_fails_closed(tmp_path):
    target = tmp_path / "outputs.py"
    target.write_bytes(SNIPPET.encode())
    with pytest.raises(ValueError, match="sha256"):
        patch.patch_file(target, stock_sha256=sha(SNIPPET), patched_sha256="0" * 64)
    assert target.read_bytes() == SNIPPET.encode()


def test_patch_script_only_patches_the_installed_vllm(tmp_path, monkeypatch):
    target = tmp_path / "outputs.py"
    target.write_bytes(SNIPPET.encode())
    with pytest.raises(SystemExit, match="no arguments"):
        patch.main([str(target)])  # a path from the command line is never opened
    assert target.read_bytes() == SNIPPET.encode()
    monkeypatch.setattr(patch, "installed_outputs_path", lambda: target)
    monkeypatch.setattr(patch, "STOCK_OUTPUTS_SHA256", sha(SNIPPET))
    monkeypatch.setattr(patch, "PATCHED_OUTPUTS_SHA256", sha(patch.apply_backport_55708(SNIPPET)))
    assert patch.main([]) == 0
    assert hashlib.sha256(target.read_bytes()).hexdigest() == sha(patch.apply_backport_55708(SNIPPET))


# --------------------------------------------------------------------------
# Serving requirements per workload
# --------------------------------------------------------------------------
def test_serving_requirements_default_and_w1_v2():
    assert lanes.workload_serving("W1") == {"max_model_len": 4096, "timeout_s": None, "vllm_runtime": None}
    assert lanes.workload_serving("W3") == lanes.workload_serving("W1")
    assert lanes.workload_serving("W1_V2") == {
        "max_model_len": 8192, "timeout_s": 600, "vllm_runtime": "backport-55708"}
    with pytest.raises(ValueError):
        lanes.workload_serving("W9")


def test_resolve_vllm_runtime():
    assert lanes.resolve_vllm_runtime({}) == "stock"
    assert lanes.resolve_vllm_runtime({"PTIT_VLLM_RUNTIME": "backport-55708"}) == "backport-55708"
    with pytest.raises(ValueError):
        lanes.resolve_vllm_runtime({"PTIT_VLLM_RUNTIME": "nightly"})


def harness_flags(workload: str) -> tuple[list[str], dict[str, str]]:
    args = lanes.bench_harness_args(
        "eagle", base_url="https://x.test/v1", server_env_json="/a/server_env.json", raw_out="/a/raw.jsonl",
        summary_csv="/a/h.csv", experiment_id="m5-01", workload=workload, concurrency=32, repeats=5,
        num_requests=32)
    return args, dict(zip(args, args[1:]))


def test_only_w1_v2_harness_gets_a_longer_request_timeout():
    import sys
    from unittest.mock import patch as mock_patch

    from experiments import benchmark_harness as harness

    args, flags = harness_flags("W1_V2")
    assert flags["--timeout-s"] == "600"
    with mock_patch.object(sys, "argv", ["harness", *args]):
        assert harness.parse_args().timeout_s == 600.0
    args, _ = harness_flags("W1")
    assert "--timeout-s" not in args


# --------------------------------------------------------------------------
# Cell validation for W1_V2
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Campaign plan, drive and aggregation
# --------------------------------------------------------------------------


# [M5-01 canonical flow] the campaign runs on W1_V3 (library OCR, no marks)
def test_w1_v3_is_a_candidate_with_the_same_serving_needs():
    from experiments.workload_adapter import validate_workload_label

    assert lanes.workload_file("W1_V3") == "experiments/configs/w1_v3/node1_chat_requests.jsonl"
    assert lanes.workload_serving("W1_V3") == lanes.workload_serving("W1_V2")
    assert "W1_V3" not in lanes.BENCH_WORKLOADS
    assert validate_workload_label("W1_V3", "w1_node1_invoice_extraction") == "W1_V3"


