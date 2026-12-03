"""Tests for the W1_v2 full-receipt workload package ([M5-01] node1-full-receipt-workload spec)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from src.pipeline import w1_workload  # noqa: E402

DEVSET = REPO_ROOT / "data/processed/m0_04_mcocr_devset/samples.jsonl"
V1_PROMPT = REPO_ROOT / "src/pipeline/prompts/node1_extractor_system.md"
RULES = REPO_ROOT / "src/pipeline/prompts/node1_full_receipt_rules.md"
W1_V1_PACKAGE_SHA256 = "e7cba647035f8834920d523ce8f6a70ef68896069ee71d3a862fac2fc42eff66"


def devset_rows() -> list[dict]:
    return [json.loads(line) for line in DEVSET.read_text(encoding="utf-8").splitlines() if line.strip()]


def ocr_rows(**overrides: dict) -> list[dict]:
    rows = []
    for sample in devset_rows():
        row = {
            "sample_id": sample["sample_id"],
            "img_id": sample["img_id"],
            "image_path": sample["image_path"],
            "image_sha256": "a" * 64,
            "scaled_sha256": "b" * 64,
            "scale": 2.0,
            "scaled_size": [1536, 2048],
            "ocr_model": "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
            "ocr_revision": "536a35794df8831aa814970ee8f89eff577e7718",
            "ocr_prompt_version": "receipt_ocr_full.v1",
            "ocr_prompt_sha256": "c" * 64,
            "text": f"CỬA HÀNG {sample['sample_id']}\n  Tổng tiền: 42.000  ",
            "finish_reason": "stop",
            "error": None,
        }
        row.update(overrides.get(sample["sample_id"], {}))
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def load(path: Path) -> list[dict]:
    return w1_workload.load_jsonl(path)


def test_prompt_v2_is_v1_plus_rules():
    v1 = V1_PROMPT.read_text(encoding="utf-8")
    rules = RULES.read_text(encoding="utf-8")
    prompt = w1_workload.compose_node1_prompt_v2(v1, rules)
    assert prompt == v1.strip() + "\n\n" + rules.strip()
    assert "Never invent a time" in rules
    assert "totals.discount" in rules


def test_artifact_hash_policy(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"x\r\ny\r\n")
    assert w1_workload.artifact_sha256("samples_jsonl", path, None) == w1_workload.w1_v1_artifact_sha256("samples_jsonl", path)
    assert w1_workload.artifact_sha256("anything", path, "lf-canonical") == w1_workload.sha256_text("x\ny\n")
    with pytest.raises(ValueError):
        w1_workload.artifact_sha256("anything", path, "md5")


