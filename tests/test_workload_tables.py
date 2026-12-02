"""The workload tables name only the frozen packages that ship with the product."""
from pathlib import Path

from experiments import modal_lanes, workload_adapter

ROOT = Path(__file__).resolve().parents[1]


def test_workload_files_named_by_the_product_exist():
    for path in getattr(modal_lanes, "ALL_WORKLOADS", {}).values():
        assert (ROOT / path).is_file(), path


def test_only_the_final_workloads_remain():
    assert set(getattr(modal_lanes, "ALL_WORKLOADS", {})) <= {"W1_V3", "W2", "W3"}
    assert "W1_V2" not in workload_adapter.WORKLOAD_LABEL_TO_ID
    assert workload_adapter.WORKLOAD_LABEL_TO_ID["W1"] == "w1_node1_invoice_extraction"  # label used by the API
