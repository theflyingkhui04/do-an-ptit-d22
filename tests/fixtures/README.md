# Test fixtures

Byte-exact copies used by the CPU test suite. Every file here is marked `-text` in
`.gitattributes`, so a Windows checkout keeps the bytes that hashes are pinned on.
The campaign evidence they come from is kept on the `develop` branch.

| Path | What it is | Used by |
| --- | --- | --- |
| `profiles/{a10,a100,t4}_component_calibration.json` | Component calibrations recorded by the A10, A100 and T4 benchmark campaigns of 26–29/11/2026 | step-profile building, bootstrap profiles, the cost-driven controller tests |
| `profiles/hardware_profile_l4.json` | M3-02 component calibration of an NVIDIA L4 | `test_cost_model_l4.py` |
| `profiles/legacy_vendor_{t4,l4}.json` | Unmeasured vendor profiles of the first releases | tests that check they are still rejected |
| `m2_03/boundary279_…/vllm-originals/v1/core/sched/scheduler.py` | Unmodified vLLM 0.30.0 scheduler pinned by the M2-03 boundary run | `test_adaptive_scheduler_glue.py` |
| `m2_03/diagnostics/p177-attention-…tar.gz` | M2-03 P177 attention diagnostic archive | `test_m005_ab.py` |
| `m2_03/protocol_b_…/frozen_plan.json`, `pair1-vanilla/run.json` | The two files of the M2-03 protocol B reference run that `experiments/m005_ab.py` reads | `test_m005_ab.py` |
| `m4_02_04/…/installed/vllm/` | 18 unmodified vLLM 0.30.0 sources of the installed wheel (Apache-2.0, see `protocol_b_boundary_LICENSE.txt`), matching `installed_source_manifest.json` | scheduler glue, lineage start-up and executor tests |
| `m5_01/20261108-m501-ocrlib-choice/ocr_lib_A.jsonl` | Library-OCR text of the 30 W1 invoices (engine A) | `test_node1_marks.py` |
| `configs/w1/` | Request file and manifest of the first W1 package, pinned by `experiments/protocol_b.py` | `test_protocol_b.py` |
| `vllm-0.30.0-t4-rowwise-attention.patch` | The reviewed diff of the T4 row-wise attention transform | `test_t4_rowwise_attention.py` |
| `protocol_b_boundary_*` | See `protocol_b_boundary_sources.README.md` | boundary observer and source tests |
