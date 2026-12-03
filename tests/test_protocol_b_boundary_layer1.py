"""CPU byte/index and serialized-evidence contracts; no CUDA replay emulation."""
import copy
import ast
import hashlib
import inspect
import json
import unittest
from unittest.mock import patch

import torch

import test_protocol_b_boundary_kv as kv_tests
from experiments.protocol_b import EvidenceError, fingerprint
from experiments import protocol_b_boundary_observer as observer


def extract(changes=(), shift=0, strided=False):
    cache, table, expected, current = kv_tests.cache_fixture(shift, strided)
    for component, p, value in changes:
        cache[int(table[0, p // 16]), 0, p % 16, 0 if component == "K" else 3] = value
    result = observer.hash_history(cache, table, 16, 2, 3, current, localize_layer1=True)
    return result, expected


def evidence(changes=(("K", 17, -123), ("V", 33, -124))):
    """Two-layer synthetic whole-model records, using real CPU-derived content digests."""
    args = kv_tests.synthetic_evidence()
    snapshots, captures = args[:2]
    for lane in ("vanilla", "adaptive"):
        s = snapshots[lane]
        layer0 = s["expected_layers"][0]
        content, _ = extract(changes if lane == "adaptive" else (), shift=3 if lane == "adaptive" else 0)
        content["cache_identity"]["device"] = "cuda:0"  # Serialization fixture, not a GPU result.
        s["layers"][observer.LAYER1] = dict(content, group=0, spec_block_size=16,
                                           interpretation=copy.deepcopy(s["layers"][layer0]["interpretation"]))
        b = s["runtime_binding"]
        b["layers"][observer.LAYER1] = copy.deepcopy(b["layers"][layer0])
        b["layers"][observer.LAYER1]["cache"] = content["cache_identity"]
        s["expected_layers"] = b["expected_layers"] = sorted(s["layers"])
        s["model_layer_count"] = b["model_layer_count"] = 2
        if captures[lane]:
            captures[lane][0]["bindings"] = copy.deepcopy(b)
    return args


class Layer1ExtractionTests(unittest.TestCase):
    def test_prefix_and_position_hashes_share_exact_original_bytes(self):
        content, expected = extract()
        loc = content["localization"]
        for component, values in (("K", expected), ("V", -expected)):
            raw = values.contiguous().view(torch.uint8).numpy().tobytes()
            spans = observer.position_spans(raw, loc["bytes_per_position"])
            self.assertEqual(len(spans), 454)
            self.assertEqual(b"".join(spans), raw)
            self.assertEqual(loc[component]["position_sha256"],
                             [hashlib.sha256(span).hexdigest() for span in spans])
            self.assertEqual(loc[component]["prefix_sha256"], content["digests"][component])
            self.assertEqual(content["digests"][component], hashlib.sha256(raw).hexdigest())
        cache, table, _, current = kv_tests.cache_fixture()
        self.assertEqual(content["digests"], observer.hash_history(cache, table, 16, 2, 3, current)["digests"])

    def test_byte_accounting_and_incomplete_raw_are_rejected(self):
        content, _ = extract()
        self.assertEqual(content["localization"]["bytes_per_position"], 2 * 3 * 2)
        for raw, width in ((b"x", 12), (b"x" * (454 * 12 - 1), 12),
                           (b"x" * (454 * 12 + 1), 12), (b"", 0)):
            with self.assertRaises(EvidenceError):
                observer.position_spans(raw, width)

    def test_strides_and_physical_allocations_do_not_change_logical_digests(self):
        baseline, _ = extract()
        for shift, strided in ((3, False), (0, True), (3, True)):
            other, _ = extract(shift=shift, strided=strided)
            self.assertEqual(baseline["localization"], other["localization"])

    def test_position_454_and_unused_tails_are_excluded(self):
        before, _ = extract()
        after, _ = extract((("K", 454, 99), ("V", 454, 101), ("K", 463, 77)))
        self.assertEqual(before["localization"], after["localization"])


    def test_existing_cpu_transfer_count_is_unchanged(self):
        cache, table, _, current = kv_tests.cache_fixture()
        cpu = torch.Tensor.cpu
        calls = []
        def copy(tensor, *args, **kwargs):
            calls.append(tuple(tensor.shape))
            return cpu(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, "cpu", copy):
            observer.hash_history(cache, table, 16, 2, 3, current)
        original = list(calls)
        calls.clear()
        with patch.object(torch.Tensor, "cpu", copy):
            observer.hash_history(cache, table, 16, 2, 3, current, localize_layer1=True)
        self.assertEqual(original, calls)  # Metadata row plus one transfer per component.
        self.assertEqual(calls.count((454, 2, 3)), 2)

    def test_default_extraction_has_no_per_position_content(self):
        cache, table, _, current = kv_tests.cache_fixture()
        self.assertNotIn("localization", observer.hash_history(cache, table, 16, 2, 3, current))

    def test_snapshot_enables_position_content_only_for_exact_target_layer1(self):
        # Evaluate the actual caller's scope guard without executing CUDA-only snapshot code.
        tree = ast.parse(inspect.getsource(observer.kv_snapshot))
        call, = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "hash_history"]
        guard, = [kw.value for kw in call.keywords if kw.arg == "localize_layer1"]
        code = compile(ast.Expression(guard), "<layer-1 scope guard>", "eval")
        for enabled in (False, True):
            for name in (observer.LAYER1, "model.layers.0.self_attn.attn",
                         "model.layers.10.self_attn.attn", "draft.model.layers.1.self_attn.attn"):
                self.assertEqual(eval(code, {"localize": enabled, "name": name, "LAYER1": observer.LAYER1}),
                                 enabled and name == observer.LAYER1)


if __name__ == "__main__":
    unittest.main()
