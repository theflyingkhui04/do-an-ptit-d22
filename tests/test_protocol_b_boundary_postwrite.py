"""CPU bytes, metadata and serialized evidence contracts; no GPU replay emulation."""
import ast
import copy
import hashlib
import inspect
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import test_protocol_b_boundary as base_tests
import test_protocol_b_boundary_early as early_tests
import test_protocol_b_boundary_kv as kv_tests
import test_protocol_b_boundary_layer1 as layer1_tests
from experiments.protocol_b import EvidenceError, fingerprint, file_sha
from experiments import protocol_b_boundary_observer as observer
from experiments import protocol_b_boundary_sources as sources


LANES = ("vanilla", "adaptive")
LAYER1 = observer.LAYER1


def stable_cache_addresses(snapshot):
    """Explicit disjoint synthetic addresses, independent of freed CPU allocations."""
    for i, name in enumerate(snapshot["expected_layers"], 1):
        identity = snapshot["layers"][name]["cache_identity"]
        identity.update(data_ptr=i * 1000000, storage_ptr=i * 1000000, storage_offset=0)
        snapshot["runtime_binding"]["layers"][name]["cache"] = copy.deepcopy(identity)


def post_event(lane, later, *, changes=(), query=None, schedule=3, scheduler_id=123):
    """Real CPU-derived row hashes with explicitly synthetic runtime metadata."""
    cache, table, _, _ = kv_tests.cache_fixture(3 if lane == "adaptive" else 0)
    block = int(table[0, 177 // 16])
    for component, value in changes:
        cache[block, 0, 177 % 16, 0 if component == "K" else 3] = value
    positions = [177] if lane == "vanilla" else [177, 178, 179, 180]
    binding = copy.deepcopy(later["runtime_binding"])
    n = len(positions)
    binding["inputs"]["positions"] = dict(binding["inputs"]["positions"], shape=[n])
    binding["inputs"]["input_ids"] = dict(binding["inputs"]["input_ids"], shape=[n])
    for layer in binding["layers"].values():
        layer["metadata"]["slot_mapping"] = dict(layer["metadata"]["slot_mapping"], shape=[n])
    slots = [int(table[0, p // 16]) * 16 + p % 16 for p in positions]
    query = query or [[p, 7] for p in positions]
    return dict(kind="postwrite_position177", postwrite_schema=observer.POSTWRITE_SCHEMA, timestamp="1.5",
        lane=lane, phase="post_target_forward", logical_position=177, target_layer=LAYER1,
        request_id=later["request_id"], pid=later["pid"], auth_id=later["auth_id"],
        request_state_index=later["request_state_index"], batch_row=0,
        actual_positions=positions, active_query=query, input_token_id=query[0][1],
        graph_mode="FULL" if lane == "vanilla" else "PIECEWISE",
        hook="postwrite_v2_full" if lane == "vanilla" else "postwrite_v1",
        forward_id=lane + "-forward", descriptor="position177-FULL" if lane == "vanilla" else None,
        capture_id="position177-capture" if lane == "vanilla" else None,
        schedule_seq=None if lane == "vanilla" else schedule,
        scheduler_output_id=None if lane == "vanilla" else scheduler_id,
        runtime_binding=binding, cache_identity=copy.deepcopy(binding["layers"][LAYER1]["cache"]),
        cache_peers={name: copy.deepcopy(layer["cache"]) for name, layer in binding["layers"].items()},
        block_table=table[0, :177 // 16 + 1].tolist(), write_slots=slots,
        execution_stream=dict(device="cuda:0", cuda_stream=0), runtime_probe_changes_timing=True,
        blocking_device_to_cpu=True, device_wide_synchronize=False, capture_warmup=False,
        **observer.position177_slot(table[0].tolist(), slots, positions, 16, cache.shape[0]),
        **observer.hash_position177(cache, block, 177 % 16))


def full_capture(event):
    return dict(kind="kv_capture", capture_id=event["capture_id"], descriptor=event["descriptor"],
                pid=event["pid"], auth_id=event["auth_id"], timestamp="1",
                bindings=copy.deepcopy(event["runtime_binding"]))


class SlotAndBytesTests(unittest.TestCase):
    def test_nontrivial_blocks_and_selected_row(self):
        table = list(reversed(range(32)))
        slots = [table[p // 16] * 16 + p % 16 for p in range(177, 181)]
        for positions, selected in (([177], [slots[0]]), (list(range(177, 181)), slots)):
            result = observer.position177_slot(table, selected + [-1], positions, 16, 32)
            self.assertEqual((result["physical_block"], result["offset"], result["slot"], result["selected_row"]),
                             (20, 1, 321, 0))
        result = observer.position177_slot(table, [slots[1], slots[0]], [178, 177], 16, 32)
        self.assertEqual(result["selected_row"], 1)

    def test_wrong_missing_duplicate_positions_slots_blocks_and_aliases(self):
        table = list(range(32))
        cases = [
            (table, [178], [177], 16, 32),
            (table, [177], [178], 16, 32),
            (table, [177, 178], [177, 177], 16, 32),
            (table, [177, 177], [177, 178], 16, 32),
            (table, [177, 177], [177], 16, 32),
            (table[:11] + [32], [513], [177], 16, 32),
            (table[:11] + [-1], [177], [177], 16, 32),
            (table[:11], [177], [177], 16, 32),
            (table, [-1], [177], 16, 32),
            (table, [177, 512], [177], 16, 32),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(EvidenceError):
                observer.position177_slot(*args)

    def test_exact_k_v_bytes_and_only_two_bounded_cpu_transfers(self):
        cache, table, expected, _ = kv_tests.cache_fixture(3)
        calls, original = [], torch.Tensor.cpu
        def cpu(tensor, *args, **kwargs):
            calls.append((tensor.numel(), tensor.dtype))
            return original(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, "cpu", cpu):
            row = observer.hash_position177(cache, int(table[0, 11]), 1)
        self.assertEqual(calls, [(6, torch.float16), (6, torch.float16)])
        for component, value in (("K", expected[177]), ("V", -expected[177])):
            raw = value.contiguous().view(torch.uint8).numpy().tobytes()
            self.assertEqual(row[component]["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual((row["shape"], row["byte_count"], row["total_value_bytes"]), ([2, 3], 12, 24))
        cache[int(table[0, 11]), :, 2:, :] = -123
        self.assertEqual(row, observer.hash_position177(cache, int(table[0, 11]), 1))

    def test_signed_zero_preserved_for_each_component(self):
        cache = torch.zeros(16, 2, 16, 6, dtype=torch.float16)
        for component, col in (("K", 0), ("V", 3)):
            before = observer.hash_position177(cache, 11, 1)
            cache[11, 0, 1, col] = -0.0
            after = observer.hash_position177(cache, 11, 1)
            self.assertNotEqual(before[component], after[component])


class StorageOwnershipTests(unittest.TestCase):
    def ownership(self, selected, peer):
        binding = dict(expected_layers=[LAYER1], layers={LAYER1: dict(cache=selected)})
        observer.postwrite_ownership(binding, {LAYER1: selected, "peer.attn": peer})

    def test_strided_and_contiguous_caches_with_separate_storage_are_accepted(self):
        peer = torch.zeros(64, 2, 16, 6, dtype=torch.float16)
        base = torch.zeros(64, 2, 16, 12, dtype=torch.float16)
        token_major = torch.zeros(64, 16, 2, 6, dtype=torch.float16).transpose(1, 2)
        for cache in (base[..., ::2], token_major, base[..., :6].contiguous()):
            with self.subTest(strides=cache.stride()):
                self.ownership(observer.tensor_identity(cache), observer.tensor_identity(peer))

    def test_identity_records_entire_backing_storage_for_offset_strided_view(self):
        base = torch.zeros(64, 2, 16, 12, dtype=torch.float16)
        view = base[1:, ..., ::2]
        identity = observer.tensor_identity(view)
        self.assertEqual(identity["storage_nbytes"], base.untyped_storage().nbytes())
        self.assertEqual(identity["storage_ptr"], base.untyped_storage().data_ptr())
        self.assertNotEqual(identity["data_ptr"], identity["storage_ptr"])
        self.assertGreater(identity["storage_nbytes"], view.numel() * view.element_size())

    def test_shared_storage_disjoint_contiguous_and_strided_view_intervals_are_accepted(self):
        base = torch.zeros(64, 2, 16, 12, dtype=torch.float16)
        for left, right in ((base[:32], base[32:]), (base[:32, ..., ::2], base[32:, ..., ::2])):
            selected, peer = observer.tensor_identity(left), observer.tensor_identity(right)
            self.assertEqual(selected["storage_ptr"], peer["storage_ptr"])
            with self.subTest(strides=left.stride()):
                self.ownership(selected, peer)

    def test_shared_storage_overlapping_views_rejected_despite_different_data_pointers(self):
        base = torch.zeros(64, 2, 16, 6, dtype=torch.float16)
        selected, peer = observer.tensor_identity(base[:32]), observer.tensor_identity(base[1:33])
        self.assertNotEqual(selected["data_ptr"], peer["data_ptr"])
        with self.assertRaises(EvidenceError):
            self.ownership(selected, peer)

    def test_interleaved_disjoint_elements_with_overlapping_bounds_fail_closed(self):
        base = torch.zeros(64, 2, 2, 16, 6, dtype=torch.float16)
        # Synthetic block-outermost layer views: distinct elements, overlapping bounds.
        selected, peer = observer.tensor_identity(base[:, 0]), observer.tensor_identity(base[:, 1])
        self.assertNotEqual(selected["data_ptr"], peer["data_ptr"])
        with self.assertRaises(EvidenceError):
            self.ownership(selected, peer)

    def test_partial_backing_overlap_rejected_and_adjacent_ranges_accepted(self):
        selected = observer.tensor_identity(torch.zeros(4, 2, 16, 6, dtype=torch.float16))
        selected.update(storage_ptr=100000, data_ptr=100000)
        peer = copy.deepcopy(selected)
        peer.update(storage_ptr=100000 + selected["storage_nbytes"] // 2, data_ptr=900000)
        with self.assertRaises(EvidenceError):
            self.ownership(selected, peer)
        peer["storage_ptr"] = 100000 + selected["storage_nbytes"]
        self.ownership(selected, peer)

    def test_invalid_storage_bounds_and_different_device_are_rejected(self):
        selected = observer.tensor_identity(torch.zeros(4, 2, 16, 6, dtype=torch.float16))
        peer = dict(selected, storage_ptr=selected["storage_ptr"] + 100000,
                    data_ptr=selected["data_ptr"] + 100000)
        self.ownership(selected, peer)
        for field, values in (("storage_nbytes", (0, -1, None, True, 1.5)),
                              ("storage_ptr", (0, -1, None, True, 1.5)),
                              ("storage_offset", (-1, None, True, 1.5)),
                              ("strides", ([-1, 96, 6, 1], [True, 96, 6, 1], [192, 96, 6])),
                              ("device", ("cuda:1",)),
                              ("dtype", ("torch.float32",)),
                              ("shape", ([0, 2, 16, 6], [4, 2, 16]))):
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(EvidenceError):
                    self.ownership(selected, dict(peer, **{field: value}))

    def test_reachable_interval_must_fit_inside_backing_storage(self):
        cache = torch.zeros(4, 2, 16, 6, dtype=torch.float16)
        selected = observer.tensor_identity(cache)
        peer = dict(selected, storage_ptr=selected["storage_ptr"] + 100000,
                    data_ptr=selected["data_ptr"] + 100000)
        for change in (dict(storage_nbytes=selected["storage_nbytes"] - 1),
                       dict(storage_offset=1), dict(storage_offset=selected["storage_nbytes"] // 2),
                       dict(strides=[100000, 96, 6, 1])):
            with self.subTest(change=change), self.assertRaises(EvidenceError):
                self.ownership(selected, dict(peer, **change))

    def test_strided_position177_hashes_match_contiguous_exact_bytes(self):
        dense, table, expected, _ = kv_tests.cache_fixture(3)
        strided, strided_table, _, _ = kv_tests.cache_fixture(3, noncontiguous=True)
        self.assertFalse(strided.is_contiguous())
        self.assertEqual(table.tolist(), strided_table.tolist())
        block, offset = int(table[0, 177 // 16]), 177 % 16
        result = observer.hash_position177(strided, block, offset)
        self.assertEqual(result, observer.hash_position177(dense, block, offset))
        for component, values in (("K", expected[177]), ("V", -expected[177])):
            raw = values.contiguous().view(torch.uint8).numpy().tobytes()
            self.assertEqual(result[component]["sha256"], hashlib.sha256(raw).hexdigest())


class SourcePlacementTests(unittest.TestCase):
    def test_exact_post_placements_old_pre_hooks_and_pristine_ast(self):
        raw_sources = base_tests.pinned_sources()
        for name, (anchor, insertion) in sources.POSTWRITE_INSERTIONS.items():
            raw = raw_sources[name].encode()
            patched = sources.transform(name, raw)
            sources.validate_transform(name, raw, patched)
            self.assertIn(anchor + insertion, patched.decode())
            self.assertEqual(ast.dump(sources.normalized_transform_ast(name, patched)), ast.dump(ast.parse(raw)))
            tree = ast.parse(patched)
            if name.endswith("gpu_model_runner.py"):
                enclosing = [node for node in ast.walk(tree) if isinstance(node, ast.With)
                             and any(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                                     and isinstance(stmt.value.func, ast.Name)
                                     and stmt.value.func.id == "_pb279_observe"
                                     and stmt.value.args[0].value == "postwrite_v1" for stmt in node.body)]
                self.assertEqual(len(enclosing), 1)
            bad = patched.decode().replace(anchor + insertion, insertion + anchor)
            with self.assertRaises(EvidenceError):
                sources.validate_transform(name, raw, bad)
            for bad in (patched.decode().replace(insertion, insertion * 2),
                        patched.decode().replace(insertion, "")):
                with self.assertRaises(EvidenceError):
                    sources.validate_transform(name, raw, bad)


if __name__ == "__main__":
    unittest.main()
