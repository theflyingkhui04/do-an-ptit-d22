"""CPU scheduler/bytes/evidence contracts; no CUDA execution is emulated."""
import ast
import copy
import functools
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import m203_frozen_sources as frozen
import test_protocol_b_boundary_kv as kv_tests
import test_protocol_b_boundary_postwrite as post_tests
from experiments import protocol_b_boundary_observer as observer
from experiments import protocol_b_boundary_sources as sources
from experiments.protocol_b import EvidenceError, fingerprint


# vLLM v0.30.0 Apache-2.0 source; pinned read-only native control dependency.
ASYNC_SCHEDULER_SOURCE = "# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n\nfrom vllm.logger import init_logger\nfrom vllm.v1.core.sched.output import SchedulerOutput\nfrom vllm.v1.core.sched.scheduler import Scheduler\nfrom vllm.v1.request import Request, RequestStatus\n\nlogger = init_logger(__name__)\n\n\nclass AsyncScheduler(Scheduler):\n    def __init__(self, *args, **kwargs) -> None:\n        super().__init__(*args, **kwargs)\n        # reusable read-only placeholder list for speculative decoding.\n        self._spec_token_placeholders: list[int] = [-1] * self.num_spec_tokens\n        self.pp_size = self.parallel_config.pipeline_parallel_size\n\n    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:\n        super()._update_after_schedule(scheduler_output)\n        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens\n        # Use the latest num of scheduled draft tokens in next step as placeholder.\n        self._spec_token_placeholders = [\n            -1\n        ] * scheduler_output.num_spec_tokens_to_schedule\n        for req_id in scheduler_output.num_scheduled_tokens:\n            request = self.requests[req_id]\n            if request.is_prefill_chunk:\n                continue\n\n            scheduler_output.pending_structured_output_tokens |= (\n                request.use_structured_output and request.num_output_placeholders > 0\n            )\n            # The request will generate num_sampled_tokens_per_step new tokens\n            # plus num_spec_tokens in this scheduling step. Diffusion has no AR\n            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas\n            # (spec) tokens.\n            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))\n            request.num_output_placeholders += (\n                self.num_sampled_tokens_per_step + cur_num_spec_tokens\n            )\n            # Add placeholders for the new draft/spec tokens.\n            # We will update the actual spec token ids in the worker process.\n            request.spec_token_ids = self._spec_token_placeholders\n\n            if self.use_v2_model_runner:\n                # Set the next step index in which this request is eligible to be\n                # scheduled for decode (for PP microbatching).\n                request.next_decode_eligible_step = self.current_step + self.pp_size\n\n    def _update_request_with_output(\n        self, request: Request, new_token_ids: list[int], is_stale: bool = False\n    ) -> tuple[list[int], bool]:\n        status_before_update = request.status\n        new_token_ids, stopped = super()._update_request_with_output(\n            request, new_token_ids\n        )\n\n        # Placeholders were zeroed at preemption; a stale delivery must not\n        # decrement them (it would underflow).\n        if not is_stale:\n            request.num_output_placeholders -= len(new_token_ids)\n            assert request.num_output_placeholders >= 0\n\n        # Cache the new tokens. Preempted requests should be skipped.\n        if status_before_update == RequestStatus.RUNNING:\n            self.kv_cache_manager.cache_blocks(\n                request, request.num_computed_tokens - request.num_output_placeholders\n            )\n        return new_token_ids, stopped\n"


class PrefixTests(unittest.TestCase):
    def test_exact_original_fp16_prefix_and_only_two_bounded_transfers(self):
        cache, table, expected, _ = kv_tests.cache_fixture(3, noncontiguous=True)
        calls, original = [], torch.Tensor.cpu
        def cpu(tensor, *args, **kwargs):
            calls.append(tensor.numel())
            return original(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, "cpu", cpu):
            result = observer.hash_control_prefix(cache, table[0].tolist(), [225, -1])
        self.assertEqual(calls, [177*2*3]*2)
        for component, values in (("K", expected), ("V", -expected)):
            self.assertEqual(result[component], [hashlib.sha256(
                values[p].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for p in range(177)])

    def test_duplicate_history_current_and_padding_aliases_fail(self):
        cache, table, _, _ = kv_tests.cache_fixture()
        for mapping, writes in (([0]*12, [177]), (table[0].tolist(), [176]), (table[0].tolist(), [177, 0])):
            with self.subTest(writes=writes), self.assertRaises(EvidenceError):
                observer.hash_control_prefix(cache, mapping, writes)

    def test_prefix_signed_zero_bits_preserved(self):
        cache, table, _, _ = kv_tests.cache_fixture()
        before = observer.hash_control_prefix(cache, table[0].tolist(), [177])
        cache[0, 0, 0, 0] = -0.0
        self.assertNotEqual(before["K"], observer.hash_control_prefix(cache, table[0].tolist(), [177])["K"])


class SourceTests(unittest.TestCase):


    def test_pinned_vllm_transforms_remain_supported(self):
        # Existing lifecycle tests exercise temporary packages, not installed /usr/local vLLM.
        data = {name: raw.encode() for name, raw in post_tests.base_tests.pinned_sources().items()}
        self.assertEqual(set(data), set(sources.HASHES))
        for name, raw in data.items():
            sources.validate_transform(name, raw, sources.transform(name, raw))


if __name__ == "__main__":
    unittest.main()
