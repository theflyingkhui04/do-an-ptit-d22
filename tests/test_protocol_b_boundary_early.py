"""CPU observation/serialized-evidence contracts, not a simulation of GPU execution."""
import ast
import copy
import json
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import test_protocol_b_boundary as boundary_tests
import test_protocol_b_boundary_layer1 as layer1_tests
import m203_frozen_sources as frozen
from experiments.protocol_b import EvidenceError, fingerprint, file_sha
from experiments import protocol_b_boundary_observer as observer
from experiments import protocol_b_boundary_sources as sources


RID = "chatcmpl-early-12345678"


class ObservationAndSourceContracts(unittest.TestCase):
    def tearDown(self):
        observer._early.clear()

    def test_disabled_scope_does_not_read_runtime_or_emit(self):
        with patch.object(observer, "ints", side_effect=AssertionError("unexpected copy")), patch.object(observer, "emit") as emit:
            observer.early_schedule({}, None, None)
            observer.early_prepare({}, None, None, None, None)
            observer.early_produced({}, None, None)
        emit.assert_not_called()
        with self.assertRaises(EvidenceError):
            observer.early_state(dict(early_timeline=True, lane="vanilla"))


    def test_pinned_sources_compile_strip_and_production_hook_is_after_proposal(self):
        raw = boundary_tests.pinned_sources()["v1/worker/gpu_model_runner.py"].encode()
        patched = sources.transform("v1/worker/gpu_model_runner.py", raw)
        text = patched.decode()
        start = text.index("def propose_draft_token_ids(sampled_token_ids):")
        proposal = text.index("self._draft_token_ids = self.propose_draft_token_ids(", start)
        hook = text.index('_pb279_observe("early_produced", self, scheduler_output)', proposal)
        self.assertLess(hook, text.index("self._copy_draft_token_ids_to_cpu(scheduler_output)", start))
        self.assertEqual(ast.dump(sources.normalized_transform_ast("v1/worker/gpu_model_runner.py", patched)),
                         ast.dump(ast.parse(raw)))


if __name__ == "__main__":
    unittest.main()
