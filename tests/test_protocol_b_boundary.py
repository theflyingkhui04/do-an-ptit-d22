"""CPU evidence/mapping checks; these do not simulate GPU nondeterminism."""
import ast
import copy
import gzip
import hashlib
import json
import tempfile
import unittest
import shutil
import os
import stat
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.protocol_b import EvidenceError, file_sha, write_new, fingerprint
from experiments.protocol_b_boundary_observer import map_rows, selected_tokens
from experiments.protocol_b_boundary_sources import (HASHES, PATCHED_FILES,
    normalized_transform_ast, transform)


def pinned_sources():
    sources = {}
    for name in ("protocol_b_boundary_v030.json.gz", "protocol_b_boundary_v2_v030.json.gz",
                 "protocol_b_boundary_kv_v030.json.gz"):
        sources.update(json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / name).read_bytes())))
    return sources


class ObserverImportPathTests(unittest.TestCase):
    def test_runbook_exports_repo_root_before_prepare_or_launch(self):
        root = Path(__file__).resolve().parents[1]
        runbook = (root / "docs/runbooks/m2-03-boundary-279.md").read_text(encoding="utf-8")
        block = runbook.split("```bash\n", 1)[1].split("```", 1)[0]
        commands = [
            'test "$PWD" = "$(git rev-parse --show-toplevel)"',
            'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"',
            "python -c 'import experiments.protocol_b_boundary_observer'",
            'python -m experiments.protocol_b_boundary prepare',
            'bash scripts/switch_lane.sh "$selector"',
        ]
        positions = [block.index(command) for command in commands]
        self.assertEqual(positions, sorted(positions))

    def test_observer_import_inherited_by_child_and_grandchild_outside_repo(self):
        root = Path(__file__).resolve().parents[1]
        probe = (
            "import experiments.protocol_b_boundary_observer as observer; "
            "from pathlib import Path; "
            f"assert Path(observer.__file__).resolve() == Path({str(root / 'experiments/protocol_b_boundary_observer.py')!r})"
        )
        child = (
            "import subprocess, sys; "
            f"exec({probe!r}); "
            f"subprocess.run([sys.executable, '-c', {probe!r}], check=True)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for previous in (None, "", tmp):
                with self.subTest(previous=previous):
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(root) + (os.pathsep + previous if previous else "")
                    subprocess.run([sys.executable, "-c", child], cwd=tmp, env=env,
                                   check=True, capture_output=True, text=True, timeout=30)


class RowMappingTests(unittest.TestCase):
    def test_ordinary_boundary_uses_actual_position(self):
        rows = map_rows(176, [454], [0], 0, [], [0])
        self.assertEqual(rows[0]["generated_index"], 279)

    def test_speculative_boundary_may_be_bonus_or_verification(self):
        rows = map_rows(176, [452, 453, 454, 455, 456], list(range(5)), 4, list(range(4)), [4])
        self.assertEqual(rows[2]["generated_index"], 279)
        self.assertEqual(rows[2]["role"], "draft_verification")
        rows = map_rows(176, [452, 453, 454], [0, 1, 2], 2, [0, 1], [2])
        self.assertEqual(rows[-1]["generated_index"], 279)
        self.assertEqual(rows[-1]["role"], "bonus")

    def test_flat_indices_are_not_row_indices(self):
        rows = map_rows(176, list(range(450, 455)), [2, 3, 4], 2, [0, 1], [2])
        self.assertEqual((rows[2]["row"], rows[2]["flat_index"], rows[2]["generated_index"]), (2, 4, 279))

    def test_missing_duplicate_or_noncontiguous_mapping_fails(self):
        for positions, indices, n, targets, bonus in [
            ([454], [], 0, [], [0]), ([453, 454], [0, 0], 1, [0], [1]),
            ([452, 454], [0, 1], 1, [0], [1]), ([454], [1], 0, [], [0]),
            ([453, 454], [0, 1], 1, [1], [0]),
        ]:
            with self.subTest(indices=indices), self.assertRaises(EvidenceError):
                map_rows(176, positions, indices, n, targets, bonus)

    def test_padding_does_not_become_output(self):
        self.assertEqual(selected_tokens([1, 2, -1, -1]), [1, 2])
        for ids in ([1, -1, 2], [1, -2], [True]):
            with self.assertRaises(EvidenceError):
                selected_tokens(ids)


class SourceTransformTests(unittest.TestCase):
    def test_real_pinned_sources_restore_original_ast(self):
        sources = pinned_sources()
        self.assertEqual(set(sources), set(HASHES))
        for name, text in sources.items():
            with self.subTest(name=name):
                raw = text.encode()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), HASHES[name])
                patched = transform(name, raw)
                self.assertEqual(ast.dump(normalized_transform_ast(name, patched)), ast.dump(ast.parse(raw)))
                with self.assertRaises(EvidenceError):
                    transform(name, raw + b"\n")
                if name in PATCHED_FILES:
                    with self.assertRaises(EvidenceError):
                        transform(name, patched)
                else:
                    self.assertEqual(patched, raw)  # Authenticated dependency, no hook inserted.


class CapturePrefixTests(unittest.TestCase):

    def test_wrong_boundary_stops_before_contacting_server(self):
        from experiments import protocol_b_capture as collector
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(collector, "load_plan", return_value={"prompts": []}), \
             patch.object(collector, "server_processes") as server:
            with self.assertRaises(EvidenceError):
                collector.capture(Path(tmp) / "lane", "boundary279", "vanilla", "vanilla", "session",
                                  diagnostic_through="other-sample")
            server.assert_not_called()


class AtomicSourceWriteTests(unittest.TestCase):
    def setUp(self):
        from experiments import protocol_b_boundary_sources as sources
        self.sources = sources
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.package, self.run = root / "vllm", root / "run"
        self.run.mkdir()
        self.originals = {name: text.encode() for name, text in
                          pinned_sources().items()}
        for name, raw in self.originals.items():
            path = self.package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        self.spec = patch.object(sources.importlib.util, "find_spec",
                                 return_value=SimpleNamespace(origin=str(self.package / "__init__.py")))
        self.spec.start()
        self.addCleanup(self.spec.stop)

    def assert_complete_sources_and_backups(self):
        for name, raw in self.originals.items():
            self.assertIn((self.package / name).read_bytes(), (raw, transform(name, raw)))
            self.assertEqual((self.run / "vllm-originals" / name).read_bytes(), raw)
        self.assertFalse(list(self.package.rglob("pb279-source-*")))

    def test_atomic_install_and_restore_preserve_bytes_and_modes(self):
        modes = {name: stat.S_IMODE((self.package / name).stat().st_mode) for name in HASHES}
        self.sources.install(self.run)
        for name, raw in self.originals.items():
            self.assertEqual((self.package / name).read_bytes(), transform(name, raw))
            self.assertEqual(stat.S_IMODE((self.package / name).stat().st_mode), modes[name])
        self.sources.restore(self.run)
        for name, raw in self.originals.items():
            self.assertEqual((self.package / name).read_bytes(), raw)
            self.assertEqual(stat.S_IMODE((self.package / name).stat().st_mode), modes[name])

    def test_interrupted_install_staging_keeps_target_and_backups_intact(self):
        with patch.object(os, "fsync", side_effect=KeyboardInterrupt("interrupted staging")):
            with self.assertRaises(KeyboardInterrupt):
                self.sources.install(self.run)
        self.assert_complete_sources_and_backups()
        self.sources.restore(self.run)
        self.assertTrue(all((self.package / name).read_bytes() == raw
                            for name, raw in self.originals.items()))

    def test_failed_replace_during_install_leaves_recoverable_mixed_tree(self):
        real_replace, calls = os.replace, []

        def replace(source, target):
            self.assertEqual(Path(source).parent, Path(target).parent)
            calls.append(target)
            if len(calls) == 2:
                raise OSError("injected replace failure")
            return real_replace(source, target)

        with patch.object(os, "replace", side_effect=replace):
            with self.assertRaises(OSError):
                self.sources.install(self.run)
        self.assert_complete_sources_and_backups()
        self.sources.restore(self.run)
        self.assertTrue(all((self.package / name).read_bytes() == raw
                            for name, raw in self.originals.items()))

    def test_interrupted_restore_staging_leaves_sources_whole_and_can_resume(self):
        self.sources.install(self.run)
        with patch.object(os, "fsync", side_effect=KeyboardInterrupt("interrupted restore")):
            with self.assertRaises(KeyboardInterrupt):
                self.sources.restore(self.run)
        self.assert_complete_sources_and_backups()
        self.assertFalse((self.run / "restored.json").exists())
        self.sources.restore(self.run)
        self.assertTrue(all((self.package / name).read_bytes() == raw
                            for name, raw in self.originals.items()))

    def test_failed_replace_during_restore_preserves_authoritative_backups(self):
        self.sources.install(self.run)
        real_replace, calls = os.replace, []

        def replace(source, target):
            calls.append(target)
            if len(calls) == 2:
                raise OSError("injected restore replace failure")
            return real_replace(source, target)

        with patch.object(os, "replace", side_effect=replace):
            with self.assertRaises(OSError):
                self.sources.restore(self.run)
        self.assert_complete_sources_and_backups()
        self.assertFalse((self.run / "restored.json").exists())
        self.sources.restore(self.run)
        self.assertTrue(all((self.package / name).read_bytes() == raw
                            for name, raw in self.originals.items()))


class ObserverConfigSafetyTests(unittest.TestCase):
    def test_malformed_or_unreadable_config_records_error_and_skips_capture(self):
        from experiments import protocol_b_boundary_observer as observer
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "observer").mkdir()
            path = root / "boundary_config.json"
            for text in ("{broken", "[]", "{}", None):
                with self.subTest(config=text):
                    if text is None:
                        path.unlink()
                    else:
                        path.write_text(text)
                    before = set((root / "observer").glob("*.json"))
                    observer._local.context = ("stale", "capture")
                    with patch.dict(os.environ, PROTOCOL_B_BOUNDARY_CONFIG=str(path)), \
                         patch.object(observer, "begin") as begin:
                        observer.observe("begin")
                    begin.assert_not_called()
                    self.assertIsNone(observer._local.context)
                    added = set((root / "observer").glob("*.json")) - before
                    self.assertEqual(len(added), 1)
                    event = json.loads(added.pop().read_text())
                    self.assertEqual(event["kind"], "observer_error")
                    self.assertEqual(event["stage"], "begin")

    def test_config_error_with_unwritable_evidence_falls_back_to_server_log(self):
        from experiments import protocol_b_boundary_observer as observer
        with patch.dict(os.environ, PROTOCOL_B_BOUNDARY_CONFIG="missing-config.json"), \
             patch.object(Path, "read_text", side_effect=PermissionError("unreadable config")), \
             patch.object(observer, "write_new", side_effect=PermissionError("unwritable evidence")), \
             patch("sys.stderr") as log:
            observer._local.context = ("stale", "capture")
            observer.observe("begin")
        self.assertIsNone(observer._local.context)
        self.assertIn("observer_error", "".join(str(call) for call in log.write.call_args_list))


if __name__ == "__main__":
    unittest.main()
