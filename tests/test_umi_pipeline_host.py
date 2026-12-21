"""Offline contracts for the standalone UMI acquisition suite."""
from contextlib import redirect_stdout
import io
from pathlib import Path, PureWindowsPath
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_umi_pipeline_tests as runner


def _name(value):
    return str(value)


class UMIPipelineHost(unittest.TestCase):
    def test_windows_normalization_is_local_and_reversible(self):
        module = SimpleNamespace(matches_exist=_name)
        sample = PureWindowsPath("task_001", "data", "frame.parquet")
        with patch.object(runner, "os", SimpleNamespace(name="nt")):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with runner.portable_matches(module):
                    self.assertEqual(module.matches_exist(sample), "task_001/data/frame.parquet")
                    self.assertEqual(module.matches_exist(r"literal\backslash"), r"literal\backslash")
                    self.assertEqual(str(sample), r"task_001\data\frame.parquet")
                    raise RuntimeError("probe")
        self.assertIs(module.matches_exist, _name)

    def test_posix_leaves_matcher_intact(self):
        module = SimpleNamespace(matches_exist=_name)
        with patch.object(runner, "os", SimpleNamespace(name="posix")), runner.portable_matches(module):
            self.assertIs(module.matches_exist, _name)

    def test_refuse_partial_suite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / runner.SCRIPT
            path.parent.mkdir(parents=True)
            path.write_text("import unittest\nclass PipelineTest(unittest.TestCase): pass\n", encoding="utf-8")
            with patch.object(runner.checkout, "validate", return_value=Path(temp)):
                with self.assertRaisesRegex(RuntimeError, "Expected 8"):
                    runner.run(Path(temp))

    @unittest.skipUnless((runner.checkout.location() / ".git").exists(), "Requires a pinned StarVLA checkout")
    def test_original_eight_cases_offline(self):
        # Validate before blocking subprocesses, since checkout verification uses Git.
        root = runner.checkout.validate(runner.checkout.location())
        path = root / runner.SCRIPT
        originals = {p: p.read_bytes() for p in (path, path.parents[1] / "umi_pipeline.py")}
        before = set(sys.modules)
        stdout = io.StringIO()
        with patch.object(runner.checkout, "validate", return_value=root), \
                patch.object(socket.socket, "connect", side_effect=AssertionError("unexpected network")) as network, \
                patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected command")) as command, \
                redirect_stdout(stdout):
            self.assertEqual(runner.main(["--source", str(root)]), 0, stdout.getvalue())
        network.assert_not_called()
        command.assert_not_called()
        self.assertIn("8/8 passed", stdout.getvalue())
        self.assertFalse((set(sys.modules) - before) & {"jittor", "torch", "starVLA"})
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)
