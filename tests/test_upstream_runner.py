"""Exercise fail-closed reporting without importing Jittor, PyTorch or simulator code."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from tools import run_upstream_tests as runner


class RunnerTests(unittest.TestCase):
    def test_mislabeled_tensor_probe_is_rejected(self):
        unknown = SimpleNamespace(tensor=lambda _: object())
        with self.assertRaisesRegex(RuntimeError, "native PyTorch"):
            runner.verify_backend("pytorch", unknown)
        with self.assertRaisesRegex(RuntimeError, "inactive"):
            runner.verify_backend("jittor", unknown, SimpleNamespace(Var=int))

    def test_filtered_run_does_not_count_as_full(self):
        evidence = runner.Evidence()
        evidence.collected = ["case1"]
        for phase in ("setup", "call", "teardown"):
            evidence.pytest_runtest_logreport(SimpleNamespace(
                nodeid="case1", when=phase, outcome="passed", passed=True))
        result = evidence.results({"case1", "case2"}, True)
        self.assertTrue(result["selection_passed"])
        self.assertFalse(result["full_suite_passed"])
        self.assertEqual(result["missing"], ["case2"])
        self.assertFalse(evidence.results({"case1", "case2"}, False)["selection_passed"])

    def test_missing_failed_or_skipped_teardown_is_not_a_pass(self):
        for teardown in (None, "skipped", "failed"):
            with self.subTest(teardown=teardown):
                evidence = runner.Evidence()
                evidence.collected = ["case1"]
                for phase, outcome in (("setup", "passed"), ("call", "passed"), ("teardown", teardown)):
                    if outcome:
                        evidence.pytest_runtest_logreport(SimpleNamespace(
                            nodeid="case1", when=phase, outcome=outcome,
                            passed=outcome == "passed", longrepr="test fixture"))
                self.assertEqual(evidence.results({"case1"}, False)["passed"], 0)

    def test_missing_checkout_logs_failure_and_preserves_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "evidence.json"
            command = [sys.executable, "-B", str(Path(runner.__file__).resolve()),
                       "--source", str(Path(tmp) / "missing"), "--report", str(report),
                       "--backend", "pytorch"]
            first = subprocess.run(command, capture_output=True, check=False)
            self.assertNotEqual(first.returncode, 0)
            original = report.read_bytes()
            result = json.loads(original)
            self.assertFalse(result["source_verified"])
            self.assertFalse(result["full_suite_passed"])
            self.assertEqual(result["phase"], "inventory")
            self.assertNotEqual(result["exit_code"], 0)
            second = subprocess.run(command, capture_output=True, check=False)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(original, report.read_bytes())
