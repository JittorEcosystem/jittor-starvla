"""Host-only checks for benchmark reporting and read-only input handling."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import aggregate_results as aggregate
from tools import benchmark


class BenchmarkTests(unittest.TestCase):
    def test_preview_has_no_fake_samples_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preview.json"
            with redirect_stdout(io.StringIO()) as stdout:
                benchmark.main(["--backend", "jittor", "--task", "LIBERO", "--dry-run",
                                "--output", str(out)])
            plan = json.loads(stdout.getvalue())
            self.assertTrue(plan["dry_run"])
            self.assertNotIn("latencies_ms", plan)
            self.assertFalse(out.exists())

    def test_rejects_bad_options_before_backend_start(self):
        for args in ([], ["--task", "LIBERO", "--n-runs", "0"],
                     ["--task", "LIBERO", "--robot-tag", "ur5"],
                     ["--checkpoint", "policy.pt", "--n-warmup", "-1"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                benchmark.options(["--backend", "pytorch", *args])

    def test_unrounded_upstream_timings(self):
        handler = benchmark.RunSamples()
        for i, duration in enumerate((2.145, 1.127, 9.012)):
            handler.emit(SimpleNamespace(msg="run %d: %.1f ms", args=(i, duration, (8, 8), [0])))
        report = benchmark.summarize(handler.times)
        self.assertEqual(report["median_ms"], 2.145)
        self.assertEqual(report["p95_ms"], 9.012)
        for timings in ([], [-1], [float("inf")]):
            with self.assertRaises(ValueError):
                benchmark.summarize(timings)


class AggregateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.work = self.root / "work"
        self.work.mkdir()

    def summary(self, name, values, checkpoint="a"):
        path = self.inputs / name
        path.write_text(json.dumps(dict(checkpoint=checkpoint, environment="env", successes=values,
                                       num_successes=sum(values), num_episodes=len(values),
                                       success_rate=sum(values) / len(values))), encoding="utf-8")
        return path

    def test_episode_weighting_and_mismatched_policy(self):
        first = self.summary("a.json", [True])
        second = self.summary("b.json", [True, False, False])
        result = aggregate.simpler_summaries([first, second])
        self.assertEqual(result["overall"], dict(num_episodes=4, num_successes=2, success_rate=.5))
        with self.assertRaises(ValueError):
            aggregate.simpler_summaries([first, self.summary("c.json", [False], "b")])

    def test_never_overwrite_an_existing_report_or_write_inside_inputs(self):
        output = self.root / "existing.json"
        output.write_bytes(b"untouched")
        for path in (output, self.inputs / "report.json"):
            with (patch.object(aggregate.checkout, "validate", return_value=self.root / "source"),
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                aggregate.main(["SimplerEnv", "--input", str(self.inputs), "--output", str(path)])
        self.assertEqual(output.read_bytes(), b"untouched")
        self.assertFalse(list(self.inputs.iterdir()))

    def test_stages_only_expected_suite_files(self):
        for suite in aggregate.SUITES:
            (self.inputs / f"{suite}.json").write_bytes(b'{"category":{"total_count":2,"success_count":1}}')
        existing = self.inputs / "overall_results.json"
        existing.write_bytes(b"old")

        def inspect_staging(script, work, **env):
            self.assertEqual(env["LOG_DIR"], str(self.work))
            self.assertEqual(work, self.work)
            self.assertEqual(script.name, "aggregate_results.py")
            self.assertEqual(len(list(work.glob("*.json"))), 4)
            self.assertFalse((work / existing.name).exists())
            (work / existing.name).write_bytes(b'{"overall":{}}')

        with patch.object(aggregate, "upstream", inspect_staging):
            aggregate.libero_plus(self.root, self.inputs, self.work)
        self.assertEqual(existing.read_bytes(), b"old")

    def test_unfinished_logs_and_invalid_counts_are_rejected(self):
        (self.inputs / "steps_21_pytorch_model_infer_Eggplant-v0.log.run1").write_bytes(b"starting")
        with self.assertRaisesRegex(ValueError, "Average success"):
            aggregate.widowx(self.root, self.inputs, self.work)
        (self.inputs / "libero_10.json").write_bytes(b'{"task":{"total_count":1,"success_count":2}}')
        with self.assertRaisesRegex(ValueError, "success_count"):
            aggregate.libero_plus(self.root, self.inputs, self.work)
