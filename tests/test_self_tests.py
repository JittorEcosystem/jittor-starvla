"""Self-test launcher contracts using local fixtures, without model runtimes."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools import run_self_tests as runner


class SelfTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "source"
        self.output = self.root / "result"
        self.common = ["--backend", "jittor", "--source", str(self.source), "--output", str(self.output)]

    def test_listing_and_preview_outside_checkout_without_backend(self):
        for args in (["--list"], [*self.common, "--case", "qwen-oft", "--vlm", "Qwen3-VL", "--dry-run"]):
            cli = [sys.executable, "-B", "-S", str(runner.ROOT / "tools/run_self_tests.py"), *args]
            result = subprocess.run(cli, cwd=self.root, capture_output=True, text=True,
                                    env=dict(os.environ, PYTHONUTF8="1"), encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("QwenOFT.py", result.stdout)
        self.assertFalse(self.output.exists())

    def test_case_requirements_and_destinations(self):
        for extra in (
            ["--case", "qwen-gr00t"],
            ["--case", "masked-l1", "--vlm", "unused"],
            ["--case", "umi-loader", "--config", "unused"],
            ["--case", "lerobot"],
            ["--case", "lerobot", "--dataset-root", str(self.root)],
            ["--case", "umi-registry", "--output", str(self.source / "result")],
        ):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.options([*self.common, *extra])

    def test_optimized_python_cannot_skip_assertions(self):
        cli = [sys.executable, "-O", "-B", "-S", str(runner.ROOT / "tools/run_self_tests.py"),
               *self.common, "--case", "masked-l1"]
        result = subprocess.run(cli, cwd=self.root, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"PYTHONOPTIMIZE", result.stderr)
        self.assertFalse(self.output.exists())

    def test_real_entry_point_dispatch_and_failure_report(self):
        entry = self.source / runner.CASES["masked-l1"]
        entry.parent.mkdir(parents=True)
        entry.write_text("assert __name__ == '__main__'\nprint('test started')\nraise AssertionError('mask')\n",
                         encoding="utf-8")
        previous = Path.cwd()
        argv = [*self.common, "--case", "masked-l1"]
        with patch.object(runner.checkout, "validate"), patch.object(runner, "activate"), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(AssertionError, "mask"):
                runner.main(argv)
            self.assertEqual(Path.cwd(), previous)
            self.assertEqual((self.output / "stdout.log").read_text().strip(), "test started")
            report = json.loads((self.output / "report.json").read_bytes())
            self.assertEqual(report["status"], "failed")
            self.assertIn("mask", report["error"])
            with self.assertRaises(FileExistsError):
                runner.main(argv)

    def test_cpu_umi_success_uses_direct_upstream_script(self):
        entry = self.source / runner.CASES["umi-registry"]
        entry.parent.mkdir(parents=True)
        entry.write_text("import sys\nassert sys.argv == [__file__]\n", encoding="utf-8")
        jt = Mock()
        jt.core.backend_fallback_count.return_value = 2

        def activate(args, folder, report):
            report["fallback_before"] = 2

        with patch.object(runner.checkout, "validate") as verify, patch.object(runner, "activate", activate), \
                patch.dict(sys.modules, jittor=jt), \
                redirect_stdout(io.StringIO()):
            runner.main([*self.common, "--case", "umi-registry"])
            verify.assert_called_once_with(self.source)
            jt.sync_all.assert_called_once_with()
            jt.core.backend_fallback_count.return_value = 3
            with self.assertRaisesRegex(RuntimeError, "backend fallback"):
                runner.main([*self.common[:-1], str(self.root / "failed"), "--case", "umi-registry"])
            failed = json.loads((self.root / "failed/report.json").read_bytes())
            self.assertEqual((failed["status"], failed["fallback_delta"]), ("failed", 1))
        report = json.loads((self.output / "report.json").read_bytes())
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["fallback_delta"], 0)
        self.assertEqual(report["device"], "cpu")
        self.assertEqual(report["result"], {"upstream_assertions": "passed"})

    def test_metadata_is_private_and_pickle_cache_not_imported(self):
        name = "libero_goal_no_noops_1.0.0_lerobot"
        subset = self.root / "datasets" / name
        view = self.root / "view"
        for key in ("meta", "data", "videos"):
            (subset / key).mkdir(parents=True)
        for key in ("info.json", "modality.json", "stats_gr00t.json", "steps_data_index.pkl"):
            (subset / "meta" / key).write_bytes(b"fixture")
        # No privileged symlink creation needed on Windows.
        with patch.object(Path, "symlink_to") as link:
            runner.dataset_view(subset.parent, "libero_goal", view)
            self.assertEqual([call.args[0] for call in link.call_args_list], [subset / "data", subset / "videos"])
        self.assertFalse((view / name / "meta/steps_data_index.pkl").exists())
        (view / name / "meta/stats_gr00t.json").unlink()
        self.assertEqual((subset / "meta/stats_gr00t.json").read_bytes(), b"fixture")

    def test_loader_requires_batches_and_statistics(self):
        args = runner.options([*self.common, "--case", "lerobot", "--dataset-root", str(self.root / "data")])
        self.assertEqual(args.data_mix, "libero_goal")
        self.assertEqual(args.config, self.source / runner.CONFIG)
        folder = self.output / "results/debug"
        folder.mkdir(parents=True)
        stats = folder / "dataset_statistics.json"
        with patch.object(runner, "config_file", return_value=args.config), \
                patch.object(runner.runpy, "run_path", return_value={"count": 0}) as launch:
            with self.assertRaises(ValueError):
                runner.execute(args, self.output, None)
            launch.return_value = {"count": 4}
            stats.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                runner.execute(args, self.output, None)
            stats.write_bytes(b'{"franka":{}}')
            result = runner.execute(args, self.output, None)
        self.assertEqual(result["batches_counted"], 4)
        self.assertEqual(launch.call_args.kwargs["run_name"], "__main__")

    def test_model_requires_finite_loss_and_correct_actions_for_both_branches(self):
        head = SimpleNamespace(action_horizon=8, action_dim=7)
        data = dict(cfg=SimpleNamespace(framework=SimpleNamespace(action_model=head)),
                    action_loss=np.array(1.0), normalized_actions=np.zeros((1, 8, 7)),
                    forward_no_state={"action_loss": np.array(2.0)},
                    predict_no_state={"normalized_actions": np.ones((1, 8, 7))})
        self.assertEqual(set(runner.model_summary("qwen-oft", data)), {"default", "no_state"})
        self.assertEqual(set(runner.model_summary("qwen-gr00t", data)), {"default"})
        data["predict_no_state"]["normalized_actions"][0, 0, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "no_state"):
            runner.model_summary("qwen-oft", data)
        for changed in ({"action_loss": np.array(np.inf)}, {"normalized_actions": np.zeros((1, 7, 8))}):
            with self.assertRaises(ValueError):
                runner.model_summary("qwen-gr00t", {**data, **changed})
