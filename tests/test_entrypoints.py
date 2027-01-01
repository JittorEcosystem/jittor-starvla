"""Offline checks for CLI dispatch. These tests never load a policy or start a job."""
from contextlib import contextmanager, redirect_stderr
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import run
from tools import predict, run_sim_benchmark as sim


ROOT = Path(__file__).resolve().parents[1]


class Entrypoints(unittest.TestCase):
    def cli(self, *args):
        env = dict(os.environ, PYTHONUTF8="1", WORLD_SIZE="1")
        proc = subprocess.run([sys.executable, "-B", str(ROOT / "run.py"), *args], env=env,
                              capture_output=True, encoding="utf-8", cwd=ROOT.parent)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_usage_and_catalog(self):
        for command in run.COMMANDS:
            with self.subTest(command=command):
                self.assertIn("usage:", self.cli(command, "--help"))
        self.assertIn("LIBERO", self.cli("sim", "--list"))

    @unittest.skipUnless((sim.DEFAULT_STAR / ".git").exists(), "Requires a pinned StarVLA checkout")
    def test_pinned_catalog(self):
        self.assertIn("16 benchmarks", self.cli("sim", "--check"))

    def test_weight_profiles(self):
        for name, variant in (("LIBERO", "qwen3_oft_4in1"), ("LIBERO-plus", "qwen3_oft_4in1"),
                              ("VLA-Arena", "qwen3_oft"), ("MetaWorld", "la_finetune")):
            args = ["weights", "--benchmark", name, "--variant", variant]
            with self.subTest(name=name):
                policy = self.cli(*args)
                self.assertIn(".pt", policy)
                self.assertNotIn("BLOCKED", policy)
                assets = self.cli(*args, "--base", "--assets-only")
                self.assertIn("tokenizer.json", assets)
                self.assertNotIn("BLOCKED", assets)
                self.assertNotIn(".safetensors\n", assets)

    def test_training_preview(self):
        for backend in ("jittor", "pytorch"):
            output = self.cli("train", "--backend", backend, "--model", "Qwen3.5-0.8B",
                              "--dataset-root", "data", "--output", "outputs/test", "--dry-run")
            self.assertIn(backend, output)
            self.assertIn("2 steps", output)

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "Linux Bash launchers")
    def test_libero_training_recipes(self):
        env = dict(os.environ, STARVLA_PYTHON=sys.executable, WORLD_SIZE="1")
        for backend in ("jittor", "pytorch"):
            for steps, mix, logging in ((2, "libero_goal", 1), (80000, "libero_all", 100)):
                script = ROOT / "examples/libero" / f"train_{steps}steps.sh"
                with self.subTest(backend=backend, steps=steps):
                    output = subprocess.check_output(
                        ["bash", str(script), "--backend", backend, "--model", "Qwen3.5-0.8B",
                         "--dataset-root", "data", "--output", "outputs/test", "--dry-run"],
                        cwd=ROOT.parent, env=env, text=True,
                    )
                    self.assertIn(f"| {backend} |", output)
                    self.assertIn(f"| {steps} steps", output)
                    self.assertIn(f"({mix})", output)
                    self.assertIn(f"logging_frequency={logging}, eval_interval=100, save_interval=10000", output)

    def test_linux_environment_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env = root / ".venv-jittor-train"
            (env / "bin").mkdir(parents=True)
            (env / "bin/python").touch()
            (env / "pyvenv.cfg").touch()
            with patch.object(run, "ROOT", root), patch.object(sys, "platform", "linux"), \
                    patch.object(os, "execve") as execute:
                run.model_environment("train", ["--backend", "jittor"])
                self.assertEqual(execute.call_args.args[0], env / "bin/python")
                execute.reset_mock()
                run.model_environment("sim", ["LIBERO", "--role", "client", "--", "--backend", "jittor"])
                env = root / ".venv-jittor"
                (env / "bin").mkdir(parents=True)
                (env / "bin/python").touch()
                (env / "pyvenv.cfg").touch()
                for name in ("SIMPLE", "HUMANO"):
                    for role in ("client", "server"):
                        run.model_environment("sim", [name, "--role", role, "--backend=jittor"])
                execute.assert_not_called()
                run.model_environment("train-vlm", ["--backend=jittor"])
                self.assertEqual(execute.call_args.args[0], env / "bin/python")
                execute.reset_mock()
                run.model_environment("sim", ["HUMANO", "--role=server", "--variant", "gr00t", "--backend=jittor"])
                self.assertEqual(execute.call_args.args[0], env / "bin/python")
                execute.reset_mock()
                execute.assert_not_called()

    @unittest.skipUnless((sim.DEFAULT_STAR / ".git").exists(), "Requires a pinned StarVLA checkout")
    def test_simulator_arguments(self):
        with patch.object(sim, "launch") as launch:
            sim.main(["LIBERO", "--role", "client", "--", "--args.max-tasks", "1"])
            args, script, flags = launch.call_args.args
            self.assertIsNone(args.backend)
            self.assertEqual(script.name, "eval_libero.py")
            self.assertEqual(flags, ["--args.max-tasks", "1"])
            for backend in ("jittor", "pytorch"):
                sim.main(["LIBERO", "--role", "server", "--backend", backend, "--",
                          "--ckpt_path", "checkpoint.pt"])
                args, script, flags = launch.call_args.args
                self.assertEqual(args.backend, backend)
                self.assertEqual(script.name, "server_policy.py")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                sim.main(["LIBERO", "--role", "client", "--backend", "jittor"])

    def test_prediction_with_stub_policy(self):
        # Exercise RGB conversion and resizing, camera order and call contract.
        args = SimpleNamespace(star=sim.DEFAULT_STAR,
                               primary=predict.SAMPLE / "primary.png", wrist=predict.SAMPLE / "wrist.png",
                               instruction=predict.INSTRUCTION, vlm=predict.DEFAULT_VLM,
                               checkpoint=predict.DEFAULT_POLICY)
        module = ModuleType("deployment.model_server.policy_wrapper")
        model = unittest.mock.Mock()
        model.predict_action.return_value = {"actions": np.zeros((1, 8, 7))}
        module.PolicyServerWrapper = unittest.mock.Mock(return_value=model)

        @contextmanager
        def server(jt, torch, *, benchmark, vlm):
            self.assertEqual(benchmark, "LIBERO")
            with patch.dict(sys.modules, {module.__name__: module}):
                yield

        with patch.object(os, "environ", os.environ.copy()), patch.object(sys, "path", list(sys.path)), \
                patch("jittor_starvla.sim_eval.backend.activate", return_value=(None, object())), \
                patch("jittor_starvla.oft.policy_server", server):
            for backend in ("jittor", "pytorch"):
                args.backend = backend
                result = predict.predict(args)
                self.assertEqual(result["backend"], args.backend)
                self.assertEqual(np.shape(result["actions"]), (8, 7))
                kwargs = model.predict_action.call_args.kwargs
                self.assertEqual(kwargs["unnorm_key"], "franka")
                sample = kwargs["examples"][0]
                self.assertEqual(sample["lang"], predict.INSTRUCTION)
                self.assertEqual([x.shape for x in sample["image"]], [(224, 224, 3)] * 2)
                self.assertFalse(np.array_equal(*sample["image"]))


if __name__ == "__main__":
    unittest.main()
