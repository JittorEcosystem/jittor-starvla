"""Offline contracts for the SIMPLE and HUMANO launchers."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import humano_server, humanoid_clients as clients, run_sim_benchmark as sim


class HumanoidRoutes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.env = {**os.environ, "HUMANO_ROOT": str(self.root / "simulator root"),
                    "HUMANO_PYTHON": sys.executable, "EVAL_ROOT": str(self.root / "outputs"),
                    "LAMBDA0_PYTHON": sys.executable, "LAMBDA0_DATASET": "humano_basic__fixture",
                    "LAMBDA0_CHECKPOINT": str(self.root / "weights"), "SEED": "42", "GPU_IDS": "0",
                    "OPENLAMBDA_ROOT": str(self.root / "openlambda"), "SIMPLE_PYTHON": sys.executable}
        env = patch.object(os, "environ", self.env)
        env.start()
        self.addCleanup(env.stop)

    def plan(self, *args):
        with patch.object(sim.checkout, "validate") as verify, patch("subprocess.run") as run:
            with redirect_stdout(StringIO()) as out:
                sim.main(["--dry-run", *args])
            verify.assert_not_called()
            run.assert_not_called()
            return json.loads(out.getvalue())

    def test_servers_and_tiny_probes(self):
        for backend in ("jittor", "pytorch"):
            for benchmark, key in (("SIMPLE", "--model"), ("HUMANO", "--checkpoint")):
                args = [benchmark, "--role", "server", "--backend", backend]
                with self.subTest(backend=backend, benchmark=benchmark):
                    result = self.plan(*args, "--checkpoint", "model", "--", "--port", "9010")
                    flags = result["arguments"]
                    self.assertEqual(flags[flags.index(key) + 1], str(Path("model").absolute()))
                    self.assertEqual(flags[flags.index("--host") + 1], "127.0.0.1")
                    self.assertEqual(flags[flags.index("--port") + 1], "9010")
                    self.assertEqual(result["backend"], backend)
                    probe = self.plan(*args, "--probe")
                    self.assertEqual((probe["device"], probe["arguments"], probe["probe"]), ("cpu", [], True))

    def test_simple_reuses_the_upstream_arguments_and_egl_defaults(self):
        flags = ["--task", "xmove_pick", "--level", "level-0", "--num-episodes", "1",
                 "--data-root", "data with spaces", "--output", "new", "--no-save-video"]
        self.env["MUJOCO_GL"] = "osmesa"
        self.env.pop("PYOPENGL_PLATFORM", None)
        result = self.plan("SIMPLE", "--role", "client", "--", *flags)
        self.assertEqual(result["command"][2:], flags)
        self.assertEqual(result["env"], dict(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="egl", SIMPLE_DISABLE_TUI="1"))

    def test_simple_script_pin_and_exit_status(self):
        root = Path(self.env["OPENLAMBDA_ROOT"])
        script = root / "scripts/eval_simple.py"
        script.parent.mkdir(parents=True)
        script.write_bytes(b"raise SystemExit(7)\n")
        with self.assertRaisesRegex(ValueError, "7f76469"):
            clients.simple([], False)
        pin = {"scripts/eval_simple.py": hashlib.sha256(script.read_bytes()).hexdigest()}
        with patch.object(clients, "SIMPLE_FILES", pin), self.assertRaises(SystemExit) as failure:
            clients.simple([], False)
        self.assertEqual(failure.exception.code, 7)

    def test_humano_managed_process_and_suite_scope(self):
        result = self.plan("HUMANO", "--role", "client", "--backend", "jittor", "--",
                           "basic", "ood/camera", "--num-episodes", "1", "--gpu-ids", "0,0")
        env, cmd = result["env"], result["command"]
        self.assertEqual(env["LAMBDA0_SUITE"], "basic")
        self.assertEqual(env["STARVLA_HUMANO_BACKEND"], "jittor")
        self.assertEqual(env["LAMBDA0_DATASET"], "humano_basic__fixture")
        self.assertEqual(cmd[cmd.index("--server-module") + 1], "tools.humano_server")
        self.assertEqual(cmd[cmd.index("--gpu-ids") + 1], "0,0")
        self.assertEqual(cmd[cmd.index("--num-episodes") + 1], "1")
        self.assertEqual(Path(cmd[cmd.index("--eval-dir") + 1]), self.root / "outputs/ood/camera/basic/seed42")
        flags = ["--host", "127.0.0.1", "--port", "11002", "--policy", "remote", "--run-dir", "model"]
        with patch.object(os, "environ", env), patch.object(sys, "argv", ["humano_server", *flags]), \
                patch.object(sim, "main") as main:
            humano_server.main()
        actual, = main.call_args.args
        self.assertEqual(actual[:5], ["HUMANO", "--role", "server", "--backend", "jittor"])
        self.assertEqual(actual[actual.index("--") + 1:], flags)

    def test_humano_missing_resources_and_output_collision(self):
        args = ["HUMANO", "--role", "client", "--backend", "jittor", "--", "basic", "id"]
        root = Path(self.env["HUMANO_ROOT"])
        runner = root / "scripts/run/launch_evaluation.py"
        runner.parent.mkdir(parents=True)
        suite = root / "configs/suites/basic.json"
        suite.parent.mkdir(parents=True)
        suite.write_bytes(b"{}")
        (root / "data/eval/id").mkdir(parents=True)
        Path(self.env["LAMBDA0_CHECKPOINT"]).mkdir()
        runner.write_text("import sys, os\n"
                          "assert os.environ['STARVLA_HUMANO_BACKEND']=='jittor'\n"
                          "assert sys.argv[sys.argv.index('--server-module')+1]=='tools.humano_server'\n")
        with patch.object(sim.checkout, "validate"), patch.object(sim, "local_file"):
            sim.main(args)
            (self.root / "outputs/id/basic/seed42").mkdir(parents=True)
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as messages:
                sim.main(args)
            self.assertIn("already exists", messages.getvalue())
            self.env.pop("HUMANO_ROOT")
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as messages:
                sim.main(args)
            self.assertIn("HUMANO_ROOT", messages.getvalue())

    def test_gr00t_uses_its_own_model_environment(self):
        self.env["CHECKPOINT_ROOT"] = str(self.root / "checkpoints")
        self.env["STARVLA_PYTHON"] = str(self.root / "gr00t/bin/python")
        base = ["HUMANO", "--variant", "gr00t", "--backend", "pytorch"]
        result = self.plan(*base, "--role", "client", "--", "advanced")
        cmd = result["command"]
        self.assertEqual(cmd[cmd.index("--server-python") + 1], self.env["STARVLA_PYTHON"])
        self.assertEqual(Path(cmd[cmd.index("--run-dir") + 1]), self.root / "checkpoints/advanced/gr00t-starvla")
        self.assertEqual(result["env"]["STARVLA_HUMANO_VARIANT"], "gr00t")
        server = self.plan(*base, "--role", "server", "--checkpoint", "weights")
        self.assertEqual(Path(server["script"]).name, "serve_policy.py")

    def test_invalid_requests_stop_before_launch(self):
        server = ["SIMPLE", "--role", "server", "--backend", "jittor"]
        managed = ["HUMANO", "--role", "client", "--backend", "pytorch"]
        for args in [
            [*server, "--bind", "127.0.0.1", "--", "--host=localhost"],
            [*server, "--checkpoint", "a", "--", "--model", "b"],
            [*server, "--variant", "gr00t"],
            [*server, "--probe", "--", "--port", "10093"],
            ["SIMPLE", "--role", "client", "--backend", "pytorch"],
            ["HUMANO", "--role", "client", "--", "basic"],
            [*managed, "--", "basic", "ood/../../outside"],
            [*managed, "--", "basic", "--num-episodes", "0"],
            [*managed, "--", "basic", "--gpu-ids", "0;echo"],
            ["LIBERO", "--role", "client"],
        ]:
            with self.subTest(args=args), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                self.plan(*args)


if __name__ == "__main__":
    unittest.main()
