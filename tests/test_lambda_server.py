"""Host-only checks for the two Lambda0 serving paths and their isolated launcher."""

from contextlib import redirect_stdout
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

from tools import lambda_server as server


class LambdaServerTests(unittest.TestCase):
    def test_import_loads_no_backends(self):
        subprocess.run(
            [sys.executable, "-B", "-S", "-c",
             "import sys; from tools import lambda_server; "
             "assert not {'torch', 'lambda0', 'jittor', 'fastapi', 'starVLA'} & sys.modules.keys()"],
            cwd=server.ROOT, check=True,
        )

    def test_preview_needs_no_assets_or_runtimes(self):
        for name, backend in (("SIMPLE", "pytorch"), ("HUMANO", "jittor")):
            with self.subTest(name=name), patch.object(server, "_bootstrap") as boot:
                with redirect_stdout(io.StringIO()) as output:
                    server.main([name, "--backend", backend, "--probe", "--dry-run"])
                plan = json.loads(output.getvalue())
                self.assertEqual(plan["benchmark"], name)
                self.assertEqual(plan["backend"], backend)
                self.assertEqual(plan["device"], "cpu")
                self.assertEqual(plan["arguments"], [])
                self.assertTrue(plan["probe"])
                boot.assert_not_called()

    def test_aligned_cuda_plans(self):
        for name, args in [
            ("SIMPLE", ["--model", "weights/xmove_pick"]),
            ("HUMANO", ["--suite", "basic", "--dataset", "humano_basic__G1WholebodyGroundBoxPickTeleop"]),
        ]:
            with self.subTest(benchmark=name), redirect_stdout(io.StringIO()) as out, \
                    patch.object(server, "_bootstrap") as boot, patch.object(server, "_python", return_value=None):
                server.launch(name, "jittor", ".", args + ["--aligned-cuda", "--dtype=bfloat16",
                                                          "--inference-steps", "10"], dry_run=True)
                plan = json.loads(out.getvalue())
                self.assertTrue(plan["aligned_cuda"])
                self.assertNotIn("--aligned-cuda", plan["arguments"])
                self.assertIn("--dtype=bfloat16", plan["arguments"])
                boot.assert_not_called()

    def test_alignment_is_opt_in_and_restricted(self):
        flags = ["--model", "xmove_pick", "--dtype", "bfloat16", "--inference-steps", "10"]
        self.assertEqual(server._aligned_flags("SIMPLE", "pytorch", "cpu", flags), (False, flags))
        for backend, extra in [
            ("pytorch", []), ("jittor", ["--device=cpu"]), ("jittor", ["--inference-steps=9"]),
            ("jittor", ["--model=other"]), ("jittor", ["--default-embodiment-id=5"]),
            ("jittor", ["--dtype=float32"]), ("jittor", ["--aligned-cuda"]),
        ]:
            with self.subTest(backend=backend, extra=extra), self.assertRaises(ValueError):
                server.launch("SIMPLE", backend, ".", flags + ["--aligned-cuda"] + extra, dry_run=True)
        with self.assertRaisesRegex(ValueError, "HUMANO"):
            server.launch("HUMANO", "jittor", ".", flags[2:] + ["--aligned-cuda", "--suite=basic",
                                                                "--dataset=other"], dry_run=True)

    def test_alignment_preserved_across_exec_and_removed_from_upstream(self):
        flags = ["--model", "xmove_pick", "--dtype", "bfloat16", "--inference-steps", "10", "--aligned-cuda"]
        with patch.object(server, "_python", return_value=Path(sys.executable)), \
                patch.object(os, "execve", side_effect=SystemExit) as execute, self.assertRaises(SystemExit):
            server.launch("SIMPLE", "jittor", ".", flags)
        self.assertIn("--aligned-cuda", execute.call_args.args[1])
        jt, torch = object(), object()
        with patch.object(server, "_python", return_value=None), patch.object(server.checkout, "validate"), \
                patch.object(server, "_bootstrap", return_value=(jt, torch)), \
                patch("jittor_starvla.lambda_cuda.profile") as profile, \
                patch.object(server, "_serve", side_effect=RuntimeError("end worker")) as serve, \
                self.assertRaisesRegex(RuntimeError, "end worker"):
            server.launch("SIMPLE", "jittor", ".", flags)
        profile.assert_called_once_with("SIMPLE", jt, torch)
        profile.return_value.__enter__.assert_called_once()
        profile.return_value.__exit__.assert_called_once()
        self.assertNotIn("--aligned-cuda", serve.call_args.args[-1])

    def test_options_preserve_explicit_simple_arguments(self):
        original = ["--model", "my model", "--device=cpu", "--port=9123",
                    "--default-embodiment-id=4", "--default-action-space-id", "3"]
        device, flags = server._options("SIMPLE", original)
        self.assertEqual(device, "cpu")
        self.assertEqual(flags, original)
        _, defaults = server._options("SIMPLE", [])
        self.assertEqual(defaults, ["--default-action-space-id", "3", "--default-embodiment-id", "7",
                                    "--port", "8000"])
        self.assertEqual(server._options("HUMANO", ["--suite", "object"]),
                         ("cuda:0", ["--suite", "object"]))

    def test_reject_invalid_protocol_options(self):
        for names in (["--default-action-space-id=5"], ["--rtc-training-max-delay", "3"],
                      ["--rtc-allow-extrapolation"], ["--port=65536"], ["--host", "  "]):
            with self.subTest(flags=names), self.assertRaises(ValueError):
                server._options("SIMPLE", names)
        with self.assertRaises(ValueError):
            server.launch("SIMPLE", "pytorch", Path.cwd(), ["--port=8000"], probe=True)
        with self.assertRaises(ValueError):
            server.launch("HUMANO", "bad", Path.cwd(), [])
        with self.assertRaises(ValueError):
            server.launch("SimplerEnv", "pytorch", Path.cwd(), [])

    def test_reexec_preserves_managed_server_arguments(self):
        path = Path("/opt/model-env/bin/python")
        args = ["--run-dir", "saved models", "--policy", "remote", "--seed", "10"]
        with patch.object(server, "_python", return_value=path), \
                patch.object(server.os, "execve", side_effect=SystemExit) as execute, \
                self.assertRaises(SystemExit):
            server.launch("HUMANO", "jittor", Path.cwd(), args, runtime="test runtime")
        python, command, env = execute.call_args.args
        self.assertEqual(python, path)
        self.assertEqual(Path(command[1]), Path(server.__file__).resolve())
        self.assertEqual(command[2:5], ["HUMANO", "--backend", "jittor"])
        self.assertEqual(command[command.index("--runtime") + 1], str(Path("test runtime").resolve()))
        self.assertEqual(command[command.index("--") + 1:], args)
        self.assertEqual(env["VIRTUAL_ENV"], str(path.parent.parent))

    def test_explicit_interpreter_respects_managed_venv(self):
        executable = Path.cwd() / "custom lambda" / "bin" / "python"
        with patch.object(os, "environ", {"LAMBDA0_PYTHON": str(executable)}):
            self.assertEqual(server._python("jittor"), executable)
            with patch.object(server.sys, "executable", str(executable)):
                self.assertIsNone(server._python("jittor"))

    def test_simple_invokes_upstream_main_with_local_paths(self):
        main = Mock()
        flags = ["--model", "checkpoints/my model", "--normalization", "stats.json", "--output", "run"]
        with patch.object(os, "environ", {}), patch.dict(sys.modules, {
            "lambda0.inference": SimpleNamespace(server=SimpleNamespace(main=main)),
        }):
            server._serve("SIMPLE", Path.cwd(), flags)
        main.assert_called_once_with(flags)

    def test_do_not_execute_a_different_simple_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "serve.py").write_text("raise AssertionError()", encoding="utf-8")
            with patch.object(os, "environ", {"OPENLAMBDA_ROOT": tmp}), \
                    self.assertRaisesRegex(ValueError, "scripts/serve.py"):
                server._serve("SIMPLE", Path.cwd(), [])

    def test_humano_runs_the_original_protocol_with_managed_options(self):
        flags = ["--run-dir", "checkpoints/official", "--dataset", "humano_fixture", "--port", "10093"]
        root = Path.cwd()
        original_argv = sys.argv

        def verify(path, *, run_name):
            self.assertEqual(run_name, "__main__")
            self.assertEqual(Path(path), root / server.HUMANO_SERVER)
            self.assertEqual(sys.argv, [path, *flags])
            self.assertIn(str(root / "src"), sys.path)

        with patch.object(os, "environ", {"HUMANO_ROOT": str(root)}), \
                patch.object(sys, "path", list(sys.path)), patch.object(server.runpy, "run_path", verify):
            server._serve("HUMANO", root, flags)
        self.assertIs(sys.argv, original_argv)


if __name__ == "__main__":
    unittest.main()
