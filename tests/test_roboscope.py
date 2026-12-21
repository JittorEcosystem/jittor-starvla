"""Host-only tests for routing, SDK argument passing and scoped loader restoration."""
from contextlib import ExitStack, nullcontext, redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import run_roboscope as cli


class RoboScopeLauncherTests(unittest.TestCase):
    def test_preview_selects_each_upstream_class_without_sdk_or_device(self):
        for name, cls in (("libero", "StarVLALiberoPolicy"), ("robotwin", "StarVLARoboTwinPolicy"),
                          ("calvin", "StarVLACalvinPolicy"), ("robodojo", "StarVLARoboDojoPolicy")):
            with self.subTest(name=name), patch.object(cli, "execute") as launch:
                with redirect_stdout(io.StringIO()) as output:
                    cli.main(["--backend", "jittor", "--benchmark", name, "--dry-run"])
                self.assertEqual(json.loads(output.getvalue())["policy"], cls)
                launch.assert_not_called()

    def test_cli_separates_local_inference_and_runtime(self):
        for args in (["--benchmark", "robotwin", "--once"], ["--checkpoint", "demo.pt"],
                     ["--benchmark", "calvin", "--config-override", "a=1"],
                     ["--once", "--primary", "image.png"], ["--execute-horizon", "16"],
                     ["--benchmark", "robodojo", "--execute-horizon", "51"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.options(["--backend", "pytorch", *args])
        with patch.object(os, "environ", dict(os.environ, ROBOSCOPE_INFERENCE_SOCKET="")), self.assertRaises(ValueError):
            cli.main(["--backend", "jittor"])

    def test_once_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "existing.json"
            out.write_bytes(b"keep")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.options(["--backend", "pytorch", "--once", "--output", str(out)])
            self.assertEqual(out.read_bytes(), b"keep")

    def test_oft_benchmark_name_and_backend(self):
        for name, expected in (("libero", "LIBERO"), ("robotwin", "Robotwin"), ("robodojo", "RoboDojo")):
            factory = Mock(return_value=nullcontext())
            module = SimpleNamespace(policy_server=factory)
            opt = cli.options(["--backend", "jittor", "--benchmark", name])
            jt, torch = object(), object()
            with patch.dict(sys.modules, {"jittor_starvla.oft": module}), ExitStack() as stack:
                cli.bind_loader(stack, opt, jt, torch)
                factory.assert_called_once_with(jt, torch, benchmark=expected, vlm=opt.vlm)

    def test_calvin_uses_runtime_checkpoint_without_recursion(self):
        original = object()
        module = SimpleNamespace(PolicyServerWrapper=original)
        opt = cli.options(["--backend", "pytorch", "--benchmark", "calvin"])
        marker = object()

        def build(stack, jt, torch, *, benchmark, checkpoint, vlm):
            self.assertIsNone(jt)
            self.assertIs(module.PolicyServerWrapper, original)
            self.assertEqual((checkpoint, benchmark, vlm), ("selected.pt", "calvin", opt.vlm))
            return marker

        modules = {"deployment.model_server": SimpleNamespace(policy_wrapper=module),
                   "jittor_starvla.bench_models": SimpleNamespace(build=build)}
        with patch.dict(sys.modules, modules):
            with ExitStack() as stack:
                cli.bind_loader(stack, opt, None, object())
                result = module.PolicyServerWrapper(ckpt_path="selected.pt", device="cuda", use_bf16=True,
                                                    unnorm_key=None, config_overrides=[])
                self.assertIs(result, marker)
            self.assertIs(module.PolicyServerWrapper, original)

    def test_local_call_preserves_kit_output_and_both_images(self):
        opt = cli.options(["--backend", "jittor", "--once"])
        kit = Mock(SessionContext=SimpleNamespace, Observation=SimpleNamespace)
        policy = Mock()
        actions = [[0.0] * 6 + [-1.0]] * 8
        policy.act.return_value = SimpleNamespace(actions=SimpleNamespace(shape=(8, 7), tolist=lambda: actions))
        example = {"image": ["front", "wrist"], "lang": "pick up"}
        result = cli.single_observation(opt, policy, kit, example)
        self.assertEqual(result["actions"], actions)
        self.assertEqual(policy.load.call_args.args[0].checkpoint_path, str(opt.checkpoint))
        self.assertEqual(policy.act.call_args.args[0].features, {
            "images.primary": "front", "images.wrist": "wrist", "language.instruction": "pick up"})
        policy.act.assert_called_once()
        kit.validate_action_chunk.assert_called_once()
        kit.run.assert_not_called()
