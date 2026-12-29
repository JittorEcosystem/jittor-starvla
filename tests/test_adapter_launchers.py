"""Launcher wiring checks without importing or activating any native backend."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from jittor_starvla import _pins, registration
from jittor_starvla.qwenpi_training import ds_compat
from jittor_starvla.sim_eval import backend
from tools import predict, run_qwenpi_deepspeed as trainer, run_sim_benchmark as sim


class FutureTokenPrecisionTests(unittest.TestCase):
    def test_only_bf16_pairs_use_custom_backward(self):
        from jittor_starvla.qwenpi_training.precision import _future_tokens

        for batch, dtype in ((1, "bfloat16"), (3, "bfloat16"), (2, "float32")):
            with self.subTest(batch=batch, dtype=dtype):
                weight = Mock(dtype=dtype)
                out = _future_tokens(weight, batch, None)
                weight.unsqueeze.assert_called_once_with(0)
                weight.unsqueeze.return_value.expand.assert_called_once_with(batch, -1, -1)
                self.assertIs(out, weight.unsqueeze.return_value.expand.return_value)

    def test_cast_before_reducing_two_copies(self):
        from jittor_starvla.qwenpi_training.precision import _future_tokens

        class Function:
            @classmethod
            def apply(cls, weight):
                op = cls()
                return op.execute(weight), op.grad

        jt = SimpleNamespace(Function=Function, flag_scope=lambda **kw: nullcontext())
        weight = Mock(dtype="torch.bfloat16")
        output, grad = _future_tokens(weight, 2, jt)
        expanded = weight.unsqueeze.return_value.expand
        expanded.assert_called_once_with(2, -1, -1)
        self.assertIs(output, expanded.return_value.float.return_value)
        dy = Mock()
        copies = [Mock(), Mock()]
        copies[0].__add__ = Mock(return_value=Mock())
        dy.bfloat16.return_value.float.return_value = copies
        delta = grad(dy)
        dy.bfloat16.assert_called_once_with()
        copies[0].__add__.assert_called_once_with(copies[1])
        self.assertIs(delta, copies[0].__add__.return_value.bfloat16.return_value)


class Launchers(unittest.TestCase):
    def setUp(self):
        self.source = Path("external checkout").resolve()
        self.env = dict(os.environ, STARVLA_DIR="another checkout", WORLD_SIZE="1")
        self.training = [
            "--source", str(self.source), "--backend", "jittor", "--model", "Qwen3.5-0.8B",
            "--dataset-root", "data", "--output", "out", "--dry-run",
        ]

    def test_explicit_prediction_source(self):
        with patch.object(os, "environ", self.env), \
                patch.object(predict.checkout, "validate", return_value=self.source) as validate, \
                patch.object(Path, "is_file", return_value=True):
            args = predict.options(["--source", str(self.source), "--backend", "jittor"])
            validate.assert_called_once_with(self.source)
            self.assertEqual(args.star, self.source)

    def test_explicit_simulator_source_and_forwarded_arguments(self):
        for flag in ("--source", "--star"):
            with self.subTest(flag=flag), patch.object(os, "environ", self.env), \
                    patch.object(sim.checkout, "validate") as validate, \
                    patch.object(sim, "local_file"), patch.object(sim, "launch") as launch:
                sim.main(["LIBERO", flag, str(self.source), "--role", "client", "--", "--source", "client"])
                validate.assert_called_once_with(self.source)
                args, _, forwarded = launch.call_args.args
                self.assertEqual(args.star, self.source)
                self.assertEqual(forwarded, ["--source", "client"])

    def test_accelerate_worker_preserves_explicit_source(self):
        with patch.object(os, "environ", self.env):
            args = trainer.parse_args(self.training)
            self.assertEqual(args.source, self.source)
            self.assertEqual(args.config, self.source / trainer.TRAIN_CONFIG)
            child = trainer.parse_args([*trainer.worker_args(args)[1:], "--dry-run"])
            self.assertTrue(child.worker)
            for attr in ("config", "model", "dataset_root", "output", "source"):
                self.assertTrue(getattr(child, attr).is_absolute())
                self.assertEqual(getattr(child, attr), getattr(args, attr))

    def test_training_backend_order(self):
        events = []
        jt = ModuleType("jittor")
        shim = ModuleType("jittor.compat.shim")

        def activate(**opts):
            self.assertEqual(opts["project_root"], self.source)
            self.assertFalse(opts["inference"])
            events.append("shim")
            return {"shim_site": "test-site"}

        shim.activate = activate
        with patch.dict(sys.modules, {"jittor": jt, shim.__name__: shim}), \
                patch.object(os, "environ", self.env), patch.object(sys, "path", list(sys.path)), \
                patch.object(_pins, "check_source", side_effect=lambda p: events.append(p)), \
                patch.object(_pins, "check_runtime", side_effect=lambda: events.append("runtime")), \
                patch.object(registration, "install") as install, \
                patch.object(ds_compat, "install", side_effect=lambda: events.append("deepspeed")), \
                patch.object(ds_compat, "verify", side_effect=lambda: events.append("verify")):
            sys.modules.pop("torch", None)
            args = trainer.parse_args(self.training)
            self.assertIs(trainer.activate(args), jt)
        install.assert_not_called()
        self.assertEqual(events, [self.source, "shim", "runtime", "deepspeed", "verify"])

    def test_native_training_does_not_install_jittor(self):
        args = SimpleNamespace(backend="pytorch", source=self.source)
        with patch.object(_pins, "check_source"), patch.object(sys, "path", list(sys.path)), \
                patch.object(registration, "install") as install:
            self.assertIsNone(trainer.activate(args))
            install.assert_not_called()

    def test_inference_activation_order_and_external_checkout(self):
        events = []
        args = SimpleNamespace(backend="jittor", star=self.source, runtime=Mock())
        jt = ModuleType("jittor")
        jt.flags = SimpleNamespace()
        torch = ModuleType("torch")
        torch.__file__ = "mock"
        torch.backends = Mock()
        shim = ModuleType("jittor.compat.shim")

        def activate(**opts):
            self.assertEqual(opts["project_root"], self.source)
            self.assertTrue(opts["inference"])
            self.assertEqual(os.environ["STARVLA_DIR"], str(self.source))
            events.append("shim")
            sys.modules["torch"] = torch
            return {"shim_site": "test-site"}

        shim.activate = activate
        with patch.dict(sys.modules, {"jittor": jt, shim.__name__: shim}), \
                patch.object(os, "environ", self.env), patch.object(sys, "path", list(sys.path)), \
                patch.object(_pins, "check_source", return_value=self.source), \
                patch.object(registration, "install", side_effect=lambda: events.append("plugin")), \
                patch.object(backend, "check", side_effect=lambda *a: events.append("check")), \
                patch.object(sys, "stderr", Mock()):
            sys.modules.pop("torch", None)
            self.assertEqual(backend.activate(args), (jt, torch))
            with self.assertRaisesRegex(RuntimeError, "clean worker"):
                backend.activate(args)
        self.assertEqual(events, ["shim", "plugin", "check"])
