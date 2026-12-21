"""Launcher wiring checks without importing or activating any native backend."""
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
                patch.object(registration, "install", side_effect=lambda: events.append("plugin")), \
                patch.object(ds_compat, "install", side_effect=lambda: events.append("deepspeed")), \
                patch.object(ds_compat, "verify", side_effect=lambda: events.append("verify")):
            sys.modules.pop("torch", None)
            args = trainer.parse_args(self.training)
            self.assertIs(trainer.activate(args), jt)
        self.assertEqual(events, [self.source, "shim", "plugin", "deepspeed", "verify"])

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
