"""Host-only checks of the optional model smoke runner."""
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr

import numpy as np

from tools import model_smoke as smoke


class SmokeTests(unittest.TestCase):
    def test_import_never_activates_a_backend(self):
        subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; from tools import model_smoke; "
             "assert not set(sys.modules).intersection({'jittor','torch','diffusion_policy','starVLA','diffusers'})"],
            cwd=smoke.runner.ROOT, check=True,
        )

    def test_fixture_has_two_distinct_cameras_and_repeatable_draws(self):
        examples, noise, digest = smoke.fixture()
        self.assertEqual(digest, smoke.fixture()[2])
        self.assertEqual(np.asarray(examples[0]["image"]).shape, (2, 2, 32, 32, 3))
        self.assertEqual(examples[0]["state"].shape, (2, 8))
        self.assertEqual(noise.shape, (2, 1, 16, 8))
        left, right = examples[0]["image"]
        self.assertFalse(np.array_equal(left, right))
        self.assertFalse(np.array_equal(left[0], left[1]))
        self.assertFalse(np.array_equal(noise[0], noise[1]))
        np.testing.assert_array_equal(noise, smoke.fixture()[1])
        np.testing.assert_array_equal(smoke._value("a", (32, 32)), smoke._value("a", (32, 32)))
        self.assertFalse(np.array_equal(smoke._value("a", (32, 32)), smoke._value("b", (32, 32))))

    def test_comparison_requires_same_model_weights_and_inputs(self):
        reference = dict(
            backend="pytorch", native_tensor_verified=True, exit_code=0, phase="complete",
            model="DiffusionPolicy", source_commit=smoke.checkout.SHA, config=smoke.CONFIG,
            inputs_sha256="b" * 64, weights_sha256="a" * 64, parameters=22000000,
            normalized_actions=np.ones((1, 8, 8)).tolist(),
        )
        actual = dict(deepcopy(reference), backend="jittor", native_tensor_verified=False)
        self.assertEqual(smoke.compare(actual, reference)["exact"], 64)
        actual["normalized_actions"][0][0][0] += 1.1e-5
        self.assertTrue(smoke.compare(actual, reference)["passed"])
        actual["normalized_actions"][0][0][0] += 1e-6
        self.assertFalse(smoke.compare(actual, reference)["passed"])
        for bad in ({"backend": "jittor"}, {"exit_code": 1}, {"inputs_sha256": "c" * 64},
                    {"native_tensor_verified": False}, {"source_commit": "changed"},
                    {"weights_sha256": "d" * 64}, {"normalized_actions": []}):
            with self.subTest(key=next(iter(bad))), self.assertRaises(ValueError):
                smoke.compare(actual, dict(reference, **bad))
        actual["normalized_actions"][0][0][1] = np.nan
        with self.assertRaises(ValueError):
            smoke.compare(actual, reference)

    def test_discrete_head_checks_logits_and_decoded_actions(self):
        reference = dict(
            backend="pytorch", native_tensor_verified=True, exit_code=0, phase="complete",
            model=smoke.HEAD, source_commit=smoke.checkout.SHA, config=smoke.HEAD_CONFIG,
            inputs_sha256="b" * 64, weights_sha256="a" * 64, parameters=200000,
            normalized_actions=np.zeros((1, 4, 7)).tolist(), logits=np.zeros((1, 4, 7, 256)).tolist(),
        )
        actual = dict(deepcopy(reference), backend="jittor")
        stats = smoke.compare(actual, reference)
        self.assertTrue(stats["passed"])
        self.assertEqual(stats["actions"]["exact"], 28)
        self.assertEqual(stats["logits"]["exact"], 7168)
        actual["logits"][0][3][6][255] = 2e-5
        stats = smoke.compare(actual, reference)
        self.assertFalse(stats["passed"])
        self.assertTrue(stats["actions"]["passed"])
        self.assertEqual(stats["logits"]["within"], 7167)
        actual["logits"][0][3][6][255] = 0.0
        actual["normalized_actions"][0][0][0] = 2e-5
        stats = smoke.compare(actual, reference)
        self.assertFalse(stats["passed"])
        self.assertTrue(stats["logits"]["passed"])
        with self.assertRaises(ValueError):
            smoke.compare(actual, dict(reference, logits=[]))

    def test_jittor_uses_frontend_class_and_resnet_groups_only_in_scope(self):
        class Module:
            pass

        class NativeResNet:
            def __init__(self, block, layers, norm_layer):
                self.block, self.layers = block, layers
                self.norms = [norm_layer(n) for n in (64, 128, 256, 512)]

        class Policy:
            set_normalizer = object()

        def adapt(cls):
            self.assertIs(cls, NativeResNet)
            return type("FrontendResNet", (cls, Module), {})

        Module._nn_frontend_owner = SimpleNamespace(adapt_class=adapt)
        torch = SimpleNamespace(nn=SimpleNamespace(Module=Module, GroupNorm=lambda g, n: (g, n)))
        tv = SimpleNamespace(transforms=SimpleNamespace(Normalize=lambda **kw: lambda x: (x, kw)))
        framework = SimpleNamespace(torchvision=tv)
        encoder = SimpleNamespace(torchvision=tv)
        original = Policy.set_normalizer
        block = object()
        modules = {
            "jittor.models.resnet": SimpleNamespace(BasicBlock=block, ResNet=NativeResNet),
            "diffusion_policy.model.vision": SimpleNamespace(multi_image_obs_encoder=encoder),
            "diffusion_policy.policy.diffusion_unet_image_policy": SimpleNamespace(DiffusionUnetImagePolicy=Policy),
        }
        with patch.dict(sys.modules, modules), smoke._bindings(torch, framework, "jittor"):
            model = framework.torchvision.models.resnet18(weights=None)
            self.assertIsInstance(model, Module)
            self.assertIs(model.block, block)
            self.assertEqual(model.layers, [2] * 4)
            self.assertEqual(deepcopy(model).norms, [(4, 64), (8, 128), (16, 256), (32, 512)])
            with self.assertRaises(ValueError):
                framework.torchvision.models.resnet18(weights="IMAGENET1K_V1")
            normalizer = encoder.torchvision.transforms.Normalize(0, 1)
            self.assertEqual(normalizer.forward(3), (3, {"mean": 0, "std": 1}))
            policy = Policy()
            policy.set_normalizer(normalizer)
            self.assertIs(policy.normalizer, normalizer)
        self.assertIs(framework.torchvision, tv)
        self.assertIs(encoder.torchvision, tv)
        self.assertIs(Policy.set_normalizer, original)

    def test_noise_is_scoped_and_checked(self):
        _, noise, _ = smoke.fixture()
        dp = SimpleNamespace(torch=object())
        ddpm = SimpleNamespace(randn_tensor=object())
        before = (dp.torch, ddpm.randn_tensor)
        pt = SimpleNamespace(from_numpy=lambda a: SimpleNamespace(to=lambda **kw: a), float32="f32")
        fake = {
            "diffusion_policy.policy": SimpleNamespace(diffusion_unet_image_policy=dp),
            "diffusers.schedulers": SimpleNamespace(scheduling_ddpm=ddpm),
        }
        with patch.dict(sys.modules, fake):
            with smoke.fixed_noise(pt, noise):
                options = dict(device="cpu", dtype="f32")
                np.testing.assert_array_equal(dp.torch.randn(size=(1, 16, 8), **options), noise[0])
                np.testing.assert_array_equal(ddpm.randn_tensor((1, 16, 8), **options), noise[1])
            with self.assertRaises(RuntimeError), smoke.fixed_noise(pt, noise):
                pass
            with self.assertRaises(RuntimeError), smoke.fixed_noise(pt, noise):
                dp.torch.randn((8,), **options)
        self.assertEqual((dp.torch, ddpm.randn_tensor), before)

    def test_refuse_overwrite_and_record_stage_on_failure(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "record.json"
            args = ["--model", "DiffusionPolicy", "--backend", "pytorch", "--report", str(output)]
            with redirect_stderr(io.StringIO()), patch.object(smoke, "execute", side_effect=ValueError("test")):
                self.assertEqual(smoke.main(args), 1)
                data = json.loads(output.read_bytes())
                self.assertEqual(data["exit_code"], 1)
                self.assertEqual(data["phase"], "source")
                with self.assertRaises(FileExistsError):
                    smoke.main(args)
                with self.assertRaises(SystemExit):
                    smoke.parse_args([*args, "--reference", str(output)])


if __name__ == "__main__":
    unittest.main()
