"""Host contracts for the OpenLambda CPU autocast guard."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import lambda_attention


class LambdaAttentionTests(unittest.TestCase):
    def setUp(self):
        state = self.state = {"cuda": True, "cpu": False}
        calls = self.calls = []

        @contextmanager
        def autocast(device, *, enabled):
            calls.append((device, enabled))
            previous, state[device] = state[device], enabled
            try:
                yield
            finally:
                state[device] = previous

        class Policy:
            def forward(self, input_ids, *args, **kwargs):
                if kwargs.pop("fail", False):
                    raise ValueError("model error")
                return state.copy(), input_ids, args, kwargs

        models = SimpleNamespace(Lambda0=Policy)
        modules = {
            "torch": SimpleNamespace(is_autocast_enabled=state.__getitem__, autocast=autocast),
            "lambda0": SimpleNamespace(models=models),
            "lambda0.models": models,
        }
        with patch.dict(sys.modules, modules):
            lambda_attention.install()
            installed = Policy.forward
            lambda_attention.install()
            self.assertIs(Policy.forward, installed)
        self.policy = Policy()
        self.cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))

    def test_only_cuda_amp_is_masked_on_cpu(self):
        self.state["cpu"] = True
        output = self.policy.forward(self.cpu, 2, option=True)
        self.assertEqual(output, ({"cuda": False, "cpu": True}, self.cpu, (2,), {"option": True}))
        self.assertEqual(self.calls, [("cuda", False)])
        self.assertEqual(self.state, {"cuda": True, "cpu": True})

    def test_restore_when_forward_raises(self):
        with self.assertRaisesRegex(ValueError, "model error"):
            self.policy.forward(input_ids=self.cpu, fail=True)
        self.assertTrue(self.state["cuda"])

    def test_cuda_and_no_autocast_pass_through(self):
        gpu = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        self.assertTrue(self.policy.forward(input_ids=gpu)[0]["cuda"])
        self.state["cuda"] = False
        self.assertFalse(self.policy.forward(input_ids=self.cpu)[0]["cuda"])
        self.assertEqual(self.calls, [])
