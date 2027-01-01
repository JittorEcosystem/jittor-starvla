"""Host contracts for the QwenPI worker's ZeRO-2 configuration."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from jittor_starvla.qwenpi_training.ds_grad import _configure_zero2


class Tensor(np.ndarray):
    """Expose the few tensor operations needed by the worker to NumPy."""

    def __new__(cls, data):
        return np.asarray(data, dtype=np.float32).view(cls)

    def numel(self):
        return self.size

    def detach(self):
        return self

    def double(self):
        return self.astype(np.float64)

    def float(self):
        return self.astype(np.float32)


class Zero2HostTests(unittest.TestCase):
    def setUp(self):
        def mask(tensor, device):
            self.assertEqual(device, "test")
            self.assertEqual(tensor.dtype, np.float32)
            if not np.isfinite(tensor):
                tensor[...] = -1

        def stack(values):
            self.assertTrue(all(v.dtype == np.float64 for v in values))
            return np.stack(values).view(Tensor)

        self.utils = SimpleNamespace(mask_nan_or_inf_with_val_inplace=Mock(side_effect=mask))
        self.jt = SimpleNamespace(flag_scope=Mock(return_value=nullcontext()), stack=stack, sqrt=np.sqrt)
        self.grad = [Tensor([3, 4])] + [Tensor([0])] * 359
        self.group = dict(fused=True, foreach=None, lr=1e-6)
        self.zero = SimpleNamespace(
            cpu_offload=False, has_moe_layers=False, bit16_groups=[[]], partition_count=[1],
            optimizer=SimpleNamespace(param_groups=[self.group]), params_in_partition=[list(range(360))],
            averaged_gradients=[self.grad], groups_padding=[2], device="test",
        )
        self.engine = SimpleNamespace(optimizer=self.zero, zero_optimization_stage=lambda: 2)

    def configure(self, world_size=1):
        with patch.dict(sys.modules, {"deepspeed.runtime.utils": self.utils}):
            _configure_zero2(self.engine, self.jt, world_size)

    def test_two_shards_keep_deepspeed_global_norm(self):
        with self.assertRaises(ValueError):
            self.configure(world_size=2)
        self.zero.partition_count = [2]
        native = self.zero.scaled_global_norm = Mock()
        self.configure(world_size=2)
        self.assertIs(self.zero.scaled_global_norm, native)

    def test_padding_omitted_and_precision_scoped_to_worker(self):
        self.configure()
        self.assertEqual(self.zero.scaled_global_norm(), 5.)
        self.jt.flag_scope.assert_called_once_with(amp_reg=0, auto_convert_64_to_32=0, no_fuse=1)
        self.zero.averaged_gradients[0] = self.grad + [Tensor([np.inf, np.nan])]
        self.assertEqual(self.zero.scaled_global_norm(), 5.)
        self.assertEqual(self.group, dict(fused=False, foreach=False, lr=1e-6))

    def test_real_nonfinite_gradients_still_reach_deepspeed(self):
        self.configure()
        for value in (np.nan, np.inf):
            self.grad[0] = Tensor([value])
            self.assertEqual(self.zero.scaled_global_norm(), -1.)
        self.assertEqual(self.utils.mask_nan_or_inf_with_val_inplace.call_count, 2)

    def test_reject_unsupported_norm_and_malformed_partitions(self):
        self.configure()
        with self.assertRaises(ValueError):
            self.zero.scaled_global_norm(1)
        for values in (self.grad[:-1], self.grad + [Tensor([7])], self.grad + self.grad):
            self.zero.averaged_gradients = [values]
            with self.assertRaises(ValueError):
                self.zero.scaled_global_norm()
        self.jt.flag_scope.assert_not_called()

    def test_reject_unsupported_engine_before_mutation(self):
        for key, wrong in (
            ("cpu_offload", True), ("has_moe_layers", True), ("partition_count", [2]),
            ("bit16_groups", [[], []]), ("optimizer", SimpleNamespace(param_groups=[self.group, {}])),
        ):
            with self.subTest(key=key), patch.object(self.zero, key, wrong), self.assertRaises(ValueError):
                self.configure()
        self.engine.zero_optimization_stage = lambda: 3
        with self.assertRaises(ValueError):
            self.configure()
        self.assertEqual(self.group, dict(fused=True, foreach=None, lr=1e-6))
        self.assertFalse(hasattr(self.zero, "scaled_global_norm"))
