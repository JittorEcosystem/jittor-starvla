"""Guards for the pinned, offline Table30v2 benchmark."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import sys
import tempfile
import unittest
from unittest.mock import patch

from jittor_starvla import ur5
from tools import benchmark, support_matrix


class UR5Test(unittest.TestCase):
    def test_requires_explicit_request_and_expected_inputs(self):
        args = ["--backend", "jittor", "--checkpoint", "demo.safetensors", "--dry-run"]
        self.assertFalse(benchmark.options(args).ur5_qwen35)
        self.assertTrue(benchmark.options(args + ["--ur5-qwen35"]).ur5_qwen35)
        for arg in (["--task", "LIBERO"], ["--robot-tag", "arx5"], ["--prompt", "different"],
                    ["--n-action-steps", "4"], ["--seed", "1"]):
            with self.subTest(arg=arg), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                benchmark.options(args + ["--ur5-qwen35"] + arg)

    def test_weights_checked_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "steps_100.safetensors"
            file.write_bytes(b"test")
            with self.assertRaises(ValueError):
                ur5.check_weights(file)
            with patch.object(ur5, "WEIGHTS", sha256(b"test").hexdigest()):
                ur5.check_weights(file)

    def test_only_fresh_policy_is_bound_and_hook_is_restored_on_error(self):
        class Policy:
            def __init__(self):
                self.model = object()

        mapping = {"previous": "kept"}
        modules = {
            "transformers": SimpleNamespace(__version__="5.3.0"),
            "transformers.modeling_utils": SimpleNamespace(
                ALL_ATTENTION_FUNCTIONS=SimpleNamespace(_global_mapping=mapping)),
        }
        original = Policy.__init__
        with patch.dict(sys.modules, modules), patch.object(ur5, "_bind") as bind:
            with self.assertRaisesRegex(ValueError, "test abort"), ur5.self_test(Policy, 1, 2):
                model = Policy().model
                bind.assert_called_once_with(model, 1, 2)
                mapping["new"] = "temporary"
                raise ValueError("test abort")
        self.assertIs(Policy.__init__, original)
        self.assertEqual(mapping, {"previous": "kept"})

    def test_only_unaffected_workloads_accept_the_previous_tree(self):
        old = "55bf67a9d9b65649bd952927d75ad52282c20787ebe107ff58453d85d41bbe7c"
        self.assertTrue(support_matrix.matches_adapter("vlm-training", old))
        self.assertFalse(support_matrix.matches_adapter("qwenpi-training", old))
        self.assertFalse(support_matrix.matches_adapter("robochallenge", old))
        self.assertFalse(support_matrix.matches_adapter("unknown", old))
        with patch.object(support_matrix, "adapter_digest", return_value="1" * 64):
            self.assertFalse(support_matrix.matches_adapter("vlm-training", old))
