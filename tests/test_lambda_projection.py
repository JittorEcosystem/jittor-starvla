"""Exercise the zero-length sequence route without importing either ML backend."""

from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tools import lambda_projection


class Projection:
    def __init__(self):
        self.weight = np.arange(15, dtype=np.float32).reshape(3, 5)
        self.bias = np.arange(3, dtype=np.float32)
        self.calls = []

    def execute(self, features):
        self.calls.append(features.shape)
        return features @ self.weight.T + self.bias


class OpenLambdaProjectionTests(unittest.TestCase):
    def test_explicit_matrix_preserves_empty_sequence_and_width(self):
        for batch in (1, 3):
            with self.subTest(batch=batch):
                layer = Projection()
                features = np.empty((batch, 0, 5), dtype=np.float32)
                result = lambda_projection._project(layer, features)
                self.assertEqual(result.shape, (batch, 0, 3))
                self.assertEqual(result.dtype, features.dtype)
                self.assertEqual(layer.calls, [(0, 5)])

    def test_nonempty_and_rank_two_are_unchanged(self):
        for shape in ((2, 4, 5), (0, 5), (4, 5)):
            with self.subTest(shape=shape):
                layer = Projection()
                features = np.ones(shape, dtype=np.float32)
                result = lambda_projection._project(layer, features)
                np.testing.assert_array_equal(result, features @ layer.weight.T + layer.bias)
                self.assertEqual(layer.calls, [shape])

    def test_empty_sequence_still_checks_input_width(self):
        with self.assertRaises(ValueError):
            lambda_projection._project(Projection(), np.empty((2, 0, 8)))

    def test_only_new_auxiliary_projections_receive_an_override(self):
        class Expert:
            def __init__(self):
                self.auxiliary_projection = Projection()
                self.context_projection = Projection()

        existing = Expert()
        expert_module = SimpleNamespace(LayerwiseActionExpert=Expert)
        with patch.dict(sys.modules, {"lambda0.models.action_expert": expert_module}):
            lambda_projection.install()
            installed = Expert.__init__
            lambda_projection.install()
            self.assertIs(Expert.__init__, installed)
        new = Expert()
        self.assertFalse(hasattr(existing.auxiliary_projection, "forward"))
        self.assertFalse(hasattr(new.context_projection, "forward"))
        layer = new.auxiliary_projection
        self.assertEqual(layer.forward(np.zeros((1, 0, 5))).shape, (1, 0, 3))
        self.assertEqual(layer.calls, [(0, 5)])


if __name__ == "__main__":
    unittest.main()
