"""Offline validation of the two CPU state-history reports."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.check_neurovla import compare


class NeuroReports(unittest.TestCase):
    def test_device_fallback_and_window_integrity(self):
        shared = dict(
            device="cpu",
            hardware="test CPU",
            loader=dict(shape=[112, 16, 8], sha256="a" * 64),
            sim=dict(shape=[32, 16, 8], sha256="b" * 64),
        )
        pt = dict(shared, backend="pytorch", native_tensor_verified=True)
        jt = dict(shared, backend="jittor", jittor_var_verified=True, fallback_delta=0)
        with TemporaryDirectory() as name:
            root = Path(name)

            def run(left, right):
                for side, data in (("pytorch", left), ("jittor", right)):
                    (root / (side + ".json")).write_text(json.dumps(data), encoding="utf-8")
                compare(root)

            run(pt, jt)
            for change in (
                dict(device="cuda"),
                dict(fallback_delta=1),
                dict(hardware="other"),
                dict(jittor_var_verified=False),
                dict(loader=dict(shared["loader"], sha256="c" * 64)),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    run(pt, dict(jt, **change))
            for field, value in (("shape", [31, 16, 8]), ("shape", [32, 8, 16]), ("sha256", "?" * 64)):
                left, right = copy.deepcopy(pt), copy.deepcopy(jt)
                left["sim"][field] = right["sim"][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    run(left, right)
