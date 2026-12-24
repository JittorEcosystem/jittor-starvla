"""Use the upstream Franka examples without entering their robot control loops."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from jittor_starvla._pins import source_root
from tools import support_matrix


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = """
from pathlib import Path
import os
import runpy

import numpy as np
from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

folder = Path(os.environ["STARVLA_DIR"]) / "examples/realRobots/Franka/eval_files"
for mode, width in (("single", 7), ("dual", 14)):
    example = runpy.run_path(str(folder / f"inference_{mode}_example.py"))
    assert example["WebsocketClientPolicy"] is WebsocketClientPolicy
    images = [np.zeros((16, 16, 3), dtype=np.uint8)]
    request = example["build_request"](images, "Pick up the cup")
    item, = request["examples"]
    assert item["lang"] == "Pick up the cup" and item["image"] is images
    values = np.zeros((1, 3, width), dtype=np.float32)
    values[0, :, 6::7] = np.array([0.499, 0.5, 0.501])[:, None]
    chunk = example["parse_response"]({"data": {"normalized_actions": values}})
    stats = {"min": np.zeros(width), "max": np.ones(width)}
    actions = example["unnormalize_actions"](chunk, stats)
    expected = np.full((3, width), 0.5)
    expected[:, 6::7] = np.array([0, 1, 1])[:, None]
    np.testing.assert_array_equal(actions, expected)
"""


class FrankaClientTests(unittest.TestCase):
    def run_example(self, code):
        star = source_root()
        if not star.is_dir():
            self.skipTest("Requires a StarVLA checkout")
        env = dict(os.environ, STARVLA_DIR=str(star), PYTHONPATH=os.pathsep.join(map(str, (
            ROOT / "jittor_starvla/franka_client", ROOT, star,
        ))))
        subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=env, check=True, timeout=30)

    def test_examples(self):
        self.run_example(SCRIPT)

    def test_reject_foreign_client(self):
        self.run_example("""
from deployment.model_server.tools import websocket_policy_client
websocket_policy_client.__file__ = 'another-checkout.py'
try:
    import websocketclient
except RuntimeError as exc:
    assert 'outside the selected StarVLA checkout' in str(exc)
else:
    raise AssertionError('foreign client was accepted')
""")

    def test_only_the_recorded_ur5_workload_can_reuse_the_parent_digest(self):
        old = "31208572b2039035f74c9f333bfb2c49125d97fb16d4dca694415ebe33d706e9"
        self.assertTrue(support_matrix.matches_adapter("robochallenge", old))
        for task in ("franka", "unknown", "simple"):
            self.assertFalse(support_matrix.matches_adapter(task, old))
        with patch.object(support_matrix, "adapter_digest", return_value="1" * 64):
            self.assertFalse(support_matrix.matches_adapter("robochallenge", old))
