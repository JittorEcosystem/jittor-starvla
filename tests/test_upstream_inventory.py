"""Host-only checks. No imports from the training stack or simulator packages."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools import upstream_inventory as inventory


class InventoryTests(unittest.TestCase):
    def test_offline_snapshot(self):
        with patch.object(inventory, "git", side_effect=AssertionError("unexpected Git call")):
            index = inventory.check()
        self.assertEqual(index["counts"], dict(test_files=12, test_cases=64,
                                              simulation_benchmarks=16, other_examples=14))
        nodes = [node for item in index["entries"] for node in item.get("nodes", [])]
        self.assertEqual(len(set(nodes)), 64)
        self.assertIn("tests/test_model_tools.py::PreprocessImagesTest::"
                      "test_different_sample_resolutions_are_padded_before_stacking", nodes)
        self.assertIn("tests/test_simpler_env_evaluation_utils.py::"
                      "test_build_and_write_evaluation_summary", nodes)
        self.assertTrue(all(item["default_status"] == "unverified" for item in index["entries"]))
        examples = {item["group"] for item in index["entries"] if "group" in item}
        self.assertEqual(examples, {"simBenchmarks", "realRobots", "modelExtensions", "human2robots"})

    def test_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = shutil.copytree(inventory.UPSTREAM, Path(tmp) / "snapshot")
            path = root / "starVLA" / "tests" / "test_model_tools.py"
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "test_model_tools"):
                inventory.check(upstream=root)
            path.write_bytes(original)
            (root / "catalog.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "catalog"):
                inventory.check(upstream=root)

    def test_check_does_not_accept_snapshot_as_checkout(self):
        with self.assertRaises(ValueError):
            inventory.check(inventory.SNAPSHOT)

    def test_checks_worktree_but_retains_git_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "LICENSE"
            path.write_bytes(b"fixture\r\n")
            with (patch.object(inventory.checkout, "validate", return_value=root),
                  patch.object(inventory, "selected_paths", return_value={"LICENSE"}),
                  patch.object(inventory, "git", return_value=b"fixture\n")):
                self.assertEqual(inventory.source_files(root), {"LICENSE": b"fixture\n"})
                path.write_bytes(b"edited\r\n")
                with self.assertRaisesRegex(ValueError, "LICENSE"):
                    inventory.source_files(root)

    def test_lock_covers_all_original_blobs(self):
        lock = json.loads((inventory.UPSTREAM / "lock.json").read_bytes())
        self.assertEqual(lock["commit"], inventory.COMMIT)
        self.assertEqual(lock["version"], "1.0.1")
        self.assertIn("LICENSE", lock["files"])
        self.assertEqual(len(lock["files"]), 50)
        self.assertTrue(all(len(item) == 64 for item in lock["files"].values()))
