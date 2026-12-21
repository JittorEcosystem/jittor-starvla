"""Host-only source guards. The fixtures need neither the models nor Git."""
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
import os
import unittest
from unittest.mock import patch

from jittor_starvla import _pins as pins


class SourceGuard(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.project = self.root / "pyproject.toml"
        self.model = self.root / "model.py"
        self.project.write_bytes(b'[project]\r\nname = "starVLA"\r\nversion = "1.0.1"\r\n')
        self.model.write_bytes(b"fixture\n")
        hashes = {
            f.name: sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in (self.project, self.model)
        }
        guard = patch.object(pins, "_FINGERPRINTS", hashes)
        guard.start()
        self.addCleanup(guard.stop)

    def test_source_archive_and_windows_line_endings(self):
        with patch.object(os, "environ", {**os.environ, "STARVLA_DIR": str(self.root)}):
            self.assertEqual(pins.check_source(), self.root)
        with patch.object(os, "environ", {**os.environ, "STARVLA_DIR": str(self.root / "other")}):
            self.assertEqual(pins.check_source(self.root), self.root)

    def test_version_alone_is_insufficient(self):
        self.model.write_bytes(b"modified\n")
        with self.assertRaisesRegex(RuntimeError, r"source mismatch for model\.py"):
            pins.check_source(self.root)

    def test_wrong_version(self):
        self.project.write_bytes(b'[project]\nversion = "1.6"\n')
        with self.assertRaisesRegex(RuntimeError, "version"):
            pins.check_source(self.root)

    def test_incomplete_checkout(self):
        self.model.unlink()
        with self.assertRaisesRegex(RuntimeError, "STARVLA_DIR"):
            pins.check_source(self.root)

    def test_full_git_revision_and_worktree(self):
        (self.root / ".git").mkdir()
        with patch.object(subprocess, "run") as git:
            git.return_value.stdout = pins.STARVLA_COMMIT + "\n"
            self.assertEqual(pins.check_source(self.root), self.root)
            git.return_value.stdout = pins.STARVLA_COMMIT[:7]
            with self.assertRaisesRegex(RuntimeError, "revision"):
                pins.check_source(self.root)
            git.return_value.stdout = pins.STARVLA_COMMIT
            self.model.write_bytes(b"modified")
            with self.assertRaisesRegex(RuntimeError, "source mismatch"):
                pins.check_source(self.root)
            git.side_effect = subprocess.TimeoutExpired("git", 10)
            with self.assertRaisesRegex(RuntimeError, "Unable to verify"):
                pins.check_source(self.root)


class RuntimeGuard(unittest.TestCase):
    def test_expected_pair(self):
        with patch.object(pins.metadata, "version", return_value="2.0.2+local") as version:
            pins.check_runtime()
        self.assertEqual([call.args[0] for call in version.call_args_list], ["jittor", "jittor-compat"])

    def test_old_compat(self):
        with patch.object(pins.metadata, "version", side_effect=["2.0.2", "2.0.1"]):
            with self.assertRaisesRegex(RuntimeError, "jittor-compat"):
                pins.check_runtime()

    def test_missing_runtime(self):
        with patch.object(pins.metadata, "version", side_effect=pins.metadata.PackageNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "Missing jittor"):
                pins.check_runtime()
