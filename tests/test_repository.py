"""Keep public links, archives, install previews and source pins consistent."""
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from urllib.parse import unquote, urlsplit

from tools import check_artifacts, check_compatibility, checkout


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_pins(self):
        check_compatibility.check()

    def test_checkout_refuses_missing_source(self):
        with self.assertRaisesRegex(ValueError, "full StarVLA"):
            checkout.validate(ROOT / "upstream/starVLA")

    def test_install_preview(self):
        for backend in ("jittor", "pytorch"):
            for profile in ("inference", "train"):
                flags = ["--train"] if profile == "train" else []
                cmd = [sys.executable, str(ROOT / "tools/setup_env.py"), backend, "--dry-run", *flags]
                env = dict(os.environ, PYTHONUTF8="1")
                result = subprocess.check_output(cmd, cwd=ROOT.parent, env=env, encoding="utf-8")
                self.assertIn("tools/checkout.py", result)
                self.assertIn(f"requirements/{profile}.txt", result)
                self.assertEqual("torch==2.6.0" in result, backend == "pytorch")
                self.assertEqual("requirements/no-native-torch.txt" in result, backend == "jittor")

    def test_bad_archive_paths(self):
        for files in (["/root"], ["../other"], ["C:/secret"], ["a\\b"], ["a/a", "a/a"], ["./a"]):
            with self.assertRaises(ValueError):
                check_artifacts.members(files)
        with self.assertRaises(ValueError):
            check_artifacts.compare({"needed"}, {"extra"})

    def test_guides(self):
        for name in ("index", "quickstart", "benchmarks", "upstream-guide",
                     "testing", "development", "support", "validation"):
            for language in ("", ".en"):
                self.assertTrue((ROOT / f"docs/{name}{language}.md").is_file(), name)
        files = [*ROOT.glob("README*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("support/*.md"),
                 ROOT / "upstream/README.md"]
        for file in files:
            text = file.read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^ )\n]+)\)", text):
                url = urlsplit(link)
                if url.scheme or not url.path:
                    continue
                target = (file.parent / unquote(url.path)).resolve()
                self.assertTrue(target.is_relative_to(ROOT) and target.exists(), f"{file.name} -> {link}")
