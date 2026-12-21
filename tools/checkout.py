"""Fetch the named StarVLA revision once, never change an existing user checkout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))["upstream"]
SHA = UPSTREAM["source_commit"]
URL = UPSTREAM["repository"] + ".git"


def location():
    return Path(os.environ.get("STARVLA_DIR") or ROOT / ".sources" / "starVLA").expanduser().resolve()


def validate(path):
    path = Path(path).resolve()
    if not (path / "starVLA" / "__init__.py").is_file() or not (path / ".git").exists():
        raise ValueError(f"Missing full StarVLA checkout at {path}. Run python tools/checkout.py or set STARVLA_DIR.")
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != SHA:
        raise ValueError(f"Expected StarVLA {SHA}, found {head}. Use a separate checkout.")
    dirty = subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"])
    if dirty.returncode:
        raise ValueError("StarVLA checkout has tracked changes or cannot be verified. No files were replaced.")
    return path


def prepare():
    dest = location()
    if dest.exists() or "STARVLA_DIR" in os.environ:
        return validate(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tree = Path(temp) / "starVLA"
        def git(*args):
            subprocess.run(["git", "-C", str(tree), *args], check=True)

        tree.mkdir()
        git("init", "--quiet")
        git("config", "core.autocrlf", "false")
        git("remote", "add", "origin", URL)
        git("fetch", "--depth=1", "origin", SHA)
        git("checkout", "--detach", SHA)
        validate(tree)
        if dest.exists():
            raise FileExistsError(dest)
        tree.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Inspect only; do not download")
    args = parser.parse_args()
    path = validate(location()) if args.check else prepare()
    print(f"StarVLA {SHA} {path}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
