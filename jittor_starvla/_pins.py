"""Version and source guards shared by the entry point and local launchers."""
from __future__ import annotations

from hashlib import sha256
from importlib import metadata
import os
from pathlib import Path
import re
import subprocess

ADAPTER_VERSION = "2.0.0.dev2"
JITTOR_VERSION = "2.0.2"
JITTOR_COMMIT = "5825968f1e669d9dcedac25c77790b415d5fb1dd"
STARVLA_VERSION = "1.0.1"
STARVLA_COMMIT = "db52b2aeb2e2732f90e7a52cb30587a6ebdc7733"

# The same project version has been used for multiple StarVLA revisions.
# These are LF-normalized hashes of the interfaces used by this adapter.
# Checking the files also covers source archives and modified worktrees.
_FINGERPRINTS = {
    "pyproject.toml": "e23767adbfad23c6285ceb6640cb66a7ab16e0868ad9c8b7f79f4718684c39a4",
    "starVLA/model/framework/base_framework.py": "392babb5fc316dfb310197ccf6c7431d916353a4d16f37fbcf82fbc873a2c440",
    "starVLA/model/framework/share_tools.py": "dd71a1e429eafcf3a85f08e72be494884ca4bb18b5ae06541290a6d87ef18991",
    "starVLA/model/modules/vlm/__init__.py": "0fdb89619ee01dd236caecbfd511459bbb482811eb2366b7f592d3545faa9982",
    "starVLA/training/train_starvla.py": "932b3e7952d8d3a0df44b5ecfbf0274ca2ee07370456232526b5dde4669e004a",
    "deployment/model_server/policy_wrapper.py": "f297d841177b5c214fde9140f0b6b356f2eefb077dbd5d8dc10cbfc47c3c569e",
    "examples/simBenchmarks/VLN-CE/eval_files/qwenvl_vlm_server.py": "9804f5c6bcc865205b3348ffecadba2be90bb2511f16d02298f940f559255cca",
    "starVLA/model/framework/VLM4A/QwenOFT.py": "b65da4bf86b9d6c571c7a3217307042cc884d1c655f91a0268cccaf1f6033f32",
    "starVLA/model/framework/VLM4A/QwenPI.py": "be9520f9677285ae7177c1d271307729bdde2983e4dde96341d634e5578681a2",
    "starVLA/model/framework/VLM4A/QwenGR00T.py": "645d99d8d6a8daaccb7bb6e3211971b5cc7396d39968b0e9c20c3894d6883249",
    "starVLA/model/framework/VLM4A/QwenDual.py": "063966c825b3ea9cd16291d2084eaebe6f284763e436fedc2de7a14f92eb400b",
    "starVLA/model/framework/VLM4A/QwenPI_v3.py": "75215cd27542524858105f0715c02574ef024f5fc0ac08230ee8d6f987690807"
}


def source_root(path: str | os.PathLike | None = None) -> Path:
    if path is None:
        path = os.environ.get("STARVLA_DIR") or Path(__file__).resolve().parents[1] / ".sources" / "starVLA"
    return Path(path).expanduser().resolve()


def _check_head(root: Path) -> None:
    if not (root / ".git").exists():
        return
    try:
        # git variables inherited from a pre-commit hook can name another repo.
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Unable to verify StarVLA Git revision in {root}") from exc
    if head != STARVLA_COMMIT:
        raise RuntimeError(f"Expected StarVLA revision {STARVLA_COMMIT}, found {head} in {root}")


def check_source(path: str | os.PathLike | None = None) -> Path:
    """Return a verified full checkout or source archive, without importing it."""
    root = source_root(path)
    _check_head(root)
    for name, expected in _FINGERPRINTS.items():
        try:
            content = (root / name).read_bytes().replace(b"\r\n", b"\n")
        except OSError as exc:
            raise RuntimeError(
                f"Cannot read {name} in {root}. Set STARVLA_DIR to the full StarVLA "
                f"source tree at {STARVLA_COMMIT}."
            ) from exc
        if name == "pyproject.toml":
            # The pinned file uses a literal version in its [project] table.
            match = re.search(rb'^version\s*=\s*"([^"]+)"\s*$', content, re.MULTILINE)
            if not match or match[1] != STARVLA_VERSION.encode("ascii"):
                raise RuntimeError(f"Expected StarVLA version {STARVLA_VERSION} in {root}")
        if sha256(content).hexdigest() != expected:
            raise RuntimeError(f"StarVLA source mismatch for {name} in {root}, expected {STARVLA_COMMIT}")
    return root


def check_runtime() -> None:
    """Require the Jittor/compat pair used by the pinned plugin API."""
    for package in ("jittor", "jittor-compat"):
        try:
            found = metadata.version(package)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Missing {package} {JITTOR_VERSION}") from exc
        if found.split("+", 1)[0] != JITTOR_VERSION:
            raise RuntimeError(f"Expected {package} {JITTOR_VERSION}, found {found}")
