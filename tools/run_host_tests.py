"""Run adapter tests from this checkout with no device, weights or runtime activation."""
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTEST_PLUGINS", "PYTEST_ADDOPTS", "PYTHONHOME"):
        env.pop(key, None)
    if env.get("STARVLA_DIR"):
        env["STARVLA_DIR"] = str(Path(env["STARVLA_DIR"]).expanduser().resolve())
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", JT_USE_CUDA="0",
               PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    return subprocess.call([sys.executable, "-B", "-m", "pytest", "-q", "-rs", "--tb=short",
                            "tests", *sys.argv[1:]], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
