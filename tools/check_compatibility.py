"""Verify the revision and packaging contract without importing a model framework."""
import json
from pathlib import Path
import sys

try:
    import tomllib
except ImportError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jittor_starvla import _pins as pins
from tools import checkout, setup_env


def check():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    contract = json.loads((ROOT / "compatibility.json").read_bytes())
    upstream = contract["upstream"]
    framework = contract["framework_source"]
    lock = json.loads((ROOT / "upstream/lock.json").read_bytes())
    values = {
        "package": ("jittor-starvla", project["name"], contract["package"]),
        "module": ("jittor_starvla", contract["module"], contract["entry_point"]),
        "adapter": (project["version"], pins.ADAPTER_VERSION, contract["version"]),
        "Jittor version": (framework["version"], pins.JITTOR_VERSION),
        "Jittor revision": (framework["commit"], framework["compat_commit"],
                            pins.JITTOR_COMMIT, setup_env.JITTOR_REV),
        "StarVLA version": (upstream["default_version"], lock["version"], pins.STARVLA_VERSION),
        "StarVLA revision": (upstream["source_commit"], lock["commit"], checkout.SHA, pins.STARVLA_COMMIT),
    }
    for key, group in values.items():
        if len(set(group)) != 1:
            raise ValueError(f"{key} mismatch: {group}")
    if upstream["admitted_versions"] != [pins.STARVLA_VERSION]:
        raise ValueError("Unexpected upstream version range")
    if project["entry-points"]["jittor.module_patches"] != {"jittor_starvla": "jittor_starvla:register"}:
        raise ValueError("Unexpected entry point")
    tar = "https://codeload.github.com/Jittor/jittor/tar.gz/" + pins.JITTOR_COMMIT
    if set(project["dependencies"]) != {f"jittor @ {tar}", f"jittor-compat @ {tar}#subdirectory=compat"}:
        raise ValueError("Jittor and compat sources must match the pinned commit")
    source = "starVLA @ https://codeload.github.com/starVLA/starVLA/tar.gz/" + pins.STARVLA_COMMIT
    if project["optional-dependencies"]["upstream"] != [source]:
        raise ValueError("StarVLA source mismatch")
    for profile in ("inference", "train"):
        lines = (ROOT / f"requirements/{profile}.txt").read_text(encoding="utf-8").splitlines()
        for package, version in contract["profiles"][profile].items():
            if f"{package}=={version}" not in lines:
                raise ValueError(f"{profile} requires {package}=={version}")
    if (checkout.location() / ".git").exists():
        pins.check_source(checkout.validate(checkout.location()))
    print(f"Adapter {pins.ADAPTER_VERSION} | Jittor {pins.JITTOR_COMMIT[:8]} | StarVLA {pins.STARVLA_COMMIT[:8]}")


if __name__ == "__main__":
    check()
