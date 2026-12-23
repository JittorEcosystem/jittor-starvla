"""Inspect one build directory without extracting or installing untrusted members."""
import argparse
from email.parser import BytesParser
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "compatibility.json").read_bytes())
STEM = CONFIG["module"] + "-" + CONFIG["version"]
PREFIX = STEM + ".dist-info/"
EXTRA = {"PKG-INFO", "setup.cfg"}


def members(names):
    seen = set()
    for name in names:
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name
                or name != str(path) or name in seen):
            raise ValueError(f"Unsafe or duplicate member: {name}")
        seen.add(name)
    return seen


def compare(expected, actual):
    if actual != expected:
        raise ValueError(f"Missing files: {sorted(expected - actual)}. Unexpected files: {sorted(actual - expected)}")


def compare_bytes(name, content):
    if content != (ROOT / name).read_bytes():
        raise ValueError(f"Contents differ from source: {name}")


def check_wheel(path):
    package = {p.relative_to(ROOT).as_posix() for p in (ROOT / CONFIG["module"]).rglob("*.py")}
    extra = {PREFIX + name for name in ("WHEEL", "METADATA", "RECORD", "entry_points.txt",
                                        "top_level.txt", "licenses/LICENSE.txt", "licenses/licenses/Jittor.txt")}
    with zipfile.ZipFile(path) as wheel:
        compare(package | extra, members(wheel.namelist()))
        for name in package:
            compare_bytes(name, wheel.read(name))
        for name in ("LICENSE.txt", "licenses/Jittor.txt"):
            compare_bytes(name, wheel.read(PREFIX + "licenses/" + name))
        metadata = BytesParser().parsebytes(wheel.read(PREFIX + "METADATA"))
        if metadata["Name"] != CONFIG["package"] or metadata["Version"] != CONFIG["version"]:
            raise ValueError("Invalid wheel metadata")
        requirements = metadata.get_all("Requires-Dist", [])
        exact = "starvla==" + CONFIG["upstream"]["default_version"]
        if exact not in {item.lower().replace(" ", "") for item in requirements}:
            raise ValueError(f"Missing wheel requirement: {exact}")
        for name, revision in (("jittor", CONFIG["framework_source"]["commit"]),
                               ("jittor-compat", CONFIG["framework_source"]["compat_commit"]),
                               ("starvla", CONFIG["upstream"]["source_commit"])):
            if not any(item.lower().split("@")[0].strip() == name and revision in item for item in requirements):
                raise ValueError(f"Missing wheel pin: {name}")

    # Only import this checkout's reviewed distribution, isolated from the working tree.
    probe = """
from importlib.metadata import distributions
import sys
sys.path.insert(0, sys.argv[1])
dist, = distributions(path=sys.path[:1])
entry, = dist.entry_points.select(group='jittor.module_patches', name='jittor_starvla')
targets = []
entry.load()(lambda target, callback: targets.append((target, callable(callback))))
assert targets == [('starVLA.model.framework.base_framework', True)], targets
assert not {'jittor', 'torch', 'starVLA'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", probe, str(path.resolve())], check=True)
    return len(package)


def check_source(path):
    if not (ROOT / ".git").exists():
        raise ValueError("Run from the adapter Git checkout to compare the archive with tracked files")
    source = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).decode("utf-8")
    expected = members(filter(None, source.split("\x00")))
    if "README.md" not in expected:
        raise ValueError("Stage reviewed sources before checking the distribution")
    with tarfile.open(path, "r:gz") as archive:
        files = [member for member in archive if not member.isdir()]
        if any(not item.isfile() or not item.name.startswith(STEM + "/") for item in files):
            raise ValueError("Unexpected source archive root or non-regular file")
        names = members(item.name.split("/", 1)[1] for item in files)
        generated = {CONFIG["module"] + ".egg-info/" + name for name in
                     ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
                      "requires.txt", "top_level.txt")}
        compare(expected | EXTRA | generated, names)
        for name in expected:
            compare_bytes(name, archive.extractfile(STEM + "/" + name).read())
    return len(expected)


def main():
    if __package__:
        from . import check_compatibility
    else:
        import check_compatibility
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    check_compatibility.check()
    if not folder.is_dir():
        parser.error(f"No artifact directory: {folder}")
    wheel = folder / (STEM + "-py3-none-any.whl")
    source = folder / (STEM + ".tar.gz")
    compare({wheel, source}, set(folder.glob("*.whl")) | set(folder.glob("*.tar.gz")))
    print(f"Wheel: {check_wheel(wheel)} adapter files, isolated plugin import passed.")
    print(f"Source: {check_source(source)} tracked files matched byte for byte.")


if __name__ == "__main__":
    main()
