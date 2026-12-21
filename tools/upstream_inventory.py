#!/usr/bin/env python3
"""Verify the bundled StarVLA test sources and derive a static example index."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

if __package__:
    from . import checkout
else:
    import checkout

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream"
SNAPSHOT = UPSTREAM / "starVLA"
REPOSITORY = checkout.UPSTREAM["repository"]
COMMIT = checkout.SHA
VERSION = checkout.UPSTREAM["default_version"]
BASE_FILES = {
    "LICENSE", "pyproject.toml", "requirements.txt", "README.md", "examples/eval_protocol.md",
    "examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh",
    "examples/simBenchmarks/Robocasa_tabletop/eval_files/model2robocasa_interface.py",
    "examples/simBenchmarks/SimplerEnv/eval_files/evaluation_utils.py",
}


def manifest(files):
    return {
        "schema_version": 1, "repository": REPOSITORY, "version": VERSION, "commit": COMMIT,
        "selection": "All tests, license, root metadata, evaluation protocol, one README per "
                     "example directory and three example files referenced by tests.",
        "files": {p: hashlib.sha256(files[p]).hexdigest() for p in sorted(files)},
    }


def discover_nodes(path, data):
    """Discover unittest methods and standalone pytest functions in this pinned version."""
    nodes = []
    for node in ast.parse(data, filename=path).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            nodes.append(path + "::" + node.name)
        if isinstance(node, ast.ClassDef) and any(
            isinstance(base, ast.Attribute) and base.attr == "TestCase" for base in node.bases
        ):
            nodes.extend(path + "::" + node.name + "::" + method.name for method in node.body
                         if isinstance(method, ast.FunctionDef) and method.name.startswith("test_"))
    return nodes


def catalog(files):
    entries = []
    for name in sorted(files):
        parts = PurePosixPath(name).parts
        if name.startswith("tests/test_") and name.endswith(".py"):
            kind, key = "test_file", name
            details = {"nodes": discover_nodes(name, files[name])}
        elif len(parts) >= 4 and parts[0] == "examples" and parts[-1].lower() == "readme.md":
            kind = "simulation_benchmark" if parts[1] == "simBenchmarks" else "example"
            key = "/".join(parts[1:3])
            details = {"group": parts[1], "name": parts[2]}
        else:
            continue
        entries.append({
            "id": kind + ":" + key, "kind": kind, "source": name,
            "url": f"{REPOSITORY}/blob/{COMMIT}/{name}",
            "default_status": "unverified", **details,
        })
    nodes = [node for e in entries for node in e.get("nodes", [])]
    counts = {
        "test_files": sum(e["kind"] == "test_file" for e in entries),
        "test_cases": len(nodes),
        "simulation_benchmarks": sum(e["kind"] == "simulation_benchmark" for e in entries),
        "other_examples": sum(e["kind"] == "example" for e in entries),
    }
    if counts != dict(test_files=12, test_cases=64, simulation_benchmarks=16, other_examples=14):
        raise ValueError(f"Unexpected coverage for StarVLA {VERSION}: {counts}")
    if len(set(nodes)) != len(nodes) or len({e["id"] for e in entries}) != len(entries):
        raise ValueError("Duplicate test nodes or example identifiers")
    return {
        "schema_version": 1, "upstream_commit": COMMIT,
        "interpretation": "Static discovery only. Execution and numerical parity require separate evidence.",
        "counts": counts, "entries": entries,
    }


def git(source, *args):
    # Keep Git's stdout as bytes even on Windows with core.autocrlf enabled.
    result = subprocess.run(["git", "-C", str(source), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"Git failed for {source}: {reason}")
    return result.stdout


def selected_paths(names):
    """Choose one representative README, including the nested RoboChallenge readme."""
    selected = BASE_FILES | {name for name in names if name.startswith("tests/")}
    groups = {}
    for path in map(PurePosixPath, names):
        if len(path.parts) >= 4 and path.parts[0] == "examples":
            group = groups.setdefault(path.parts[1:3], [])
            if path.name.lower() == "readme.md":
                group.append(path)
    for group, docs in groups.items():
        if not docs:
            raise ValueError(f"No README for {group}")
        selected.add(min(docs, key=lambda p: (len(p.parts), str(p))).as_posix())
    return selected


def source_files(source):
    source = checkout.validate(source)
    names = git(source, "ls-tree", "-r", "-z", "--name-only", COMMIT).decode().split("\0")
    files = {}
    for name in sorted(selected_paths(names)):
        blob = git(source, "show", f"{COMMIT}:{name}")
        worktree = (source / name).read_bytes()
        if worktree != blob and worktree.replace(b"\r\n", b"\n") != blob:
            raise ValueError(f"Working copy differs from pinned blob: {name}")
        files[name] = blob
    return files


def check(source=None, *, upstream=UPSTREAM):
    """Require an exact file set, digest inventory and derived discovery index."""
    root = Path(upstream)
    snapshot = root / "starVLA"
    lock = json.loads((root / "lock.json").read_bytes())
    files = {}
    for path in snapshot.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {path}")
        if path.is_file() and "__pycache__" not in path.relative_to(snapshot).parts:
            files[path.relative_to(snapshot).as_posix()] = path.read_bytes()
    if not BASE_FILES.issubset(files) or set(files) != selected_paths(files):
        raise ValueError("Snapshot selection mismatch")
    actual = manifest(files)
    if actual != lock:
        expected = lock.get("files", {})
        changed = [p for p in set(expected) | set(files)
                   if actual["files"].get(p) != expected.get(p)]
        raise ValueError("Snapshot lock mismatch: " + ", ".join(sorted(changed)[:8] or ["metadata"]))
    index = catalog(files)
    if index != json.loads((root / "catalog.json").read_bytes()):
        raise ValueError("Discovery catalog mismatch")
    if source is not None and files != source_files(source):
        raise ValueError("Snapshot differs from pinned StarVLA Git objects")
    return index


def export(source, target):
    """Recreate the snapshot in a new directory without replacing pinned sources."""
    files = source_files(source)
    artifacts = {"catalog.json": catalog(files), "lock.json": manifest(files)}
    target.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = target / "starVLA" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name, obj in artifacts.items():
        (target / name).write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())
    return check(upstream=target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, help="Also compare to a clean pinned local checkout")
    parser.add_argument("--export", type=Path, help="Recreate the inventory in a NEW directory")
    args = parser.parse_args(argv)
    if args.export and not args.source:
        parser.error("--export requires --source")
    try:
        index = export(args.source, args.export) if args.export else check(args.source)
    except (OSError, ValueError, SyntaxError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps({"commit": COMMIT, "source_checked": bool(args.source), **index["counts"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
