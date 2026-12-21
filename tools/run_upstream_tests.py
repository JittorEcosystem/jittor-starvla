#!/usr/bin/env python3
"""Run the pinned official StarVLA CPU tests with a verified backend and JSON evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.machinery
from importlib.metadata import entry_points
import importlib.util
import json
import os
import platform
from pathlib import Path
import sys
import traceback

if __package__:
    from . import upstream_inventory as inventory
else:
    import upstream_inventory as inventory

ROOT = inventory.ROOT
SNAPSHOT = inventory.SNAPSHOT


def adapter_hash():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "jittor_starvla").rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and ":" in line:
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def suite_files(index):
    config = json.loads((ROOT / "support/upstream-suites.json").read_bytes())
    files = [entry["source"] for entry in index["entries"] if entry["kind"] == "test_file"]
    suites = config["suites"]
    if (config["upstream_commit"] != index["upstream_commit"] or suites["all"] != files
            or any(not group or len(set(group)) != len(group) or not set(group) <= set(files)
                   for group in suites.values())):
        raise ValueError("Stale StarVLA test selection")
    return suites


def prepare(source):
    """Match the CWD used by StarVLA's Bash launchers and Python child processes."""
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", JT_USE_CUDA="0", USE_TORCH_XLA="0",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", STARVLA_DISABLE_DEEPSPEED="1",
        STARVLA_USE_DEEPSPEED="0", TOKENIZERS_PARALLELISM="false", NO_ALBUMENTATIONS_UPDATE="1",
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        STARVLA_DIR=str(source), PYTHONDONTWRITEBYTECODE="1",
    )
    # The upstream launcher suite checks its own defaults and missing-CKPT errors.
    # Do not let a surrounding evaluation shell choose weights for those tests.
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "CKPT", "ROBOSCOPE_BIN", "STARVLA_PYTHON",
                "TASK_SUITE_NAME", "NUM_TRIALS_PER_TASK", "CALVIN_SUITE", "NUM_SEQUENCES",
                "AUTOTUNE", "CONFIG_OVERRIDE", "USE_CANONICAL_FORWARD"):
        os.environ.pop(key, None)
    sys.dont_write_bytecode = True
    os.chdir(source)
    sys.path.insert(0, str(source))
    spec = importlib.util.find_spec("starVLA")
    if not spec or Path(spec.origin).resolve() != source / "starVLA" / "__init__.py":
        raise RuntimeError("The installed starVLA package shadows the pinned checkout")


def framework_revision(module, expected):
    folder = Path(module.__file__).resolve().parent
    head = inventory.git(folder, "rev-parse", "HEAD").decode().strip()
    if head != expected:
        raise RuntimeError(f"{module.__name__}: expected {expected}, found {head}")
    if inventory.git(folder, "diff", "--no-ext-diff", "--name-only", "HEAD", "--"):
        raise RuntimeError(f"Tracked changes in the {module.__name__} checkout")
    return head


def verify_backend(backend, torch, jt=None):
    """Reject a mislabeled environment before pytest sees any test."""
    sample = torch.tensor([1])
    if backend == "jittor":
        if jt is None or not isinstance(sample, jt.Var):
            raise RuntimeError("The Jittor torch compatibility layer is inactive")
    else:
        native = getattr(torch, "_C", None)
        extension = str(getattr(native, "__file__", ""))
        if not (extension.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
                and isinstance(sample, getattr(native, "_TensorBase", ()))):
            raise RuntimeError("Expected a native PyTorch installation without a shim")
        if sample.device.type != "cpu":
            raise RuntimeError("PyTorch probe was not on CPU")
    return f"{type(sample).__module__}.{type(sample).__qualname__}"


def activate(backend, source, record):
    paths = [str(source)]
    jt = None
    if backend == "jittor":
        from jittor_starvla import _pins, cpu_rand, register

        _pins.check_source(source)
        _pins.check_runtime()
        plugins = list(entry_points(group="jittor.module_patches", name="jittor_starvla"))
        if len(plugins) != 1 or plugins[0].load() is not register:
            raise RuntimeError("The jittor_starvla entry point is missing or ambiguous")
        if Path(cpu_rand.__file__).resolve() != ROOT / "jittor_starvla" / "cpu_rand.py":
            raise RuntimeError("Install this checkout in editable mode to test its adapter")
        record["entry_point"] = plugins[0].value
        import jittor as jt
        from jittor.compat import shim

        config = json.loads((ROOT / "compatibility.json").read_bytes())["framework_source"]
        record["jittor_commit"] = framework_revision(jt, config["commit"])
        record["compat_commit"] = framework_revision(shim, config["compat_commit"])
        record["jittor_file"] = str(jt.__file__)
        runtime = ROOT / ".runtime" / "upstream-tests" / "shim"
        runtime.mkdir(exist_ok=True, parents=True)
        os.environ["JITTOR_TORCH_RUNTIME_ROOT"] = str(runtime)
        site = shim.activate(project_root=source, runtime_root=runtime, inference=False)
        paths.insert(0, str(site["shim_site"]))
        cpu_rand.install()
        record["adapter_sha256"] = adapter_hash()
        record["fallback_before"] = int(jt.core.backend_fallback_count())
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([previous] if previous else []))
    import torch

    record["torch_file"] = str(getattr(torch, "__file__", ""))
    record["torch_version"] = str(getattr(torch, "__version__", ""))
    record["probe_type"] = verify_backend(backend, torch, jt)
    record["native_tensor_verified"] = jt is None
    record["jittor_var_verified"] = jt is not None and isinstance(torch.tensor([1]), jt.Var)
    record["hardware"] = cpu_name()
    record["device"] = str(torch.tensor([1]).device).split(":")[0]
    if record["device"] != "cpu":
        raise RuntimeError("The CPU suite created a non-CPU probe")


class Evidence:
    """Track setup, call and teardown separately so a teardown failure cannot count as a pass."""

    def __init__(self):
        self.collected = []
        self.reports = []
        self.collection_errors = []

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            self.collection_errors.append(str(report.longrepr))

    def pytest_runtest_logreport(self, report):
        entry = dict(nodeid=report.nodeid, phase=report.when, outcome=report.outcome)
        if getattr(report, "wasxfail", None) is not None:
            entry["outcome"] = "xfail"
        if not report.passed:
            entry["details"] = str(report.longrepr)
        self.reports.append(entry)

    def results(self, expected, filtered):
        phases = {node: [] for node in self.collected}
        for report in self.reports:
            phases.setdefault(report["nodeid"], []).append((report["phase"], report["outcome"]))
        passed = [node for node, stages in phases.items() if stages == [
            ("setup", "passed"), ("call", "passed"), ("teardown", "passed")]]
        clean = (len(self.collected) == len(set(self.collected)) and not self.collection_errors and bool(passed) and len(passed) == len(self.collected)
                 and set(passed) == set(self.collected) == set(phases) and set(passed) <= expected)
        full = clean and set(passed) == expected
        return dict(collected=self.collected, reports=self.reports, collection_errors=self.collection_errors,
                    passed=len(passed), missing=sorted(expected - set(self.collected)),
                    unexpected=sorted(set(self.collected) - expected), full_suite_passed=full,
                    selection_passed=full or (clean and filtered))


def execute(args, source, record):
    index = inventory.check(source)
    expected = {node for entry in index["entries"] for node in entry.get("nodes", [])}
    suites = suite_files(index)
    if args.suite not in suites:
        raise ValueError("Choose --suite from " + ", ".join(suites))
    selected = {node for node in expected if node.split("::")[0] in suites[args.suite]}
    record.update(source_verified=True, expected=len(expected), phase="backend", suite=args.suite,
                  selection_size=len(selected), adapter_sha256=adapter_hash())
    if not sys.flags.optimize == 0:
        raise RuntimeError("Do not disable assertions with Python optimization")
    prepare(source)
    activate(args.backend, source, record)
    record["phase"] = "pytest"
    import pytest

    record["pytest_version"] = pytest.__version__
    evidence = Evidence()
    options = [
        "-c", str(source / "pyproject.toml"), "--rootdir", str(source),
        "--confcutdir", str(source), "-p", "no:cacheprovider", "-ra", "--tb=short",
        *[str(source / test) for test in suites[args.suite]],
    ]
    if args.k:
        options.extend(["-k", args.k])
    code = int(pytest.main(options, plugins=[evidence]))
    record.update(evidence.results(expected, bool(args.k) or selected != expected), pytest_exit_code=code)
    actual = set(evidence.collected)
    if not actual <= selected or (not args.k and actual != selected):
        record.update(full_suite_passed=False, selection_passed=False)
    if args.backend == "jittor":
        import jittor as jt

        record["fallback_after"] = int(jt.core.backend_fallback_count())
        record["fallback_delta"] = record["fallback_after"] - record["fallback_before"]
        if record["fallback_delta"] != 0:
            record.update(full_suite_passed=False, selection_passed=False)
    if code:
        record.update(full_suite_passed=False, selection_passed=False)
    return code or int(not record["selection_passed"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("pytorch", "jittor"), required=True)
    parser.add_argument("--source", type=Path, default=os.getenv("STARVLA_DIR") or ROOT / ".sources/starVLA",
                        help="Clean StarVLA checkout (STARVLA_DIR or .sources/starVLA)")
    parser.add_argument("--suite", default="all", help="Named selection in support/upstream-suites.json")
    parser.add_argument("-k", help="Only run nodes matching the given pytest expression")
    parser.add_argument("--report", "--evidence", type=Path, help="New evidence JSON path")
    args = parser.parse_args(argv)
    source = args.source.expanduser().resolve()
    now = datetime.now(timezone.utc)
    filename = f"{args.backend}-{now:%Y%m%dT%H%M%S%fZ}.json"
    report = (args.report or ROOT / ".runtime" / "upstream-tests" / filename).expanduser().resolve()
    if report.is_relative_to(SNAPSHOT) or report.is_relative_to(source):
        parser.error("Choose a report path outside the snapshot and upstream checkout")
    report.parent.mkdir(parents=True, exist_ok=True)
    try:
        output = report.open("x", encoding="utf-8")
    except FileExistsError:
        parser.error(f"Evidence already exists: {report}")
    record = dict(schema_version=1, started_utc=now.isoformat(), source=str(source),
                  source_commit=inventory.COMMIT, source_verified=False, phase="inventory",
                  executable=sys.executable, backend=args.backend, requested_device="cpu",
                  scope="Parent-process backend probe and original StarVLA assertions",
                  filter=args.k, full_suite_passed=False, selection_passed=False, exit_code=1)
    with output:
        try:
            record["exit_code"] = execute(args, source, record)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            record["finished_utc"] = datetime.now(timezone.utc).isoformat()
            json.dump(record, output, ensure_ascii=False, indent=2)
            output.write("\n")
            print(f"Evidence: {report}", file=sys.stderr)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
