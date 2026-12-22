"""List StarVLA framework decorators or verify CPU imports and registration without loading weights."""
import argparse
import ast
import importlib
import json
from pathlib import Path, PurePosixPath
import sys
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import checkout, run_upstream_tests as runner, upstream_inventory


FRAMEWORK = "starVLA/model/framework"


def declarations(relative, data):
    """Treat stacked decorators on the same top-level class as aliases."""
    path = PurePosixPath(relative)
    module = ".".join(path.with_suffix("").parts)
    if path.stem == "__init__":
        module = module.rpartition(".")[0]
    for node in ast.parse(data, filename=relative).body:
        if not isinstance(node, ast.ClassDef):
            continue
        keys = []
        for dec in node.decorator_list:
            if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "register" and isinstance(dec.func.value, ast.Name)
                    and dec.func.value.id == "FRAMEWORK_REGISTRY"):
                continue
            if (len(dec.args) != 1 or dec.keywords or not isinstance(dec.args[0], ast.Constant)
                    or not isinstance(dec.args[0].value, str) or not dec.args[0].value.strip()):
                raise ValueError(f"Unknown registration syntax at {relative}:{dec.lineno}")
            keys.append(dec.args[0].value)
        if keys:
            # Prefer the spelling matching the filename when multiple names are registered.
            name = path.stem if path.stem in keys else keys[0]
            keys.remove(name)
            yield dict(name=name, aliases=keys, module=module, class_name=node.name, source=relative)


def discover(source):
    # Only inspect paths in the pinned Git tree. An untracked file must never
    # become a candidate for import by being placed in a framework directory.
    names = upstream_inventory.git(source, "ls-tree", "-r", "-z", "--name-only", checkout.SHA, "--", FRAMEWORK)
    entries, seen = [], set()
    for relative in sorted(names.decode().split("\0")):
        if not relative.endswith(".py"):
            continue
        path = source / relative
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing file or redirected source path: {relative}")
        for entry in declarations(relative, path.read_bytes()):
            for key in [entry["name"], *entry["aliases"]]:
                if key in seen:
                    raise ValueError(f"Duplicate registry name: {key}")
                seen.add(key)
            entries.append(entry)
    if not entries:
        raise ValueError("No framework registrations found")
    return entries


def _failure(exc):
    missing = set()
    cause = exc
    visited = set()
    while cause is not None and id(cause) not in visited:
        visited.add(id(cause))
        if isinstance(cause, ModuleNotFoundError) and cause.name:
            missing.add(cause.name)
        cause = cause.__cause__ or cause.__context__
    return dict(error=f"{type(exc).__name__}: {exc}", missing_dependencies=sorted(missing),
                traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def check_imports(source, entries, fallback_count=None):
    """Check all classes against the final registry, including aliases overwritten by later imports."""
    loaded = []
    for row in entries:
        row.update(imported=False, registered=False, status="import_failed")
        before = fallback_count() if fallback_count else None
        try:
            module = importlib.import_module(row["module"])
            if Path(module.__file__).resolve() != source / row["source"]:
                raise RuntimeError(f"Unexpected module origin: {module.__file__}")
            row["imported"] = True
            loaded.append((row, module))
        except (Exception, SystemExit) as exc:
            row.update(_failure(exc))
        if fallback_count:
            row["fallback_delta"] = fallback_count() - before
    if not loaded:
        return
    try:
        from starVLA.model.tools import FRAMEWORK_REGISTRY

        registry = FRAMEWORK_REGISTRY.list()
    except (Exception, SystemExit) as exc:
        for row, _ in loaded:
            row.update(status="registry_failed", **_failure(exc))
        return
    for row, module in loaded:
        try:
            cls = getattr(module, row["class_name"])
            if not isinstance(cls, type) or cls.__module__ != row["module"] or cls.__name__ != row["class_name"]:
                raise ValueError(f"Expected local framework class {row['class_name']}")
            expected = {row["name"], *row["aliases"]}
            actual = {key for key, value in registry.items() if value is cls}
            row["registered_names"] = sorted(actual)
            if actual != expected:
                raise ValueError(f"Missing or reassigned: {sorted(expected - actual)}, extra: {sorted(actual - expected)}")
            row.update(registered=True, status="passed")
            if row.get("fallback_delta", 0):
                row.update(status="fallback", error="Jittor backend fallback count changed during import")
        except (Exception, SystemExit) as exc:
            row.update(status="registry_failed", **_failure(exc))


def inventory(source):
    source = checkout.validate(source)
    entries = discover(source)
    return dict(source_commit=checkout.SHA, total=len(entries),
                registry_names=sum(1 + len(entry["aliases"]) for entry in entries), models=entries)


def execute(source, backend, record):
    record.update(inventory(source))
    record.update(phase="backend", source_verified=True)
    runner.prepare(source)
    runner.activate(backend, source, record)
    counter = None
    if backend == "jittor":
        import jittor as jt

        def counter():
            return int(jt.core.backend_fallback_count())

    record["phase"] = "imports"
    rows = record["models"]
    check_imports(source, rows, counter)
    passed = sum(row["status"] == "passed" for row in rows)
    missing = {name for row in rows for name in row.get("missing_dependencies", [])}
    if counter:
        record["fallback_delta"] = counter() - record["fallback_before"]
    record.update(phase="complete", imported=sum(row["imported"] for row in rows),
                  passed=passed, failed=len(rows) - passed, missing_dependencies=sorted(missing),
                  exit_code=int(passed != len(rows) or bool(record.get("fallback_delta"))))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="Print JSON from the pinned source AST only")
    mode.add_argument("--backend", choices=("pytorch", "jittor"), help="Import each framework on CPU")
    cli.add_argument("--source", type=Path, default=checkout.location())
    cli.add_argument("--report", type=Path, help="New JSON report for --backend")
    args = cli.parse_args(argv)
    source = args.source.expanduser().resolve()
    if args.list:
        if args.report:
            cli.error("--list prints JSON to stdout. Use --report with --backend.")
        print(json.dumps(dict(scope="static-declarations", **inventory(source)), indent=2))
        return 0
    if not args.report:
        cli.error("--backend requires --report")
    report = args.report.expanduser().absolute()
    report.parent.mkdir(parents=True, exist_ok=True)
    record = dict(scope="cpu-import-and-registration-only", backend=args.backend, phase="source", exit_code=1)
    with report.open("x", encoding="utf-8") as file:
        try:
            execute(source, args.backend, record)
        except (Exception, SystemExit) as exc:
            record.update(_failure(exc))
        json.dump(record, file, indent=2, allow_nan=False)
    summary = {k: v for k, v in record.items()
               if k in {"backend", "phase", "total", "imported", "passed", "failed", "error", "exit_code"}}
    print(json.dumps(dict(report=str(report), **summary)))
    return record["exit_code"]


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
