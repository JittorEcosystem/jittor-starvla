"""Run the pinned OpenLambda CPU tests, or load a real local StarVLA Lambda0 policy."""

import argparse
import ast
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import sys
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jittor_starvla import _pins, openlambda
from tools import checkout, run_upstream_tests as upstream

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("pytorch", "jittor"), required=True)
    parser.add_argument(
        "--source", type=Path, default=checkout.location(), help="Pinned full StarVLA checkout"
    )
    parser.add_argument("-k", help="Filter the official CPU tests using a pytest expression")
    parser.add_argument(
        "--checkpoint", type=Path, help="Build a local Lambda0 model instead of running tests"
    )
    parser.add_argument("--bundle", type=Path, help="Prepared dataset bundle, default CHECKPOINT/data_bundle")
    parser.add_argument("--input", type=Path, help="Optional normalized example NPZ for model prediction")
    parser.add_argument("--steps", type=int, help="Flow sampler steps in model mode (default 10)")
    parser.add_argument("--report", type=Path, help="New local JSON path for this run")
    args = parser.parse_args(argv)
    if args.checkpoint is None and any(x is not None for x in (args.bundle, args.input, args.steps)):
        parser.error("--bundle, --input and --steps require --checkpoint")
    if args.checkpoint and args.k:
        parser.error("-k selects tests and cannot be used with --checkpoint")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.checkpoint and not args.bundle:
        args.bundle = args.checkpoint / "data_bundle"
    for field in ("source", "checkpoint", "bundle", "input", "report"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.expanduser().resolve())
    return args


def expected_nodes(source):
    """Expand the simple literal parametrizations in this exact upstream suite."""
    nodes = set()
    tree = ast.parse((source / openlambda.SUITE).read_bytes())
    for test in tree.body:
        if not isinstance(test, ast.FunctionDef) or not test.name.startswith("test_"):
            continue
        groups = []
        for mark in reversed(test.decorator_list):
            if not isinstance(mark, ast.Call) or ast.unparse(mark.func) != "pytest.mark.parametrize":
                raise ValueError(f"Unexpected decorator on {test.name}")
            choices = ast.literal_eval(mark.args[1])
            groups.append(["-".join(map(str, v)) if isinstance(v, tuple) else str(v) for v in choices])
        for combination in product(*groups):
            suffix = "[" + "-".join(combination) + "]" if combination else ""
            nodes.add(f"{openlambda.SUITE}::{test.name}{suffix}")
    if len(nodes) != 35:
        raise RuntimeError(f"Expected 35 OpenLambda test nodes, found {len(nodes)}")
    return nodes


def run_tests(args, record):
    import pytest

    expected = expected_nodes(args.source)
    record.update(phase="pytest", expected=len(expected), pytest_version=pytest.__version__)
    evidence = upstream.Evidence()
    options = [
        "--rootdir",
        str(args.source),
        "--confcutdir",
        str(args.source),
        "-c",
        str(args.source / "pyproject.toml"),
        "-p",
        "no:cacheprovider",
        "-ra",
        "--tb=short",
        str(args.source / openlambda.SUITE),
    ]
    if args.k:
        options.extend(["-k", args.k])
    code = int(pytest.main(options, plugins=[evidence]))
    record.update(evidence.results(expected, bool(args.k)), pytest_exit_code=code)
    if args.backend == "jittor":
        import jittor as jt

        record["fallback_after"] = int(jt.core.backend_fallback_count())
        record["fallback_delta"] = record["fallback_after"] - record["fallback_before"]
    if code or record.get("fallback_delta", 0) != 0:
        record.update(full_suite_passed=False, selection_passed=False)
    return code or int(not record["selection_passed"])


def execute(args, record):
    _pins.check_source(args.source)
    openlambda.check_files(args.source, openlambda.STAR_FILES)
    record.update(phase="dependencies", source_verified=True)
    upstream.prepare(args.source)
    record["dependencies"] = openlambda.check_dependencies(args.backend)
    record["phase"] = "backend"
    upstream.activate(args.backend, args.source, record)
    # Import explicitly after the backend probe. The upstream module uses
    # pytest.importorskip, which would otherwise mask dependency failures.
    import lambda0

    openlambda.check_files(Path(lambda0.__file__).resolve().parent, openlambda.LAMBDA_FILES)
    if args.backend == "jittor":
        from tools import lambda_attention, lambda_crop, lambda_projection

        lambda_projection.install()
        lambda_attention.install()
        if args.checkpoint is None:
            lambda_crop.install()
    if args.checkpoint is None:
        return run_tests(args, record)
    record["phase"] = "model"
    model = openlambda.build_model(args.checkpoint, args.bundle, args.steps or 10)
    parameter = next(model.parameters())
    if args.backend == "jittor":
        import jittor as jt

        if not isinstance(parameter, jt.Var):
            raise TypeError("Lambda0 policy parameters are not Jittor variables")
    record.update(
        model_class=type(model).__name__,
        parameter_type=type(parameter).__name__,
        action_horizon=model.action_horizon,
        steps=model.inference_steps,
    )
    if args.input:
        record["phase"] = "predict"
        actions = openlambda.predict(model, args.input)
        record["normalized_actions"] = actions.tolist()
        print(f"Normalized actions {actions.shape}")
    return 0


def main(argv=None):
    args = parse_args(argv)
    now = datetime.now(timezone.utc)
    mode = "tests" if args.checkpoint is None else "model"
    filename = f"{args.backend}-{mode}-{now:%Y%m%dT%H%M%S%fZ}.json"
    target = args.report or ROOT / ".runtime" / "openlambda" / filename
    record = dict(
        schema_version=1,
        backend=args.backend,
        requested_device="cpu",
        mode=mode,
        source_commit=_pins.STARVLA_COMMIT,
        lambda0_commit=openlambda.REVISION,
        filter=args.k,
        started_utc=now.isoformat(),
        source_verified=False,
        phase="source",
        exit_code=1,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as output:
        try:
            record["exit_code"] = execute(args, record)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            print("See docs/openlambda.md for the dedicated environment and source pins.", file=sys.stderr)
        finally:
            record["finished_utc"] = datetime.now(timezone.utc).isoformat()
            json.dump(record, output, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"OpenLambda {mode} report: {target}", flush=True)
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
