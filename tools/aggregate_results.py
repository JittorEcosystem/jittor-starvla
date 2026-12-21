#!/usr/bin/env python3
"""Aggregate existing LIBERO-plus or SimplerEnv evaluations without touching their files."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__:
    from . import checkout
else:
    import checkout

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
LOG = re.compile(r"steps_\d+_pytorch_model_infer_.+-v0\.log\.run\d+")


def upstream(script, work, *args, **env):
    # The original aggregators create or replace files next to their inputs.
    # Run them only in a private temporary directory with staged data.
    variables = dict(os.environ, MPLCONFIGDIR=str(work / "mpl"), MPLBACKEND="Agg",
                     PYTHONUTF8="1", **env)
    subprocess.run([sys.executable, "-B", str(script), *map(str, args)], check=True,
                   cwd=work, env=variables, stdout=sys.stderr)


def libero_plus(source, folder, work, parallel=False):
    base = source / "examples/simBenchmarks/LIBERO-plus/eval_files"
    for suite in SUITES:
        files = sorted((folder / "logs" / suite).glob("*.json")) if parallel else [folder / f"{suite}.json"]
        if not files:
            raise ValueError(f"No records for {suite}")
        for path in files:
            content = path.read_bytes()
            records = json.loads(content)
            if not isinstance(records, dict) or not records or "overall" in records:
                raise ValueError(f"Expected per-category results in {path}")
            for item in records.values():
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid record in {path}")
                count, success = item.get("total_count"), item.get("success_count")
                if type(count) is not int or type(success) is not int or not 0 <= success <= count:
                    raise ValueError(f"Invalid total_count or success_count in {path}")
            staged = work / path.relative_to(folder)
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(content)
    if parallel:
        upstream(base / "parallel_eval/aggregate_results.py", work, "--root_path", work)
    else:
        upstream(base / "aggregate_results.py", work, LOG_DIR=str(work))
    return json.loads((work / "overall_results.json").read_bytes())


def simpler_summaries(files):
    """Pool episode counts from upstream --results-file summaries for one checkpoint."""
    groups = {}
    identity = None
    for path in files:
        summary = json.loads(path.read_bytes())
        if not isinstance(summary, dict) or not summary.get("checkpoint") or not summary.get("environment"):
            raise ValueError(f"Expected an evaluator summary: {path}")
        key = (summary["checkpoint"], summary.get("policy_model"), summary.get("policy_setup"))
        if identity is not None and key != identity:
            raise ValueError("Keep different checkpoints and policies in separate inputs")
        identity = key
        values = summary.get("successes")
        if (not isinstance(values, list) or not values or any(type(v) is not bool for v in values)
                or summary.get("num_episodes") != len(values) or summary.get("num_successes") != sum(values)
                or not isinstance(summary.get("success_rate"), (int, float))
                or not math.isclose(summary["success_rate"], sum(values) / len(values))):
            raise ValueError(f"Inconsistent episode data in {path}")
        group = groups.setdefault(summary["environment"], dict(num_episodes=0, num_successes=0))
        group["num_episodes"] += len(values)
        group["num_successes"] += sum(values)
    if not groups:
        raise ValueError("No SimplerEnv results found")
    overall = {key: sum(g[key] for g in groups.values()) for key in ("num_episodes", "num_successes")}
    for item in [*groups.values(), overall]:
        item["success_rate"] = item["num_successes"] / item["num_episodes"]
    return dict(method="episode counts", checkpoint=identity[0], policy_model=identity[1],
                policy_setup=identity[2], environments=groups, overall=overall)


def widowx(source, folder, work):
    """Run the original WidowX task-average implementation on copied log lines."""
    lines = []
    for path in sorted(folder.glob("*.log.run*")):
        if not LOG.fullmatch(path.name):
            continue
        with path.open(encoding="utf-8", errors="replace") as stream:
            scores = [line.split()[-1] for line in stream if "Average success" in line]
        if (len(scores) != 1 or not re.fullmatch(r"\d+(?:\.\d+)?", scores[0])
                or not 0 <= float(scores[0]) <= 1):
            raise ValueError(f"Expected one 'Average success' value in {path}")
        lines.append(f"{path.name} → Average success: {scores[0]}\n")
    if not lines:
        raise ValueError(f"No official WidowX *.log.runN files in {folder}")
    raw = work / "raw_success.txt"
    raw.write_text("".join(lines), encoding="utf-8")
    output = work / "summary.csv"
    script = (source / "examples/simBenchmarks/SimplerEnv/eval_files/auto_eval_scripts"
              / "auto_collect_results/plot_widowx_results.py")
    upstream(script, work, raw, output)
    with output.open(encoding="utf-8", newline="") as stream:
        rows = [{key: int(v) if key == "step" else float(v) if v else None
                 for key, v in row.items()} for row in csv.DictReader(stream)]
    if not rows or any("Average Across Tasks" not in row for row in rows):
        raise ValueError("Missing WidowX task averages")
    return dict(method="upstream WidowX mean by step and task", logs=len(lines), rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("benchmark", choices=("LIBERO-plus", "SimplerEnv"))
    parser.add_argument("--source", type=Path, default=checkout.location(), help="Pinned StarVLA checkout")
    parser.add_argument("--input", type=Path, required=True, help="Suite directory, SimplerEnv summary or logs")
    parser.add_argument("--parallel", action="store_true", help="LIBERO-plus logs/<suite>/*.json layout")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report outside the input directory")
    args = parser.parse_args(argv)
    source = checkout.validate(args.source.expanduser())
    folder = args.input.expanduser().resolve(strict=True)
    target = args.output.expanduser().absolute()
    if target.exists() or target.resolve().is_relative_to(folder) or target.resolve().is_relative_to(source):
        parser.error("Choose a new report outside the input and upstream directories")
    if args.parallel and args.benchmark != "LIBERO-plus":
        parser.error("--parallel applies only to LIBERO-plus")
    with tempfile.TemporaryDirectory(prefix="starvla-results-") as tmp:
        work = Path(tmp).resolve()
        if args.benchmark == "LIBERO-plus":
            result = libero_plus(source, folder, work, args.parallel)
        elif folder.is_file():
            result = simpler_summaries([folder])
        else:
            logs = folder / "checkpoints" if (folder / "checkpoints").is_dir() else folder
            if any(logs.glob("*.log.run*")):
                result = widowx(source, logs, work)
            else:
                result = simpler_summaries(sorted(folder.glob("*.json")))
        data = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as file:
        print(data, file=file)
    print(target)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
