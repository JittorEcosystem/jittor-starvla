"""Run the pinned SIMPLE and HUMANO launch protocols without mixing model and simulator environments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SUITES = ("basic", "advanced", "condition", "goal", "long", "movement", "object", "spatial")
CONDITIONS = ("id", "ood/background", "ood/camera", "ood/distractor", "ood/language",
              "ood/lighting", "ood/robot_initial", "ood/sensor_noise")
# LambdaHumanoid/openlambda 7f76469, as used by the StarVLA SIMPLE wrapper.
SIMPLE_FILES = {
    "scripts/eval_simple.py": "a3d0c66b210410b9b24b69f3165f55352931591b235e2f16dd17303dd13d672b",
    "configs/simple/tasks.json": "69fad1c058f78df30d2143cef5ab6aeba0a366ab081c28fbe7f87306a9e4c98b",
}


def _envpath(key, dry, default=None):
    value = os.getenv(key)
    if not value and default is not None:
        return default
    if not value:
        if not dry:
            raise ValueError(f"Set {key} before starting this simulation")
        return Path("$" + key)
    # Keep bin/python symlinks intact so each interpreter sees its own venv.
    return Path(value).expanduser().absolute()


def _file(root, name):
    item = (root / name).resolve()
    if not item.is_relative_to(root.resolve()) or not item.is_file():
        raise FileNotFoundError(f"Missing file in {root}: {name}")
    return item


def _client(python, script, flags, settings, dry):
    command = [str(python), str(script), *flags]
    if dry:
        print(json.dumps({"command": command, "env": settings}, ensure_ascii=False))
        return
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(f"Missing simulator Python executable: {python}")
    env = {**os.environ, **settings}
    env.pop("DEBUG", None)
    if "PYTHONPATH" in settings and os.getenv("PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
    result = subprocess.run(command, env=env)
    if result.returncode:
        raise SystemExit(result.returncode)


def simple(flags, dry):
    root = _envpath("OPENLAMBDA_ROOT", dry)
    python = _envpath("SIMPLE_PYTHON", dry)
    if not dry:
        for name, digest in SIMPLE_FILES.items():
            raw = _file(root, name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Expected OpenLambda 7f76469 for {name}")
    # As in evaluate_lambda0.sh, leave task, dataset, /health and output
    # validation to the pinned evaluator, including --help and extra options.
    settings = {name: os.getenv(name) or "egl" for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM")}
    settings["SIMPLE_DISABLE_TUI"] = "1"
    _client(python, root / "scripts/eval_simple.py", flags, settings, dry)


def _humano_checkpoint(args, suite):
    if args.checkpoint:
        return args.checkpoint.expanduser().absolute()
    if args.variant == "gr00t":
        return _envpath("CHECKPOINT_ROOT", args.dry_run) / suite / "gr00t-starvla"
    return _envpath("LAMBDA0_CHECKPOINT", args.dry_run)


def _humano_output(base, condition, suite, seed):
    output = base / condition / suite / f"seed{seed}"
    if not output.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"Evaluation destination escapes EVAL_ROOT: {output}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    return output


def humano(args, flags):
    """Match evaluate_lambda0_suite.sh with our backend-aware server module."""
    parser = argparse.ArgumentParser(description="Run one managed HUMANO suite", allow_abbrev=False)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("condition", choices=CONDITIONS, nargs="?", default="id")
    parser.add_argument("--seed", type=int, default=os.getenv("SEED", "42"))
    parser.add_argument("--num-episodes", type=int, default=os.getenv("NUM_EPISODES", "25"))
    parser.add_argument("--gpu-ids", default=os.getenv("GPU_IDS", "0"))
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument("--dataset", default=os.getenv("LAMBDA0_DATASET"))
    opt = parser.parse_args(flags)
    if opt.seed < 0 or opt.num_episodes < 1 or not re.fullmatch(r"[0-9]+(,[0-9]+)*", opt.gpu_ids):
        parser.error("Use a nonnegative seed, positive episode count and comma-separated integer GPU IDs")
    dry = args.dry_run
    root = _envpath("HUMANO_ROOT", dry)
    runner = "scripts/run/launch_evaluation.py"
    python = _envpath("HUMANO_PYTHON", dry, root / ".venv/bin/python")
    checkpoint = _humano_checkpoint(args, opt.suite)
    eval_root = opt.eval_root.expanduser().absolute() if opt.eval_root else _envpath("EVAL_ROOT", dry)
    output = _humano_output(eval_root, opt.condition, opt.suite, opt.seed)
    suite = f"configs/suites/{opt.suite}.json"
    data = root / "data/eval" / opt.condition
    gr00t = args.variant == "gr00t"
    profile = args.backend if gr00t else args.backend + "-openlambda"
    model = _envpath("STARVLA_PYTHON" if gr00t else "LAMBDA0_PYTHON", dry,
                     ROOT / f".venv-{profile}/bin/python")
    if not dry:
        _file(root, runner)
        _file(root, suite)
        if not data.is_dir():
            raise FileNotFoundError(f"Install HUMANO evaluation assets at {data}")
        if not model.is_file() or not os.access(model, os.X_OK):
            raise FileNotFoundError(f"Missing model Python executable: {model}")
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing HUMANO checkpoint: {checkpoint}")
        if not gr00t and not opt.dataset:
            raise ValueError("Set LAMBDA0_DATASET or --dataset to the checkpoint's normalization key")
    settings = {
        "STARVLA_DIR": str(args.star),
        "STARVLA_HUMANO_BACKEND": args.backend,
        "STARVLA_HUMANO_VARIANT": args.variant,
        "STARVLA_HUMANO_RUNTIME": str(args.runtime),
        "HUMANO_ROOT": str(root),
        "HUMANO_EVAL_INSTRUCTION_SOURCE": "data",
        "MUJOCO_GL": "egl",
        "PYTHONPATH": os.pathsep.join(map(str, (ROOT, args.star, root / "src"))),
    }
    if not gr00t:
        settings.update(LAMBDA0_SUITE=opt.suite, LAMBDA0_DATASET=opt.dataset or "$LAMBDA0_DATASET")
    command = [
        "--policy", "remote", "--server-module", "tools.humano_server",
        "--server-python", str(model), "--server-host", "127.0.0.1",
        "--run-dir", str(checkpoint), "--suite-config", str(root / suite),
        "--data-root", str(data), "--eval-dir", str(output),
        "--data-format", "lerobot", "--sim-mode", "mujoco_isaac", "--episode-start", "0",
        "--num-episodes", str(opt.num_episodes), "--gpu-ids", opt.gpu_ids,
        "--seed", str(opt.seed), "--fast", "--headless", "--no-save-video",
    ]
    _client(python, root / runner, command, settings, dry)


def _server_flags(args, flags):
    flags = list(flags)
    keys = [value.split("=", 1)[0] for value in flags]
    if args.bind and "--host" in keys:
        raise ValueError("Select either --bind or --host")
    if "--host" not in keys:
        flags.extend(["--host", args.bind or "127.0.0.1"])
    if args.checkpoint:
        names = ("--model",) if args.benchmark == "SIMPLE" else ("--checkpoint", "--run-dir")
        if set(names).intersection(keys):
            raise ValueError("Pass only one checkpoint argument")
        flags.extend([names[0], str(args.checkpoint.expanduser().absolute())])
    return flags


def launch(args, script, flags):
    if args.role == "client":
        if args.benchmark == "SIMPLE":
            return simple(flags, args.dry_run)
        return humano(args, flags)
    flags = [] if args.probe else _server_flags(args, flags)
    paths = [str(ROOT), str(args.star)]
    if args.benchmark == "HUMANO" and os.getenv("HUMANO_ROOT"):
        paths.append(str(_envpath("HUMANO_ROOT", args.dry_run) / "src"))
    with patch.object(sys, "path", [*paths, *sys.path]):
        if args.variant != "gr00t":
            from tools import lambda_server
            return lambda_server.launch(args.benchmark, args.backend, args.star, flags,
                                        dry_run=args.dry_run, runtime=args.runtime, probe=args.probe)
        if args.dry_run:
            print(json.dumps({"backend": args.backend, "script": str(script), "argv": flags}))
            return
        from jittor_starvla.sim_eval.backend import activate
        os.environ.pop("DEBUG", None)
        activate(args)
        with patch.object(sys, "argv", [str(script), *flags]):
            runpy.run_path(str(script), run_name="__main__")
