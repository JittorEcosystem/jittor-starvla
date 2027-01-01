"""Run StarVLA from this checkout. See README.md for environment setup."""
import argparse
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "roboscope": ("run_roboscope.py", "Serve RoboScope Kit policies or run one LIBERO observation"),
    "openlambda": ("run_openlambda.py", "Run the official Lambda0 checks or a local checkpoint"),
    "selftest": ("run_self_tests.py", "Exercise upstream model, loss and data paths"),
    "models": ("model_inventory.py", "List upstream models or check CPU imports and registration"),
    "benchmark": ("benchmark.py", "Measure resident prediction latency on local inputs"),
    "aggregate": ("aggregate_results.py", "Summarize LIBERO-plus or SimplerEnv outputs"),
    "predict": ("predict.py", "Predict actions from a pair of LIBERO images"),
    "sim": ("run_sim_benchmark.py", "List benchmarks, serve a policy or start an evaluator"),
    "train": ("run_qwenpi_deepspeed.py", "Train a QwenPI action head"),
    "train-vlm": ("run_vlm.py", "Train selected VLM, QwenOFT or QwenGR00T parameters"),
    "weights": ("prepare_sim_weights.py", "Preview, download or verify model weights"),
    "tests": ("run_upstream_tests.py", "Run the official StarVLA CPU tests"),
}


def model_environment(command, args):
    """Prefer the selected project venv. Leave simulator clients in their own environment."""
    if command == "weights" or not sys.platform.startswith("linux"):
        return
    flags = args[:args.index("--")] if "--" in args else args
    if any(flag in flags for flag in ("--dry-run", "--help", "-h")):
        return
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--backend", choices=("pytorch", "jittor"))
    selector.add_argument("--role")
    selector.add_argument("--variant")
    selected = selector.parse_known_args(flags)[0]
    if command == "sim" and any(name in flags for name in ("SIMPLE", "HUMANO")):
        # Lambda0 and its evaluation clients select separate interpreters.
        if not ("HUMANO" in flags and selected.role == "server" and selected.variant == "gr00t"):
            return
    backend = selected.backend
    if not backend:
        return
    profile = backend + ("-train" if command == "train" else "")
    if command == "openlambda":
        profile += "-openlambda"
    venv = ROOT / (".venv-" + profile)
    if not (venv / "pyvenv.cfg").is_file() or Path(sys.prefix).resolve() == venv.resolve():
        return
    python = venv / "bin" / "python"
    if not python.is_file():
        sys.exit(f"Incomplete environment: {venv}. See docs/quickstart.md")
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.update(VIRTUAL_ENV=str(venv), PYTHONNOUSERSITE="1",
               PATH=str(python.parent) + os.pathsep + env.get("PATH", ""))
    os.execve(python, [str(python), str(ROOT / "run.py"), command, *args], env)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {k:10} {v[1]}" for k, v in COMMANDS.items())
        + "\n\nUse python run.py COMMAND --help for options.",
    )
    parser.add_argument("command", choices=COMMANDS)
    if len(sys.argv) == 1:
        parser.print_help()
        return
    name = parser.parse_args(sys.argv[1:2]).command
    model_environment(name, sys.argv[2:])
    entry = ROOT / "tools" / COMMANDS[name][0]
    sys.path.insert(0, str(entry.parent))
    sys.argv = [str(entry), *sys.argv[2:]]
    try:
        runpy.run_path(str(entry), run_name="__main__")
    except ModuleNotFoundError as error:
        if error.name not in {"torch", "jittor", "jittor.compat", "jittor.compat.shim",
                              "accelerate", "transformers", "pytest", "PIL", "numpy"}:
            raise
        sys.exit(f"Missing dependency {error.name!r} in {sys.executable}. "
                 "See docs/quickstart.md for model environments or docs/upstream-guide.md for clients.")


if __name__ == "__main__":
    main()
