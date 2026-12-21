"""Launch the pinned StarVLA evaluators with scoped client-side fixes.

Run in the simulator environment. The policy server chooses the tensor backend.
Pass the evaluator's existing tyro options after the separator, for example

    python jittor_starvla/simbench_clients.py LIBERO-plus -- --args.num-trials-per-task 1
    python jittor_starvla/simbench_clients.py calvin -- --args.dataset-path /path/to/task_D_D
    python jittor_starvla/simbench_clients.py Robocasa_365 -- --args.env-name robocasa/OpenDrawer

Supply the other normal dataset, host, port and output arguments for your setup.
The fcb0075 RoboCasa365 run_eval.sh client branch uses a pre-reorganization
module name. Use this launcher in place of that command, retaining its options.
"""
import argparse
from contextlib import contextmanager
from importlib import import_module
import inspect
import logging
import os
from pathlib import Path
import sys
from unittest.mock import patch


DEFAULT_STAR = Path(os.environ.get("STARVLA_DIR") or Path(__file__).resolve().parents[1] / ".sources" / "starVLA").expanduser().resolve()
LEGACY_ROBOCASA = "examples.Robocasa_365.eval_files.simulation_env"
ENTRYPOINTS = {
    "LIBERO-plus": ("examples.simBenchmarks.LIBERO-plus.eval_files.eval_libero", "eval_libero"),
    "calvin": ("examples.simBenchmarks.calvin.eval_files.eval_calvin", "main"),
    "Robocasa_365": ("examples.simBenchmarks.Robocasa_365.eval_files.simulation_env", "main"),
}
LIBERO_CLIENT = "examples.simBenchmarks.LIBERO.eval_files.model2libero_interface"


def _client_type(original):
    """Keep the original class and its resize, cache, reset and websocket behavior."""
    if "policy_ckpt_path" in inspect.signature(original).parameters:
        return original

    class ModelClient(original):
        def __init__(self, *args, policy_ckpt_path=None, **kwargs):
            # Both callers supply this obsolete keyword. The server owns the
            # checkpoint and normalization. Forward every other argument intact.
            super().__init__(*args, **kwargs)

    return ModelClient


def _load(star, name):
    expected = star.joinpath(*name.split(".")).with_suffix(".py")
    if not expected.is_file():
        raise FileNotFoundError(expected)
    module = import_module(name)
    if Path(module.__file__).resolve() != expected.resolve():
        raise ImportError(f"Expected {expected}, imported {module.__file__}. Start a fresh interpreter.")
    return module


def _name(benchmark):
    return "Robocasa_365" if benchmark == LEGACY_ROBOCASA else benchmark


@contextmanager
def evaluation(benchmark, star=DEFAULT_STAR):
    """Yield the actual evaluator module in a single-process simulator client.

    Only the caller's ModelClient binding changes. The class in the shared
    LIBERO module stays untouched. In particular LIBERO-plus retains the PIL
    bilinear resize of the client that fcb0075 actually imports. The separate
    OpenCV client in LIBERO-plus would change the pixels sent to the model.
    """
    name = _name(benchmark)
    module_name, _ = ENTRYPOINTS[name]
    root = Path(star).resolve()
    # These are process-wide settings assigned at import by the two evaluators.
    keys = {"calvin": ("MUJOCO_GL", "PYOPENGL_PLATFORM"),
            "LIBERO-plus": ("TOKENIZERS_PARALLELISM",)}.get(name, ())
    before = {key: os.environ.get(key) for key in keys}
    try:
        with patch.object(sys, "path", [str(root), *sys.path]):
            # A cached module won't set its environment on a later invocation.
            for key in keys:
                os.environ[key] = "false" if key == "TOKENIZERS_PARALLELISM" else "osmesa"
            # CALVIN calls logging.basicConfig on import. Avoid changing the
            # calling application's root level/handlers when none are set.
            if name == "calvin" and not logging.root.handlers:
                with patch.object(logging.root, "handlers", [logging.NullHandler()]):
                    module = _load(root, module_name)
            else:
                module = _load(root, module_name)
            if name == "Robocasa_365":
                # Its PolicyWarper still accepts policy_ckpt_path and expects
                # 12-dimensional actions. Only the module path needs changing.
                yield module
                return
            client = _load(root, LIBERO_CLIENT).ModelClient
            if module.ModelClient is not client:
                raise RuntimeError(f"Unexpected {name} ModelClient binding")
            with patch.object(module, "ModelClient", _client_type(client)):
                yield module
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", choices=(*ENTRYPOINTS, LEGACY_ROBOCASA))
    parser.add_argument("--star", type=Path, default=DEFAULT_STAR, help="StarVLA fcb0075 checkout")
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    opts = parser.parse_args(argv[:split])
    name = _name(opts.benchmark)
    with evaluation(name, opts.star) as module:
        import tyro
        function = getattr(module, ENTRYPOINTS[name][1])
        return tyro.cli(function, args=argv[split+1:])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
