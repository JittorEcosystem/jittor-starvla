"""Run one pinned StarVLA self-test in a fresh process. See docs/self-tests.md."""
import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from unittest.mock import patch

if __package__:
    from . import checkout, run_upstream_tests
else:
    import checkout
    import run_upstream_tests


ROOT = checkout.ROOT
UMI = "examples/human2robots/UMI4Pretraining/train_files/"
VLM = "starVLA/model/framework/VLM4A/"
CASES = {
    "masked-l1": UMI + "test_masked_l1.py",
    "umi-registry": UMI + "test_registry.py",
    "umi-loader": UMI + "test_umi_dataloader.py",
    "lerobot": "starVLA/dataloader/lerobot_datasets.py",
    "qwen-oft": VLM + "QwenOFT.py",
    "qwen-gr00t": VLM + "QwenGR00T.py",
}
MODELS = {"qwen-oft": "QwenOFT", "qwen-gr00t": "QwenGR00T"}
CONFIG = "examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--list", action="store_true", help="Show available entry points")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--backend", choices=("jittor", "pytorch"))
    parser.add_argument("--source", type=Path, default=checkout.location(), help="Pinned StarVLA checkout")
    parser.add_argument("--output", type=Path, help="New directory for logs and results (default outputs/selftests/...)")
    parser.add_argument("--config", type=Path, help="Local LIBERO-compatible YAML for model or lerobot cases")
    parser.add_argument("--vlm", type=Path, help="Complete local Qwen3-VL-4B-Instruct model for CUDA cases")
    parser.add_argument("--dataset-root", type=Path, help="Parent of the LIBERO LeRobot directories")
    parser.add_argument("--data-mix", choices=("libero_goal", "libero_all"), help="Default libero_goal")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without opening assets or loading a backend")
    args = parser.parse_args(argv)
    if args.list:
        return args
    if not args.case or not args.backend:
        parser.error("Choose --case and --backend, or use --list")
    if (args.case in MODELS) != bool(args.vlm):
        parser.error("--vlm is required only for qwen-oft and qwen-gr00t")
    if args.case == "lerobot":
        if not args.dataset_root:
            parser.error("lerobot requires --dataset-root")
        args.data_mix = args.data_mix or "libero_goal"
    elif args.dataset_root or args.data_mix:
        parser.error("--dataset-root and --data-mix apply only to lerobot")
    args.source = args.source.expanduser().resolve()
    if args.case in MODELS or args.case == "lerobot":
        args.config = args.config.expanduser().resolve() if args.config else args.source / CONFIG
    elif args.config:
        parser.error("--config applies only to model and lerobot cases")
    if args.vlm:
        # Upstream chooses the model family using the local directory name.
        args.vlm = args.vlm.expanduser().absolute()
    if args.dataset_root:
        args.dataset_root = args.dataset_root.expanduser().resolve()
    if args.output:
        args.output = args.output.expanduser().resolve()
    target = args.output or ROOT / "outputs/selftests"
    for protected in (args.source, args.dataset_root, args.vlm):
        if protected and target.resolve().is_relative_to(protected.resolve()):
            parser.error("Keep output outside source, dataset and model directories")
    args.device = "cuda" if args.case in MODELS else "cpu"
    return args


def workdir(args):
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        return args.output
    parent = ROOT / "outputs/selftests"
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{args.case}-{args.backend}-", dir=parent))


def activate(args, folder, report):
    """Use the project's verified CPU test or CUDA policy backend before model imports."""
    sys.path.insert(0, str(ROOT))
    from jittor_starvla._pins import check_source

    check_source(args.source)
    os.environ.update(DEBUGPY_ENABLE="0", PYTHONBREAKPOINT="0", PYTHONDONTWRITEBYTECODE="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled",
                      STARVLA_DISABLE_DEEPSPEED="1", STARVLA_USE_DEEPSPEED="0",
                      NO_ALBUMENTATIONS_UPDATE="1", TOKENIZERS_PARALLELISM="false",
                      STARVLA_DIR=str(args.source))
    os.environ.pop("DEBUG", None)
    sys.dont_write_bytecode = True
    if "torch" in sys.modules:
        raise RuntimeError("Start a fresh process for each self-test")
    if args.device == "cpu":
        run_upstream_tests.prepare(args.source)
        os.chdir(folder)
        run_upstream_tests.activate(args.backend, args.source, report)
        import torch
        if args.backend == "jittor":
            from jittor_starvla.registration import install
            install()
        return torch
    from jittor_starvla.sim_eval.backend import activate as cuda_backend

    args.star = args.source
    args.runtime = folder / "shim"
    jt, torch = cuda_backend(args)
    if not torch.cuda.is_available():
        raise RuntimeError("Model self-tests require a CUDA device")
    report["torch_file"] = str(torch.__file__)
    if jt is not None:
        report["jittor_file"] = str(jt.__file__)
    return torch


def dataset_view(root, mix, destination):
    """Separate writable metadata/caches from the original LIBERO dataset."""
    subsets = ("goal",) if mix == "libero_goal" else ("goal", "spatial", "object", "10")
    for subset in subsets:
        name = f"libero_{subset}_no_noops_1.0.0_lerobot"
        source, view = root / name, destination / name
        for key in ("meta/info.json", "meta/modality.json", "data", "videos"):
            if not (source / key).exists():
                raise FileNotFoundError(source / key)
        # StarVLA may invalidate meta/stats_gr00t.json and load/write a
        # pickled steps index. Start with a private copy and rebuild the index.
        shutil.copytree(source / "meta", view / "meta", ignore=shutil.ignore_patterns("*.pkl", "*.pickle", "*.tmp"))
        for key in ("data", "videos"):
            (view / key).symlink_to((source / key).resolve(strict=True), target_is_directory=True)


def config_file(args, folder, stack):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config)
    if args.case == "lerobot":
        # Upstream writes caches beside the dataset, plus results/debug
        # relative to the process cwd. Do not expose the original meta/ tree.
        view = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder)))
        dataset_view(args.dataset_root, args.data_mix, view)
        data = cfg.datasets.vla_data
        data.data_mix = args.data_mix
        data.data_root_dir = str(view)
        data.video_backend = "pyav" if args.backend == "jittor" else "torchvision_av"
    else:
        cfg.framework.name = MODELS[args.case]
        cfg.framework.qwenvl.base_vlm = str(args.vlm)
        cfg.framework.qwenvl.attn_implementation = "sdpa"
    path = folder / "config.yaml"
    OmegaConf.save(cfg, path)
    return path


def model_context(stack, args, torch):
    # The upstream examples call forward and predict_action, never backward.
    stack.enter_context(torch.no_grad())
    if args.backend == "jittor":
        import jittor as jt
        from jittor_starvla.oft.processor import build_processor, vision_support
        from jittor_starvla.oft import backbone
        from jittor_starvla.bench_models import _device_ranges

        stack.enter_context(vision_support())
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        processor = build_processor(args.vlm, torch)
        load = Qwen3VLForConditionalGeneration.from_pretrained

        def load_vlm(*a, **kw):
            model = load(*a, **kw)
            _device_ranges(model.model, torch)
            backbone.install(model.model, jt, torch)
            return model

        stack.enter_context(patch.object(AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: processor)))
        stack.enter_context(patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", staticmethod(load_vlm)))


def model_summary(case, namespace):
    import numpy as np

    head = namespace["cfg"].framework.action_model
    expected = (1, int(head.action_horizon), int(head.action_dim))
    outputs = {"default": (namespace["action_loss"], namespace["normalized_actions"])}
    if case == "qwen-oft":
        outputs["no_state"] = (namespace["forward_no_state"]["action_loss"],
                               namespace["predict_no_state"]["normalized_actions"])
    summary = {}
    for name, (loss, actions) in outputs.items():
        value = float(loss.item())
        if not math.isfinite(value) or actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"{name}: invalid loss or actions, loss={value}, shape={actions.shape}, expected={expected}")
        summary[name] = {"loss": value, "shape": list(actions.shape)}
    return summary


def execute(args, folder, torch):
    entry = args.source / CASES[args.case]
    argv = [str(entry)]
    with ExitStack() as stack:
        if args.config:
            argv += ["--config_yaml", str(config_file(args, folder, stack))]
        if args.case in MODELS:
            model_context(stack, args, torch)
        stack.enter_context(patch.object(sys, "argv", argv))
        result = runpy.run_path(str(entry), run_name="__main__")
        if args.case in MODELS:
            return model_summary(args.case, result)
        if args.case == "lerobot":
            stats = folder / "results/debug/dataset_statistics.json"
            if not result.get("count") or not json.loads(stats.read_bytes()):
                raise ValueError("Upstream LeRobot loader returned no batches or empty statistics")
            return {"batches_counted": int(result["count"]), "statistics": str(stats.relative_to(folder))}
    return {"upstream_assertions": "passed"}


def main(argv=None):
    args = options(argv)
    if args.list:
        for name, path in CASES.items():
            print(f"{name:15} {'cuda' if name in MODELS else 'cpu':5} {path}")
        return
    print(f"{args.case} | {args.backend} | {args.device} | {args.source / CASES[args.case]}")
    if args.dry_run:
        print(f"Preview only. config={args.config} vlm={args.vlm} dataset={args.dataset_root} mix={args.data_mix}")
        return
    if not __debug__:
        raise RuntimeError("Python optimization disables upstream assertions. Remove -O and PYTHONOPTIMIZE.")
    checkout.validate(args.source)
    if args.vlm and ("Qwen3-VL" not in str(args.vlm) or not (args.vlm / "config.json").is_file()
                     or not any(args.vlm.glob("*.safetensors"))):
        raise ValueError("Supply the full local Qwen3-VL model including config.json and safetensors weights")
    entry = args.source / CASES[args.case]
    report = {"case": args.case, "backend": args.backend, "device": args.device,
              "source_commit": checkout.SHA, "entry": CASES[args.case],
              "entry_sha256": hashlib.sha256(entry.read_bytes()).hexdigest(), "status": "failed"}
    folder = workdir(args)
    print(f"Output: {folder}", flush=True)
    before = Path.cwd()
    try:
        os.chdir(folder)
        with (folder / "stdout.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
            torch = activate(args, folder, report)
            report["result"] = execute(args, folder, torch)
            if args.backend == "jittor" and args.device == "cpu":
                import jittor as jt

                jt.sync_all()
                report["fallback_after"] = int(jt.core.backend_fallback_count())
                report["fallback_delta"] = report["fallback_after"] - report["fallback_before"]
                if report["fallback_delta"]:
                    raise RuntimeError("Unexpected Jittor backend fallback during CPU self-test")
        report["status"] = "passed"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        os.chdir(before)
        (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["result"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
