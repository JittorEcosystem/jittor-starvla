"""Train the QwenPI action head on LIBERO with one GPU and DeepSpeed ZeRO-2."""
import argparse
import os
from pathlib import Path
import socket
import sys


ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import checkout
else:
    import checkout
TRAIN_CONFIG = "examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml"
ACCELERATE_CONFIG = "starVLA/config/deepseeds/deepspeed_zero2.yaml"
INTERVALS = ("logging_frequency", "eval_interval", "save_interval")


def path_arg(value):
    # StarVLA identifies the VLM by its path. Keep names of local symlinks.
    return Path(value).expanduser().absolute()


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=checkout.location(),
                        help="Clean StarVLA checkout (STARVLA_DIR or .sources/starVLA)")
    parser.add_argument("--backend", choices=("jittor", "pytorch"), required=True)
    parser.add_argument("--model", type=path_arg, required=True, help="Local Qwen3.5-0.8B directory")
    parser.add_argument("--dataset-root", type=path_arg, required=True, help="Parent of the LeRobot subsets")
    parser.add_argument("--data-mix", choices=("libero_goal", "libero_all"), default="libero_goal")
    parser.add_argument("--output", type=path_arg, required=True, help="New or empty training output directory")
    parser.add_argument("--steps", type=int, default=2, help="Number of optimizer steps (default 2)")
    for field in INTERVALS:
        parser.add_argument("--" + field.replace("_", "-"), type=int, metavar="N",
                            help=f"Override trainer.{field} in the base YAML (in optimizer steps)")
    parser.add_argument("--config", type=path_arg,
                        help="Base StarVLA LIBERO training YAML")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without CUDA or training")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS)
    opt = parser.parse_args(argv)
    opt.source = opt.source.expanduser().resolve()
    if opt.config is None:
        opt.config = opt.source / TRAIN_CONFIG
    for field in ("steps", *INTERVALS):
        value = getattr(opt, field)
        if value is not None and value < 1:
            parser.error("--" + field.replace("_", "-") + " must be positive")
    if opt.local_rank != 0 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use a single-process launcher with one GPU")
    if opt.dry_run:
        return opt
    try:
        checkout.validate(opt.source)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not (opt.source / ACCELERATE_CONFIG).is_file() or not (opt.source / "starVLA/training/train_starvla.py").is_file():
        parser.error("Missing StarVLA sources. Run python tools/checkout.py")
    if not opt.config.is_file():
        parser.error(f"Missing training YAML: {opt.config}")
    if opt.worker:
        return opt
    if "Qwen3.5" not in str(opt.model):
        parser.error("StarVLA requires 'Qwen3.5' in the local model path")
    if not (opt.model / "config.json").is_file():
        parser.error(f"Missing {opt.model / 'config.json'}. See docs/upstream-guide.md")
    subsets = ("goal",) if opt.data_mix == "libero_goal" else ("goal", "spatial", "object", "10")
    for subset in subsets:
        directory = opt.dataset_root / f"libero_{subset}_no_noops_1.0.0_lerobot"
        for name in ("meta/info.json", "meta/modality.json", "data", "videos"):
            if not (directory / name).exists():
                parser.error(f"Missing {directory / name}. See docs/upstream-guide.md")
    if opt.output.exists() and (not opt.output.is_dir() or any(opt.output.iterdir())):
        parser.error(f"Choose a new or empty --output: {opt.output}")
    return opt


def activate(opt):
    """Select the backend before Accelerate or the trainer imports torch."""
    sys.path[:0] = [str(ROOT), str(opt.source)]
    from jittor_starvla._pins import check_source

    check_source(opt.source)
    if opt.backend == "pytorch":
        return None
    if "torch" in sys.modules:
        raise RuntimeError("Start Jittor training in a fresh Python process")
    os.environ.update(JT_USE_CUDA="1", JITTOR_TORCH_ALLOW_STUB="0", USE_TORCH_XLA="0")
    import jittor as jt
    from jittor.compat.shim import activate as shim

    rt = shim(project_root=opt.source, runtime_root=opt.output / ".runtime" / "shim",
              configure_cuda=True, inference=False, auto_scan_extensions=False,
              build_extensions=False, local_home=False)
    sys.path.insert(0, str(rt["shim_site"]))
    from jittor_starvla.registration import install
    from jittor_starvla.qwenpi_training import ds_compat

    install()
    ds_compat.install()
    ds_compat.verify()
    return jt


def worker_args(opt):
    """Keep the CLI overrides intact when Accelerate starts a new interpreter."""
    args = [
        str(Path(__file__).resolve()), "--worker", "--backend", opt.backend,
        "--source", str(opt.source),
        "--model", str(opt.model), "--dataset-root", str(opt.dataset_root),
        "--data-mix", opt.data_mix, "--steps", str(opt.steps),
        "--output", str(opt.output), "--config", str(opt.config),
    ]
    for field in INTERVALS:
        value = getattr(opt, field)
        if value is not None:
            args.extend(["--" + field.replace("_", "-"), str(value)])
    return args


def launch(opt):
    from accelerate.commands.launch import main as accelerate_launch

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Accelerate spawns a fresh interpreter. Use absolute paths after chdir.
    sys.argv = [
        "accelerate-launch", "--config_file", str(opt.source / ACCELERATE_CONFIG),
        "--num_processes", "1", "--num_machines", "1", "--main_process_port", str(port),
        *worker_args(opt),
    ]
    accelerate_launch()


def worker(opt, jt):
    import torch
    from omegaconf import OmegaConf
    from starVLA.training import train_starvla as program
    from starVLA.model.framework.share_tools import apply_config_compat
    from starVLA.model.framework.VLM4A.QwenPI import Qwen_PI

    if str(program.accelerator.state.distributed_type).split(".")[-1] != "DEEPSPEED":
        raise RuntimeError("Expected a single DeepSpeed worker")
    cfg = OmegaConf.load(opt.config)
    cfg.framework.name = "QwenPI"
    cfg.framework.qwenvl.base_vlm = str(opt.model)
    cfg.framework.qwenvl.attn_implementation = "sdpa"
    data = cfg.datasets.vla_data
    data.data_root_dir = str(opt.dataset_root)
    data.data_mix = opt.data_mix
    data.per_device_batch_size = 1
    data.video_backend = "pyav" if jt is not None else "torchvision_av"
    cfg.trainer.freeze_modules = "qwen_vl_interface"
    cfg.trainer.max_train_steps = opt.steps
    for field in INTERVALS:
        value = getattr(opt, field)
        if value is not None:
            setattr(cfg.trainer, field, value)
    cfg.run_root_dir = str(opt.output.parent)
    cfg.run_id = opt.output.name
    cfg = apply_config_compat(cfg)
    cfg.config_yaml = str(opt.config)

    # The plugin limits the Jittor builder to the configured architecture.
    # PyTorch can construct the same model directly without loading the plugin.
    construct = program.build_framework if jt is not None else Qwen_PI

    def build(config):
        model = construct(config)
        # QwenPI converts the prediction to NumPy in eval_action_model. Only
        # widen the final BF16 prediction, leaving the training forward intact.
        predict = model.action_model.predict_action

        def predict_for_numpy(*args, **kwargs):
            actions = predict(*args, **kwargs)
            return actions.float() if actions.dtype == torch.bfloat16 else actions

        model.action_model.predict_action = predict_for_numpy
        if jt is not None:
            from jittor_starvla.qwenpi_training import ds_mask
            ds_mask.install(model.qwen_vl_interface.model.model, jt)
        return model

    program.build_framework = build
    if jt is not None:
        from jittor_starvla.qwenpi_training import ds_grad
        ds_grad.install(program.VLATrainer, jt, torch)
    program.main(cfg)


def main(argv=None):
    opt = parse_args(argv)
    if not opt.worker:
        print(f"QwenPI | {opt.backend} | BF16 | ZeRO-2 | 1 GPU | frozen VLM | batch 1 | {opt.steps} steps")
        print(f"Config: {opt.config}\nModel: {opt.model}\nData: {opt.dataset_root} ({opt.data_mix})")
        print("Intervals: " + ", ".join(f"{k}={getattr(opt, k) or 'YAML'}" for k in INTERVALS))
        print(f"Output: {opt.output}", flush=True)
    if opt.dry_run:
        return
    # ds_config.yaml is relative to the upstream repository in Accelerate's YAML.
    os.environ["STARVLA_DIR"] = str(opt.source)
    os.chdir(opt.source)
    os.environ["STARVLA_DISABLE_DEEPSPEED"] = "0"
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not opt.worker:
        opt.output.mkdir(parents=True, exist_ok=True)
    jt = activate(opt)
    if opt.worker:
        worker(opt, jt)
    else:
        launch(opt)


if __name__ == "__main__":
    main()
