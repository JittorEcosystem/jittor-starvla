"""Train the QwenPI action head on LIBERO on one or two local GPUs with DeepSpeed ZeRO-2."""
import argparse
import os
from pathlib import Path
import re
import shutil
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
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1,
                        help="Local GPUs, one sample per worker (default 1)")
    for field in INTERVALS:
        parser.add_argument("--" + field.replace("_", "-"), type=int, metavar="N",
                            help=f"Override trainer.{field} in the base YAML (in optimizer steps)")
    parser.add_argument("--config", type=path_arg,
                        help="Base StarVLA LIBERO training YAML")
    parser.add_argument("--resume-from", type=path_arg, metavar="PT",
                        help="Trusted step checkpoint from this backend. Restore weights, step and LR only.")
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
    world = opt.gpus if opt.worker else 1
    if (int(os.environ.get("WORLD_SIZE", "1")) != world or not 0 <= opt.local_rank < world
            or not 0 <= int(os.environ.get("RANK", "0")) < world):
        parser.error("Launch a single parent process with --gpus 1 or 2")
    if opt.resume_from:
        match = re.fullmatch(r"steps_([0-9]+)_pytorch_model\.pt", opt.resume_from.name)
        if not match or not 0 < int(match[1]) < opt.steps:
            parser.error("Use a steps_N_pytorch_model.pt checkpoint with 0 < N < --steps")
        if not opt.dry_run and not opt.resume_from.is_file():
            parser.error("Missing checkpoint file")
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


def activate(opt, stack=None):
    """Select the backend before Accelerate or the trainer imports torch."""
    sys.path[:0] = [str(ROOT), str(opt.source)]
    from jittor_starvla._pins import check_runtime, check_source

    check_source(opt.source)
    if opt.backend == "pytorch":
        return None
    if "torch" in sys.modules:
        raise RuntimeError("Start Jittor training in a fresh Python process")
    os.environ.update(JT_USE_CUDA="1", JITTOR_TORCH_ALLOW_STUB="0", USE_TORCH_XLA="0")
    import jittor as jt
    from jittor.compat.shim import activate as shim

    site = "shim" if opt.gpus == 1 else f"shim-{os.environ['RANK']}"
    rt = shim(project_root=opt.source, runtime_root=opt.output / ".runtime" / site,
              configure_cuda=True, inference=False, auto_scan_extensions=False,
              build_extensions=False, local_home=False)
    sys.path.insert(0, str(rt["shim_site"]))
    from jittor_starvla.qwenpi_training import ds_compat

    check_runtime()
    ds_compat.install()
    if stack is not None:
        from jittor_starvla.oft.processor import vision_support
        stack.enter_context(vision_support())
    ds_compat.verify()
    return jt


def worker_args(opt):
    """Keep the CLI overrides intact when Accelerate starts a new interpreter."""
    args = [
        str(Path(__file__).resolve()), "--worker", "--backend", opt.backend,
        "--source", str(opt.source), "--gpus", str(opt.gpus),
        "--model", str(opt.model), "--dataset-root", str(opt.dataset_root),
        "--data-mix", opt.data_mix, "--steps", str(opt.steps),
        "--output", str(opt.output), "--config", str(opt.config),
    ]
    if opt.resume_from:
        args.extend(["--resume-from", str(opt.resume_from)])
    for field in INTERVALS:
        value = getattr(opt, field)
        if value is not None:
            args.extend(["--" + field.replace("_", "-"), str(value)])
    return args


def launch_pair(opt, command=None):
    """Use each backend's static launcher for two workers on one host."""
    devices = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    if len(devices) != 2 or not all(devices) or devices[0] == devices[1]:
        raise ValueError("Expose exactly two assigned GPUs via CUDA_VISIBLE_DEVICES")
    if command is None:
        command = worker_args(opt)
        os.environ.update(
            ACCELERATE_USE_DEEPSPEED="true", ACCELERATE_MIXED_PRECISION="bf16",
            ACCELERATE_DEEPSPEED_ZERO3_INIT="false",
            ACCELERATE_DEEPSPEED_CONFIG_FILE=str(opt.source / "starVLA/config/deepseeds/ds_config.yaml"),
        )
    common = ["--standalone", "--nproc-per-node", "2", "--log-dir", str(opt.output / ".runtime/logs")]
    if opt.backend == "jittor":
        os.environ.update(JITTOR_TORCH_DISTRIBUTED_AUTO_INIT="0", JT_BUILD_USE_MPI="0",
                          JT_BUILD_USE_NCCL="1", JT_USE_CUDA="1", JITTOR_TORCH_ALLOW_STUB="0")
        cmd = ["jittor.distributed.launch", *common, "--backend", "nccl",
               "--device-ids", ",".join(devices), "--timeout", "720", "--", sys.executable, "-u"]
    else:
        cmd = ["torch.distributed.run", *common, "--nnodes=1", "--max-restarts=0", "--tee", "3"]
    os.execv(sys.executable, [sys.executable, "-u", "-m", *cmd, *command])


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

    if str(program.accelerator.state.distributed_type).split(".")[-1] != "DEEPSPEED":
        raise RuntimeError("Expected the DeepSpeed backend")
    if program.accelerator.num_processes != opt.gpus:
        raise RuntimeError("Worker count does not match --gpus")
    cfg = OmegaConf.load(opt.config)
    cfg.framework.name = "QwenPI"
    cfg.framework.module = "starVLA.model.framework.VLM4A.QwenPI"
    cfg.framework.qwenvl.base_vlm = str(opt.model)
    cfg.framework.qwenvl.attn_implementation = "sdpa"
    data = cfg.datasets.vla_data
    data.data_root_dir = str(opt.dataset_root)
    data.data_mix = opt.data_mix
    data.per_device_batch_size = 1
    data.video_backend = "pyav" if jt is not None else "torchvision_av"
    cfg.trainer.freeze_modules = "qwen_vl_interface"
    cfg.trainer.max_train_steps = opt.steps
    if opt.resume_from:
        cfg.trainer.is_resume = True
    for field in INTERVALS:
        value = getattr(opt, field)
        if value is not None:
            setattr(cfg.trainer, field, value)
    cfg.run_root_dir = str(opt.output.parent)
    cfg.run_id = opt.output.name
    cfg = apply_config_compat(cfg)
    cfg.config_yaml = str(opt.config)

    construct = program.build_framework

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
        print(f"QwenPI | {opt.backend} | BF16 | ZeRO-2 | {opt.gpus} GPU | frozen VLM | per-device batch 1 | {opt.steps} steps")
        print(f"Config: {opt.config}\nModel: {opt.model}\nData: {opt.dataset_root} ({opt.data_mix})")
        print("Intervals: " + ", ".join(f"{k}={getattr(opt, k) or 'YAML'}" for k in INTERVALS))
        if opt.resume_from:
            print(f"Resume weights, step and LR only from {opt.resume_from}")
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
        if opt.resume_from:
            # StarVLA scans the output directory. Keep the previous run untouched.
            checkpoints = opt.output / "checkpoints"
            checkpoints.mkdir()
            shutil.copyfile(opt.resume_from, checkpoints / opt.resume_from.name)
        if opt.gpus == 2:
            return launch_pair(opt)
    jt = activate(opt)
    if opt.worker:
        worker(opt, jt)
    else:
        launch(opt)


if __name__ == "__main__":
    main()
