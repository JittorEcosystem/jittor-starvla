#!/usr/bin/env python3
"""Serve a pinned StarVLA RoboScope Kit Policy, or call LIBERO Policy.act once on two images."""
import argparse
from contextlib import ExitStack, redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __package__:
    from . import checkout, predict
else:
    import checkout
    import predict

ROOT = checkout.ROOT
POLICIES = {
    # SDK name, StarVLA benchmark and the original Policy class.
    "libero": ("LIBERO", "StarVLALiberoPolicy"),
    "robotwin": ("Robotwin", "StarVLARoboTwinPolicy"),
    "calvin": ("calvin", "StarVLACalvinPolicy"),
    "robodojo": ("RoboDojo", "StarVLARoboDojoPolicy"),
}
KIT = Path("examples/modelExtensions/RoboScope-Kit")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("jittor", "pytorch"), required=True)
    parser.add_argument("--benchmark", choices=POLICIES, default="libero")
    parser.add_argument("--vlm", type=Path, help="Local processor and config directory")
    parser.add_argument("--unnorm-key", help="Dataset normalization key")
    parser.add_argument("--execute-horizon", type=int, help="RoboDojo only (default 16)")
    parser.add_argument("--config-override", action="append", default=[], help="Repeatable QwenOFT override")
    parser.add_argument("--sdk-root", type=Path, help="Directory containing roboscope_kit/ or pure Python Kit wheel")
    parser.add_argument("--once", action="store_true", help="LIBERO only: load and act without the simulator")
    parser.add_argument("--checkpoint", type=Path, help="For --once only. The Kit CLI otherwise supplies it.")
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--wrist", type=Path)
    parser.add_argument("--instruction")
    parser.add_argument("--output", type=Path, help="New --once JSON file")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without loading the Kit SDK or model")
    args = parser.parse_args(argv)
    if args.once and args.benchmark != "libero":
        parser.error("--once supports the LIBERO two-view example only")
    if args.execute_horizon is not None and (args.benchmark != "robodojo" or not 1 <= args.execute_horizon <= 50):
        parser.error("--execute-horizon requires robodojo and a value between 1 and 50")
    if args.benchmark == "calvin" and (args.config_override or args.unnorm_key not in (None, "franka")):
        parser.error("The CALVIN adapter uses the fixed QwenGR00T configuration and franka statistics")
    cameras = (args.primary, args.wrist, args.instruction)
    if any(v is not None for v in cameras) and not (all(cameras) and args.instruction.strip()):
        parser.error("Pass --primary, --wrist and --instruction together")
    if not args.once and any(v is not None for v in (*cameras, args.output, args.checkpoint)):
        parser.error("Pass the checkpoint to roboscope eval. Direct inputs and --output require --once.")
    args.star = checkout.location()
    args.runtime = ROOT / ".runtime" / "roboscope" / args.benchmark / args.backend / str(os.getpid())
    default = ROOT / "models/Qwen2.5-VL-3B-Instruct-Action" if args.benchmark == "calvin" else predict.DEFAULT_VLM
    args.vlm = (args.vlm or default).expanduser().absolute()
    if args.once:
        args.checkpoint = (args.checkpoint or predict.DEFAULT_POLICY).expanduser().absolute()
    if args.output:
        args.output = args.output.expanduser().absolute()
        if args.output.exists() or args.output.resolve().is_relative_to(args.star):
            parser.error("Choose a new --output outside the upstream checkout")
    return args


def load_sdk(root):
    # The official CLI injects the SDK on PYTHONPATH. --once can also use its
    # pure-Python wheel, keeping the model's NumPy and msgpack installations.
    if root is not None:
        root = root.expanduser().resolve(strict=True)
        if not (root.is_dir() or root.name.endswith(".whl")):
            raise ValueError("--sdk-root expects a directory or a .whl file")
        sys.path.append(str(root))
    try:
        import roboscope_kit as kit
    except ImportError as exc:
        raise RuntimeError(f"Cannot import the RoboScope Kit SDK: {exc}. See docs/roboscope.md") from exc
    if root is not None and not Path(kit.__file__).absolute().is_relative_to(root):
        raise ImportError(f"Another RoboScope SDK shadows --sdk-root: {kit.__file__}")
    return kit


def load_policy(args, kit):
    """Import the original policy. Keep its load/act and action conversion unchanged."""
    name = args.benchmark
    path = args.star / KIT / name / f"roboscope_{name}_policy.py"
    spec = importlib.util.spec_from_file_location(f"starvla_roboscope_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, POLICIES[name][1])
    if not issubclass(cls, kit.Policy):
        raise TypeError(f"Expected a RoboScope Kit Policy in {path}")
    kwargs = {"config_overrides": args.config_override}
    if args.unnorm_key is not None:
        kwargs["unnorm_key"] = args.unnorm_key
    if args.execute_horizon is not None:
        kwargs["execute_horizon"] = args.execute_horizon
    return cls(**kwargs)


def bind_loader(stack, args, jt, torch):
    """Apply the same weight loaders as the corresponding StarVLA simulation servers."""
    benchmark = POLICIES[args.benchmark][0]
    if benchmark != "calvin":
        from jittor_starvla.oft import policy_server

        stack.enter_context(policy_server(jt, torch, benchmark=benchmark, vlm=args.vlm))
        return
    from deployment.model_server import policy_wrapper
    from jittor_starvla.bench_models import build

    # The Kit supplies the checkpoint only at policy.load(context) time.
    original = policy_wrapper.PolicyServerWrapper

    def calvin(*, ckpt_path, device, use_bf16, unnorm_key, config_overrides):
        if str(device) != "cuda" or not use_bf16 or config_overrides or unnorm_key not in (None, "franka"):
            raise ValueError("Unexpected CALVIN policy options")
        with patch.object(policy_wrapper, "PolicyServerWrapper", original):
            return build(stack, jt, torch, benchmark=benchmark, checkpoint=ckpt_path, vlm=args.vlm)

    stack.enter_context(patch.object(policy_wrapper, "PolicyServerWrapper", calvin))


def single_observation(args, policy, kit, example):
    """Exercise the actual SDK types and upstream policy without a simulator session."""
    spec = kit.get_benchmark_spec("libero", "libero_goal")
    context = kit.SessionContext(session_id="local", checkpoint_path=str(args.checkpoint), benchmark=spec)
    capabilities = policy.load(context)
    kit.validate_policy_capabilities(spec, capabilities)
    observation = kit.Observation(episode_id="local", step=0, features={
        "images.primary": example["image"][0],
        "images.wrist": example["image"][1],
        "language.instruction": example["lang"],
    })
    chunk = policy.act(observation)
    kit.validate_action_chunk(chunk, spec)
    if chunk.actions.shape != (8, 7):
        raise ValueError(f"Expected a LIBERO action chunk of shape (8, 7), got {chunk.actions.shape}")
    return dict(backend=args.backend, benchmark=args.benchmark, policy=type(policy).__name__,
                source_commit=checkout.SHA, scope="one local Policy.act, no simulator",
                instruction=example["lang"], actions=chunk.actions.tolist())


def execute(args):
    checkout.validate(args.star)
    if not (args.vlm / "config.json").is_file():
        raise FileNotFoundError(f"Missing processor configuration in {args.vlm}")
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline")
    kit = load_sdk(args.sdk_root)
    if args.once:
        options = ["--backend", args.backend, "--source", str(args.star), "--checkpoint", str(args.checkpoint), "--vlm", str(args.vlm)]
        if args.primary:
            options.extend(["--primary", str(args.primary), "--wrist", str(args.wrist),
                            "--instruction", args.instruction])
        example = predict.observation(predict.options(options))
    from jittor_starvla.sim_eval.backend import activate

    jt, torch = activate(args)
    policy = load_policy(args, kit)
    with ExitStack() as stack:
        bind_loader(stack, args, jt, torch)
        if args.once:
            return single_observation(args, policy, kit, example)
        kit.run(policy)


def main(argv=None):
    args = options(argv)
    if args.dry_run:
        print(json.dumps(dict(benchmark=args.benchmark, backend=args.backend, policy=POLICIES[args.benchmark][1],
                              mode="one observation" if args.once else "Kit policy server",
                              vlm=str(args.vlm), source_commit=checkout.SHA), indent=2))
        return
    if not args.once and not os.getenv("ROBOSCOPE_INFERENCE_SOCKET"):
        raise ValueError("Use this command as roboscope eval --policy, or pass --once for a local LIBERO call")
    with redirect_stdout(sys.stderr):
        result = execute(args)
    if args.once:
        data = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x", encoding="utf-8") as file:
                print(data, file=file)
        print(data)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
