"""Predict one LIBERO action chunk from the front and wrist cameras using Qwen3-OFT."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import checkout
else:
    import checkout
SAMPLE = ROOT / "examples" / "libero"
DEFAULT_POLICY = ROOT / "models/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt"
DEFAULT_VLM = ROOT / "models/Qwen3-VL-4B-Instruct"
INSTRUCTION = "pick up the chocolate pudding and place it in the basket"


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, default=checkout.location(),
                        help="Clean StarVLA checkout (STARVLA_DIR or .sources/starVLA)")
    parser.add_argument("--backend", choices=("jittor", "pytorch"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_POLICY, help="Local LIBERO 4-in-1 OFT .pt file")
    parser.add_argument("--vlm", type=Path, default=DEFAULT_VLM, help="Local Qwen3-VL-4B-Instruct processor directory")
    parser.add_argument("--primary", type=Path, help="Primary RGB image. Supply both cameras and the instruction.")
    parser.add_argument("--wrist", type=Path, help="Wrist RGB image")
    parser.add_argument("--instruction", help="Task description in English")
    parser.add_argument("--output", type=Path, help="Write an additional JSON file (must not already exist)")
    args = parser.parse_args(argv)
    if args.primary is None and args.wrist is None and args.instruction is None:
        args.primary, args.wrist = SAMPLE / "primary.png", SAMPLE / "wrist.png"
        args.instruction = INSTRUCTION
    if not (args.primary and args.wrist and args.instruction and args.instruction.strip()):
        parser.error("Pass --primary, --wrist and --instruction together, or omit all three for the demo")
    try:
        args.star = checkout.validate(args.source.expanduser())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.runtime = ROOT / ".runtime" / "predict" / args.backend
    args.checkpoint = args.checkpoint.expanduser().absolute()
    args.vlm = args.vlm.expanduser().absolute()
    args.primary = args.primary.expanduser()
    args.wrist = args.wrist.expanduser()
    if args.output:
        args.output = args.output.expanduser()
        if args.output.exists():
            parser.error(f"Choose a new --output path: {args.output}")
    folder = args.checkpoint.parent.parent
    for p in (args.primary, args.wrist, args.checkpoint, folder / "config.yaml",
              folder / "dataset_statistics.json", args.vlm / "config.json",
              args.vlm / "tokenizer.json", args.vlm / "preprocessor_config.json",
              args.vlm / ("chat_template.jinja" if (args.vlm / "chat_template.jinja").is_file() else "chat_template.json")):
        if not p.is_file():
            parser.error(f"Missing file: {p}. See README.md for model preparation.")
    if "Qwen3-VL" not in str(args.vlm):
        parser.error("The VLM directory name must include Qwen3-VL")
    return args


def observation(args):
    import numpy as np
    from PIL import Image

    views = []
    for path in (args.primary, args.wrist):
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            views.append(np.array(rgb))
    return {"image": views, "lang": args.instruction.strip()}


def predict(args):
    sys.path.insert(0, str(ROOT))
    os.environ["STARVLA_DIR"] = str(args.star)
    os.environ.pop("DEBUG", None)
    from jittor_starvla.sim_eval.backend import activate
    from jittor_starvla.oft import policy_server

    example = observation(args)
    jt, torch = activate(args)
    with policy_server(jt, torch, benchmark="LIBERO", vlm=args.vlm):
        from deployment.model_server.policy_wrapper import PolicyServerWrapper
        policy = PolicyServerWrapper(str(args.checkpoint), device="cuda", use_bf16=True)
        actions = policy.predict_action(
            examples=[example], unnorm_key="franka", do_sample=False, use_ddim=True, num_ddim_steps=10,
        )["actions"]
    if actions.shape != (1, 8, 7):
        raise ValueError(f"Expected a single LIBERO action chunk [1,8,7], received {actions.shape}")
    return {"backend": args.backend, "instruction": example["lang"], "actions": actions[0].tolist()}


def main():
    args = options()
    with redirect_stdout(sys.stderr):
        result = predict(args)
    data = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as out:
            print(data, file=out)
    print(data)


if __name__ == "__main__":
    main()
