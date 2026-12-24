"""Compare deterministic StarVLA MaskGIT inference on one three-view RoboTwin observation.

Run PyTorch first, then Jittor in its own environment with the same arguments and
output directory. Allow 10 GB for the initial head and reports. The backbone
comes from a Qwen2.5-VL-3B MT50 checkpoint. The head is untrained. Outputs are
normalized numerical test data and must not be sent to a robot.
"""

import argparse
from contextlib import ExitStack, nullcontext
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CONFIG = "starVLA/config/training/starvla_train_discrete_diffusion.yaml"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("pytorch", "jittor"), required=True)
    parser.add_argument(
        "--rtc", action="store_true", help="Also test real-time chunking with a five-step delay"
    )
    parser.add_argument(
        "--source", type=Path, help="Pinned StarVLA checkout (defaults to STARVLA_DIR or .sources/starVLA)"
    )
    parser.add_argument(
        "--vlm", type=Path, required=True, help="Qwen2.5-VL-3B-Instruct tokenizer and processor directory"
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local MT50 QwenPI_v3 .pt checkpoint")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="NPZ with image (3,224,224,3) uint8 RGB and scalar text lang",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Empty for PyTorch, reuse its directory for Jittor"
    )
    args = parser.parse_args(argv)
    if __package__:
        from . import checkout
    else:
        import checkout
    try:
        args.star = checkout.validate(args.source.expanduser() if args.source else checkout.location())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for key in ("input", "checkpoint", "vlm", "output"):
        setattr(args, key, getattr(args, key).expanduser().absolute())
    if not args.input.is_file() or not args.checkpoint.is_file() or not (args.vlm / "config.json").is_file():
        parser.error("Missing input, checkpoint or VLM config")
    if "Qwen2.5-VL" not in str(args.vlm):
        parser.error("StarVLA selects this model by the Qwen2.5-VL substring in the VLM path")
    args.runtime = args.output / "shim"
    if args.backend == "pytorch":
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            parser.error("Choose a new or empty output directory")
    else:
        for name in ("pytorch.json", "initial-head.pt", "pytorch-actions.npy"):
            if not (args.output / name).is_file():
                parser.error("Run PyTorch successfully in this output directory first")
        if (args.output / "jittor.json").exists() or (args.output / "jittor-actions.npy").exists():
            parser.error("The output directory already contains a Jittor run")
    return args


def state_digest(model, np, torch):
    """Check actual device values in chunks, including frozen parameters and buffers."""
    inventory = {}
    for name, value in sorted(model.state_dict().items()):
        h = hashlib.sha256()
        flat = value.detach().reshape(-1)
        size = int(flat.numel())
        chunk = 8 * 1024 * 1024
        for offset in range(0, size, chunk):
            x = flat[offset : offset + chunk]
            if x.dtype == torch.bfloat16:
                x = x.float()
            data = x.cpu().contiguous().numpy()
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite state at {name}")
            h.update(np.ascontiguousarray(data).view("uint8"))
        inventory[name] = dict(
            d=str(value.dtype).split(".")[-1], shape=list(value.shape), sha256=h.hexdigest(), n=size
        )
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(), len(inventory)


def bind_inference(model, jt, torch):
    from jittor_starvla.bench_models import _device_ranges
    from jittor_starvla.bench_models.actions import _terminal_silu
    from jittor_starvla.bench_models.vision_language import install_calvin
    from jittor_starvla import qwenpi_training as library
    from jittor_starvla.oft.ordered_norm import _HEADER, _LAUNCH
    from jittor_starvla.oft.warp import softmax
    from jittor_starvla.qwenpi_training.time_projection import install

    core = model.qwen_vl_interface.model.model
    _device_ranges(core, torch)
    install_calvin(core, jt, torch)
    head = model.action_model
    library.install_head_linears(head, torch)
    library.install_head_attention(head, torch, softmax=softmax, max_length=512)
    library.install_head_gelu(head, jt, torch)
    library.install_head_activations(head, jt, torch)
    install(head, jt, torch)
    _terminal_silu(head, jt, torch)
    ones = torch.ones((2048,), device="cuda", dtype=torch.float32)
    zeros = torch.zeros((2048,), device="cuda", dtype=torch.float32)

    def normalize(layer, x):
        if tuple(layer.normalized_shape) != (2048,) or x.dtype != torch.float32 or x.shape[-1] != 2048:
            raise ValueError("Expected the FP32 2048-channel DiT LayerNorm")
        weight = layer.weight if layer.weight is not None else ones
        bias = layer.bias if layer.bias is not None else zeros
        inputs = [v.contiguous() for v in (x, weight, bias)]
        return jt.code(
            x.shape, "float32", inputs, cuda_header=_HEADER, cuda_src=_LAUNCH, data={"eps": float(layer.eps)}
        )

    layers = [m for block in head.model.transformer_blocks for m in (block.norm1.norm, block.norm3)]
    for layer in [*layers, head.model.norm_out]:
        layer.forward = partial(normalize, layer)


def build(args, jt, torch):
    from transformers import AutoConfig, AutoImageProcessor, AutoProcessor, AutoTokenizer
    from transformers import Qwen2_5_VLForConditionalGeneration as VLM, Qwen2_5_VLProcessor
    from transformers.modeling_utils import no_init_weights
    from starVLA.model.framework.VLM4A.QwenDiscreteDiffusion import Qwen_DiscreteDiffusion
    from starVLA.model.framework.share_tools import apply_config_compat
    from omegaconf import OmegaConf

    class ImagesOnly(Qwen2_5_VLProcessor):
        @classmethod
        def _get_arguments_from_pretrained(cls, path, **kwargs):
            return [
                AutoImageProcessor.from_pretrained(path, use_fast=False, local_files_only=True),
                AutoTokenizer.from_pretrained(path, local_files_only=True),
            ]

        def check_argument_for_proper_class(self, name, value):
            if name == "video_processor" and value is None:
                return
            return super().check_argument_for_proper_class(name, value)

    def processor(path, **kwargs):
        return ImagesOnly.from_pretrained(path, local_files_only=True)

    def backbone(path, **kwargs):
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        config._attn_implementation = "sdpa"
        with no_init_weights():
            vlm = VLM(config).to(dtype=torch.bfloat16)
        state = torch.load(
            str(args.checkpoint), map_location="cpu", weights_only=True, **({} if jt else {"mmap": True})
        )
        prefix = "qwen_vl_interface.model."
        vlm.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
        )
        return vlm

    cfg = apply_config_compat(OmegaConf.load(str(args.star / CONFIG)))
    cfg.framework.qwenvl.base_vlm = str(args.vlm)
    cfg.framework.qwenvl.attn_implementation = "sdpa"
    with (
        patch.object(VLM, "from_pretrained", staticmethod(backbone)),
        patch.object(AutoProcessor, "from_pretrained", staticmethod(processor)),
    ):
        model = Qwen_DiscreteDiffusion(cfg)
    head = model.action_model
    if (
        len(head.model.transformer_blocks),
        head.num_inference_steps,
        head.num_bins,
        head.action_dim,
        head.action_horizon,
    ) != (36, 8, 256, 14, 16):
        raise ValueError("Expected the full Qwen2.5-VL-3B RoboTwin discrete diffusion configuration")
    initial = args.output / "initial-head.pt"
    if jt:
        head.load_state_dict(torch.load(str(initial), map_location="cpu", weights_only=True), strict=True)
    else:
        torch.save(head.state_dict(), initial)
    gc.collect()
    if jt and hasattr(jt, "gc"):
        jt.gc()
    model.requires_grad_(False)
    return model.to("cuda").eval()


def main(argv=None):
    args = parse_args(argv)
    import numpy as np

    with np.load(args.input, allow_pickle=False) as data:
        image, lang = data["image"], data["lang"].item()
    if (
        image.dtype != np.uint8
        or image.shape != (3, 224, 224, 3)
        or not isinstance(lang, str)
        or not lang.strip()
    ):
        raise ValueError("Expected three 224x224 RGB views and a nonempty text instruction")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        STARVLA_USE_DEEPSPEED="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    sys.path.insert(0, str(ROOT))
    from jittor_starvla.sim_eval.backend import activate, check

    jt, torch = activate(args)
    with ExitStack() as stack:
        if jt:
            before = int(jt.core.backend_fallback_count())
            from importlib import import_module
            from jittor_starvla.oft.processor import vision_support

            stack.enter_context(vision_support())
            lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
            stack.enter_context(patch.object(lt, "_CANDIDATES", 1))
        else:
            torch.manual_seed(42)
        model = build(args, jt, torch)
        if not all(
            str(p.device).startswith("cuda")
            and not p.requires_grad
            and isinstance(p, jt.Var if jt else torch.Tensor)
            for p in model.parameters()
        ):
            raise RuntimeError("Expected a frozen model on the selected CUDA backend")
        digest, count = state_digest(model, np, torch)
        info = dict(
            backend=args.backend,
            policy_trained=False,
            initial_head_seed=42,
            weight_sha256=digest,
            state_tensors=count,
            image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            language_sha256=hashlib.sha256(lang.encode()).hexdigest(),
            device_resident=True,
        )
        if jt:
            baseline = json.loads((args.output / "pytorch.json").read_text(encoding="utf-8"))
            if bool(baseline.get("rtc_rounds")) != args.rtc:
                raise ValueError("Both runs must use the same --rtc option")
            for name in ("weight_sha256", "image_sha256", "language_sha256"):
                if info[name] != baseline[name]:
                    raise RuntimeError(f"Reference differs at {name}")
            bind_inference(model, jt, torch)
        check(jt, torch)
        head = model.action_model
        predict = head.predict_action
        logits = head._forward_logits
        rounds = 0

        def widened(hidden, state=None, **kwargs):
            # Both backends widen the BF16 vision-language features at the FP32 DiT boundary.
            with jt.flag_scope(no_fuse=1) if jt else nullcontext():
                return predict(
                    [x.float() for x in hidden], None if state is None else state.float(), **kwargs
                )

        def counted(*a, **kw):
            nonlocal rounds
            result = logits(*a, **kw)
            rounds += 1
            return result

        with patch.object(head, "predict_action", widened), patch.object(head, "_forward_logits", counted):
            out = model.predict_action(
                examples=[dict(image=list(image), lang=lang)],
                choice_temperature=0.0,
                decode_temperature=0.0,
                use_simple_max=False,
            )
        actions = np.asarray(out["normalized_actions"])
        check(jt, torch)
        if (
            rounds != 8
            or actions.shape != (1, 16, 14)
            or actions.dtype != np.float32
            or not np.isfinite(actions).all()
        ):
            raise RuntimeError("Incomplete MaskGIT decode or invalid FP32 action block")
        info.update(rounds=rounds, shape=list(actions.shape), finite=True)
        if args.rtc:
            # The pinned decoder indexes its known prefix starting at position zero.
            # Supply the eleven unexecuted actions after consuming five.
            previous = np.zeros_like(actions)
            previous[:, :11] = actions[:, 5:]
            predict = head.predict_action_realtime
            rounds = 0
            with (
                patch.object(head, "predict_action_realtime", widened),
                patch.object(head, "_forward_logits", counted),
            ):
                result = model.predict_action_realtime(
                    examples=[dict(image=list(image), lang=lang)],
                    prev_action_chunk_normalized=previous,
                    inference_delay=5,
                    execution_horizon=5,
                    choice_temperature=0.0,
                    decode_temperature=0.0,
                )
            rtc = np.asarray(result["normalized_actions"])
            check(jt, torch)
            if (
                rounds != 2
                or rtc.shape != actions.shape
                or rtc.dtype != actions.dtype
                or not np.isfinite(rtc).all()
            ):
                raise RuntimeError("Bad RTC decode with five new positions")
            if not np.array_equal(rtc[:, :11], previous[:, :11]):
                raise RuntimeError("RTC changed the unexecuted prefix")
            info.update(rtc_rounds=rounds, prefix_preserved=True)
            if jt:
                reference = np.load(args.output / "pytorch-rtc.npy", allow_pickle=False)
                if (
                    reference.shape != rtc.shape
                    or reference.dtype != rtc.dtype
                    or not np.isfinite(reference).all()
                ):
                    raise ValueError("Invalid PyTorch RTC reference")
                info.update(rtc_changed=int(np.count_nonzero(rtc != reference)), rtc_total=int(rtc.size))
            np.save(args.output / (args.backend + "-rtc.npy"), rtc, allow_pickle=False)
        passed = True
        if jt:
            jt.sync_all()
            delta = int(jt.core.backend_fallback_count()) - before
            ref = np.load(args.output / "pytorch-actions.npy", allow_pickle=False)
            if ref.shape != actions.shape or ref.dtype != actions.dtype or not np.isfinite(ref).all():
                raise ValueError("Invalid PyTorch reference")
            # Decoded bin centers are exactly representable, so require equality.
            changed = int(np.count_nonzero(actions != ref))
            passed = changed == 0 and delta == 0 and info.get("rtc_changed", 0) == 0
            info.update(
                fallback_delta=delta,
                changed=changed,
                total=int(ref.size),
                max_abs=float(np.max(np.abs(actions - ref))),
                aligned=passed,
            )
        np.save(args.output / (args.backend + "-actions.npy"), actions, allow_pickle=False)
        result = json.dumps(info, indent=2, allow_nan=False)
        (args.output / (args.backend + ".json")).write_text(result + "\n", encoding="utf-8")
        print(result)
        return 0 if passed else 3


if __name__ == "__main__":
    sys.exit(main())
