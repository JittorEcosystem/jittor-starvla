"""Fixed-input CPU checks for StarVLA's DiffusionPolicy and Qwen discrete diffusion action head."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import checkout, run_upstream_tests as runner

MODULE = "starVLA.model.framework.VM4A.DiffusionPolicy"
CONFIG = {
    "name": "DiffusionPolicy", "module": MODULE,
    "image_size": [32, 32], "image_keys": ["cam0_rgb", "cam1_rgb"],
    "horizon": 16, "n_obs_steps": 2, "n_action_steps": 8, "action_dim": 8, "state_dim": 8,
    "pretrained_backbone": False, "num_inference_steps": 2, "num_train_timesteps": 100,
    "down_dims": [32, 64, 128], "diffusion_step_embed_dim": 32, "n_groups": 8,
}
ATOL, RTOL = 1e-5, 1.3e-6


HEAD = "QwenDiscreteDiffusionHead"
HEAD_MODULE = "starVLA.model.modules.action_model.LayerwiseDiscreteDiffusion_ActionHeader"
HEAD_CONFIG = {
    "name": HEAD, "module": HEAD_MODULE,
    "qwenvl": {"num_vl_layers": 2, "vl_hidden_dim": 128},
    "action_model": {
        "state_dim": 7, "action_dim": 7, "future_action_window_size": 3,
        "action_horizon": 4, "representation": "bin", "num_bins": 256,
        "use_simple_max": True, "num_target_vision_tokens": 4, "max_seq_len": 64,
        "diffusion_model_cfg": {
            "dropout": 0.2, "final_dropout": True, "interleave_self_attention": True,
            "norm_type": "ada_norm", "positional_embeddings": "sinusoidal",
            "attention_head_dim": 64,
        },
    },
}


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--model", choices=("DiffusionPolicy", HEAD), required=True)
    cli.add_argument("--backend", choices=("pytorch", "jittor"), required=True)
    cli.add_argument("--report", type=Path, required=True, help="New JSON output file")
    cli.add_argument("--reference", type=Path, help="Compare to a successful PyTorch report")
    cli.add_argument("--source", type=Path, default=checkout.location())
    args = cli.parse_args(argv)
    if args.reference and args.backend != "jittor":
        cli.error("--reference is only used when running Jittor")
    for field in ("report", "reference", "source"):
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.expanduser().resolve())
    return args


def _feed(h, name, array):
    h.update(json.dumps([name, list(array.shape), str(array.dtype)]).encode())
    h.update(array.tobytes())


def fixture():
    rng = np.random.default_rng(202704)
    frames = rng.integers(256, size=(2, 2, 32, 32, 3), dtype=np.uint8)
    state = rng.uniform(-1, 1, (2, 8)).astype(np.float32)
    noise = rng.standard_normal((2, 1, 16, 8)).astype(np.float32)
    digest = hashlib.sha256()
    for name, array in (("frames", frames), ("state", state), ("noise", noise)):
        _feed(digest, name, array)
    return [{"image": [list(camera) for camera in frames], "state": state}], noise, digest.hexdigest()


def _value(name, shape):
    # A per-name seed avoids any reliance on backend registration order or global RNGs.
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    if len(shape) == 1 and name.endswith(".weight"):
        return np.ones(shape, np.float32)
    limit = float(np.prod(shape[1:])) ** -0.5 if len(shape) > 1 else 0.02
    return rng.uniform(-limit, limit, shape).astype(np.float32)


def fix_weights(torch, model, record, *, minimum=20_000_000):
    """Populate and read back the parameters used for inference, keeping the identity normalizer."""
    digest = hashlib.sha256()
    count = 0
    names = []
    with torch.no_grad():
        for name, parameter in sorted(model.named_parameters(), key=lambda pair: pair[0]):
            if name.startswith("normalizer.") or name.endswith("_dummy_variable"):
                continue
            if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
                raise RuntimeError(f"Expected FP32 CPU parameter: {name}")
            shape = tuple(parameter.shape)
            value = _value(name, shape)
            parameter.copy_(torch.from_numpy(value.copy()))
            loaded = parameter.detach().cpu().numpy()
            if loaded.shape != value.shape or not np.array_equal(loaded, value):
                raise RuntimeError(f"Failed to initialize {name}")
            _feed(digest, name, loaded)
            names.append(name)
            count += value.size
    if count < minimum or len(set(names)) != len(names):
        raise RuntimeError("Missing or duplicate inference parameters")
    record.update(weights_sha256=digest.hexdigest(), weight_tensors=len(names), parameters=count)


@contextmanager
def _bindings(torch, framework_module, backend):
    if backend != "jittor":
        yield
        return
    from jittor.models.resnet import BasicBlock, ResNet
    from diffusion_policy.model.vision import multi_image_obs_encoder as encoder
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy

    def backbone(*, weights):
        if weights is not None:
            raise ValueError("This fixed fixture requires untrained ResNet18")
        # A raw jt.Module is not an instance of the shim's torch.nn.Module. Use the
        # pinned frontend's own constructor bridge, retaining the native parameter names.
        frontend = torch.nn.Module._nn_frontend_owner
        resnet = frontend.adapt_class(ResNet)
        # StarVLA converts every ResNet18 BatchNorm to GroupNorm(channels // 16, channels).
        # Build those norms directly, including shortcuts in native Sequential containers.
        def norm_layer(channels):
            return torch.nn.GroupNorm(channels // 16, channels)

        return resnet(BasicBlock, [2, 2, 2, 2], norm_layer=norm_layer)

    # Jittor's torchvision Normalize is a callable, while StarVLA stores it in a Sequential.
    normalize = encoder.torchvision.transforms.Normalize

    class Normalize(torch.nn.Module):
        def __init__(self, mean, std):
            super().__init__()
            self.op = normalize(mean=mean, std=std)

        def forward(self, image):
            return self.op(image)

    def set_normalizer(policy, normalizer):
        # The frontend does not traverse dictionaries of nested ParameterDict modules.
        # Bind the actual StarVLA-created identity fields instead of round-tripping state_dict.
        policy.normalizer = normalizer

    local = SimpleNamespace(models=SimpleNamespace(resnet18=backbone), transforms=SimpleNamespace(Normalize=Normalize))
    with ExitStack() as stack:
        stack.enter_context(patch.object(framework_module, "torchvision", local))
        stack.enter_context(patch.object(encoder, "torchvision", local))
        stack.enter_context(patch.object(DiffusionUnetImagePolicy, "set_normalizer", set_normalizer))
        yield


@contextmanager
def fixed_noise(torch, noise):
    """Feed the same initial trajectory and DDPM variance, keeping upstream denoising intact."""
    from diffusion_policy.policy import diffusion_unet_image_policy as dp
    from diffusers.schedulers import scheduling_ddpm as ddpm

    draws = []

    def draw(size, *, device, dtype, generator=None, **kwargs):
        if tuple(size) != tuple(noise.shape[1:]) or len(draws) >= len(noise) or dtype != torch.float32:
            raise RuntimeError(f"Unexpected noise request: {size}, {dtype}")
        value = torch.from_numpy(noise[len(draws)].copy()).to(device=device, dtype=dtype)
        draws.append(tuple(size))
        return value

    class LocalTorch:
        randn = staticmethod(draw)

        def __getattr__(self, key):
            return getattr(torch, key)

    with patch.object(dp, "torch", LocalTorch()), patch.object(ddpm, "randn_tensor", draw):
        yield
    if len(draws) != len(noise):
        raise RuntimeError(f"Unexpected number of noise draws: {len(draws)}")


def compare(record, reference):
    if (reference.get("backend") != "pytorch" or not reference.get("native_tensor_verified")
            or reference.get("exit_code") != 0 or reference.get("phase") != "complete"):
        raise ValueError("Expected a complete native PyTorch report")
    for key in ("model", "source_commit", "config", "inputs_sha256", "weights_sha256", "parameters"):
        if record[key] != reference[key]:
            raise ValueError(f"Reference differs in {key}")
    if record["model"] != HEAD:
        return _compare_array(record, reference, "normalized_actions", (1, 8, 8))
    actions = _compare_array(record, reference, "normalized_actions", (1, 4, 7))
    logits = _compare_array(record, reference, "logits", (1, 4, 7, 256))
    return dict(actions=actions, logits=logits, passed=actions["passed"] and logits["passed"])


def _compare_array(record, reference, field, shape):
    outputs = [np.asarray(r[field], dtype=np.float64) for r in (record, reference)]
    if not all(v.shape == shape and np.isfinite(v).all() for v in outputs):
        raise ValueError(f"Invalid {field} in comparison")
    actual, expected = outputs
    delta = np.abs(actual - expected)
    ok = delta <= ATOL + RTOL * np.abs(expected)
    return dict(atol=ATOL, rtol=RTOL, values=delta.size, exact=int((delta == 0).sum()),
                within=int(ok.sum()), maximum=float(delta.max()), mean=float(delta.mean()), passed=bool(ok.all()))


def execute(args, record):
    checkout.validate(args.source)
    runner.prepare(args.source)
    record.update(phase="backend", source_verified=True)
    runner.activate(args.backend, args.source, record)
    import torch

    record["phase"] = "import"
    if args.model == HEAD:
        _discrete_head(torch, record)
    else:
        _diffusion_policy(torch, args.backend, record)
    if args.backend == "jittor":
        import jittor as jt

        record["fallback_delta"] = int(jt.core.backend_fallback_count()) - record["fallback_before"]
        if record["fallback_delta"] != 0:
            raise RuntimeError("Jittor backend fallback count increased")
    if args.reference:
        record["phase"] = "compare"
        record["comparison"] = compare(record, json.loads(args.reference.read_bytes()))
        if not record["comparison"]["passed"]:
            raise ValueError("Outputs outside FP32 tolerances")
    record.update(phase="complete", exit_code=0)


def _diffusion_policy(torch, backend, record):
    from omegaconf import OmegaConf
    from starVLA.model.framework.base_framework import build_framework

    module = importlib.import_module(MODULE)
    from diffusion_policy.policy import diffusion_unet_image_policy
    vendor = (Path(module.__file__).parent / "_dp_vendor").resolve()
    if not Path(diffusion_unet_image_policy.__file__).resolve().is_relative_to(vendor):
        raise RuntimeError("The pinned StarVLA vendor package was shadowed")
    examples, noise, record["inputs_sha256"] = fixture()
    record["phase"] = "build"
    with _bindings(torch, module, backend):
        model = build_framework(OmegaConf.create({"framework": CONFIG}))
    model.eval()
    policy = model._ema.averaged_model
    policy.eval()
    record["phase"] = "weights"
    fix_weights(torch, policy, record)
    record["phase"] = "predict_action"
    with fixed_noise(torch, noise):
        actions = model.predict_action(examples)["normalized_actions"]
    if actions.shape != (1, 8, 8) or actions.dtype != np.float32 or not np.all(np.isfinite(actions)):
        raise ValueError(f"Invalid action output {actions.shape}, {actions.dtype}")
    record["normalized_actions"] = actions.tolist()


def _discrete_head(torch, record):
    """Use the original action head with explicit synthetic VLM features and single-pass decoding."""
    from omegaconf import OmegaConf

    module = importlib.import_module(HEAD_MODULE)
    record["phase"] = "build"
    head = module.get_action_model(OmegaConf.create({"framework": HEAD_CONFIG}))
    head.eval()
    record["phase"] = "weights"
    fix_weights(torch, head, record, minimum=100_000)
    rng = np.random.default_rng(202704)
    features = rng.standard_normal((2, 1, 12, 128)).astype(np.float32)
    state = rng.uniform(-1, 1, size=(1, 7)).astype(np.float32)
    digest = hashlib.sha256()
    _feed(digest, "features", features)
    _feed(digest, "state", state)
    record["inputs_sha256"] = digest.hexdigest()
    layers = [torch.from_numpy(row) for row in features]
    proprio = torch.from_numpy(state)
    record["phase"] = "predict_action"
    with torch.no_grad():
        tokens = torch.full((1, 4, 7), head.mask_token_id, dtype=torch.long, device=proprio.device)
        logits = head._forward_logits(layers, tokens, head.state_encoder(proprio).unsqueeze(1), proprio.device)
        actions = head.predict_action(layers, state=proprio, use_simple_max=True)
    for key, tensor, shape in (("logits", logits, (1, 4, 7, 256)), ("normalized_actions", actions, (1, 4, 7))):
        values = tensor.detach().cpu().numpy()
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}: {values.shape}, {values.dtype}")
        record[key] = values.tolist()


def main(argv=None):
    args = parse_args(argv)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    record = dict(model=args.model, backend=args.backend, source_commit=checkout.SHA,
                  config=HEAD_CONFIG if args.model == HEAD else CONFIG,
                  fixture=("action head only, synthetic FP32 weights, two fixed VLM features, single-pass decode"
                           if args.model == HEAD else
                           "synthetic FP32 weights, two cameras, two time steps, fixed DDPM noise"),
                  phase="source", exit_code=1)
    with args.report.open("x", encoding="utf-8") as file:
        try:
            execute(args, record)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            json.dump(record, file, indent=2, allow_nan=False)
    print(f"{args.model} {args.backend}: {record['phase']} ({args.report})")
    return record["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
