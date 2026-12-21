"""BEHAVIOR QwenDual model and the R1Pro client contract."""
from functools import partial
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np


def bind_source(loading, torch, dino):
    """Use the local DINOv2 source. The policy checkpoint includes its weights."""
    if dino is None:
        raise ValueError("BEHAVIOR requires --dino pointing to the local DINOv2 source tree")
    root = Path(dino).expanduser().resolve()
    for entry in ("hubconf.py", "dinov2/hub/backbones.py"):
        if not (root / entry).is_file():
            raise FileNotFoundError(f"Missing DINOv2 source: {root / entry}")
    loading.enter_context(patch.object(sys, "path", [str(root), *sys.path]))
    loading.enter_context(patch.dict(os.environ, {"XFORMERS_DISABLED": "1"}))
    from dinov2.hub import backbones

    if Path(backbones.__file__).resolve() != (root / "dinov2/hub/backbones.py").resolve():
        raise ImportError(f"Another DINOv2 package was loaded from {backbones.__file__}")

    def local(repo, name, *args, **kwargs):
        if name != "dinov2_vits14":
            raise ValueError(f"Unexpected DINOv2 architecture: {name}")
        return backbones.dinov2_vits14(pretrained=False)

    if hasattr(torch, "hub"):
        loading.enter_context(patch.object(torch.hub, "load", local, create=True))
    else:
        loading.enter_context(patch.object(torch, "hub", types.SimpleNamespace(load=local), create=True))


class BehaviorPolicy:
    """Server-side counterpart of the stock BEHAVIOR M1Inference client (fcb0075)."""

    def __init__(self, model, cfg, stats):
        config = cfg["framework"]
        head = config["action_model"]
        if (config["name"], head["action_horizon"], head["action_dim"], head["state_dim"]) != ("QwenDual", 50, 23, 44):
            raise ValueError("Expected the BEHAVIOR QwenDual 50 x 23 checkpoint with 44 state values")
        if set(stats) != {"R1Pro"}:
            raise ValueError("Expected R1Pro statistics")
        action = stats["R1Pro"]["action"]
        self.mask = np.asarray(action["mask"], dtype=bool)
        self.high, self.low = np.asarray(action["max"]), np.asarray(action["min"])
        for x in (self.mask, self.high, self.low):
            if x.shape != (23,) or not np.isfinite(x).all():
                raise ValueError("Invalid R1Pro action statistics")
        if (self.high < self.low).any() or np.flatnonzero(~self.mask).tolist() != [14, 22]:
            raise ValueError("Unexpected R1Pro ranges or gripper mask")
        self._framework = model
        self.metadata = self.get_server_metadata()

    def get_server_metadata(self):
        return {"available_unnorm_keys": ["R1Pro"], "action_chunk_size": 50}

    def predict_action(self, examples, unnorm_key="R1Pro", **kwargs):
        if unnorm_key != "R1Pro":
            raise ValueError("Unexpected robot")
        if not examples:
            raise ValueError("Expected at least one BEHAVIOR observation")
        for ex in examples:
            if len(ex["image"]) != 1 or len(ex["wrist_views"]) != 2 or np.shape(ex["state"]) != (1, 44):
                raise ValueError("Expected one head view, two wrist views, and R1Pro joint sin/cos")
        result = self._framework.predict_action(examples=examples, **kwargs)
        raw = np.asarray(result["normalized_actions"])
        if raw.shape != (len(examples), 50, 23) or not np.isfinite(raw).all():
            raise ValueError("Invalid BEHAVIOR output")
        # Match M1Inference.unnormalize_actions in model2behavior_interface.py.
        # The existing _PhysicalActions client treats this as already denormalized.
        norm = np.clip(raw, -1, 1)
        physical = np.where(self.mask, 0.5 * (norm + 1) * (self.high - self.low) + self.low, norm)
        return dict(result, actions=physical)


def bind_dino(body, torch, jt):
    """Retain the DINOv2 fractional sampling grid when interpolating positions."""
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.frontend import tensor_frontend
    from .dino_ops import resize_fma
    original = body.interpolate_pos_encoding.__func__
    native = original.__globals__["nn"].functional.interpolate

    def resize(image, *args, **kwargs):
        sf = kwargs.get("scale_factor")
        if kwargs.get("mode") != "bicubic" or kwargs.get("antialias") or sf is None:
            return native(image, *args, **kwargs)
        if args or kwargs.get("align_corners") or kwargs.get("recompute_scale_factor"):
            raise ValueError("Unexpected DINOv2 sampling configuration")
        sx, sy = sf
        n, c, h, w = image.shape
        shape = (n, c, int(h * sx), int(w * sy))
        # Replacing scale_factor by size alone would remove interpolate_offset.
        backend = get_install_context(jt).target_namespace
        with tensor_frontend(backend.Var, device=image.device), jt.flag_scope(amp_reg=0):
            return resize_fma(jt, image, shape, sx, sy)

    # The function's local globals are isolated from all other models.
    nn = types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=resize))
    fn = types.FunctionType(original.__code__, dict(original.__globals__, nn=nn),
                            original.__name__, original.__defaults__, original.__closure__)
    body.interpolate_pos_encoding = types.MethodType(fn, body)


def install_behavior(stack, model, jt, torch):
    from ..oft import alignment, backbone
    from ..oft.warp import softmax
    from ..sim_eval.mt50 import linear_lt
    from .dino_ops import layernorm

    core = model.qwen_vl_interface.model.model
    backbone.install(core, jt, torch)
    alignment.install(stack, core, jt, torch)
    encoder = model.dino_encoder
    bind_dino(encoder.body, torch, jt)
    prepare = encoder.prepare_dino_input

    def prepare_views(views):
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
            return prepare(views)

    def vision(q, k, v, **kwargs):
        if (q.shape[-1] != 64 or kwargs.get("attn_mask") is not None
                or kwargs.get("dropout_p") or kwargs.get("is_causal")):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
            scale = 0.125 ** 0.5
            q, k, v = q.float() * scale, k.float() * scale, v.float()
            logits = torch.matmul(q, k.transpose(-2, -1))
            return torch.matmul(softmax(torch, logits), v).to(torch.bfloat16)

    # The normalized images are FP32. Keep input and convolution weights in
    # matching dtypes when dispatching the patch projection to cuDNN.
    encoder.prepare_dino_input = prepare_views
    projection = encoder.body.patch_embed.proj
    conv = projection.forward

    def patch_proj(image):
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
            return conv(image.to(dtype=projection.weight.dtype))

    projection.forward = patch_proj
    for block in encoder.body.blocks:
        attn = block.attn
        src = next(c.forward for c in type(attn).__mro__ if c.__name__ == "Attention")
        if attn.training or attn.num_heads != 6:
            raise ValueError("Expected the DINOv2-S/14 evaluation model")
        # Use the upstream SDPA implementation without the optional xFormers route.
        nn = types.SimpleNamespace(functional=types.SimpleNamespace(scaled_dot_product_attention=vision))
        forward = types.FunctionType(src.__code__, dict(src.__globals__, nn=nn),
                                     src.__name__, src.__defaults__, src.__closure__)
        forward.__kwdefaults__ = src.__kwdefaults__
        attn.forward = types.MethodType(forward, attn)
        for layer in (attn.qkv, attn.proj, block.mlp.fc1, block.mlp.fc2):
            linear_lt(layer)

        def promote(x, fn=block.mlp.act.forward):
            with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
                return fn(x.float()).to(x.dtype)

        block.mlp.act.forward = promote
        for norm in (block.norm1, block.norm2):
            norm.forward = partial(layernorm, jt, torch, norm)
    last = encoder.body.norm
    last.forward = partial(layernorm, jt, torch, last)
    linear_lt(model.dino_pro)
