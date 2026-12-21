"""Opt-in inference operators for the Qwen3-VL OFT visual encoder on Jittor."""
from collections import ChainMap
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
from threading import RLock
from types import FunctionType, MethodType
from unittest.mock import patch

from ..vision_prefix import _layer_norm, _qkv_operator


class _Overlay:
    """One local attribute binding; other module attributes retain their behavior."""

    def __init__(self, base, **attrs):
        self._base = base
        self.__dict__.update(attrs)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _bind_globals(function, **changes):
    rebound = FunctionType(function.__code__, dict(function.__globals__, **changes),
                           function.__name__, function.__defaults__, function.__closure__)
    rebound.__kwdefaults__ = function.__kwdefaults__
    return rebound


def _attention_method(attn, enabled, sdpa):
    # Keep both the real Qwen forward (including its original Jittor rotary
    # binding) and the Hugging Face SDPA adapter. Localize the functional
    # kernel binding to this one instance instead of changing it for language.
    vision_forward = attn.forward.__func__
    registry = vision_forward.__globals__["ALL_ATTENTION_FUNCTIONS"]
    hf_sdpa = registry["sdpa"]
    torch = hf_sdpa.__globals__["torch"]
    functional = torch.nn.functional
    previous = functional.scaled_dot_product_attention

    def dispatch(q, k, v, **options):
        if (not enabled.get() or any(tuple(t.shape) != (1, 16, 256, 64) for t in (q, k, v))
                or options.get("attn_mask") is not None or options.get("dropout_p", 0)
                or options.get("is_causal") or options.get("scale") not in (None, 0.125)):
            return previous(q, k, v, **options)
        out = sdpa(q, k, v, **options)
        return out

    local_functional = _Overlay(functional, scaled_dot_product_attention=dispatch)
    local_torch = _Overlay(torch, nn=_Overlay(torch.nn, functional=local_functional))
    local_sdpa = _bind_globals(hf_sdpa, torch=local_torch)
    local_registry = ChainMap({"sdpa": local_sdpa}, registry)
    return MethodType(_bind_globals(vision_forward, ALL_ATTENTION_FUNCTIONS=local_registry), attn)


def _enter_module(policy, module, active, selected):
    from jittor._runtime.amp_context import torch_autocast_active

    original = module.forward
    jt = policy.model.jt

    @wraps(original)
    def forward(*args, **kwargs):
        x = args[0] if args else kwargs.get("hidden_states", kwargs.get("x"))
        eligible = (selected.get() and not module.training and jt.flags.no_grad
                    and torch_autocast_active() and jt.flags.amp_reg & jt.amp_flags.prefer_bfloat16
                    and isinstance(x, jt.Var) and tuple(x.shape) in ((256, 1024), (512, 1024), (768, 1024))
                    and str(x.dtype).split(".")[-1] == "bfloat16" and str(x.device).split(":")[0] == "cuda")
        token = active.set(bool(eligible))
        try:
            return original(*args, **kwargs)
        finally:
            active.reset(token)
    return forward


def _operator(policy, layer, name, active):
    original = layer.forward

    @wraps(original)
    def forward(*args, **kwargs):
        if not active.get() or len(args) != 1 or kwargs or layer.training:
            return original(*args, **kwargs)
        x = args[0]
        if name in ("norm1", "norm2", "norm"):
            out = _layer_norm(policy, layer, x)
        elif name == "act_fn":
            # Mergers use the original exact GELU with FP32 internal arithmetic.
            with policy.torch.autocast("cuda", enabled=False), policy.model.jt.flag_scope(amp_reg=0):
                out = original(x.float()).to(x.dtype)
        else:
            out = _qkv_operator()(x, layer.weight, layer.bias)
            if out is None:
                return original(*args, **kwargs)
        return out
    return forward


_lock = RLock()
_busy = set()


@contextmanager
def use_vision_blocks(policy, sdpa, count=24, mergers=True):
    """Bind the BF16 evaluation kernels only within this model's forward calls."""
    vis = policy.model.backbone.visual
    if not callable(sdpa) or len(vis.blocks) != 24 or not isinstance(count, int) or not 1 <= count <= 24:
        raise ValueError("Expected a callable SDPA and 1 to 24 Qwen3-VL visual blocks")
    selected = ContextVar("starvla_selected_vision", default=False)
    with ExitStack() as stack:
        with _lock:
            if vis in _busy:
                raise RuntimeError("The policy already has an active visual-operator context")
            _busy.add(vis)

        def release():
            with _lock:
                _busy.remove(vis)
        stack.callback(release)
        def install(key, module, *, block):
            names = (("norm1", "attn.qkv", "norm2", "mlp.linear_fc1") if block
                     else ("norm", "linear_fc1", "act_fn", "linear_fc2"))
            active = ContextVar(key, default=False)
            stack.enter_context(patch.object(module, "forward", _enter_module(policy, module, active, selected)))
            for name in names:
                layer = module.get_submodule(name)
                stack.enter_context(patch.object(layer, "forward", _operator(policy, layer, name, active)))
            if block:
                method = _attention_method(module.attn, active, sdpa)
                stack.enter_context(patch.object(module.attn, "forward", method))

        for i in range(count):
            install(f"vision.block{i}", vis.blocks[i], block=True)
        if mergers:
            for j, i in enumerate(vis.deepstack_visual_indexes):
                if i < count:
                    install(f"vision.deep{j}", vis.deepstack_merger_list[j], block=False)
            if count == len(vis.blocks):
                install("vision.merger", vis.merger, block=False)
        token = selected.set(True)
        stack.callback(selected.reset, token)
        yield
