"""Model-local bindings for Qwen3-VL last-layer training."""
from functools import partial, wraps


def _oft(action, jt, torch):
    from ..action_head import install

    install(action, jt, torch)
    # The ordered OFT kernels require a frozen prefix. Keep fc2 on the tape.
    def frozen(op, x):
        if x.requires_grad:
            raise RuntimeError("The frozen OFT prefix received a differentiable input")
        with jt.no_grad(), torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
            return op(x)

    for _, layer in action.model.named_modules():
        if layer is not action.model.fc2 and isinstance(layer, (torch.nn.LayerNorm, torch.nn.Linear)):
            layer.forward = partial(frozen, layer.forward)


def _gr00t(action, jt, torch):
    from .attention import install_head_attention
    from .frozen_vision import visual_norm_768
    from .gelu import install_head_gelu
    from .linear import fixed_linear
    from .time_projection import install

    install(action, jt, torch)
    install_head_attention(action, torch, max_length=512)
    install_head_gelu(action, jt, torch)
    for _, layer in action.named_modules():
        if isinstance(layer, torch.nn.Linear) and layer.bias is not None and min(layer.weight.shape) > 1:
            # QwenPI's special key bias gradient is specific to its 1024-wide head.
            layer.forward = partial(fixed_linear, torch, layer, key_bias=False)

    ones = torch.ones((768,), device="cuda", dtype=torch.float32)
    zeros = torch.zeros_like(ones)

    def norm(layer, x):
        weight = ones if layer.weight is None else layer.weight
        bias = zeros if layer.bias is None else layer.bias
        return visual_norm_768(x.reshape(-1, 768), weight, bias, layer.eps, jt).reshape(*x.shape)

    for block in action.model.transformer_blocks:
        for layer in (block.norm1.norm, block.norm3):
            if tuple(layer.normalized_shape) != (768,):
                raise ValueError("Expected the 768-channel GR00T DiT-B head")
            layer.forward = partial(norm, layer)


def prepare(model, kind, jt, torch):
    """Configure a freshly loaded CUDA model before wrapping its trainable layers in DDP."""
    interface = model.qwen_vl_interface
    core = interface.model.model
    last = core.language_model.norm
    if kind == "vlm":
        head = None
    elif kind == "oft":
        head = model.action_model.model.fc2
    elif kind == "gr00t":
        head = model.action_model.action_decoder.layer2
    else:
        raise ValueError(f"Unknown training path {kind!r}")

    model.requires_grad_(False)
    last.float()
    last.weight.requires_grad_(True)
    if head is not None:
        head.float()
        head.weight.requires_grad_(True)
        head.bias.requires_grad_(True)
    model.train()
    if jt is not None:
        from ..bench_models import _device_ranges
        from ..bench_models.vision_language import install_qwen3

        def isolated(fn):
            @wraps(fn)
            def forward(*args, **kwargs):
                with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
                    return fn(*args, **kwargs)
            return forward

        _device_ranges(core, torch)
        install_qwen3(core, jt, torch, navigation=False)
        if head is not None:
            interface.build_qwenvl_inputs = isolated(interface.build_qwenvl_inputs)
        if kind == "oft":
            _oft(model.action_model, jt, torch)
        if kind == "gr00t":
            core.visual.forward = isolated(core.visual.forward)
            model.action_model.forward = isolated(model.action_model.forward)
            model.action_model.predict_action = isolated(model.action_model.predict_action)
            _gr00t(model.action_model, jt, torch)

    if kind == "gr00t":
        # Upstream evaluation passes the prediction directly to NumPy.
        predict = model.action_model.predict_action

        @wraps(predict)
        def predict_fp32(*args, **kwargs):
            return predict(*args, **kwargs).float()

        model.action_model.predict_action = predict_fp32
    return last, head


def shared_clip(parameters, max_norm):
    """Apply one clipping factor on both ranks after DDP has synchronized gradients."""
    import torch
    from jittor.compat.torch.installers.nn.norm_utils import _clip_grads_with_norm_, _get_total_norm

    active = [p for p in parameters if p.grad is not None]
    with torch.no_grad():
        norm = _get_total_norm([p.grad for p in active], 2.0).reshape(1).clone()
        torch.distributed.broadcast(norm, src=0)
        _clip_grads_with_norm_(active, max_norm, norm[0])
        return norm[0]
