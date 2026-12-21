"""Local compatibility for the Qwen2.5-VL MT50 model; leave upstream code intact."""

from functools import wraps, partial
import json
import math
from unittest.mock import patch


def position_scope(core, jt, torch):
    position = core.get_rope_index
    arange = torch.arange

    @wraps(position)
    def fixed(input_ids, *a, **kw):
        def device_range(*args, **kwargs):
            kwargs.setdefault("device", input_ids.device)
            return arange(*args, **kwargs)

        with jt.flag_scope(lazy_execution=0), patch.object(torch, "arange", device_range):
            return position(input_ids, *a, **kw)

    core.get_rope_index = fixed


def install(model, jt, torch):
    from jittor_starvla.qwenpi_training.vision import _install_attention
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

    core = model.qwen_vl_interface.model.model
    if (
        type(model).__name__ != "Qwen_PI_v3"
        or len(core.visual.blocks) != 32
        or len(core.language_model.layers) != 36
        or len(model.project_layers) != 36
        or model.action_model.action_dim != 4
        or model.action_model.action_horizon != 8
        or model.training
    ):
        raise ValueError("Expected the MT50 QwenPI_v3 3B inference architecture")
    position_scope(core, jt, torch)
    for block in core.visual.blocks:
        for norm in (block.norm1, block.norm2):
            ordered_rms(norm, jt, torch)
        _install_attention(block.attn, jt, torch, apply_rotary_pos_emb_vision)

        linear_lt(block.mlp.down_proj)
    from jittor_starvla.qwenpi_training.vision import _gelu
    from jittor_starvla.qwenpi_training.language import _register_attention

    merger = core.visual.merger
    ordered_rms(merger.ln_q, jt, torch)
    linear_lt(merger.mlp[0])
    linear_lt(merger.mlp[2])
    merger.mlp[1].forward = partial(_gelu, "none", jt, torch)
    key = _register_attention(torch)
    for block in core.language_model.layers:
        ordered_rms(block.input_layernorm, jt, torch)
        ordered_rms(block.post_attention_layernorm, jt, torch)
        block.self_attn.config._attn_implementation = key
        for proj in (block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj):
            linear_lt(proj)
    for proj in model.project_layers:
        linear_lt(proj[1])
    ordered_rms(core.language_model.norm, jt, torch)
    norm_proj(model, jt, torch)
    head_fp32(model, jt, torch)


def linear_lt(layer):
    from jittor_starvla.vision_prefix import _qkv_operator

    op = _qkv_operator()
    original = layer.forward

    @wraps(original)
    def forward(x):
        data = x.to(layer.weight.dtype).reshape(-1, x.shape[-1]).contiguous()
        y = op(data, layer.weight, layer.bias)
        if y is None:
            return original(x)
        return y.reshape(*x.shape[:-1], layer.weight.shape[0])

    layer.forward = forward


def ordered_rms(norm, jt, torch):
    from jittor_starvla.qwenpi_training.language import _reduce_lanes

    original = norm.forward

    @wraps(original)
    def forward(x):
        width = x.shape[-1]
        if width not in (1280, 2048):
            return original(x)
        with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
            wide = x.float()
            parts = (wide * wide).reshape(*x.shape[:-1], width // 128, 32, 4)
            total = parts[..., 0, :, :]
            for i in range(1, width // 128):
                total = total + parts[..., i, :, :]
            lanes = ((total[..., 0] + total[..., 1]) + total[..., 2]) + total[..., 3]
            mean = _reduce_lanes(lanes) * (1.0 / width)
            inv = (mean + norm.variance_epsilon).rsqrt()
            return norm.weight * (wide * inv).to(x.dtype)

    norm.forward = forward


def norm2048(layer, jt, torch, x):
    from jittor_starvla.qwenpi_training.norm import _fp32, _combine, _fma

    if tuple(layer.normalized_shape) != (2048,):
        raise ValueError(layer.normalized_shape)
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
        wide = x.float()
        rows = math.prod(x.shape[:-1])
        parts = wide.reshape(rows, 4, 128, 4)
        mean = jt.zeros((rows, 128), dtype="float32")
        m2 = jt.zeros_like(mean)
        for i in range(16):
            val = parts[:, i // 4, :, i % 4]
            delta = val - mean
            mean = _fma(delta, _fp32(1 / (i + 1)), mean)
            m2 = _fma(delta, val - mean, m2)
        count = 16.0
        for half in (16, 8, 4, 2, 1, 2, 1):
            if mean.shape[-1] == 128:
                mean, m2 = mean.reshape(rows, 4, 32), m2.reshape(rows, 4, 32)
            if mean.shape[-1] == 1:
                mean, m2 = mean.reshape(rows, 4), m2.reshape(rows, 4)
            mean, m2 = _combine(mean, m2, count, half)
            count *= 2
        shape = (*x.shape[:-1], 1)
        inv = (m2.reshape(shape) / 2048.0 + float(layer.eps)).rsqrt()
        return _fma(layer.weight.float(), (wide - mean.reshape(shape)) * inv, layer.bias.float())


def norm_proj(model, jt, torch):
    for proj in model.project_layers:
        layer = proj[0]
        layer.forward = partial(norm2048, layer, jt, torch)


def install_unapply(wrapper, jt):
    """Preserve FP32 rounding boundaries in MT50's original min/max transform."""
    processor = wrapper.get_norm_processor()
    original = processor.unapply_actions
    if getattr(original, "_mt50_unfused", False):
        return

    @wraps(original)
    def unapply_actions(*args, **kwargs):
        with jt.flag_scope(no_fuse=1):
            return original(*args, **kwargs)

    unapply_actions._mt50_unfused = True
    processor.unapply_actions = unapply_actions


def build(opt, jt, torch):
    from deployment.model_server.policy_wrapper import PolicyServerWrapper
    from starVLA.model.framework import base_framework
    from starVLA.model.framework.VLM4A.QwenPI_v3 import Qwen_PI_v3
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration
    from transformers.modeling_utils import no_init_weights

    def from_config(path, **kwargs):
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        config._attn_implementation = kwargs["attn_implementation"]
        if config.text_config.num_hidden_layers != 36:
            raise ValueError("Only validated for Qwen2.5-VL-3B")
        with no_init_weights():
            return Qwen2_5_VLForConditionalGeneration(config).to(dtype=torch.bfloat16)

    if not opt.ckpt.is_file() or opt.ckpt.stat().st_size != 9360825044:
        raise ValueError("Expected complete MT50 LA checkpoint")
    print("Constructing StarVLA framework and loading strict state dict", flush=True)
    # Load this model directly, avoiding optional imports for other robot families.
    with patch.object(Qwen2_5_VLForConditionalGeneration, "from_pretrained", staticmethod(from_config)), \
            patch.object(base_framework, "build_framework", lambda cfg: Qwen_PI_v3(cfg)):
        wrapper = PolicyServerWrapper(
            str(opt.ckpt),
            device="cuda",
            use_bf16=True,
            config_overrides=[f"framework.qwenvl.base_vlm={json.dumps(str(opt.vlm), ensure_ascii=False)}"],
        )
    model = wrapper._framework
    params = list(model.parameters())
    if not params or not all(isinstance(p, jt.Var if jt else torch.Tensor) for p in params):
        raise TypeError("Incorrect parameter backend")
    if model.training or wrapper.metadata["action_chunk_size"] != 8:
        raise ValueError("Expected MT50 evaluation mode, horizon=8")
    if jt is None:
        # The upstream framework converts the denoised actions to NumPy.
        predict = model.action_model.predict_action
        model.action_model.predict_action = lambda *a, **kw: predict(*a, **kw).float()
    print("Loaded", type(model).__name__, len(params), "tensors", wrapper.metadata, flush=True)
    return wrapper


def head_fp32(model, jt, torch):
    from jittor_starvla import qwenpi_training as library
    from jittor_starvla.qwenpi_training.time_projection import install as time_proj

    head = model.action_model
    library.install_head_linears(head, torch)
    library.install_head_attention(head, torch)
    library.install_head_norm(head, jt, torch)
    library.install_head_gelu(head, jt, torch)
    library.install_head_activations(head, jt, torch)
    time_proj(head, jt, torch)
    original = head.predict_action

    def predict(*a, **kw):
        with jt.flag_scope(no_fuse=1):
            return original(*a, **kw)

    head.predict_action = predict
