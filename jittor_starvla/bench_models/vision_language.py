"""Jittor inference bindings for Qwen2.5-VL and Qwen3-VL."""
from functools import partial, wraps
from importlib import import_module
import math
from types import SimpleNamespace
from unittest.mock import patch

from ..oft import backbone
from ..oft.ordered_norm import ordered_norm
from ..oft.reductions import _ordered_norm128, _ordered_norm2560
from ..oft.warp import softmax
from ..qwenpi_training.language import _register_attention
from ..qwenpi_training.vision import _gelu, _install_attention
from ..sim_eval.mt50 import linear_lt, ordered_rms
from ..vision_prefix import _layer_norm


def install_calvin(core, jt, torch):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

    if len(core.visual.blocks) != 32 or len(core.language_model.layers) != 36:
        raise ValueError("Expected the CALVIN Qwen2.5-VL-3B backbone")
    for block in core.visual.blocks:
        for norm in (block.norm1, block.norm2):
            ordered_rms(norm, jt, torch)
        _install_attention(block.attn, jt, torch, apply_rotary_pos_emb_vision)
        linear_lt(block.attn.proj)
        linear_lt(block.mlp.down_proj)
    merger = core.visual.merger
    ordered_rms(merger.ln_q, jt, torch)
    linear_lt(merger.mlp[0])
    linear_lt(merger.mlp[2])
    merger.mlp[1].forward = partial(_gelu, "none", jt, torch)
    key = _register_attention(torch)
    for block in core.language_model.layers:
        attn = block.self_attn
        attn.config._attn_implementation = key
        for norm in (block.input_layernorm, block.post_attention_layernorm):
            ordered_rms(norm, jt, torch)
        for layer in (attn.q_proj, attn.k_proj, attn.v_proj):
            linear_lt(layer)
    ordered_rms(core.language_model.norm, jt, torch)


def _math_attention(jt, torch):
    """Use FP32 math for vision, causal prefill and one-token cached decoding."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    def attention(module, q, k, v, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kwargs):
        length, width = int(q.shape[-2]), int(k.shape[-2])
        causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
        if dropout or length not in (1, width) or attention_mask is not None or not 1 <= width <= 512:
            return sdpa_attention_forward(module, q, k, v, attention_mask, dropout=dropout,
                                          scaling=scaling, is_causal=is_causal, **kwargs)
        scale = math.sqrt(float(scaling if scaling is not None else q.shape[-1] ** -0.5))
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
            repeats = module.num_key_value_groups
            qf = q.float() * scale
            kf = repeat_kv(k.float() * scale, repeats)
            vf = repeat_kv(v.float(), repeats)
            logits = torch.matmul(qf, kf.transpose(-2, -1))
            if causal and length > 1:
                mask = torch.ones((length, width), device=q.device, dtype=torch.bool).triu(1)
                logits = logits.masked_fill(mask, float("-inf"))
            result = torch.matmul(softmax(torch, logits), vf).to(q.dtype)
        return result.transpose(1, 2).contiguous(), None

    key = "starvla_flow_q3_math"
    ALL_ATTENTION_FUNCTIONS.register(key, attention)
    return key


def install_qwen3(core, jt, torch, *, navigation):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

    if (len(core.visual.blocks), len(core.language_model.layers), core.config.text_config.hidden_size) != (24, 36, 2560):
        raise ValueError("Expected the Qwen3-VL-4B backbone")
    policy = SimpleNamespace(torch=torch, model=SimpleNamespace(jt=jt, backbone=core))
    backbone.install(core, jt, torch)
    key = _math_attention(jt, torch)

    def norm(layer, x):
        y = _layer_norm(policy, layer, x)
        # VLN calls generate directly. RoboCasa encodes views under CUDA autocast.
        return y.to(x.dtype) if navigation else y

    for block in core.visual.blocks:
        for layer in (block.norm1, block.norm2):
            layer.forward = partial(norm, layer)
        if navigation:
            block.attn.config._attn_implementation = key
        else:
            _install_attention(block.attn, jt, torch, apply_rotary_pos_emb_vision)
        for layer in (block.attn.qkv, block.attn.proj, block.mlp.linear_fc1, block.mlp.linear_fc2):
            linear_lt(layer)
    for merger in [core.visual.merger, *core.visual.deepstack_merger_list]:
        merger.norm.forward = partial(norm, merger.norm)
        linear_lt(merger.linear_fc1)
        linear_lt(merger.linear_fc2)
        merger.act_fn.forward = partial(_gelu, "none", jt, torch)
    for block in core.language_model.layers:
        block.self_attn.config._attn_implementation = key
        for layer in (block.self_attn.q_norm, block.self_attn.k_norm):
            layer.forward = partial(_ordered_norm128, policy, layer)
        for layer in (block.input_layernorm, block.post_attention_layernorm):
            layer.forward = partial(_ordered_norm2560, policy, layer)
    last = core.language_model.norm
    last.forward = partial(_ordered_norm2560, policy, last)


def install_projectors(model, jt, torch):
    """RoboCasa uses one 2560-wide affine normalization per language representation."""
    def normalize(layer, x):
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
            params = SimpleNamespace(weight=layer.weight.float(), bias=layer.bias.float(),
                                     normalized_shape=layer.normalized_shape, eps=layer.eps)
            return ordered_norm(jt, params, x.float())

    for project in model.project_layers:
        project[0].forward = partial(normalize, project[0])
        linear_lt(project[1])


def install_decode(model, jt, torch):
    """Keep the one-token VLN projections on the BF16 matrix product path."""
    lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")

    def project(layer):
        original = layer.forward

        @wraps(original)
        def forward(x):
            if (layer.bias is not None or len(x.shape) != 3 or tuple(x.shape[:2]) != (1, 1)
                    or x.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16):
                return original(x)
            cout, cin = map(int, layer.weight.shape)
            with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1), \
                    patch.object(lt, "_CANDIDATES", 1):
                return lt.lt_linear_gemm_cuda("fwd", x.contiguous(), layer.weight, 1, cin, cout)

        layer.forward = forward

    for block in model.model.language_model.layers:
        attn, mlp = block.self_attn, block.mlp
        for layer in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            project(layer)
    project(model.lm_head)
