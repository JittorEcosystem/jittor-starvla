"""Qwen3-VL BF16 inference on the Jittor CUDA backend."""
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

from .reductions import _ordered_norm128, _ordered_norm2560
from .vision_blocks import use_vision_blocks
from .warp import softmax
from ..qwenpi_training.language import _register_attention


def install(stack, core, jt, torch):
    """Match the math SDPA used by sim_eval.backend; scope changes to this model."""
    from ..sim_eval.mt50 import linear_lt

    def vision(q, k, v, **kwargs):
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
            scale = 0.125 ** 0.5
            q, k, v = q.float() * scale, k.float() * scale, v.float()
            logits = torch.matmul(q, k.transpose(-2, -1))
            return torch.matmul(softmax(torch, logits), v).to(torch.bfloat16)

    policy = SimpleNamespace(torch=torch, model=SimpleNamespace(jt=jt, backbone=core))
    stack.enter_context(use_vision_blocks(policy, vision))
    text = _register_attention(torch, softmax=softmax, max_length=1024)
    for block in core.visual.blocks:
        for module in (block.attn.proj, block.mlp.linear_fc2):
            stack.callback(setattr, module, "forward", module.forward)
            linear_lt(module)

    def norm(module, operation):
        stack.enter_context(patch.object(module, "forward", partial(operation, policy, module)))

    for block in core.language_model.layers:
        config = block.self_attn.config
        if config._attn_implementation != text:
            # Transformers exposes this as a property without a deleter.
            stack.callback(setattr, config, "_attn_implementation", config._attn_implementation)
            config._attn_implementation = text
        for module in (block.input_layernorm, block.post_attention_layernorm):
            norm(module, _ordered_norm2560)
        for module in (block.self_attn.q_norm, block.self_attn.k_norm):
            norm(module, _ordered_norm128)
    norm(core.language_model.norm, _ordered_norm2560)
