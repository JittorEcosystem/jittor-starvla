"""Instance-local Qwen3-VL inference operators for the Jittor backend."""
import inspect
from types import FunctionType, MethodType


def _rotary_binding(forward, symbol, operator):
    """Keep the original Transformers attention body and SDPA dispatch."""
    source = inspect.unwrap(forward)
    if symbol not in source.__code__.co_names:
        raise ValueError(f"{source.__qualname__} does not call {symbol}. Check the Transformers version.")
    namespace = dict(source.__globals__)
    namespace[symbol] = operator
    result = FunctionType(source.__code__, namespace, source.__name__, source.__defaults__, source.__closure__)
    result.__kwdefaults__ = source.__kwdefaults__
    return result


def install(backbone, jt, torch):
    from transformers.models.qwen3_vl import modeling_qwen3_vl as hf
    from transformers.utils.deprecation import deprecate_kwarg

    def rms_norm(layer, value):
        return jt.nn.rms_norm(value, layer.weight, layer.variance_epsilon, round_before_weight=True)

    def silu_mlp(layer, value):
        pair = torch.cat((layer.gate_proj(value), layer.up_proj(value)), dim=-1)
        return layer.down_proj(jt.nn.silu_and_mul(pair))

    def vision_rotary(q, k, cos, sin):
        q2, k2 = jt.nn.rotary_emb(
            q.float(), k.float(), freq_cos=cos.unsqueeze(-2).float(), freq_sin=sin.unsqueeze(-2).float()
        )
        return q2.to(q.dtype), k2.to(k.dtype)

    def text_rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        return jt.nn.rotary_emb(q, k, freq_cos=cos.unsqueeze(unsqueeze_dim), freq_sin=sin.unsqueeze(unsqueeze_dim))

    vision = _rotary_binding(hf.Qwen3VLVisionAttention.forward, "apply_rotary_pos_emb_vision", vision_rotary)
    text = _rotary_binding(hf.Qwen3VLTextAttention.forward, "apply_rotary_pos_emb", text_rotary)
    # Restore the public alias on the unwrapped Transformers 4.57 attention body.
    text = deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")(text)
    if backbone.config.text_config.hidden_act != "silu":
        raise ValueError("Expected the Qwen3-VL SiLU-gated MLP")
    methods = {
        hf.Qwen3VLVisionAttention: vision,
        hf.Qwen3VLTextAttention: text,
        hf.Qwen3VLTextRMSNorm: rms_norm,
        hf.Qwen3VLTextMLP: silu_mlp,
    }
    for layer in backbone.modules():
        if type(layer) in methods:
            layer.forward = MethodType(methods[type(layer)], layer)

    # Keep positional coordinates and the visual tanh-GELU in FP32.
    interpolate = backbone.visual.fast_pos_embed_interpolate

    def fp32_coordinates(grid):
        with torch.autocast("cuda", enabled=False):
            return interpolate(grid)

    backbone.visual.fast_pos_embed_interpolate = fp32_coordinates
    for block in backbone.visual.blocks:
        module = block.mlp.act_fn

        def activate(x, fn=module.act):
            with torch.autocast("cuda", enabled=False):
                return fn(x.float()).to(x.dtype)

        module.act = activate
