"""Frozen Qwen3.5-0.8B vision path for the controlled QwenPI training comparison."""

from functools import partial

from ..vision_prefix import _qkv_operator
from .vision import _gelu, _install_attention


def visual_norm_768(x, weight, bias, eps, jt):
    if len(x.shape) != 2 or x.shape[-1] != 768:
        raise ValueError("This reduction order is implemented for width 768")
    # The reference visits groups of four adjacent features, 128 groups at a time.
    # Lanes 0..63 get two groups and lanes 64..127 get one. Each arithmetic
    # boundary below matches the FP32 online moments and pairwise merges.
    def fma(a, b, c):
        if not isinstance(a, jt.Var):
            return (a * b.float64() + c.float64()).float32()
        return (a.float64() * b.float64() + c.float64()).float32()

    def update(u, mean, m2, n):
        delta = u - mean
        mean = fma(1.0 / n, delta, mean) if n in (1, 2, 4, 8) else fma(
            (jt.ones((1,), dtype="float32") / n), delta, mean)
        return mean, fma(delta, u - mean, m2)

    def combine(a, b):
        am, av, an = a
        bm, bv, bn = b
        n = an + bn
        inv = 1.0 / n
        wb = bn * inv
        wa = an * inv
        delta = am - bm
        return fma(wb, bm, wa * am), fma(delta.square() * bn, wa, av + bv), n

    rows = int(x.shape[0])
    with jt.flag_scope(amp_reg=0):
        xf = x.float32()
        groups = xf.reshape((rows, 192, 4))
        mean = jt.zeros((rows, 128), dtype="float32")
        m2 = jt.zeros_like(mean)
        for i in range(4):
            mean, m2 = update(groups[:, :128, i], mean, m2, i + 1)
        extra, extra2 = mean[:, :64], m2[:, :64]
        for i in range(4):
            extra, extra2 = update(groups[:, 128:, i], extra, extra2, i + 5)
        mean = jt.concat((extra, mean[:, 64:]), dim=1).reshape((rows, 4, 32))
        m2 = jt.concat((extra2, m2[:, 64:]), dim=1).reshape((rows, 4, 32))
        n = jt.concat((jt.full((1, 2, 32), 8., dtype="float32"),
                       jt.full((1, 2, 32), 4., dtype="float32")), dim=1)
        stats = mean, m2, n
        for width in (16, 8, 4, 2, 1):
            stats = combine([t[:, :, :width] for t in stats],
                            [t[:, :, width:] for t in stats])
        for warps in (2, 1):
            stats = combine([t[:, :warps, :] for t in stats],
                            [t[:, warps:, :] for t in stats])
        mean, m2, _ = stats
        inv = jt.rsqrt(m2.reshape((rows, 1)) / 768 + float(eps))
        return fma(weight.float32(), inv * (xf - mean.reshape((rows, 1))), bias.float32())


def _norm(layer, jt, torch, x):
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
        return visual_norm_768(x.float(), layer.weight.float(), layer.bias.float(), layer.eps, jt)


def _accumulator(layer, x):
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import _linear_bias_accumulator
    return _linear_bias_accumulator(x, layer.weight, layer.bias)


def _linear(layer, mode, torch, x):
    if mode == "lt_1m":
        # Both 512 image rows and 128 merged rows take the same cuBLASLt
        # branch of the pinned Jittor dispatcher as the OFT visual prefix.
        with torch.autocast(device_type="cuda", enabled=False):
            operand = x.detach().to(layer.weight.dtype).contiguous()
            out = _qkv_operator()(operand, layer.weight, layer.bias)
        if out is not None:
            return out
    return torch.nn.functional.linear(x, layer.weight, layer.bias)


def install(model, jt, torch, policy):
    """Install once on a frozen QwenPI backbone with explicit precision settings."""
    if (policy.get("attention") != "grouped_softmax" or policy.get("gelu_fp32") is not True
            or policy.get("vision_fc2") != "lt_1m"
            or policy.get("merger") != {"fc1": "lt_1m", "fc2": "default", "gelu": "fp32"}):
        raise ValueError("Expected QwenPI visual settings")
    visual = model.qwen_vl_interface.model.model.visual
    if len(visual.blocks) != 12 or any(p.requires_grad for p in visual.parameters()):
        raise ValueError("Expected a frozen 12-block Qwen3.5-0.8B visual encoder")
    merger = visual.merger
    norms = [norm for block in visual.blocks for norm in (block.norm1, block.norm2)]
    if any(tuple(norm.normalized_shape) != (768,) for norm in [*norms, merger.norm]):
        raise ValueError("Expected 768-wide visual LayerNorms")
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

    interpolate = visual.fast_pos_embed_interpolate

    def position(grid):
        with torch.autocast(device_type="cuda", enabled=False):
            return interpolate(grid)

    visual.fast_pos_embed_interpolate = position
    for layer in [*norms, merger.norm]:
        layer.forward = partial(_norm, layer, jt, torch)
    for block in visual.blocks:
        _install_attention(block.attn, jt, torch, apply_rotary_pos_emb_vision)
        for layer in (block.attn.qkv, block.attn.proj, block.mlp.linear_fc1):
            layer.forward = partial(_accumulator, layer)
        fc2 = block.mlp.linear_fc2
        fc2.forward = partial(_linear, fc2, policy["vision_fc2"], torch)
        block.mlp.act_fn.forward = partial(_gelu, "tanh", jt, torch)
    for name in ("fc1", "fc2"):
        layer = getattr(merger, "linear_" + name)
        layer.forward = partial(_linear, layer, policy["merger"][name], torch)
    merger.act_fn.forward = partial(_gelu, "none", jt, torch)
