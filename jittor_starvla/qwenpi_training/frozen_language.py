"""Frozen Qwen3.5-0.8B decoder in the QwenPI training comparison.

The torch argument is Jittor's compatibility frontend. Install once after
freezing the VLM. This module does not load weights or reference activations.
"""
import ast
import copy
import inspect
from functools import partial, wraps

from .language import _reduce_lanes, _register_attention


_FULL_BLOCKS = (3, 7, 11, 15, 19, 23)


def _rms(norm, jt, torch, x):
    width = x.shape[-1]
    if width not in (256, 1024):
        raise ValueError(f"Untested RMS normalization width {width}")
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(no_fuse=1):
        wide = x.float()
        parts = (wide * wide).reshape(*x.shape[:-1], width // 128, 32, 4)
        total = parts[..., 0, :, :]
        for i in range(1, width // 128):
            total = total + parts[..., i, :, :]
        lanes = ((total[..., 0] + total[..., 1]) + total[..., 2]) + total[..., 3]
        inv = (_reduce_lanes(lanes) * (1.0 / width) + norm.eps).rsqrt()
        return ((wide * inv) * (1.0 + norm.weight.float())).to(x.dtype)


def _sum128(values):
    pieces = values.reshape(*values.shape[:-1], 4, 32)
    total = ((pieces[..., 0, :] + pieces[..., 1, :]) + pieces[..., 2, :]) + pieces[..., 3, :]
    return _reduce_lanes(total)


def _qk_l2(jt, torch, fallback, x, dim=-1, eps=1e-6):
    if dim != -1 or x.shape[-1] != 128 or x.dtype != torch.bfloat16:
        return fallback(x, dim=dim, eps=eps)
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(no_fuse=1):
        # Round each square to BF16 before the FP32 reduction.
        squares = (x.float() * x.float()).to(x.dtype).float()
        return x.float() * (_sum128(squares) + eps).rsqrt()


def _gate(gate, torch, x, z):
    if x.shape[-1] != 128:
        raise ValueError(f"Expected 128 gate features, got {x.shape[-1]}")
    with torch.autocast(device_type="cuda", enabled=False):
        wide = x.float()
        inv = (_sum128(wide * wide) / 128 + gate.variance_epsilon).rsqrt()
        weighted = (wide * inv).to(x.dtype) * gate.weight
        activation = torch.nn.functional.silu(z.float())
        return (weighted.float() * activation).to(x.dtype)


def _depthwise(conv, torch, x):
    with torch.autocast(device_type="cuda", enabled=False):
        bias = None if conv.bias is None else conv.bias.float()
        y = torch.nn.functional.conv1d(
            x.float(), conv.weight.float(), bias, stride=conv.stride,
            padding=conv.padding, dilation=conv.dilation, groups=conv.groups,
        )
        return y.to(x.dtype)


def _scan(torch, g):
    # Two 32-element tiles per row. Carry the first tile into the second
    # before scanning that tile to preserve FP32 rounding boundaries.
    if tuple(g.shape) != (1, 16, 3, 64) or g.dtype != torch.float32:
        return g.cumsum(dim=-1)
    with torch.autocast(device_type="cuda", enabled=False):
        parts = []
        for start in (0, 32):
            tile = g[..., start:start + 32]
            if parts:
                tile = torch.cat((tile[..., :1] + parts[-1][..., -1:], tile[..., 1:]), dim=-1)
            shape = tuple(tile.shape)
            for stride in (1, 2, 4, 8, 16):
                lanes = tile.reshape(*shape[:-1], -1, 2 * stride)
                left = lanes[..., :stride]
                right = lanes[..., stride:] + left[..., -1:]
                tile = torch.cat((left, right), dim=-1).reshape(*shape)
            parts.append(tile)
        return torch.cat(parts, dim=-1)


def _triangular_sum(jt, torch, x):
    rows, cols = x.shape[-2:]
    if str(x.dtype).split(".")[-1] != "float32" or rows != cols or not 1 <= rows < 64:
        return x.transpose(-1, -2).contiguous().sum(-1)
    with torch.autocast(device_type="cuda", enabled=False):
        x.sync()  # Materialize the rounded products before the four-way sum.
        shape = tuple(x.shape)
        pad = (-rows) % 4
        if pad:
            x = jt.concat((x, jt.zeros((*shape[:-2], pad, cols), dtype=x.dtype)), dim=-2)
        groups = x.reshape(*shape[:-2], (rows + pad) // 4, 4, cols)
        lanes = groups[..., 0, :, :]
        for group in range(1, (rows + pad) // 4):
            lanes = lanes + groups[..., group, :, :]
        return ((lanes[..., 0, :] + lanes[..., 1, :]) + lanes[..., 2, :]) + lanes[..., 3, :]


def _delta_rule(original, jt, torch):
    """Keep the upstream recurrence, replacing only its three reduction sites."""
    if getattr(original, "__name__", None) != "torch_chunk_gated_delta_rule":
        raise ValueError("Expected the Transformers 5.3.0 Python delta rule")
    tree = ast.parse(inspect.getsource(original))
    expected = {"g.cumsum(dim=-1)": "_scan", "(row.unsqueeze(-1) * sub).sum(-2)": "_triangular_sum"}

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("sum", "cumsum"):
                replacement = expected.pop(ast.unparse(node), None)
                if replacement:
                    return ast.Call(ast.Name(replacement, ast.Load()), [node.func.value], [])
            return node

    tree = ast.fix_missing_locations(Rewrite().visit(tree))
    if expected or "l2norm" not in original.__code__.co_names:
        raise ValueError("Unexpected Transformers delta rule. Check the pinned version.")
    namespace = dict(original.__globals__)
    namespace.update(_scan=partial(_scan, torch), _triangular_sum=partial(_triangular_sum, jt, torch),
                     l2norm=partial(_qk_l2, jt, torch, namespace["l2norm"]))
    exec(compile(tree, "<qwenpi-frozen-delta>", "exec"), namespace)
    return namespace[original.__name__]


def _install_linear(block, rule, torch):
    linear = block.linear_attn
    conv = linear.conv1d
    conv.forward = partial(_depthwise, conv, torch)
    linear.norm.forward = partial(_gate, linear.norm, torch)
    linear.chunk_gated_delta_rule = rule
    original = block.forward

    @wraps(original)
    def frozen(x, *args, **kwargs):
        # Evaluation may change grad mode. Only the frozen decoder is inference-only.
        with torch.no_grad():
            return original(x.detach(), *args, **kwargs)

    block.forward = frozen


def install(language_model, jt, torch, *, ordered_last_norm=False):
    """Install the 24 blocks once. Optionally include the final RMSNorm."""
    blocks = language_model.layers
    if len(blocks) != 24 or any(p.requires_grad for p in language_model.parameters()):
        raise ValueError("Expected a frozen 24-block Qwen3.5-0.8B language model")
    rules = {}
    for i, block in enumerate(blocks):
        if i in _FULL_BLOCKS:
            if block.layer_type != "full_attention":
                raise ValueError(f"Expected full attention in decoder block {i}")
        else:
            linear = block.linear_attn
            conv = linear.conv1d
            if conv.groups != conv.in_channels or conv.groups != conv.out_channels:
                raise ValueError(f"Expected a depthwise convolution in decoder block {i}")
            rule = linear.chunk_gated_delta_rule
            if rule not in rules:
                rules[rule] = _delta_rule(rule, jt, torch)

    key = _register_attention(torch)
    for i, block in enumerate(blocks):
        norms = [block.input_layernorm, block.post_attention_layernorm]
        if i in _FULL_BLOCKS:
            attn = block.self_attn
            norms.extend((attn.q_norm, attn.k_norm))
            attn.config = copy.copy(attn.config)
            attn.config._attn_implementation = key
        else:
            _install_linear(block, rules[block.linear_attn.chunk_gated_delta_rule], torch)
        for norm in norms:
            norm.forward = partial(_rms, norm, jt, torch)
    if ordered_last_norm:
        final = language_model.norm
        final.forward = partial(_rms, final, jt, torch)
