"""Layer-local FP32 SDPA for the trainable action head."""
import math
from types import FunctionType, SimpleNamespace


def _softmax(torch, scores):
    rows = math.prod(scores.shape[:-1])
    width = scores.shape[-1]
    if rows < 4096 and width <= 256:
        padding = torch.zeros((4096 - rows, width), device=scores.device, dtype=scores.dtype)
        padded = torch.cat((scores.reshape(rows, width), padding), dim=0)
        return torch.softmax(padded, dim=-1)[:rows].reshape(scores.shape)
    return torch.softmax(scores, dim=-1)


def _warp_backward_softmax(jt, torch, scores):
    """Reproduce the ATen FP32 persistent softmax VJP for the short rows in this head."""
    width = scores.shape[-1]
    if not 1 <= width <= 256 or scores.dtype != torch.float32:
        raise ValueError(f"Unsupported softmax row: width={width}, dtype={scores.dtype}")

    class WarpSoftmax(jt.Function):
        def execute(self, x):
            self.probs = _softmax(torch, x)
            return self.probs

        def grad(self, dy):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                weighted = dy * self.probs
                lanes = min(32, 1 << (width - 1).bit_length())
                groups = (width + lanes - 1) // lanes
                padded = weighted.reshape(-1, width)
                if width % lanes:
                    zeros = jt.zeros((padded.shape[0], groups * lanes - width), dtype="float32")
                    padded = jt.concat((padded, zeros), dim=-1)
                parts = padded.reshape(-1, groups, lanes)
                total = parts[:, 0, :]
                for i in range(1, groups):
                    total = total + parts[:, i, :]
                while lanes > 1:
                    lanes //= 2
                    total = total[:, :lanes] + total[:, lanes:]
                total = total.reshape(*weighted.shape[:-1], 1)
                # The CUDA expression grad_reg - output_reg * sum is a fused operation.
                return (weighted.float64() - self.probs.float64() * total.float64()).float32()

    return WarpSoftmax.apply(scores)


def math_attention(torch, query, key, value, mask=None, *, softmax=None):
    """Split the score scale across Q/K and preserve a graph through softmax."""
    with torch.autocast(device_type="cuda", enabled=False):
        scale = math.sqrt(query.shape[-1] ** -0.5)
        scores = torch.matmul(query * scale, (key * scale).transpose(-1, -2))
        keep = None
        if mask is not None:
            keep = mask.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~mask, float("-inf"))
            scores = torch.where(keep, scores, torch.zeros_like(scores))
        if softmax is None:
            import jittor as jt
            probs = _warp_backward_softmax(jt, torch, scores)
        else:
            probs = softmax(torch, scores)
        if keep is not None:
            probs = torch.where(keep, probs, torch.zeros_like(probs))
        return torch.matmul(probs, value)


def install_head_attention(head, torch, *, softmax=None, max_length=256):
    """Reuse the pinned Diffusers processor, substituting only its SDPA call."""
    from diffusers.models.attention_processor import AttnProcessor2_0

    original = AttnProcessor2_0.__call__
    native = torch.nn.functional.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if (dropout_p or is_causal or kwargs or len(query.shape) != 4 or
                any(t.dtype != torch.float32 for t in (query, key, value)) or
                attn_mask is not None and attn_mask.dtype != torch.bool or
                not 1 <= key.shape[-2] <= max_length):
            return native(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                          is_causal=is_causal, **kwargs)
        return math_attention(torch, query, key, value, attn_mask, softmax=softmax)

    # Each processor gets its own function globals. Concurrent VLM attention
    # calls keep the runtime's original F.scaled_dot_product_attention.
    proxy = SimpleNamespace(**{**vars(torch.nn.functional), "scaled_dot_product_attention": sdpa})
    call = FunctionType(original.__code__, {**original.__globals__, "F": proxy},
                        original.__name__, original.__defaults__, original.__closure__)
    call.__kwdefaults__ = original.__kwdefaults__
    processor = type("HeadMathProcessor", (AttnProcessor2_0,), {"__call__": call})
    for i, block in enumerate(head.model.transformer_blocks):
        attn = block.attn1
        if type(attn.processor) != AttnProcessor2_0:
            raise ValueError(f"Unexpected processor for action-head block {i}: {type(attn.processor)}")
        attn.set_processor(processor())
