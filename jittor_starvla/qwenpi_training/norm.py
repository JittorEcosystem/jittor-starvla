"""Ordered reduction for the 1024-wide FP32 training LayerNorm."""
from functools import partial
import math
import struct


def _fp32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def _fma(a, b, c):
    return (a.float64() * b + c.float64()).float32() if isinstance(b, float) else (
        a.float64() * b.float64() + c.float64()).float32()


def _combine(mean, m2, count, half):
    lo, hi = mean[..., :half], mean[..., half:]
    delta = (lo - hi).square()
    return (lo + hi) * 0.5, _fma(delta, count * 0.5, m2[..., :half] + m2[..., half:])


def _ordered_impl(jt):
    class HeadNorm(jt.Function):
        def execute(self, x, eps):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                rows = math.prod(x.shape[:-1])
                parts = x.reshape(rows, 2, 128, 4)
                mean = jt.zeros((rows, 128), dtype="float32")
                m2 = jt.zeros_like(mean)
                for i in range(8):
                    val = parts[:, i // 4, :, i % 4]
                    delta = val - mean
                    mean = _fma(delta, _fp32(1 / (i + 1)), mean)
                    m2 = _fma(delta, val - mean, m2)
                mean = mean.reshape(rows, 4, 32)
                m2 = m2.reshape(rows, 4, 32)
                count = 8.0
                for half in (16, 8, 4, 2, 1):
                    mean, m2 = _combine(mean, m2, count, half)
                    count *= 2
                mean = mean.reshape(rows, 4)
                m2 = m2.reshape(rows, 4)
                for half in (2, 1):
                    mean, m2 = _combine(mean, m2, count, half)
                    count *= 2
                shape = (*x.shape[:-1], 1)
                self.centered = x - mean.reshape(shape)
                self.inv = (m2.reshape(shape) / 1024.0 + eps).rsqrt()
                return self.centered * self.inv

        def grad(self, dy):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                rows = math.prod(dy.shape[:-1])
                g = dy.reshape(rows, 2, 128, 4)
                cx = self.centered.reshape(rows, 2, 128, 4)
                inv = self.inv.reshape(rows, 1)
                s1 = jt.zeros((rows, 128), dtype="float32")
                s2 = jt.zeros_like(s1)
                for i in range(8):
                    grad = g[:, i // 4, :, i % 4]
                    s1 = s1 + grad
                    s2 = _fma(grad * cx[:, i // 4, :, i % 4], inv, s2)
                def reduce(v):
                    v = v.reshape(rows, 4, 32)
                    for half in (16, 8, 4, 2, 1):
                        v = v[..., :half] + v[..., half:]
                    v = v.reshape(rows, 4)
                    v = v[:, :2] + v[:, 2:]
                    return (v[:, :1] + v[:, 1:]).reshape(*dy.shape[:-1], 1)
                s1, s2 = reduce(s1), reduce(s2)
                normalized = self.centered * self.inv
                dx = dy * 1024.0 - normalized * s2
                return (dx - s1) * (self.inv / 1024.0), None
    return HeadNorm.apply


def install_head_norm(head, jt, torch):
    ordered = _ordered_impl(jt)

    def apply(original, eps, x):
        if x.dtype != torch.float32 or x.shape[-1] != 1024:
            return original(x)
        return ordered(x, float(eps))

    for block in head.model.transformer_blocks:
        for module in (block.norm1.norm, block.norm3):
            if tuple(module.normalized_shape) != (1024,) or any(
                    getattr(module, k, None) is not None for k in ("weight", "bias")):
                raise ValueError("The training adapter requires a 1024-wide non-affine LayerNorm")
            module.forward = partial(apply, module.forward, module.eps)
