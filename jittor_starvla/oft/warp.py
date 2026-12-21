"""Select the pinned Jittor warp reduction for longer FP32 attention rows."""
import inspect
import math
from functools import lru_cache


@lru_cache(maxsize=1)
def _factory():
    from jittor.backends.cuda.kernels.nn import softmax_cuda as upstream

    # Use the same Jittor kernel and cache locally. The upstream cutoff is
    # performance-driven, but changing reduction order changes BF16 rounding.
    src = inspect.getsource(upstream._softmax_v1_cls)
    anchor = 'if length <= 256 else ""'
    if src.count(anchor) != 1 or 'softmax_warp_rows' not in src:
        raise RuntimeError("Unexpected softmax source. Use the Jittor revision in docs/quickstart.md")
    namespace = dict(vars(upstream))
    code = src.replace(anchor, 'if length <= 1024 else ""')
    exec(compile(code, "<jittor-private-warp1024>", "exec"), namespace)
    return namespace["_softmax_v1_cls"]


def softmax(torch, scores):
    from ..qwenpi_training.attention import _softmax

    width = int(scores.shape[-1])
    if not 256 < width <= 1024:
        return _softmax(torch, scores)
    if scores.dtype != torch.float32:
        raise TypeError("Expected FP32 logits")
    rows = math.prod(scores.shape[:-1])
    x = scores.contiguous()
    if rows < 4096:
        padding = torch.zeros((4096 - rows, width), device=x.device, dtype=x.dtype)
        x = torch.cat((x.reshape(rows, width), padding), dim=0)
    result = _factory()(width, False, False)()(x)
    return result[:rows].reshape(scores.shape) if rows < 4096 else result
