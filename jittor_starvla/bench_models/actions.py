"""Shared FP32 flow-matching action heads on the Jittor backend."""
from functools import partial
from types import FunctionType, MethodType

from .. import qwenpi_training as library
from ..oft.warp import softmax
from ..qwenpi_training.time_projection import install as time_projection


def install_head_norm(head, jt, torch):
    from ..oft.ordered_norm import _HEADER, _LAUNCH
    width = 768
    # 128 lanes of four FP32 values. Lanes 0..63 get a second group.
    # All lanes participate, so the existing count-aware OFT merge is valid.
    norms = [m for b in head.model.transformer_blocks for m in (b.norm1.norm, b.norm3)]
    if hasattr(head.model, "norm_out"):
        norms.append(head.model.norm_out)
    if any(tuple(m.normalized_shape) != (width,) for m in norms):
        raise ValueError("This adapter requires 768-channel DiT LayerNorm")
    with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
        ones = torch.ones((width,), dtype=torch.float32, device="cuda")
        zeros = torch.zeros((width,), dtype=torch.float32, device="cuda")

    def forward(module, original, x):
        if (x.dtype != torch.float32 or x.shape[-1] != width or x.device.type != "cuda"
                or module.training or not jt.flags.no_grad):
            return original(x)
        with torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
            weight = ones if module.weight is None else module.weight.float()
            bias = zeros if module.bias is None else module.bias.float()
            return jt.code(x.shape, "float32", [v.contiguous() for v in (x, weight, bias)],
                           cuda_header=_HEADER, cuda_src=_LAUNCH, data={"eps": float(module.eps)})
    for m in norms:
        m.forward = partial(forward, m, m.forward)


def _terminal_silu(head, jt, torch):
    """Use the native Jittor SiLU in the terminal conditioning projection."""
    forward = head.model.forward.__func__
    if not {"F", "silu", "proj_out_1", "proj_out_2"}.issubset(forward.__code__.co_names):
        raise RuntimeError("The cross-attention DiT implementation changed")
    functional = forward.__globals__["F"]

    class LocalFunctional:
        def __getattr__(self, key):
            return getattr(functional, key)

        def silu(self, x):
            if x.dtype != torch.float32 or not jt.flags.no_grad:
                return functional.silu(x)
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                return jt.core.ops.fast_silu(x.contiguous())

    fn = FunctionType(forward.__code__, dict(forward.__globals__, F=LocalFunctional()),
                      forward.__name__, forward.__defaults__, forward.__closure__)
    fn.__kwdefaults__ = forward.__kwdefaults__
    head.model.forward = MethodType(fn, head.model)


def install_head(head, benchmark, jt, torch):
    library.install_head_linears(head, torch)
    if benchmark == "calvin":
        library.install_head_attention(head, torch)
    else:
        if benchmark == "Behavior":
            from diffusers.models.attention_processor import AttnProcessor2_0

            for block in head.model.transformer_blocks:
                block.attn1.set_processor(AttnProcessor2_0())
        width = 1024 if benchmark == "Behavior" else 512
        library.install_head_attention(head, torch, softmax=softmax, max_length=width)
    library.install_head_gelu(head, jt, torch)
    library.install_head_activations(head, jt, torch)
    time_projection(head, jt, torch)
    if benchmark == "Robocasa_365":
        library.install_head_norm(head, jt, torch)
    else:
        install_head_norm(head, jt, torch)
        _terminal_silu(head, jt, torch)
    predict = head.predict_action

    def unfused(*args, **kwargs):
        with jt.flag_scope(no_fuse=1):
            return predict(*args, **kwargs)

    head.predict_action = unfused
