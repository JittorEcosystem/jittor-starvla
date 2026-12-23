"""Action-head backward reductions for the QwenPI training step."""
from contextvars import ContextVar
from functools import partial, wraps

from .training_head import install as install_head
from .key_bias import key_bias_grad
from .linear import _first_training_product, fixed_linear


_SUFFIXES = ("attn1.to_q", "attn1.to_v", "attn1.to_out.0", "ff.net.0.proj", "ff.net.2")
_SHAPES = ((2, 40, 1024), (2, 40, 4096), (2, 180, 1024))


def ordered_bias_grad(jt, dy):
    """Reproduce the ATen 2.6.0 CUDA dim-0 sum on flattened FP32 operands.

    See aten/src/ATen/native/cuda/Reduce.cuh, setReduceConfig and thread_reduce_impl.
    For 80 contiguous rows of 1024 or 4096 columns, four warps share the
    reduction. Each thread accumulates four independent partial sums.
    """
    shape = tuple(dy.shape)
    if shape not in _SHAPES or str(dy.dtype).split(".")[-1] != "float32":
        raise ValueError(f"Unexpected bias gradient operand {shape}, {dy.dtype}")
    if shape == (2, 180, 1024):
        return key_bias_grad(jt, dy)  # V and K have the same shape.
    with jt.flag_scope(amp_reg=0, no_fuse=1):
        groups = dy.reshape(5, 4, 4, shape[-1])
        partials = groups[0]
        for i in range(1, 5):
            partials = partials + groups[i]
        warps = ((partials[0] + partials[1]) + partials[2]) + partials[3]
        return (warps[0] + warps[2]) + (warps[1] + warps[3])


def _install_bias(head, jt, torch):
    modules = dict(head.named_modules())
    names = [f"model.transformer_blocks.{i}.{suffix}"
             for i in range(len(head.model.transformer_blocks)) for suffix in _SUFFIXES]
    if head.model._interleave_self_attention:
        # The current upstream DiT uses short self-attention in odd blocks.
        # Apply the same 40-row bias reduction to their K, Q and V branches.
        names.extend(f"model.transformer_blocks.{i}.attn1.to_k"
                     for i in range(1, len(head.model.transformer_blocks), 2))
    for name in names:
        module = modules[name]
        fn = module.forward
        if (not isinstance(fn, partial) or fn.func is not fixed_linear
                or fn.keywords.get("key_bias") != name.endswith("attn1.to_k") or module.bias is None):
            raise ValueError(f"{name} must use the existing action-head biased linear")

    class OrderedBiasProduct(_first_training_product()):
        def grad(self, dy):
            grads = super().grad(dy)
            if (dy is None or not self.has_bias or tuple(dy.shape) not in _SHAPES
                    or str(dy.dtype).split(".")[-1] != "float32"):
                return grads
            return (*grads[:-1], ordered_bias_grad(jt, dy))

    def forward(module, x):
        with torch.autocast(device_type="cuda", enabled=False):
            args = (x.float().contiguous(), module.weight.float().contiguous(),
                    module.bias.float().contiguous())
            return OrderedBiasProduct(fuse_bias=True)(*args)

    for name in names:
        modules[name].forward = partial(forward, modules[name])


def _install_time(head, jt):
    blocks = head.model.transformer_blocks
    active = ContextVar("time_embedding_branches", default=None)

    class TimeBranches(jt.Function):
        def execute(self, x):
            return tuple(x.clone() for _ in blocks)

        def grad(self, *branches):
            # The decoder's serial dependency exposes the last block first.
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                total = None
                for grad in reversed(branches):
                    if grad is not None:
                        total = grad if total is None else total + grad
                return total

    def select(index, original):
        def forward(x):
            cache = active.get()
            if cache is None or jt.flags.no_grad or x.is_stop_grad():
                return original(x)
            if not cache:
                cache["source"] = x
                cache["branches"] = TimeBranches.apply(x)
            if cache["source"] is not x:
                raise ValueError("Expected one shared timestep embedding per action-head call")
            return original(cache["branches"][index])
        return forward

    for index, block in enumerate(blocks):
        activation = block.norm1.silu
        activation.forward = select(index, activation.forward)

    original = head.forward

    @wraps(original)
    def forward(*args, **kwargs):
        token = active.set({})
        try:
            return original(*args, **kwargs)
        finally:
            active.reset(token)

    head.forward = forward


def _order_self_attention(attention, jt):
    """Match the reverse projection order at the shared self-attention input."""
    active = ContextVar("qwenpi_self_attention", default=None)

    class Branches(jt.Function):
        def execute(self, x):
            return x.clone(), x.clone(), x.clone()

        def grad(self, dq, dk, dv):
            # The three linear projections share one normalized input. PyTorch
            # visits the V projection before K, then Q, for this Diffusers block.
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                return (dv + dk) + dq

    def select(index, original):
        def project(x):
            state = active.get()
            if state is None or jt.flags.no_grad or x.is_stop_grad():
                return original(x)
            if not state:
                state["source"] = x
                state["branches"] = Branches.apply(x)
            if x is not state["source"]:
                raise ValueError("Expected one shared input for self-attention")
            return original(state["branches"][index])
        return project

    for idx, module in enumerate((attention.to_q, attention.to_k, attention.to_v)):
        module.forward = select(idx, module.forward)

    original = attention.forward

    @wraps(original)
    def forward(*args, **kwargs):
        if kwargs.get("encoder_hidden_states") is not None:
            return original(*args, **kwargs)
        token = active.set({})
        try:
            return original(*args, **kwargs)
        finally:
            active.reset(token)

    attention.forward = forward


def install(head, jt, torch):
    """Apply the original head adapter and the two backward refinements once."""
    if len(head.model.transformer_blocks) != 24:
        raise ValueError("Expected the pinned 24-block QwenPI action head")
    if (getattr(head, "_qwenpi_step_one_installed", False)
            or any(getattr(m.forward, "func", None) is fixed_linear for _, m in head.named_modules())):
        raise ValueError("Use step_one.install once on the unmodified action head")
    install_head(head, jt, torch)
    _install_bias(head, jt, torch)
    _install_time(head, jt)
    if head.model._interleave_self_attention:
        for i in range(1, len(head.model.transformer_blocks), 2):
            _order_self_attention(head.model.transformer_blocks[i].attn1, jt)
    head._qwenpi_step_one_installed = True
