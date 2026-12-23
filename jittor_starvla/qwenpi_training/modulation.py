"""Reproduce the observed FP32 time-axis broadcast VJP in the DiT AdaLayerNorm."""


def sum_time_40(jt, x):
    """Reduce FP32 [2,40,1024] to [2,1024] as in ATen 2.6.0 CUDA."""
    if tuple(x.shape) != (2, 40, 1024) or str(x.dtype).split(".")[-1] != "float32":
        raise ValueError("The time reduction requires an FP32 [2,40,1024] operand")
    # For 40 rows, Reduce.cuh uses one thread per output vector and
    # four independent accumulators per thread, with no warp-level sum.
    with jt.flag_scope(amp_reg=0, no_fuse=1):
        groups = x.reshape(2, 10, 4, 1024)
        total = groups[:, 0]
        for i in range(1, 10):
            total = total + groups[:, i]
        return ((total[:, 0] + total[:, 1]) + total[:, 2]) + total[:, 3]


def make_ada_modulation(jt):
    class AdaModulation(jt.Function):
        def execute(self, normalized, scale, shift):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                self.normalized = normalized
                self.factor = 1.0 + scale[:, None]
                return normalized * self.factor + shift[:, None]

        def grad(self, dy):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                return dy * self.factor, sum_time_40(jt, dy * self.normalized), sum_time_40(jt, dy)

    return AdaModulation.apply


def install_head_ada(head, jt, indices):
    """Replace only the broadcast within the training AdaLayerNorm blocks."""
    modulate = make_ada_modulation(jt)

    def wrap(module):
        original = module.forward

        def forward(x, temb=None):
            if tuple(x.shape) != (2, 40, 1024) or temb is None:
                return original(x, temb)
            scale, shift = module.linear(module.silu(temb)).chunk(2, dim=1)
            normalized = module.norm(x)
            if any(str(v.dtype).split(".")[-1] != "float32" for v in (normalized, scale, shift)):
                return normalized * (1 + scale[:, None]) + shift[:, None]
            return modulate(normalized, scale, shift)

        return forward

    for i in indices:
        module = head.model.transformer_blocks[i].norm1
        module.forward = wrap(module)
