"""Ordered RMS reductions for the Qwen3-VL-4B text stack."""

def _ordered_norm128(policy, norm, x):
    # Each lane sums four squares before the five pairwise warp reductions.
    with policy.torch.autocast("cuda", enabled=False), policy.model.jt.flag_scope(amp_reg=0):
        value = x.float()
        squares = value * value
        lanes = squares[..., :32] + squares[..., 32:64]
        lanes.sync()
        for offset in (64, 96):
            lanes = lanes + squares[..., offset:offset + 32]
            lanes.sync()
        for _ in range(5):
            lanes = lanes[..., ::2] + lanes[..., 1::2]
            lanes.sync()
        inverse = policy.torch.rsqrt(lanes * (1.0 / 128) + norm.variance_epsilon)
        return (value * inverse).to(x.dtype) * norm.weight


def _ordered_norm2560(policy, norm, x):
    """Apply the reference width-2560 reduction separately to each token row."""
    import numpy as np

    with policy.torch.autocast("cuda", enabled=False), policy.model.jt.flag_scope(amp_reg=0):
        x32 = x.float()
        squares = x32 * x32
        squares.sync()
        # Each of 32 warp lanes reduces 20 sets of four neighboring elements.
        groups = squares.reshape(int(x.shape[0]), int(x.shape[1]), 20, 32, 4)
        partial = groups[:, :, 0, :, :]
        for j in range(1, 20):
            partial = partial + groups[:, :, j, :, :]
            partial.sync()
        lanes = partial[..., 0]
        for j in range(1, 4):
            lanes = lanes + partial[..., j]
            lanes.sync()
        for _ in range(5):
            lanes = lanes[..., ::2] + lanes[..., 1::2]
            lanes.sync()
        mean = lanes * float(np.float32(1.0 / 2560))
        mean.sync()
        stabilized = mean + float(norm.variance_epsilon)
        stabilized.sync()
        inverse = policy.torch.rsqrt(stabilized)
        inverse.sync()
        before_weight = (x32 * inverse).to(x.dtype)
        before_weight.sync()
    return before_weight * norm.weight
