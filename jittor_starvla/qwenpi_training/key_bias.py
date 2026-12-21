"""PyTorch 2.6.0 CUDA reduction order for the observed 360-by-1024 key bias."""
from functools import lru_cache


def key_bias_grad(jt, dy):
    """Reduce real FP32 dY before autograd casts the bias VJP to the leaf dtype."""
    if tuple(dy.shape) != (2, 180, 1024) or str(dy.dtype).split(".")[-1] != "float32":
        raise ValueError("This reduction is validated for FP32 [2,180,1024]")
    with jt.flag_scope(amp_reg=0, no_fuse=1):
        x = dy.reshape(360, 1024)
        # ATen vectorizes four output columns, giving four rows of CUDA
        # threads. Each thread carries four independent FP32 accumulators.
        groups = x[:352].reshape(22, 4, 4, 1024)
        partial = groups[0]
        for i in range(1, 22):
            partial = partial + groups[i]
        tail = x[352:].reshape(2, 4, 1024)
        lanes = ((partial[0] + tail[0]) + (partial[1] + tail[1]))
        lanes = (lanes + partial[2]) + partial[3]
        return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3])


@lru_cache(maxsize=1)
def key_bias_product(linear_product):
    """Keep the upstream product's actual dX and dW, substituting only validated db."""
    class KeyBiasProduct(linear_product):
        def grad(self, dy):
            gradients = super().grad(dy)
            if (dy is None or not self.has_bias or tuple(dy.shape) != (2, 180, 1024)
                    or str(dy.dtype).split(".")[-1] != "float32"):
                return gradients
            import jittor as jt
            return (*gradients[:-1], key_bias_grad(jt, dy))
    return KeyBiasProduct
