"""Reproduce the FP32 SiLU used in the timestep embedder and AdaLayerNorm."""
from functools import partial


def ordered_silu(jt, torch, x):
    if x.dtype != torch.float32 or x.device.type != "cuda":
        raise ValueError(f"Unexpected SiLU input {x.dtype}/{x.device}")

    class Ordered(jt.Function):
        def execute(self, x):
            self.x = x
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                # ATen's sigmoid and its SiLU VJP both use CUDA expf and FP32 division.
                self.s = jt.code(x.shape, "float32", [x.contiguous()], cuda_src=r"""
                __global__ static void sigmoid_fp32(const float* x, float* s, int64_t n) {
                    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
                         i += (int64_t)blockDim.x * gridDim.x) {
                        s[i] = __fdiv_rn(1.0f, __fadd_rn(1.0f, ::expf(-x[i])));
                    }
                }
                long long n = in0->num;
                int blocks = (int)std::min((n + 255) / 256, 65535LL);
                sigmoid_fp32<<<blocks, 256, 0, cudaStreamPerThread>>>(in0_p, out0_p, n);
                """)
                # The upstream FP32 fast_silu already computes x / (1 + expf(-x)).
                # This Function supplies the VJP missing in that forward-only operator.
                with jt.no_grad():
                    y = jt.core.ops.fast_silu(x.contiguous())
                # The upstream inference operator explicitly stops its result.
                # Allow Function's output tape to attach this class's VJP.
                return y.start_grad() if not jt.flags.no_grad and not x.is_stop_grad() else y

        def grad(self, dy):
            with jt.flag_scope(amp_reg=0, no_fuse=1):
                s, x = self.s, self.x
                # CUDA silu_backward uses a fused multiply-add for 1+x*(1-s).
                mul_add = (1.0 + x.float64() * (1.0 - s).float64()).float32()
                return (dy * s) * mul_add

    return Ordered.apply(x)


def install_head_activations(head, jt, torch):
    modules = [head.model.timestep_encoder.timestep_embedder.act]
    modules.extend(block.norm1.silu for block in head.model.transformer_blocks)
    for module in modules:
        if not isinstance(module, torch.nn.SiLU):
            raise ValueError(f"Unexpected activation {type(module)}")
        module.forward = partial(ordered_silu, jt, torch)
