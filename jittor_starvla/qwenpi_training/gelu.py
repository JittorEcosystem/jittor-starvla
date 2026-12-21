"""FP32 tanh-GELU for diffusers' action-head feed-forward blocks."""

from functools import partial


def _cuda_gelu(jt):
    # Keep forward and derivative evaluation local to the same scalar lane.
    # The operation ordering follows ATen 2.6 ActivationGeluKernel.cu.
    header = """
        __device__ __forceinline__ float activation_tanh(float x, float square) {
            return tanhf(0.7978845608028654f * fmaf(0.044715f, square * x, x));
        }
    """
    forward = """
        __global__ static void activate(const float* x, float* y, long long n) {
            long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                float v = x[i], t = activation_tanh(v, v * v);
                y[i] = (0.5f * v) * (1.0f + t);
            }
        }
        activate<<<(in0->num + 255) / 256, 256>>>(in0_p, out0_p, in0->num);
    """
    derivative = "fmaf(0.5f, 1.0f + t, __fmul_rn(scaled, inner_grad))"
    backward = """
        __global__ static void differentiate(const float* x, const float* dy, float* dx, long long n) {
            long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                float v = x[i], square = v * v;
                float t = activation_tanh(v, square);
                float inner_grad = 0.7978845608028654f * fmaf(3.0f * 0.044715f, square, 1.0f);
                float scaled = (0.5f * v) * fmaf(-t, t, 1.0f);
                dx[i] = dy[i] * DERIVATIVE;
            }
        }
        differentiate<<<(in0->num + 255) / 256, 256>>>(in0_p, in1_p, out0_p, in0->num);
    """.replace("DERIVATIVE", derivative)

    class OrderedGelu(jt.Function):
        def execute(self, x):
            self.x = x.contiguous()
            return jt.code(x.shape, "float32", [self.x], cuda_header=header, cuda_src=forward)

        def grad(self, dy):
            return jt.code(self.x.shape, "float32", [self.x, dy.contiguous()],
                           cuda_header=header, cuda_src=backward)

    return OrderedGelu.apply


def install_head_gelu(head, jt, torch):
    ordered = _cuda_gelu(jt)

    def apply(original, x):
        if x.dtype != torch.float32 or x.device.type != "cuda" or x.numel() == 0:
            return original(x)
        return ordered(x)

    for block in head.model.transformer_blocks:
        activation = block.ff.net[0]
        if getattr(activation, "approximate", None) != "tanh" or not hasattr(activation, "gelu"):
            raise ValueError("Expected a diffusers GELU with the tanh approximation")
        activation.gelu = partial(apply, activation.gelu)
