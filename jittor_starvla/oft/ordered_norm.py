"""Inference-only FP32 LayerNorm for the OFT action head on CUDA.

The reduction order follows the vectorized forward path in PyTorch v2.6.0,
aten/src/ATen/native/cuda/{layer_norm_kernel.cu,thread_constants.h}.
This Jittor kernel has no dependency on PyTorch or on reference activations.
"""

_HEADER = r"""
#include <cuda_runtime.h>

struct OftMoments {
    float mean, m2, n;
};

static __device__ __forceinline__ void oft_observe(OftMoments& s, float x) {
    s.n += 1.f;
    float d = x - s.mean;
    s.mean = __fmaf_rn(d, __frcp_rn(s.n), s.mean);
    s.m2 = __fmaf_rn(d, x - s.mean, s.m2);
}

// Each lane has 20 or 40 values, so both sides are always nonempty.
// The first argument is the local state, the second is the upper partner.
static __device__ __forceinline__ OftMoments oft_merge(OftMoments lo, OftMoments hi) {
    float n = lo.n + hi.n;
    float inv = __frcp_rn(n);
    float a = hi.n * inv, b = lo.n * inv;
    float d = lo.mean - hi.mean;
    float mean = __fmaf_rn(a, hi.mean, __fmul_rn(b, lo.mean));
    float cross = __fmul_rn(__fmul_rn(d, d), hi.n);
    float m2 = __fmaf_rn(cross, b, __fadd_rn(hi.m2, lo.m2));
    return {mean, m2, n};
}

static __global__ void oft_ordered_ln(const float* x, const float* gamma,
                                     const float* beta, float* out, int width, float eps) {
    const int tid = threadIdx.x;
    const int base = blockIdx.x * width;
    const float* row = x + base;
    OftMoments s = {0.f, 0.f, 0.f};
    for (int j = 4 * tid; j < width; j += 4 * 128) {
        // A contiguous slice can start at a nonzero storage offset.
        float4 v = (reinterpret_cast<size_t>(row) & 15u)
            ? make_float4(row[j], row[j+1], row[j+2], row[j+3])
            : *reinterpret_cast<const float4*>(row + j);
        oft_observe(s, v.x);
        oft_observe(s, v.y);
        oft_observe(s, v.z);
        oft_observe(s, v.w);
    }
    #pragma unroll
    for (int distance = 16; distance; distance >>= 1) {
        OftMoments next = {
            __shfl_down_sync(0xffffffffu, s.mean, distance),
            __shfl_down_sync(0xffffffffu, s.m2, distance),
            __shfl_down_sync(0xffffffffu, s.n, distance)
        };
        s = oft_merge(s, next);
    }
    __shared__ OftMoments warp[4];
    __shared__ float mean, rstd;
    if ((tid & 31) == 0) warp[tid / 32] = s;
    __syncthreads();
    if (tid == 0) {
        OftMoments even = oft_merge(warp[0], warp[2]);
        OftMoments odd = oft_merge(warp[1], warp[3]);
        OftMoments total = oft_merge(even, odd);
        mean = total.mean;
        rstd = rsqrtf(__fdiv_rn(total.m2, float(width)) + eps);
    }
    __syncthreads();
    for (int j = tid; j < width; j += 128) {
        float z = __fmul_rn(rstd, row[j] - mean);
        out[base + j] = __fmaf_rn(gamma[j], z, beta[j]);
    }
}
"""

_LAUNCH = r"""
    int width = in1->num;
    int rows = in0->num / width;
    oft_ordered_ln<<<rows, 128>>>(
        in0_p, in1_p, in2_p, out0_p, width, static_cast<float>(data["eps"]));
    CHECK(0 == cudaGetLastError());
"""


def ordered_norm(jt, module, x):
    """Apply a Jittor affine LayerNorm to the final axis of an OFT activation."""
    weight, bias = module.weight, module.bias
    width = int(x.shape[-1])
    if width not in (2560, 5120) or tuple(module.normalized_shape) != (width,):
        raise ValueError(f"Unsupported OFT LayerNorm input shape: {tuple(x.shape)}")
    if any(v is None or tuple(v.shape) != (width,) for v in (weight, bias)):
        raise ValueError("OFT LayerNorm requires one weight and bias per channel")
    inputs = (x, weight, bias)
    if any(str(v.dtype).split(".")[-1] != "float32" for v in inputs):
        raise TypeError("OFT LayerNorm expects FP32 input, weight and bias")
    if str(x.device).split(":")[0] != "cuda" or not jt.flags.no_grad:
        raise RuntimeError("OFT LayerNorm requires CUDA and jt.no_grad()")
    return jt.code(x.shape, x.dtype, [v.contiguous() for v in inputs],
                   cuda_header=_HEADER, cuda_src=_LAUNCH, data={"eps": float(module.eps)})
