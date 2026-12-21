"""Jittor CUDA normalization and cuBLASLt projection for Qwen3-VL."""
from functools import lru_cache
from importlib import import_module
from types import FunctionType


_WELFORD_HEADER = r"""
struct FrameMoments { float mean, m2, count; };

// Both supported row widths give all 128 threads observations.
static __device__ __forceinline__ FrameMoments merge_frame_moments(
        FrameMoments lower, FrameMoments upper) {
    float count = upper.count + lower.count;
    float inv = __frcp_rn(count);
    float wu = upper.count * inv, wl = lower.count * inv;
    float diff = lower.mean - upper.mean;
    float mean = fmaf(wu, upper.mean, wl * lower.mean);
    float m2 = fmaf(diff * diff * upper.count, wl, upper.m2 + lower.m2);
    return {mean, m2, count};
}

static __global__ void frame_layer_norm(const float* x, const float* gamma,
        const float* beta, float* out, float eps) {
    const int width = NORMALIZED_WIDTH, threads = 128;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const float* row = x + blockIdx.x * width;
    FrameMoments s = {0.f, 0.f, 0.f};
    for (int first = tid * 4; first < width; first += 4 * threads) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float value = row[first + j];
            float delta = value - s.mean;
            s.count += 1.f;
            s.mean = fmaf(delta, __frcp_rn(s.count), s.mean);
            s.m2 = fmaf(delta, value - s.mean, s.m2);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        FrameMoments other = {
            __shfl_down_sync(0xffffffffu, s.mean, offset),
            __shfl_down_sync(0xffffffffu, s.m2, offset),
            __shfl_down_sync(0xffffffffu, s.count, offset)
        };
        s = merge_frame_moments(s, other);
    }
    __shared__ FrameMoments warps[4];
    if (lane == 0) warps[warp] = s;
    __syncthreads();
    #pragma unroll
    for (int offset = 2; offset > 0; offset /= 2) {
        if (lane == 0 && warp < offset)
            warps[warp] = merge_frame_moments(warps[warp], warps[warp + offset]);
        __syncthreads();
    }
    float mean = warps[0].mean;
    float rstd = rsqrtf(warps[0].m2 / float(width) + eps);
    for (int i = tid; i < width; i += threads)
        out[blockIdx.x * width + i] = fmaf(gamma[i], rstd * (row[i] - mean), beta[i]);
}
"""


def _layer_norm(policy, layer, x):
    jt = policy.model.jt
    width = int(x.shape[-1])
    if width not in (1024, 4096) or tuple(layer.normalized_shape) != (width,):
        raise ValueError("Expected a 1024- or 4096-wide vision LayerNorm")
    with policy.torch.autocast("cuda", enabled=False), jt.flag_scope(amp_reg=0):
        inputs = [v.float().contiguous() for v in (x, layer.weight, layer.bias)]
        return jt.code(
            x.shape, "float32", inputs, cuda_header=_WELFORD_HEADER.replace("NORMALIZED_WIDTH", str(width)),
            cuda_src=f"""
                frame_layer_norm<<<in0->num / {width}, 128>>>(
                    in0_p, in1_p, in2_p, out0_p, static_cast<float>(data["eps"]));
                CHECK(0 == cudaGetLastError());
            """, data={"eps": float(layer.eps)},
        )


@lru_cache(maxsize=1)
def _qkv_operator():
    # Upstream's template reads these parameters from module globals and caches
    # generated code by shape/dtype alone. Bind the original two function
    # bodies to private settings so cache entries and concurrent calls in the
    # upstream module retain their own workspace and heuristic policy.
    lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    settings = dict(vars(lt), _WORKSPACE=1 << 20, _CANDIDATES=1)

    def bind(function):
        return FunctionType(function.__code__, settings, function.__name__,
                            function.__defaults__, function.__closure__)

    # The validated visual linear layers have 128 or 512 rows. In this range
    # lt._source always selects the cuBLASLt template directly.
    settings["_source"] = lru_cache(maxsize=8)(bind(lt._source_cublaslt))
    return bind(lt.lt_linear_cuda)
