"""Jittor inference-only precision options for DINOv2-S/14."""
from ..oft.ordered_norm import _HEADER, _LAUNCH

# 384 input values fill 96 of the 128 four-value lanes.
if _HEADER.count("float n = lo.n + hi.n;") != 1:
    raise RuntimeError("The shared LayerNorm merge operation has changed")
_HEADER = _HEADER.replace("float n = lo.n + hi.n;", """
    if (hi.n == 0.f) return lo;
    if (lo.n == 0.f) return hi;
    float n = lo.n + hi.n;""")


def layernorm(jt, torch, module, x):
    if int(x.shape[-1]) != 384 or x.device.type != "cuda" or not jt.flags.no_grad:
        raise ValueError("This adapter expects DINOv2-S/14 in CUDA inference")
    with torch.autocast('cuda', enabled=False), jt.flag_scope(amp_reg=0):
        inputs = [v.float().contiguous() for v in (x, module.weight, module.bias)]
        return jt.code(x.shape, "float32", inputs, cuda_header=_HEADER,
                       cuda_src=_LAUNCH, data={"eps": float(module.eps)})



# The same four-point stencil and clamp semantics as Jittor _interpolate.
_CUBIC = r"""
static __device__ __forceinline__ void coeffs(float t, float* coeff) {
    constexpr float a = -0.75f;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        float x = k ? 1.f - t : t;
        coeff[1 + k] = fmaf(fmaf(a + 2.f, x, -(a + 3.f)) * x, x, 1.f);
        float y = x + 1.f;
        coeff[3 * k] = fmaf(fmaf(fmaf(a, y, -5.f * a), y, 8.f * a), y, -4.f * a);
    }
}
static __device__ __forceinline__ float dot4(float* vals, float* weights) {
    return fmaf(vals[3], weights[3], fmaf(vals[2], weights[2],
           fmaf(vals[0], weights[0], vals[1] * weights[1])));
}
static __global__ void pos_map(const float *pixels, float *out, int numel,
                               int h, int w, int oh, int ow, float sx, float sy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    float y = fmaf(float((i / ow) % oh) + 0.5f, sy, -0.5f);
    float x = fmaf(float(i % ow) + 0.5f, sx, -0.5f);
    int r = int(floorf(y)), c = int(floorf(x));
    float a[4], b[4], lines[4];
    coeffs(y - r, a); coeffs(x - c, b);
    int base = (i / (oh * ow)) * (h * w);
    #pragma unroll
    for (int u=0; u < 4; ++u) {
        float vals[4];
        int row = max(0, min(h - 1, r + u - 1));
        #pragma unroll
        for (int v=0; v < 4; ++v) {
            int col = max(0, min(w - 1, c + v - 1));
            vals[v] = pixels[base + row * w + col];
        }
        lines[u] = dot4(vals, b);
    }
    out[i] = dot4(lines, a);
}
"""
_LAUNCH_CUBIC = r"""
    pos_map<<<(out0->num + 255) / 256, 256>>>(
        in0_p, out0_p, out0->num, int(data["h"]), int(data["w"]), int(data["oh"]), int(data["ow"]),
        float(data["inv_x"]), float(data["inv_y"]));
    CHECK(0 == cudaGetLastError());
"""


def resize_fma(jt, image, shape, sx, sy):
    params = {"inv_y": 1.0 / sx, "inv_x": 1.0 / sy,
              "h": int(image.shape[2]), "w": int(image.shape[3]),
              "oh": int(shape[2]), "ow": int(shape[3])}
    return jt.code(shape, "float32", [image.contiguous()], cuda_header=_CUBIC,
                   cuda_src=_LAUNCH_CUBIC, data=params)
