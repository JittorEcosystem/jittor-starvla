"""Use the pinned Jittor training linear with a single cuBLASLt forward heuristic."""
from functools import lru_cache, partial
from importlib import import_module
from types import FunctionType


def _aligned_bias_source(code):
    """Set gemm_and_bias pointer preferences on a private copy of the upstream CUDA source."""
    cache_anchor = "JtLtChoice& choice = choices[slot];"
    preference_anchor = "cublasLtMatmulHeuristicResult_t cand[1];"
    if code.count(cache_anchor) != 1 or code.count(preference_anchor) != 1:
        raise RuntimeError("The pinned Jittor Lt source layout differs")
    alignment = """
    auto alignment_of = [](const void* ptr) {
        uint32_t n = 256;
        while (reinterpret_cast<uintptr_t>(ptr) % n) n /= 2;
        return n;
    };
    const uint32_t aa = alignment_of(in1_p), ab = alignment_of(in0_p);
    const uint32_t ac = alignment_of(out0_p), ad = alignment_of(in2_p);
    const uint64_t key = (uint64_t(aa) << 27) | (uint64_t(ab) << 18) | (uint64_t(ac) << 9) | ad;
    static uint64_t last_key[3] = {};
    if (last_key[slot] != key) {
        choices[slot] = JtLtChoice{};
        last_key[slot] = key;
    }
    """
    preferences = "\n".join(
        f"cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_{k}_BYTES, "
        f"&a{k.lower()}, sizeof(a{k.lower()}));" for k in "ABCD")
    return code.replace(cache_anchor, alignment + cache_anchor).replace(
        preference_anchor, preferences + "\n" + preference_anchor)


@lru_cache(maxsize=1)
def _first_training_product():
    lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    # ATen's CUBLASLT_WORKSPACE_SIZE defaults to 1024 KiB, independent of CUBLAS_WORKSPACE_CONFIG.
    workspace = 1 << 20
    local = dict(vars(lt), _WORKSPACE=workspace, _CANDIDATES=1, _capture_tuning=lambda dtype: False)

    def bind(function):
        bound = FunctionType(function.__code__, local, function.__name__, function.__defaults__, function.__closure__)
        bound.__kwdefaults__ = function.__kwdefaults__
        return bound

    compiled = bind(lt._gemm_source.__wrapped__)

    @lru_cache(maxsize=128)
    def source(*args, **kwargs):
        code = compiled(*args, **kwargs)
        if kwargs.get("forward_bias"):
            return _aligned_bias_source(code)
        return code

    local["_gemm_source"] = source
    local["lt_linear_gemm_cuda"] = bind(lt.lt_linear_gemm_cuda)

    class Product(lt._LtLinearProduct):
        execute = bind(lt._LtLinearProduct.execute)

    # Match the ordinary linear VJP as two matrix products and one sum.
    # The dtype casts on the edges still send BF16 gradients to BF16 leaves.
    class ReferenceProduct(Product):
        def grad(self, dy):
            if dy is None:
                return (None, None) + (None,) * self.has_bias
            import torch
            with torch.autocast(device_type="cuda", enabled=False):
                g = dy.reshape(-1, self.cout)
                x = self.x.reshape(-1, self.cin)
                dx = torch.mm(g, self.weight).reshape(self.x.shape) if self.wants_dx else None
                dw = torch.mm(g.transpose(0, 1), x)
                return (dx, dw) + ((g.sum(0),) if self.has_bias else ())

    return ReferenceProduct


def fixed_linear(torch, module, x, key_bias):
    with torch.autocast(device_type="cuda", enabled=False):
        x, w = x.float(), module.weight.float()
        bias = module.bias.float()
        product = _first_training_product()
        if key_bias:
            from .key_bias import key_bias_product
            product = key_bias_product(product)
        return product(fuse_bias=True)(x.contiguous(), w.contiguous(), bias.contiguous())


def install_head_linears(head, torch):
    for name, module in head.named_modules():
        if isinstance(module, torch.nn.Linear) and module.bias is not None and min(module.weight.shape) > 1:
            module.forward = partial(fixed_linear, torch, module, key_bias=name.endswith(".attn1.to_k"))
