"""Use the pinned Jittor CPU sampler for the shim's default FP32 torch.rand."""

from pathlib import Path


def _uniform_header(source_root):
    # The upstream helper is private to rng_state.cc. Compile its exact source
    # in the Jittor CodeOp rather than maintaining a second implementation.
    source = (source_root / "src/runtime/rng_state.cc").read_text(encoding="utf-8")
    start = source.index("template<class T>\nT torch_uniform(TorchCpuNormal& state) {")
    end = source.index("\n}", start) + len("\n}")
    helper = source[start:end]
    return ('#include "runtime/rng_state.h"\n#include <limits>\n'
            'namespace jittor { namespace {\n' + helper + '\n} }\n')


def install():
    """Call after jittor.compat.shim.activate() in the current process."""
    import jittor as jt
    from jittor.compat.torch.installers import factories

    ctx = factories.get_install_context(jt)
    original = ctx.state["factory_implementations"]["rand"]
    if getattr(original, "_starvla_cpu_rand", False):
        return
    header = _uniform_header(Path(jt.__file__).resolve().parents[2])

    def uniform(*dimensions, dtype="float32"):
        shape = dimensions
        if len(dimensions) == 1 and not factories._is_dim(dimensions[0]):
            shape = tuple(dimensions[0])

        # Eagerly execute draws in call order, sharing randn's existing state.
        jt.sync_all()
        result = jt.code(shape, "float32", [], cpu_header=header, cpu_src="""
            auto& owner = runtime_rng_state();
            if (!owner.host_torch_normal)
                owner.host_torch_normal = std::make_shared<TorchCpuNormal>(owner.host_seed);
            for (index_t i = 0; i < out0->num; ++i)
                out0_p[i] = torch_uniform<float>(*owner.host_torch_normal);
        """)
        result.sync(device_sync=True)
        return result

    def rand(*args, **kwargs):
        # _invoke_factory has already entered the requested placement. All
        # other overloads retain the implementation installed by the shim.
        dtype = kwargs.get("dtype") or ctx.target_namespace.get_default_dtype()
        if (kwargs.keys() - {"size", "device", "dtype"}
                or factories._dtype_to_str(dtype) != "float32"
                or not factories._torch_cpu_normal_available(dtype)
                or factories._is_meta_device_request(kwargs.get("device"))
                or factories.in_meta_device_context()):
            return original(*args, **kwargs)
        size = kwargs.get("size")
        if (size is not None and args) or (not args and size is None):
            return original(*args, **kwargs)
        dimensions = args if size is None else (size,)
        shape = factories._shape_tuple(dimensions[0]) if len(dimensions) == 1 else None
        if shape is None:
            shape = dimensions
        if not all(factories._is_dim(d) and d > 0 for d in shape):
            return original(*args, **kwargs)
        return factories._constructor_adapter("rand", uniform, True, *args, **kwargs)

    rand._starvla_cpu_rand = True
    factories._publish_factory(ctx.target_namespace, "rand", rand)
