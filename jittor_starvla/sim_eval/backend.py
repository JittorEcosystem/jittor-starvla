"""Start StarVLA on the selected backend before any model imports."""

import importlib.machinery
import os
import sys


def check(jt, torch):
    if jt is None:
        if not str(getattr(torch._C, "__file__", "")).endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
            raise RuntimeError("The selected environment does not provide native PyTorch")
        return
    if not isinstance(torch.zeros(1, device="cuda"), jt.Var):
        raise TypeError("Expected a Jittor tensor")
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    native = [
        k
        for k, m in tuple(sys.modules.items())
        if k.startswith("torch.") and str(getattr(m, "__file__", "")).endswith(suffixes)
    ]
    if native:
        raise RuntimeError(f"Native torch extensions in Jittor process: {native}")


def activate(opt):
    if "torch" in sys.modules:
        raise RuntimeError("Start a clean worker for each backend")
    from .._pins import check_source

    root = check_source(opt.star)
    os.environ["STARVLA_DIR"] = str(root)
    sys.path.insert(0, str(root))
    jt = None
    if opt.backend == "jittor":
        opt.runtime.mkdir(exist_ok=True, parents=True)
        os.environ.update(JT_USE_CUDA="1", JITTOR_TORCH_ALLOW_STUB="0")
        import jittor as jt
        from jittor.compat.shim import activate as shim

        rt = shim(
            project_root=root,
            runtime_root=opt.runtime,
            configure_cuda=True,
            inference=True,
            auto_scan_extensions=False,
            build_extensions=False,
            local_home=False,
        )
        sys.path.insert(0, str(rt["shim_site"]))
        from ..registration import install

        install()
        jt.flags.auto_graph_replay = 0
    import torch

    check(jt, torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for name, value in (("flash", False), ("mem_efficient", False), ("math", True), ("cudnn", False)):
        fn = getattr(torch.backends.cuda, "enable_" + name + "_sdp", None)
        if fn is not None:
            fn(value)
    print("backend", opt.backend, torch.__file__, file=sys.stderr, flush=True)
    return jt, torch
