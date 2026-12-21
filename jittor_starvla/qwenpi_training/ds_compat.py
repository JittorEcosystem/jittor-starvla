"""Single-process Jittor + DeepSpeed 0.16.9. No upstream files are changed.

The optional Elastic capability follows Jittor 0a23c2410cf3,
adapters/jittor_adapters/deepspeed/bootstrap.py:54-55, 221-226.
This project ports only the matching capability check, not the 0.19.7 package.
"""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys


ELASTIC_HASH = "fa66cffd55fe492b2d64aac4a748641707b3aa5f6990012fc71dc1c4c3b6fa27"


def static_only():
    return False


def restrict_elastic(module):
    from jittor.compat.module_patcher import patch_method
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != ELASTIC_HASH:
        raise RuntimeError("Unexpected DeepSpeed Elastic source")
    if module.is_torch_elastic_compatible is not static_only:
        patch_method(module, "is_torch_elastic_compatible", static_only, module.is_torch_elastic_compatible)


restrict_elastic._jittor_required_patch = True


def install():
    from jittor.compat.module_patcher import install_module_patches, register_module_patch
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or os.environ.get("TORCHELASTIC_RUN_ID"):
        raise ValueError("This adapter only covers static single-process training")
    if "deepspeed" in sys.modules:
        raise RuntimeError("Install the adapter before importing DeepSpeed")
    if importlib.metadata.version("deepspeed").split("+")[0] != "0.16.9":
        raise ValueError("Expected StarVLA's DeepSpeed 0.16.9")
    register_module_patch("deepspeed.elasticity.utils", restrict_elastic)
    install_module_patches(load_entry_points=False)


def verify():
    import deepspeed
    from deepspeed.elasticity import is_torch_elastic_compatible
    if (is_torch_elastic_compatible is not static_only or is_torch_elastic_compatible()
            or "deepspeed.elasticity.elastic_agent" in sys.modules
            or deepspeed.__version__.split("+")[0] != "0.16.9"):
        raise RuntimeError("DeepSpeed static-mode adapter was not applied as expected")
