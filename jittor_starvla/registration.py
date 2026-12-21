"""Public jittor.module_patches integration for StarVLA framework discovery."""
from functools import wraps
from importlib import import_module
import os
from pathlib import Path
from types import FunctionType

from ._pins import check_runtime, check_source, source_root

_BASE = "starVLA.model.framework.base_framework"
_RELATIVE = Path(*_BASE.split(".")).with_suffix(".py")
_MODELS = frozenset({"QwenOFT", "QwenPI", "QwenPI_v3", "QwenGR00T", "QwenDual"})


def _selective_builder(original):
    """Use upstream validation, registry, warnings and construction unchanged."""
    @wraps(original)
    def build_framework(cfg):
        name = getattr(getattr(cfg, "framework", None), "name", None)
        if not isinstance(name, str) or name not in _MODELS:
            return original(cfg)

        def discover():
            import_module(f"starVLA.model.framework.VLM4A.{name}")

        # Restrict discovery for this call only. Changing the real module's
        # scan function or its _FRAMEWORKS_IMPORTED flag affects other users.
        namespace = dict(original.__globals__, _auto_import_framework_modules=discover)
        builder = FunctionType(original.__code__, namespace, original.__name__,
                               original.__defaults__, original.__closure__)
        builder.__kwdefaults__ = original.__kwdefaults__
        return builder(cfg)

    build_framework._starvla_owner = _selective_builder
    return build_framework


def patch_framework(module):
    """Called after import, inside Jittor's ownership-aware runtime hook."""
    if module.__name__ != _BASE or not getattr(module, "__file__", None):
        raise RuntimeError(f"Expected a source module for {_BASE}")
    file = Path(module.__file__).resolve()
    if len(file.parents) < 4 or file != file.parents[3] / _RELATIVE:
        raise RuntimeError(f"Unexpected StarVLA module location: {file}")
    if os.environ.get("STARVLA_DIR") and file.parents[3] != source_root():
        raise RuntimeError(f"Imported StarVLA outside STARVLA_DIR: {file}")
    check_source(file.parents[3])
    check_runtime()

    original = getattr(module, "build_framework", None)
    if getattr(original, "_starvla_owner", None) is _selective_builder:
        return False
    if (not isinstance(original, FunctionType) or original.__globals__ is not vars(module)
            or original.__code__.co_name != "build_framework"
            or Path(original.__code__.co_filename).resolve() != file
            or "_auto_import_framework_modules" not in original.__code__.co_names):
        raise RuntimeError(f"Cannot replace a foreign or changed {_BASE}.build_framework")

    from jittor.compat.module_patcher import patch_method

    return patch_method(module, "build_framework", _selective_builder(original), expected=original)


# The pinned patcher propagates failures for required callbacks instead of
# allowing the model to continue with a partially applied adapter.
patch_framework._jittor_required_patch = True


def register(register_module_patch):
    """Register one stable callback. Do not import frameworks or activate them."""
    register_module_patch(_BASE, patch_framework)


def install():
    """Arm the same callback when running launchers from a source checkout."""
    check_runtime()
    from jittor.compat.module_patcher import install_module_patches, register_module_patch
    from jittor.compat.transaction import active_transaction

    register(register_module_patch)
    return install_module_patches(load_entry_points=False, transaction=active_transaction())


def release():
    """Revert owned changes without uninstalling other Jittor plugins."""
    from jittor.compat.module_patcher import release_module_patch_hooks

    release_module_patch_hooks(_BASE)
