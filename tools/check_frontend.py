"""Host-only contract for the installed, pinned Jittor frontend and adapter wheels.

Run with python -I in a disposable environment without the native Jittor core.
The concrete model classes and full tensor runtime are outside this check.
"""
import argparse
import ast
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "compatibility.json").read_bytes())
TARGET = "starVLA.model.framework.base_framework"
ENTRY = CONFIG["entry_point"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_frontend():
    """Check PEP 610 provenance as well as the version of the installed frontend."""
    pin = CONFIG["framework_source"]
    dist = metadata.distribution("jittor-compat")
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    url = "https://codeload.github.com/Jittor/jittor/tar.gz/" + pin["compat_commit"]
    require(dist.version == pin["version"] and origin.get("url") == url
            and origin.get("subdirectory") == "compat", f"Install jittor-compat from {url}#subdirectory=compat")
    return Path(dist.locate_file("jittor/compat")).resolve()


def frontend_modules(folder):
    # compat/__init__ installs runtime aliases via jittor._runtime. Expose
    # only package search paths in this interpreter to skip that native boot.
    packages = {}
    for name, path in (("jittor", folder.parent), ("jittor.compat", folder),
                       ("jittor.compat.torch", folder / "torch")):
        module = ModuleType(name)
        module.__path__ = [str(path)]
        packages[name] = module
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(packages[parent], child, module)
    return packages


def definition(path, kind, name, namespace):
    """Compile exactly one definition. The rest of the file imports model libraries."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    node, = [node for node in tree.body if isinstance(node, kind) and node.name == name]
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def framework(source):
    base = ModuleType(TARGET)
    file = source / "starVLA/model/framework/base_framework.py"
    base.__file__ = str(file)
    base.logger = logging.getLogger(TARGET)
    registry = definition(source / "starVLA/model/tools.py", ast.ClassDef, "Registry", {})
    base.FRAMEWORK_REGISTRY = registry("frameworks")
    base._auto_import_framework_modules = lambda: None
    definition(file, ast.FunctionDef, "build_framework", vars(base))
    return base


def exercise(base, patcher, tx, plugin):
    original = base.build_framework
    report = patcher.install_module_patches(expected_entry_points=(ENTRY,))
    require(report.ok and any(r.kind == "entry_point" and r.name == ENTRY and r.status == "loaded"
                              for r in report.results), f"Adapter discovery failed: {report}")
    require(patcher.registered_module_patches() == {TARGET: (plugin.patch_framework,)},
            "Unexpected registration scope")
    installed = base.build_framework
    require(installed is not original, "The builder was not patched")
    require(plugin.install().ok and base.build_framework is installed, "Repeated installation replaced the builder")

    def discover(path):
        require(path == "starVLA.model.framework.VLM4A.QwenOFT", f"Unexpected model import: {path}")
        base.FRAMEWORK_REGISTRY.register("QwenOFT")(lambda cfg: cfg)

    cfg = SimpleNamespace(framework=SimpleNamespace(name="QwenOFT"))
    with patch.object(plugin, "import_module", discover):
        require(base.build_framework(cfg) is cfg, "Upstream builder lost the model configuration")
    plugin.release()
    require(base.build_framework is original, "Release failed to restore the upstream builder")

    transaction = tx.InstallTransaction("starvla-host")
    report = patcher.install_module_patches(load_entry_points=False, transaction=transaction)
    require(report.ok and base.build_framework is not original, "Transaction did not install the builder")
    transaction.rollback()
    require(base.build_framework is original, "Parent rollback failed to restore the builder")

    handle = plugin.patch_framework(base)
    require(patcher.restore_method(handle) and base.build_framework is original, "Direct restoration failed")
    handle = plugin.patch_framework(base)
    foreign = base.build_framework = object()
    require(not patcher.restore_method(handle) and base.build_framework is foreign,
            "Restoration overwrote an external owner")
    try:
        plugin.install()
    except RuntimeError as error:
        require("foreign" in str(error), f"Unexpected rejection: {error}")
    else:
        raise RuntimeError("The required callback did not reject an external builder")
    require(base.build_framework is foreign, "Rejected installation changed the external builder")
    base.build_framework = original

    require(plugin.install().ok, "Could not reinstall the callback")
    base.build_framework = foreign
    try:
        plugin.release()
    except tx.TransactionConflict:
        require(base.build_framework is foreign, "Rollback lost the external builder")
    else:
        raise RuntimeError("Expected an ownership conflict during rollback")
    base.build_framework = original
    require(plugin.install().ok and patcher.uninstall_module_patches(), "Finder uninstall failed")
    require(base.build_framework is original, "Uninstall did not restore the original builder")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=os.getenv("STARVLA_DIR") or ROOT / ".sources/starVLA")
    args = parser.parse_args()
    require(sys.flags.isolated, "Use python -I tools/check_frontend.py to exclude the source adapter")
    require(not {"jittor", "torch", "starVLA"}.intersection(sys.modules), "Expected a clean host interpreter")
    distribution = metadata.distribution(CONFIG["package"])
    require(distribution.version == CONFIG["version"], "Wrong adapter distribution")
    folder = verify_frontend()
    import jittor_starvla
    from jittor_starvla import _pins, registration

    require(Path(jittor_starvla.__file__).resolve()
            == Path(distribution.locate_file("jittor_starvla/__init__.py")).resolve(),
            "Use the built adapter wheel in this environment")
    require(not {"jittor", "torch", "starVLA"}.intersection(sys.modules), "Adapter import activated a framework")
    source = _pins.check_source(args.source)
    os.environ["STARVLA_DIR"] = str(source)
    base = framework(source)
    # This host has no native distribution. Check only the installed frontend
    # in place of the two-package runtime guard. Keep StarVLA source checks live.
    with patch.dict(sys.modules, {**frontend_modules(folder), TARGET: base}), \
            patch.object(registration, "check_runtime", verify_frontend):
        from jittor.compat import module_patcher as patcher, transaction

        for module in (patcher, transaction):
            require(Path(module.__file__).resolve().parent == folder, "Frontend was shadowed")
        try:
            exercise(base, patcher, transaction, registration)
        finally:
            patcher.uninstall_module_patches()
        require(not {"jittor._runtime", "torch", "transformers"}.intersection(sys.modules),
                "A native or model runtime was imported")
    print(f"Host contract passed: compat {_pins.JITTOR_COMMIT[:8]}, StarVLA {_pins.STARVLA_COMMIT[:8]}, "
          "installed entry point, registry, builder, rollback and ownership conflicts.")


if __name__ == "__main__":
    main()
