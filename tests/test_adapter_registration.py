"""Host contract for the import hook. No backend or simulator is required."""
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import jittor_starvla
from jittor_starvla import registration as plugin


# The pinned builder discovers modules, looks up the class and forwards cfg.
# Its real dependencies are not needed to exercise callback ownership.
_BUILDER = """
def build_framework(cfg):
    if not hasattr(cfg, "framework"):
        raise ValueError("framework")
    _auto_import_framework_modules()
    return FRAMEWORK_REGISTRY[cfg.framework.name](cfg)
"""


def _cfg(name):
    return SimpleNamespace(framework=SimpleNamespace(name=name))


class EntryPoint(unittest.TestCase):
    def test_import_and_discovery_are_inert(self):
        subprocess.run(
            [sys.executable, "-B", "-S", "-c", """
import os, sys
env, path, finders = dict(os.environ), sys.path[:], sys.meta_path[:]
import jittor_starvla
calls = []
assert jittor_starvla.register(lambda *args: calls.append(args)) is None
assert len(calls) == 1
assert os.environ == env and path == sys.path and finders == sys.meta_path
assert not set(sys.modules).intersection({"jittor", "starVLA", "torch", "numpy", "transformers"})
"""],
            cwd=Path(__file__).resolve().parents[1], check=True,
        )

    def test_registration_identity_and_scope(self):
        calls = []
        for _ in range(2):
            jittor_starvla.register(lambda *args: calls.append(args))
        self.assertEqual(calls, [("starVLA.model.framework.base_framework", plugin.patch_framework)] * 2)
        self.assertTrue(calls[0][1]._jittor_required_patch)


class BuilderHook(unittest.TestCase):
    def setUp(self):
        module = self.module = ModuleType(plugin._BASE)
        module.__file__ = str(Path.cwd() / "mock" / plugin._RELATIVE)
        self._scope(patch.object(os, "environ", dict(os.environ, STARVLA_DIR=str(Path.cwd() / "mock"))))
        module._auto_import_framework_modules = self.scan = Mock()
        module.FRAMEWORK_REGISTRY = {}
        exec(compile(_BUILDER, module.__file__, "exec"), vars(module))
        self.original = module.build_framework
        patcher = self.patcher = ModuleType("jittor.compat.module_patcher")
        patcher.patch_method = Mock(side_effect=self._install)
        patcher.register_module_patch = Mock()
        patcher.release_module_patch_hooks = Mock()
        patcher.install_module_patches = Mock()
        tx = self.transaction = ModuleType("jittor.compat.transaction")
        tx.active_transaction = Mock(return_value=object())
        self._scope(patch.dict(sys.modules, {patcher.__name__: patcher, tx.__name__: tx}))
        self.source = self._scope(patch.object(plugin, "check_source"))
        self.runtime = self._scope(patch.object(plugin, "check_runtime"))

    def _scope(self, context):
        value = context.start()
        self.addCleanup(context.stop)
        return value

    def _install(self, owner, name, replacement, expected):
        self.assertIs(owner, self.module)
        self.assertIs(expected, getattr(owner, name))
        setattr(owner, name, replacement)
        return replacement

    def test_targeted_discovery_and_idempotence(self):
        calls = []
        def discover(module_name):
            calls.append(module_name)
            name = module_name.rsplit(".", 1)[-1]
            self.module.FRAMEWORK_REGISTRY[name] = lambda cfg: cfg

        with patch.object(plugin, "import_module", side_effect=discover):
            plugin.patch_framework(self.module)
            self.assertFalse(plugin.patch_framework(self.module))
            self.assertFalse(calls)
            for name in sorted(plugin._MODELS):
                cfg = _cfg(name)
                self.assertIs(self.module.build_framework(cfg), cfg)
                self.assertEqual(calls[-1], "starVLA.model.framework.VLM4A." + name)
            self.assertEqual(len(calls), 5)
        self.assertIs(self.module._auto_import_framework_modules, self.scan)
        self.scan.assert_not_called()
        self.patcher.patch_method.assert_called_once()

    def test_invalid_and_unknown_configs_retain_upstream_behavior(self):
        plugin.patch_framework(self.module)
        with self.assertRaisesRegex(ValueError, "framework"):
            self.module.build_framework(None)
        with self.assertRaises(KeyError):
            self.module.build_framework(_cfg("Other"))
        self.scan.assert_called_once_with()

    def test_failed_import_leaves_scan_intact(self):
        plugin.patch_framework(self.module)
        with patch.object(plugin, "import_module", side_effect=ImportError("dependency")):
            with self.assertRaisesRegex(ImportError, "dependency"):
                self.module.build_framework(_cfg("QwenPI"))
        self.assertIs(self.module._auto_import_framework_modules, self.scan)
        self.scan.assert_not_called()

    def test_changed_source_or_runtime_fails_before_patching(self):
        for guard in (self.source, self.runtime):
            with self.subTest(guard=guard):
                guard.side_effect = RuntimeError("guard")
                with self.assertRaisesRegex(RuntimeError, "guard"):
                    plugin.patch_framework(self.module)
                guard.side_effect = None
                self.assertIs(self.module.build_framework, self.original)
        self.patcher.patch_method.assert_not_called()

    def test_refuse_foreign_builder_and_path(self):
        foreign = self.module.build_framework = lambda cfg: None
        with self.assertRaisesRegex(RuntimeError, "foreign"):
            plugin.patch_framework(self.module)
        self.assertIs(self.module.build_framework, foreign)
        self.module.__file__ = __file__
        with self.assertRaisesRegex(RuntimeError, "location"):
            plugin.patch_framework(self.module)
        self.patcher.patch_method.assert_not_called()

    def test_refuse_shadow_checkout(self):
        os.environ["STARVLA_DIR"] = str(Path.cwd() / "elsewhere")
        with self.assertRaisesRegex(RuntimeError, "STARVLA_DIR"):
            plugin.patch_framework(self.module)
        self.patcher.patch_method.assert_not_called()

    def test_transaction_and_targeted_release(self):
        plugin.install()
        self.patcher.register_module_patch.assert_called_once_with(plugin._BASE, plugin.patch_framework)
        self.patcher.install_module_patches.assert_called_once_with(
            load_entry_points=False, transaction=self.transaction.active_transaction.return_value,
        )
        plugin.release()
        self.patcher.release_module_patch_hooks.assert_called_once_with(plugin._BASE)
