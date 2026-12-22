"""Exercise inventory contracts with synthetic modules, without loading model packages."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import model_inventory as inventory


class ModelInventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / inventory.FRAMEWORK / "family"
        self.folder.mkdir(parents=True)
        self.files = []
        self.module("A", '@FRAMEWORK_REGISTRY.register("Alias")\n@FRAMEWORK_REGISTRY.register("A")\n'
                         'class First: pass\nraise AssertionError("never execute source while scanning")\n')
        self.module("B", '@FRAMEWORK_REGISTRY.register("Custom-B")\nclass Second: pass\n')
        for mock in (patch.object(inventory.checkout, "validate", return_value=self.root),
                     patch.object(inventory.upstream_inventory, "git",
                                  side_effect=lambda *args: "\0".join(reversed(self.files)).encode() + b"\0")):
            mock.start()
            self.addCleanup(mock.stop)

    def module(self, name, data):
        file = self.folder / (name + ".py")
        file.write_text(data, encoding="utf-8")
        self.files.append(file.relative_to(self.root).as_posix())

    def test_list_reads_only_pinned_top_level_class_decorators(self):
        self.module("Ignored", '''
# @FRAMEWORK_REGISTRY.register("comment")
@TOOL_REGISTRY.register("tool")
class Unrelated: pass
def factory():
    @FRAMEWORK_REGISTRY.register("nested")
    class Hidden: pass
''')
        (self.folder / "Untracked.py").write_text("syntax error")
        with patch.object(inventory.runner, "activate") as activate, redirect_stdout(io.StringIO()) as out:
            self.assertEqual(inventory.main(["--source", str(self.root), "--list"]), 0)
        activate.assert_not_called()
        result = json.loads(out.getvalue())
        self.assertEqual(result["scope"], "static-declarations")
        self.assertEqual((result["total"], result["registry_names"]), (2, 3))
        first, second = result["models"]
        self.assertEqual(first["module"], "starVLA.model.framework.family.A")
        self.assertEqual((first["name"], first["aliases"]), ("A", ["Alias"]))
        self.assertEqual((second["name"], second["aliases"]), ("Custom-B", []))

    def test_ambiguous_source_fails_loudly(self):
        self.module("C", '@FRAMEWORK_REGISTRY.register("Alias")\nclass Third: pass\n')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            inventory.discover(self.root)
        self.module("C", '@FRAMEWORK_REGISTRY.register(unknown)\nclass Third: pass\n')
        self.files.pop()
        with self.assertRaisesRegex(ValueError, "syntax"):
            inventory.discover(self.root)

    def fake_backend(self, failures=None):
        rows = inventory.discover(self.root)
        modules, registry = {}, {}
        for row in rows:
            cls = type(row["class_name"], (), {"__module__": row["module"]})
            registry.update(dict.fromkeys([row["name"], *row["aliases"]], cls))
            modules[row["module"]] = SimpleNamespace(
                __file__=str(self.root / row["source"]), **{row["class_name"]: cls})
        tools = SimpleNamespace(FRAMEWORK_REGISTRY=SimpleNamespace(list=registry.copy))

        def load(name):
            if failures and name.rpartition(".")[2] in failures:
                raise failures[name.rpartition(".")[2]]
            return modules[name]

        for mock in (patch.dict(sys.modules, {"starVLA.model.tools": tools}),
                     patch.object(inventory.runner, "prepare"), patch.object(inventory.runner, "activate"),
                     patch.object(inventory.importlib, "import_module", side_effect=load)):
            mock.start()
            self.addCleanup(mock.stop)
        return rows, registry, modules

    def run_report(self, expected):
        path = self.root / "output/imports.json"
        args = ["--backend", "pytorch", "--report", str(path), "--source", str(self.root)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(inventory.main(args), expected)
        with self.assertRaises(FileExistsError):
            inventory.main(args)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_complete_report_verifies_alias_identity(self):
        self.fake_backend()
        report = self.run_report(0)
        self.assertEqual((report["imported"], report["passed"], report["failed"]), (2, 2, 0))
        self.assertEqual(report["models"][0]["registered_names"], ["A", "Alias"])
        self.assertEqual(report["scope"], "cpu-import-and-registration-only")
        inventory.runner.prepare.assert_called_once_with(self.root)
        inventory.runner.activate.assert_called_once()

    def test_failed_imports_do_not_hide_later_models(self):
        self.module("C", '@FRAMEWORK_REGISTRY.register("C")\nclass Third: pass\n')
        error = RuntimeError("model wrapper failed")
        error.__cause__ = ModuleNotFoundError("missing camera", name="camera")
        self.fake_backend({"A": error, "B": SystemExit(4)})
        report = self.run_report(1)
        self.assertEqual((report["imported"], report["passed"], report["failed"]), (1, 1, 2))
        self.assertEqual(report["missing_dependencies"], ["camera"])
        a, b, c = report["models"]
        self.assertIn("missing camera", a["traceback"])
        self.assertIn("SystemExit: 4", b["error"])
        self.assertEqual(c["status"], "passed")

    def test_wrong_owner_shadowed_source_and_fallback_are_failures(self):
        rows, registry, modules = self.fake_backend()
        registry["Alias"] = registry["Custom-B"]
        inventory.check_imports(self.root, rows)
        for row in rows:
            self.assertEqual(row["status"], "registry_failed")
            self.assertIn("Alias", row["error"])
        registry["Alias"] = registry["A"]
        modules[rows[0]["module"]].__file__ = str(self.root / "shadow.py")
        rows = inventory.discover(self.root)
        counts = iter([0, 0, 0, 1])
        inventory.check_imports(self.root, rows, lambda: next(counts))
        self.assertIn("origin", rows[0]["error"])
        self.assertEqual((rows[1]["status"], rows[1]["fallback_delta"]), ("fallback", 1))

    def test_blocked_setup_writes_failure_before_imports(self):
        with patch.object(inventory.runner, "prepare", side_effect=ValueError("invalid environment")), \
                patch.object(inventory, "check_imports") as check:
            record = self.run_report(1)
        self.assertEqual(record["phase"], "backend")
        self.assertIn("invalid environment", record["error"])
        check.assert_not_called()

    def test_backend_requires_a_report_destination(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            inventory.main(["--backend", "jittor"])


if __name__ == "__main__":
    unittest.main()
