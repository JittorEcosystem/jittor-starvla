"""Offline checks for matrix provenance, evidence gates and bilingual rendering."""

import copy
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tools import support_matrix as matrix


class SupportMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = matrix.load_data(matrix.ROOT)

    def test_bilingual_pages_cover_the_same_ordered_cases(self):
        tasks, scope, pins, _, _ = self.data
        self.assertEqual(next(iter(tasks)), "unit-tests")
        self.assertIn("qwenpi-training", tasks)
        self.assertEqual(
            len(
                [
                    c
                    for c in scope["cases"].values()
                    if re.fullmatch("examples/simBenchmarks/[^/]+", c["upstream"][0])
                ]
            ),
            16,
        )
        for lang, suffix in (("zh", ".md"), ("en", ".en.md")):
            pages = matrix.render(self.data, lang)
            support = "\n".join(pages["support" + suffix])
            detail = "\n".join(pages["validation" + suffix])
            anchors = re.findall(r'<a id="([^"]+)"></a>', detail)
            self.assertEqual(anchors, [*tasks, "history"])
            self.assertEqual(support.count(pins["upstream"]["source_commit"]), len(tasks))
            for task in tasks:
                self.assertEqual(support.count(f"(validation{suffix}#{task})"), 3)
                self.assertIn(tasks[task][lang], support)
            cpu_case = detail.split('<a id="unit-tests">', 1)[1].split("<a id=", 1)[0]
            self.assertIn("CPU **", cpu_case)
        self.assertEqual(matrix.generate(), len(tasks))

    def test_history_cannot_promote_a_device(self):
        tasks, scope, pins, _, history = self.data
        changed = copy.deepcopy(history)
        changed["notes"]["libero"]["en"] = "Outdated experiment"
        for lang, file in (("en", "support.en.md"), ("zh", "support.md")):
            baseline = matrix.render((tasks, scope, pins, {}, history), lang)[file]
            revised = matrix.render((tasks, scope, pins, {}, changed), lang)[file]
            self.assertEqual(baseline, revised)
            label = matrix.STATUS["unverified"][int(lang == "en")]
            self.assertEqual("\n".join(baseline).count(f"[{label}]"), len(tasks) * 3)

    def test_missing_or_dirty_evidence_is_rejected(self):
        _, scope, pins, _, _ = self.data
        cases = scope["cases"]
        sample = dict(
            case="unit-tests",
            device="cpu",
            status="verified",
            pins=pins,
            scope_sha256=matrix.case_hash(cases["unit-tests"]),
            engine="jittor",
            hardware="synthetic host",
            raw_sha256="b" * 64,
            passed_nodes=sorted(matrix.unit_nodes()),
            adapter_sha256=matrix.adapter_digest(),
            setup_ok=True,
            teardown_ok=True,
            device_resident=True,
            reviewed=True,
            skipped=0,
            failed=0,
            xfail=0,
            collection_errors=0,
            fallback_delta=0,
            full_scope=True,
        )
        self.assertIn(("unit-tests", "cpu"), matrix.check_runs({"sample": sample}, cases, pins))
        for invalid in (["synthetic"], sample["passed_nodes"][:-1], sample["passed_nodes"] * 2):
            with self.assertRaises(ValueError):
                matrix.check_runs({"sample": dict(sample, passed_nodes=invalid)}, cases, pins)
        changes = dict(
            pins={},
            adapter_sha256="e" * 64,
            scope_sha256="0" * 64,
            device="unknown",
            hardware="",
            passed_nodes=[],
            raw_sha256="",
            engine="torch",
            reviewed=False,
            setup_ok=False,
            teardown_ok=False,
            device_resident=False,
            skipped=1,
            xfail=1,
            failed=1,
            fallback_delta=1,
            collection_errors=1,
            full_scope=False,
            status="blocked",
        )
        for field, value in changes.items():
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                matrix.check_runs({"sample": dict(sample, **{field: value})}, cases, pins)
        with self.assertRaises(ValueError):
            matrix.check_runs({"sample": sample, "copy": sample}, cases, pins)

    def test_openlambda_rejects_stale_code_and_incomplete_full_runs(self):
        _, scope, pins, runs, _ = self.data
        record = runs.get(("openlambda", "cpu"))
        if record is None:
            self.skipTest("No current OpenLambda CPU evidence")
        name, row = record
        for changes in ({"launcher_sha256": {}}, {"passed_nodes": row["passed_nodes"][:-1]},
                        {"device": "cuda"}, {"fallback_delta": 1}):
            with self.subTest(field=next(iter(changes))), self.assertRaises(ValueError):
                matrix.check_runs({name: dict(row, **changes)}, scope["cases"], pins)

    def test_drift_and_stale_lock_are_rejected_offline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copyfile(matrix.ROOT / "compatibility.json", root / "compatibility.json")
            shutil.copytree(matrix.ROOT / "support", root / "support")
            matrix.generate(root, update=True)
            matrix.generate(root)
            page = root / "docs" / "validation.en.md"
            page.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation.en.md"):
                matrix.generate(root)
            self.assertEqual(page.read_text(encoding="utf-8"), "changed")
            lock = root / "compatibility.json"
            old = self.data[2]["upstream"]["source_commit"]
            lock.write_text(lock.read_text(encoding="utf-8").replace(old, "1" * 40), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pins"):
                matrix.generate(root, update=True)
            self.assertEqual(page.read_text(encoding="utf-8"), "changed")


if __name__ == "__main__":
    unittest.main()
