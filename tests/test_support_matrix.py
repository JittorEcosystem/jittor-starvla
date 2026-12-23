"""Offline checks for matrix provenance, evidence gates and bilingual rendering."""

import copy
import json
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
        tasks, scope, pins, runs, history = self.data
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
        executions = []
        for task in tasks:
            for device in matrix.DEVICES:
                run_id, run = runs.get((task, device), (None, {}))
                if run.get("status") in ("partial", "verified"):
                    executions.append(run_id)
        for lang, suffix in (("zh", ".md"), ("en", ".en.md")):
            pages = matrix.render(self.data, lang)
            support = "\n".join(pages["support" + suffix])
            detail = "\n".join(pages["validation" + suffix])
            anchors = re.findall(r'<a id="([^"]+)"></a>', detail)
            self.assertEqual(anchors, [*tasks, *(f"execution-{i}" for i in executions), "history"])
            self.assertTrue(set(re.findall(r"\]\(#([^)]+)\)", detail)) <= set(anchors))
            self.assertIn(f"(testing{suffix}#acceptance-criteria)", support)
            self.assertIn(f"(validation{suffix})", support)
            self.assertIn(f"(../support/README{suffix}#validation-template)", detail)
            for page, anchor in (("support/README", "validation-template"), ("docs/testing", "acceptance-criteria")):
                target = (matrix.ROOT / (page + suffix)).read_text(encoding="utf-8")
                self.assertEqual(target.count(f'<a id="{anchor}"></a>'), 1)
            self.assertNotIn("#history", support)
            self.assertNotIn("support/results.json", detail)
            self.assertIn(history["overview"][lang], detail.split('<a id="history"></a>')[1])
            rows = [line for line in support.splitlines() if line.startswith("| ")]
            self.assertTrue(rows[0].endswith("| NVIDIA / CUDA | AMD / ROCm | Ascend |"))
            self.assertEqual(len(rows), len(tasks) + 1)
            for row, task in zip(rows[1:], tasks):
                section = detail.split(f'<a id="{task}"></a>', 1)[1].split('<a id="', 1)[0]
                self.assertIn(f"## {tasks[task][lang]}\n", section)
                paths = scope["cases"][task]["upstream"]
                for path in paths:
                    self.assertIn(matrix.official(path, pins["upstream"]["source_commit"]), section)
                target = (f"testing{suffix}" if task == "unit-tests"
                          else matrix.official(paths[0], pins["upstream"]["source_commit"]))
                item, *devices = row.strip("| ").split(" | ")
                source = f"[{tasks[task][lang]}]({target})"
                cpu_id, cpu = runs.get((task, "cpu"), (None, {}))
                if cpu.get("status") == "verified":
                    n = len(cpu["passed_nodes"])
                    label = "CPU 测试通过" if lang == "zh" else "CPU tests passed"
                    source += f"<br>[{label} {n}/{n}](validation{suffix}#execution-{cpu_id})"
                self.assertEqual(item, source)
                self.assertEqual(len(devices), 3)
                self.assertNotIn("CPU", "".join(devices))
                self.assertEqual(row.count(f"(validation{suffix}#{task})"), 3)
                heading = ("| 设备 | 选定范围 | 整项验收 | 证据 | 未覆盖范围 |" if lang == "zh"
                           else "| Device | Selected scope | Full acceptance | Evidence | Not covered |")
                self.assertEqual(section.count(heading), 1)
                for device, label in matrix.DEVICES.items():
                    expected = device != "cpu" or (task, device) in runs
                    self.assertEqual(section.count(f"| {label} |"), int(expected))
                    if (task, device) not in runs:
                        continue
                    run_id, run = runs[task, device]
                    if run_id in executions:
                        self.assertEqual(section.count(f"(#execution-{run_id})"), 1)
                        summary = detail.split(f'<a id="execution-{run_id}"></a>', 1)[1].split('<a id="', 1)[0]
                        self.assertIn(run["raw_sha256"], summary)
                        if "reference_sha256" in run:
                            self.assertIn(run["reference_sha256"], summary)
                        for node in run["passed_nodes"]:
                            self.assertIn(node, summary)
        self.assertEqual(matrix.generate(), len(tasks))

    def test_inference_checks_and_full_device_acceptance_are_distinct(self):
        _, scope, _, runs, _ = self.data
        for lang, suffix, passed in (("zh", ".md", "推理验证通过"), ("en", ".en.md", "Inference checks passed")):
            pages = matrix.render(self.data, lang)
            rows = pages["support" + suffix]
            detail = "\n".join(pages["validation" + suffix])
            unit = next(row for row in rows if f"(validation{suffix}#unit-tests)" in row)
            for device, cell in zip(matrix.SUPPORT_DEVICES, unit.strip("| ").split(" | ")[1:]):
                if ("unit-tests", device) not in runs:
                    self.assertIn(f"[{matrix.STATUS['unverified'][int(lang == 'en')]}]", cell)
            for task, probe in scope["checks"].items():
                row = next(line for line in rows if f"(validation{suffix}#{task})" in line)
                if "points" not in probe:
                    self.assertNotIn(passed, row)
                    continue
                device, n = probe["device"], probe["points"]
                cell = row.strip("| ").split(" | ")[1 + matrix.SUPPORT_DEVICES.index(device)]
                self.assertEqual(cell, f"[{passed} {n}/{n}](validation{suffix}#{task})")
                status = matrix.STATUS[runs[task, device][1]["status"]][int(lang == "en")]
                section = detail.split(f'<a id="{task}"></a>', 1)[1].split('<a id="', 1)[0]
                self.assertIn(f"| {status} |", section)

    def test_invalid_names_and_ambiguous_task_anchors_are_rejected(self):
        names = {"zh": "单元测试", "en": "x" * 80}
        matrix.validate_task("unit-tests", names)
        for task in ("history", "execution-sample", "bad id", "-bad", "bad--id"):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, "anchor"):
                matrix.validate_task(task, names)
        for value in (None, {}, dict(names, status="verified"), {"zh": "单测"},
                      *(dict(names, en=s) for s in ("", "x" * 81, "trailing ", "a|b", "a\nb", "[link]"))):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "task name"):
                matrix.validate_task("unit-tests", value)

    def test_unrecorded_cpu_rows_hidden_and_limits_stay_in_one_cell(self):
        tasks, scope, pins, _, history = self.data
        empty = matrix.render((tasks, scope, pins, {}, history), "en")["validation.en.md"]
        self.assertNotIn("| CPU |", "\n".join(empty))
        run = dict(case="unit-tests", device="cpu", pins=pins, status="blocked",
                   scope_sha256=matrix.case_hash(scope["cases"]["unit-tests"]),
                   limitations={"en": "library | missing\nrequest access", "zh": "缺少运行库"})
        runs = matrix.check_runs({"sample": run}, scope["cases"], pins)
        lines = matrix.render((tasks, scope, pins, runs, history), "en")["validation.en.md"]
        self.assertIn(r"| CPU | — | Blocked | — | library \| missing<br>request access |", lines)
        self.assertNotIn("execution-sample", "\n".join(lines))

    def test_history_cannot_promote_a_device(self):
        tasks, scope, pins, _, history = self.data
        changed = copy.deepcopy(history)
        changed["notes"]["libero"]["en"] = "Outdated experiment"
        for lang, file in (("en", "support.en.md"), ("zh", "support.md")):
            baseline = matrix.render((tasks, scope, pins, {}, history), lang)[file]
            revised = matrix.render((tasks, scope, pins, {}, changed), lang)[file]
            self.assertEqual(baseline, revised)
            label = matrix.STATUS["unverified"][int(lang == "en")]
            no_checks = dict(scope, checks={})
            without_runs = matrix.render((tasks, no_checks, pins, {}, changed), lang)[file]
            self.assertEqual("\n".join(without_runs).count(f"[{label}]"), len(tasks) * 3)

    def test_failing_or_uncounted_comparisons_cannot_certify_a_device(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copyfile(matrix.ROOT / "compatibility.json", root / "compatibility.json")
            shutil.copytree(matrix.ROOT / "support", root / "support")
            path = root / "support/results.json"
            results = matrix.read(path)
            check = results["checks"]["libero"]
            self.assertGreater(check["points"], 0)
            removed = results["runs"].pop("libero-cuda")
            path.write_text(json.dumps(results), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unreviewed device comparison"):
                matrix.load_data(root)
            results["runs"]["libero-cuda"] = removed
            results["checks"]["roboscope"]["outcome"] = "mismatch"
            path.write_text(json.dumps(results), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unresolved failure"):
                matrix.load_data(root)

    def test_scoped_results_never_promote_the_device(self):
        tasks, scope, pins, _, history = self.data
        task = "libero"
        check = dict(summary={"en": "1/1 rollout passed", "zh": "闭环通过 1/1"},
                     detail={"en": "One task only.", "zh": "仅一个任务。"},
                     scope_sha256=matrix.case_hash(scope["cases"][task]),
                     adapter_sha256=matrix.adapter_digest(), outcome="passed", device="cuda",
                     evidence=["a" * 64, "b" * 64])
        local = dict(scope, checks={task: check})
        matrix.check_probes(local["checks"], scope["cases"])
        pages = matrix.render((tasks, local, pins, {}, history), "en")
        self.assertIn("[1/1 rollout passed](validation.en.md#libero)", "\n".join(pages["support.en.md"]))
        section = "\n".join(pages["validation.en.md"]).split('<a id="libero"></a>')[1].split('<a id="')[0]
        self.assertIn("One task only.", section)
        self.assertIn("| NVIDIA / CUDA | 1/1 rollout passed | Unverified |", section)
        self.assertNotIn("execution-", section)
        for changes in ({"evidence": []}, {"evidence": ["a" * 64]}, {"evidence": ["invalid"]},
                        {"scope_sha256": "0" * 64}, {"adapter_sha256": "0" * 64},
                        {"device": "unknown"}, {"outcome": "verified"}, {"points": -1},
                        {"points": 1, "exact": 2}, {"points": 1, "exact": 0, "outcome": "mismatch"}, {"detail": {"zh": "只有中文"}}):
            with self.subTest(field=next(iter(changes))), self.assertRaises(ValueError):
                matrix.check_probes({task: dict(check, **changes)}, scope["cases"])

    def test_roboscope_cpu_contracts_belong_to_the_named_suite(self):
        _, scope, pins, runs, _ = self.data
        name, record = runs["roboscope", "cpu"]
        self.assertEqual(set(record["passed_nodes"]), matrix.selected_nodes("roboscope"))
        self.assertEqual(record["status"], "partial")
        outside = next(iter(matrix.unit_nodes() - matrix.selected_nodes("roboscope")))
        for mutation in (dict(status="verified", full_scope=True), dict(passed_nodes=[outside])):
            with self.assertRaises(ValueError):
                matrix.check_runs({name: dict(record, **mutation)}, scope["cases"], pins)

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
            reference_sha256="bad digest",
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
