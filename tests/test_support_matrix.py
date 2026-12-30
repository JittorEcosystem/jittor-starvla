"""Offline checks for matrix provenance, evidence gates and bilingual rendering."""

import copy
import json
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch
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
                if run.get("status") in ("partial", "verified") and not run.get("diagnostic_only"):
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
            measured = {key for key, (_, run) in runs.items() if not run.get("diagnostic_only")}
            measured.update((task, probe["device"]) for task, probe in scope["checks"].items()
                            if not probe.get("diagnostic_only"))
            self.assertEqual(rows[0], "| 项目 | 实测设备与结果 |" if lang == "zh" else "| Item | Device and result |")
            for d, label in matrix.DEVICES.items():
                if not any(device == d for _, device in measured):
                    self.assertNotIn(label, support + detail)
            self.assertEqual(len(rows), len(tasks) + 1)
            for row, task in zip(rows[1:], tasks):
                section = detail.split(f'<a id="{task}"></a>', 1)[1].split('<a id="', 1)[0]
                self.assertIn(f"## {tasks[task][lang]}\n", section)
                paths = scope["cases"][task]["upstream"]
                for path in paths:
                    self.assertIn(matrix.official(path, pins["upstream"]["source_commit"]), section)
                target = (f"testing{suffix}" if task == "unit-tests"
                          else matrix.official(paths[0], pins["upstream"]["source_commit"]))
                item, results = row.strip("| ").split(" | ")
                self.assertEqual(item, f"[{tasks[task][lang]}]({target})")
                observed = [d for d in matrix.DEVICES if (task, d) in measured]
                if not observed:
                    label = "未验证" if lang == "zh" else "Unverified"
                    if task in ("simple", "humano") and scope["checks"].get(task, {}).get("diagnostic_only"):
                        label = ("合成输入策略对照通过 · 闭环未验证" if lang == "zh" else
                                 "Synthetic policy check passed · Closed loop unverified")
                        self.assertIn(f"(lambda-sim{suffix}#aligned-cuda)", section)
                        self.assertNotIn("#execution-", section)
                    if task == "vln-training" and scope["checks"].get(task, {}).get("diagnostic_only"):
                        label = ("替代数据短训通过 · 导航数据未验证" if lang == "zh" else
                                 "Short run passed on substitute data · Navigation data unverified")
                        self.assertIn(f"(testing{suffix}#vln-training)", section)
                        self.assertNotIn("#execution-", section)
                    self.assertEqual(results, f"[{label}](validation{suffix}#{task})")
                else:
                    cells = results.split("<br>")
                    self.assertEqual(len(cells), len(observed))
                    for d, cell in zip(observed, cells):
                        self.assertTrue(cell.startswith(f"[{matrix.DEVICES[d]} · "))
                        self.assertTrue(cell.endswith(f"](validation{suffix}#{task})"))
                heading = ("| 设备 | 选定范围 | 整项验收 | 证据 | 未覆盖范围 |" if lang == "zh"
                           else "| Device | Selected scope | Full acceptance | Evidence | Not covered |")
                self.assertEqual(section.count(heading), int(bool(observed)))
                for device, label in matrix.DEVICES.items():
                    expected = device in observed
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
        _, scope, _, runs, history = self.data
        for lang, suffix in (("zh", ".md"), ("en", ".en.md")):
            pages = matrix.render(self.data, lang)
            rows = pages["support" + suffix]
            detail = "\n".join(pages["validation" + suffix])
            unit = next(row for row in rows if f"(validation{suffix}#unit-tests)" in row)
            self.assertIn("64/64", unit)
            self.assertIn("[CPU · ", unit)
            self.assertNotIn("NVIDIA", unit)
            self.assertNotIn("45/45", detail)
            self.assertNotIn("2,054", detail)
            self.assertNotIn("NVIDIA", detail.split('<a id="unit-tests"></a>')[1].split('<a id="')[0])
            for task, probe in scope["checks"].items():
                row = next(line for line in rows if f"(validation{suffix}#{task})" in line)
                if probe.get("diagnostic_only"):
                    self.assertNotIn(probe["summary"][lang], row + detail)
                    self.assertNotIn("execution-discrete-head-cpu", detail)
                    continue
                if "points" not in probe:
                    self.assertIn(probe["summary"][lang], row)
                    continue
                status = matrix.STATUS[runs[task, probe["device"]][1]["status"]][int(lang == "en")]
                section = detail.split(f'<a id="{task}"></a>', 1)[1].split('<a id="', 1)[0]
                self.assertIn(f"| {status} |", section)
                self.assertNotIn(f"{probe['points']}/{probe['points']}", row + section)
                if task in history["paired"]:
                    pair = history["paired"][task]
                    expected = f"{pair['aligned']:,}/{pair['pairs']:,}"
                    result = runs[task, probe["device"]][1]
                    self.assertIn(expected, row)
                    if result["status"] == "verified" and "rollout_note" in result:
                        self.assertIn(result["selection"][lang], row)
                        self.assertIn(result["rollout_note"][lang], section.split("<details>")[0])
                    self.assertIn(expected, section.split("<details>")[0])
                    self.assertIn(f"{pair['both']:,}/{pair['pairs']:,}", section)
                else:
                    self.assertIn("固定输入" if lang == "zh" else "Fixed-input", row)

    def test_alignment_is_independent_of_task_success_and_regression_counts(self):
        tasks, scope, pins, runs, history = self.data
        changed = copy.deepcopy(history)
        changed["paired"]["libero"]["aligned"] = 1999
        pages = matrix.render((tasks, scope, pins, runs, changed), "zh")
        for file in ("support.md", "validation.md"):
            self.assertIn("1,999/2,000 回合", "\n".join(pages[file]))
        detail = "\n".join(pages["validation.md"])
        self.assertIn("两端均成功 1,947/2,000", detail)
        no_runs = matrix.render((tasks, dict(scope, checks={}), pins, {}, changed), "zh")
        self.assertNotIn("1,999/2,000", "\n".join(no_runs["support.md"]))

    def test_an_additional_device_only_appears_with_evidence(self):
        tasks, scope, pins, runs, history = self.data
        more = dict(scope["checks"])
        more["libero"] = dict(more["libero"], device="rocm", outcome="error",
                              summary={"zh": "启动失败", "en": "Launch failed"})
        for field in ("points", "exact"):
            more["libero"].pop(field)
        pages = matrix.render((tasks, dict(scope, checks=more), pins, runs, history), "en")
        row = next(line for line in pages["support.en.md"] if "(validation.en.md#libero)" in line)
        self.assertIn("[AMD / ROCm · Launch failed]", row)
        self.assertEqual(sum("AMD / ROCm" in line for line in pages["support.en.md"]), 1)
        self.assertNotIn("2,000/2,000", row)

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
        empty = matrix.render((tasks, dict(scope, checks={}), pins, {}, history), "en")["validation.en.md"]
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
            self.assertEqual("\n".join(without_runs).count(f"[{label}]"), len(tasks))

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

    def test_discrete_diffusion_requires_the_full_path_and_unchanged_launcher(self):
        _, scope, pins, runs, _ = self.data
        key, record = runs["discrete-diffusion", "cuda"]
        self.assertEqual(record["status"], "verified")
        nodes = record["passed_nodes"]
        for mutation in (dict(launcher_sha256="b" * 64), *(
                dict(passed_nodes=nodes[:i] + nodes[i + 1:]) for i in range(len(nodes)))):
            with self.assertRaises(ValueError):
                matrix.check_runs({key: dict(record, **mutation)}, scope["cases"], pins)

    def test_local_diagnostics_must_have_matching_evidence_and_cannot_hide_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copyfile(matrix.ROOT / "compatibility.json", root / "compatibility.json")
            shutil.copytree(matrix.ROOT / "support", root / "support")
            path = root / "support/results.json"
            original = matrix.read(path)
            # Recreate a head-only diagnostic without depending on the active evidence.
            probe = original["checks"]["discrete-diffusion"]
            probe["diagnostic_only"] = True
            record = original["runs"]["discrete-diffusion-cuda"]
            record.update(diagnostic_only=True, status="partial", full_scope=False,
                          passed_nodes=record["passed_nodes"][-1:],
                          limitations={"zh": "仅动作头", "en": "Head only"})
            path.write_text(json.dumps(original), encoding="utf-8")
            data = matrix.load_data(root)
            self.assertNotIn("execution-discrete-diffusion-cuda",
                             "\n".join(matrix.render(data, "en")["validation.en.md"]))
            for change in ({"outcome": "error"}, {"outcome": "mismatch"}, {"diagnostic_only": False},
                           {"evidence": ["a" * 64, "b" * 64]}, None):
                data = copy.deepcopy(original)
                if change is None:
                    del data["checks"]["discrete-diffusion"]
                else:
                    data["checks"]["discrete-diffusion"].update(change)
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "diagnostic"):
                    matrix.load_data(root)

    def test_bad_episode_counts_cannot_replace_the_alignment_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copyfile(matrix.ROOT / "compatibility.json", root / "compatibility.json")
            shutil.copytree(matrix.ROOT / "support", root / "support")
            path = root / "support/history.json"
            history = matrix.read(path)
            record = history["paired"]["libero"]
            for value in (None, -1, True, record["pairs"] + 1):
                record["aligned"] = value
                path.write_text(json.dumps(history), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid paired alignment"):
                    matrix.load_data(root)

    def test_rollout_breakdowns_reconcile_with_outcomes(self):
        history = self.data[-1]
        for key, change in (
            ("libero", lambda rows: rows.pop()),
            ("libero-plus", lambda rows: rows[0].__setitem__(1, rows[0][1] + 1)),
            ("metaworld", lambda rows: rows[0].__setitem__(0, rows[1][0])),
            ("vla-arena", lambda rows: rows[0].__setitem__(-1, float("nan"))),
        ):
            batch = copy.deepcopy(history["rollouts"])
            change(batch[key]["rows"])
            with self.subTest(key=key), self.assertRaises(ValueError):
                matrix.check_rollouts(batch, history["paired"])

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
        self.assertIn("[NVIDIA / CUDA · 1/1 rollout passed](validation.en.md#libero)", "\n".join(pages["support.en.md"]))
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

    def test_pre_dispatch_receipts_are_scoped_to_cpu_and_the_reviewed_tree(self):
        old = "357e1f6732c0619dacf227766df8bf63eed634e73c451456571cdfe1a1c30ec7"
        for task in ("unit-tests", "openlambda", "umi-pretraining", "roboscope"):
            self.assertTrue(matrix.matches_adapter(task, old, "cpu"))
            self.assertFalse(matrix.matches_adapter(task, old, "cuda"))
        self.assertFalse(matrix.matches_adapter("libero", old, "cpu"))
        with patch.object(matrix, "adapter_digest", return_value="1" * 64):
            self.assertFalse(matrix.matches_adapter("unit-tests", old, "cpu"))

    def test_cpu_sampler_removal_requires_new_pytest_receipts(self):
        previous = "887466f4e662f6fab1878b771fe0684c49056666476db40630c769d673bd4900"
        older = "2884e6c78c11b726ed9728bf2c07fea91a15afea3ebc3a3df6759ad384674ecf"
        for task in ("unit-tests", "openlambda", "umi-pretraining"):
            self.assertFalse(matrix.matches_adapter(task, previous))
            self.assertFalse(matrix.matches_adapter(task, older))
        self.assertFalse(matrix.matches_adapter("roboscope", older, "cpu"))
        self.assertTrue(matrix.matches_adapter("roboscope", older, "cuda"))
        self.assertTrue(matrix.matches_adapter("qwenpi-training", previous))
        self.assertFalse(matrix.matches_adapter("unknown", previous))
        with patch.object(matrix, "adapter_digest", return_value="1" * 64):
            self.assertFalse(matrix.matches_adapter("qwenpi-training", previous))

    def test_zero2_transition_only_carries_reviewed_independent_trainers(self):
        prior = "2bd93a77735ab2355d75e724603c4f7405fad1f850e8a1e87dc19f37b256f803"
        for task in ("vlm-training", "vln-training", "cotrain"):
            self.assertTrue(matrix.matches_adapter(task, prior))
        for task in ("qwenpi-training", "unknown", "libero"):
            self.assertFalse(matrix.matches_adapter(task, prior))
        with patch.object(matrix, "adapter_digest", return_value="1" * 64):
            self.assertFalse(matrix.matches_adapter("vlm-training", prior))

    def test_training_only_transition_rejects_stale_or_unknown_code(self):
        old = "2884e6c78c11b726ed9728bf2c07fea91a15afea3ebc3a3df6759ad384674ecf"
        self.assertTrue(matrix.matches_adapter("libero", old))
        self.assertFalse(matrix.matches_adapter("qwenpi-training", old))
        self.assertFalse(matrix.matches_adapter("cotrain", old))
        self.assertFalse(matrix.matches_adapter("libero", "0" * 64))
        before_grad_fix = "dbd5ea7d07f2ae0183d00f4b1a8383fe3bea89e07a003bd39872f2f601bad272"
        self.assertFalse(matrix.matches_adapter("qwenpi-training", before_grad_fix))
        self.assertFalse(matrix.matches_adapter("unknown", before_grad_fix))
        self.assertTrue(matrix.matches_adapter("qwenpi-training", matrix.adapter_digest()))
        previous = "d66f366bf36ce614d75e598d76a6b508d8906cd8995ade87d9aa115cab44197b"
        for task in ("simple", "humano"):
            self.assertFalse(matrix.matches_adapter(task, previous))
            self.assertTrue(matrix.matches_adapter(task, before_grad_fix))
            self.assertTrue(matrix.matches_adapter(task, matrix.adapter_digest()))
        with patch.object(matrix, "adapter_digest", return_value="1" * 64):
            self.assertFalse(matrix.matches_adapter("libero", old))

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

    def test_device_evidence_rejects_contradictory_hardware(self):
        _, scope, pins, runs, _ = self.data
        for key, hardware in (
            (("libero", "cuda"), "Intel CPU"),
            (("libero", "cuda"), "AMD EPYC 7763 64-Core Processor"),
            (("libero", "cuda"), "AMD Instinct MI300X"),
            (("libero", "cuda"), "Ascend910B"),
            (("unit-tests", "cpu"), "NVIDIA GeForce RTX 4090"),
        ):
            name, row = runs[key]
            with self.subTest(hardware=hardware), self.assertRaisesRegex(ValueError, "hardware mismatch"):
                matrix.check_runs({name: dict(row, hardware=hardware)}, scope["cases"], pins)

    def test_hardware_check_allows_new_model_names(self):
        for device, hardware in (
            ("cpu", "NVIDIA Grace CPU"), ("cpu", "AMD EPYC 9654"), ("cpu", "aarch64"),
            ("cuda", "NVIDIA H200"), ("cuda", "Future model 123"), ("rocm", "AMD Instinct MI350X"),
            ("ascend", "Huawei Ascend 910B"),
        ):
            with self.subTest(device=device, hardware=hardware):
                matrix.check_hardware(device, hardware, "example")

    def test_openlambda_inventory_matches_the_pinned_suite(self):
        from jittor_starvla import openlambda

        commit = self.data[2]["upstream"]["source_commit"]
        nodes = matrix.openlambda_nodes(commit)
        manifest = matrix.read(matrix.ROOT / "support/openlambda-nodes.json")
        self.assertEqual(manifest["suite"], openlambda.SUITE)
        self.assertEqual(manifest["suite_sha256"], openlambda.STAR_FILES[openlambda.SUITE])
        self.assertEqual(len(nodes), 35)
        source = matrix.ROOT / ".sources/starVLA"
        if (source / openlambda.SUITE).is_file():
            openlambda.check_files(source, {openlambda.SUITE: manifest["suite_sha256"]})
            self.assertEqual(nodes, openlambda.expected_nodes(source))
        with self.assertRaisesRegex(ValueError, "Stale OpenLambda"):
            matrix.openlambda_nodes("0" * 40)
        changed = dict(manifest, nodes=manifest["nodes"][:-1])
        with patch.object(matrix, "read", side_effect=[changed, {"commit": commit}]), \
                self.assertRaisesRegex(ValueError, "inventory changed"):
            matrix.openlambda_nodes(commit)

    def test_openlambda_requires_real_parametrized_nodes_even_for_partial_evidence(self):
        _, scope, pins, runs, _ = self.data
        name, row = runs[("openlambda", "cpu")]
        nodes = row["passed_nodes"]
        original = next(node for node in nodes if node.endswith("[3-3]"))
        for invalid in (original.split("::")[0] + "::test_does_not_exist", original.replace("[3-3]", "[3-5]")):
            changed = [invalid if node == original else node for node in nodes]
            with self.subTest(node=invalid), self.assertRaisesRegex(ValueError, "OpenLambda test scope"):
                matrix.check_runs({name: dict(row, passed_nodes=changed)}, scope["cases"], pins)
        partial = dict(row, status="partial", full_scope=False, passed_nodes=[original],
                       limitations={"zh": "仅一个参数组合", "en": "One parameter combination"})
        matrix.check_runs({name: partial}, scope["cases"], pins)
        with self.assertRaisesRegex(ValueError, "OpenLambda test scope"):
            matrix.check_runs({name: dict(partial, passed_nodes=[original + "[unknown]"])}, scope["cases"], pins)
        with self.assertRaisesRegex(ValueError, "OpenLambda coverage mismatch"):
            matrix.check_runs({name: dict(partial, passed_nodes=nodes)}, scope["cases"], pins)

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
