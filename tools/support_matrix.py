"""Validate reviewed StarVLA evidence and render the four bilingual pages offline."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEVICES = {"cpu": "CPU", "cuda": "NVIDIA / CUDA", "rocm": "AMD / ROCm", "ascend": "Ascend"}
SUPPORT_DEVICES = ("cuda", "rocm", "ascend")
STATUS = {
    "unverified": ("未验证", "Unverified"),
    "partial": ("部分验证", "Partial"),
    "verified": ("已验证", "Verified"),
    "blocked": ("阻塞", "Blocked"),
    "n/a": ("不适用", "N/A"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distinct(pairs):
    data = {}
    for key, value in pairs:
        require(key not in data, f"duplicate key: {key}")
        data[key] = value
    return data


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=distinct)


def pins(lock):
    framework, upstream = lock["framework_source"], lock["upstream"]
    data = {
        "package": lock["package"],
        "version": lock["version"],
        "framework_source": {k: framework[k] for k in ("commit", "compat_commit")},
        "upstream": {k: upstream[k] for k in ("source_commit", "default_version")},
    }
    for sha in (*data["framework_source"].values(), upstream["source_commit"]):
        require(re.fullmatch("[0-9a-f]{40}", sha), "invalid source pin")
    require(data["package"] == "jittor-starvla", "wrong integration package")
    return data


def localized(pair):
    return isinstance(pair, dict) and all(
        isinstance(pair.get(k), str) and pair[k].strip() for k in ("zh", "en")
    )


def validate_task(task, name):
    require(
        re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", task)
        and task != "history" and not task.startswith("execution-"),
        f"invalid or reserved task anchor: {task}",
    )
    require(
        localized(name) and set(name) == {"zh", "en"} and all(
            len(text) <= 80 and text == text.strip() and not re.search(r"[\r\n|\[\]<>]", text)
            for text in name.values()
        ),
        f"invalid bilingual task name: {task}",
    )


def table_cell(value):
    return "<br>".join(value.splitlines()).replace("|", r"\|")


def case_hash(case):
    payload = json.dumps(case, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def unit_nodes():
    index = read(ROOT / "upstream/catalog.json")
    return {node for item in index["entries"] for node in item.get("nodes", [])}


def adapter_digest():
    if __package__:
        from .run_upstream_tests import adapter_hash
    else:
        from run_upstream_tests import adapter_hash
    return adapter_hash()


def openlambda_launchers():
    # These backend-specific bindings live outside the installable adapter.
    paths = ("run_upstream_tests", "run_openlambda", "lambda_projection", "lambda_crop", "lambda_attention")
    return {name: hashlib.sha256((ROOT / "tools" / (name + ".py")).read_bytes()).hexdigest()
            for name in paths}


def check_probes(probes, cases):
    """Output comparisons describe exactly what ran, separately from device acceptance."""
    for task, probe in probes.items():
        require(task in cases and probe["device"] in DEVICES, f"unknown output check: {task}")
        require(probe["scope_sha256"] == case_hash(cases[task]), f"changed check scope: {task}")
        require(probe["adapter_sha256"] == adapter_digest(), f"changed check adapter: {task}")
        require(probe["outcome"] in ("passed", "mismatch", "error"), f"unknown outcome: {task}")
        for field in ("summary", "detail"):
            require(localized(probe[field]), f"missing check translation: {task}")
        evidence = probe["evidence"]
        require(isinstance(evidence, list) and evidence and all(re.fullmatch("[0-9a-f]{64}", h)
                for h in evidence), f"missing check evidence: {task}")
        if probe["outcome"] != "error":
            require(len(set(evidence)) >= 2, f"missing paired outputs: {task}")
        if "points" in probe or "exact" in probe:
            require(type(probe.get("points")) is int and probe["points"] > 0 and probe["outcome"] == "passed",
                    f"invalid passed point count: {task}")
            require(type(probe.get("exact")) is int and 0 <= probe["exact"] <= probe["points"],
                    f"invalid exact point count: {task}")


def selected_nodes(case):
    if case == "roboscope":
        paths = read(ROOT / "support/upstream-suites.json")["suites"][case]
        return {node for node in unit_nodes() if node.split("::", 1)[0] in paths}
    return unit_nodes()


def check_runs(runs, cases, current):
    """Only explicit reviewed L1 runs may affect status. History has no input here."""
    by_device = {}
    for run_id, run in runs.items():
        key = run["case"], run["device"]
        require(re.fullmatch("[a-z0-9-]+", run_id), f"invalid run id: {run_id}")
        require(key not in by_device, f"duplicate device record: {key}")
        require(key[0] in cases and key[1] in DEVICES, f"unknown case or device: {key}")
        require(run["pins"] == current, f"stale run pins: {run_id}")
        require(run["scope_sha256"] == case_hash(cases[key[0]]), f"scope changed: {run_id}")
        if "selection" in run:
            require(localized(run["selection"]), f"missing selection translation: {run_id}")
        status = run["status"]
        require(status in STATUS and status != "unverified", f"invalid status: {run_id}")
        if status != "verified":
            require(localized(run["limitations"]), f"missing limits: {run_id}")
        if status in ("verified", "partial"):
            require(run["engine"] == "jittor", f"wrong engine: {run_id}")
            require(
                isinstance(run["hardware"], str) and run["hardware"].strip(), f"missing hardware: {run_id}"
            )
            require(re.fullmatch("[0-9a-f]{64}", run["raw_sha256"]), f"invalid digest: {run_id}")
            if "reference_sha256" in run:
                require(re.fullmatch("[0-9a-f]{64}", run["reference_sha256"]),
                        f"invalid reference digest: {run_id}")
            nodes = run["passed_nodes"]
            require(
                isinstance(nodes, list) and nodes and all(isinstance(n, str) and n.strip() for n in nodes),
                f"missing official nodes: {run_id}",
            )
            require(run["adapter_sha256"] == adapter_digest(), f"adapter changed: {run_id}")
            require(len(set(nodes)) == len(nodes), f"duplicate nodes: {run_id}")
            if key[0] == "unit-tests" or key == ("roboscope", "cpu"):
                expected = selected_nodes(key[0])
                require(set(nodes) <= expected, f"unknown test nodes: {run_id}")
                if key[0] == "unit-tests":
                    require((set(nodes) == expected) == (status == "verified"), f"test coverage mismatch: {run_id}")
                else:
                    require(status == "partial", "RoboScope contracts cannot certify policy execution")
            else:
                require(cases[key[0]]["profile"]["device"] != "pending", f"missing device plan: {run_id}")
                for node in nodes:
                    file = node.split("::", 1)[0]
                    require(".." not in PurePosixPath(file).parts and any(
                        file == src or file.startswith(src + "/") for src in cases[key[0]]["upstream"]
                    ), f"unrelated upstream target: {node}")
            if key[0] == "openlambda":
                require(run.get("launcher_sha256") == openlambda_launchers(), f"OpenLambda code changed: {run_id}")
                prefix = "examples/modelExtensions/OpenLambda/test_lambda0.py::test_"
                require(key[1] == "cpu" and all(node.startswith(prefix) for node in nodes),
                        f"wrong OpenLambda test scope: {run_id}")
                require(len(nodes) <= 35 and (len(nodes) == 35) == (status == "verified"),
                        f"OpenLambda coverage mismatch: {run_id}")
            for field in ("setup_ok", "teardown_ok", "device_resident", "reviewed"):
                require(run[field] is True, f"{field} required: {run_id}")
            for field in ("failed", "skipped", "xfail", "collection_errors", "fallback_delta"):
                require(type(run[field]) is int and run[field] == 0, f"{field} must be zero: {run_id}")
            require(run["full_scope"] is (status == "verified"), f"inconsistent scope: {run_id}")
        by_device[key] = (run_id, run)
    return by_device


def load_data(root):
    current = pins(read(root / "compatibility.json"))
    tasks, scope, results, history = (
        read(root / "support" / (name + ".json")) for name in ("tasks", "scope", "results", "history")
    )
    require(scope["schema_version"] == results["schema_version"] == 1, "unsupported record schema")
    require(scope["default_status"] == "unverified", "unlisted cases must remain unverified")
    require(results["pins"] == current, "support/results.json pins differ from compatibility.json")
    cases = scope["cases"]
    require(next(iter(tasks), None) == "unit-tests", "unit-tests must come first")
    require(tasks.keys() == cases.keys(), "task and case IDs must match")
    require(scope["devices"] == list(DEVICES), "unexpected devices")
    require(set(scope["cpu_cases"]) <= cases.keys(), "unknown CPU case")
    paths = set()
    for task, name in tasks.items():
        case = cases[task]
        validate_task(task, name)
        require(localized(case["scope"]), f"missing scope translation: {task}")
        require(isinstance(case["upstream"], list) and case["upstream"], f"missing upstream: {task}")
        for field in ("model", "input", "precision", "device", "acceptance"):
            require(isinstance(case["profile"].get(field), str) and case["profile"][field].strip(),
                    f"missing profile field {field}: {task}")
        for path in case["upstream"]:
            require(
                re.fullmatch(r"(tests|(?:examples|deployment|starVLA)/[A-Za-z0-9_./+-]+)", path)
                and ".." not in PurePosixPath(path).parts
                and path not in paths,
                f"invalid or duplicate upstream path: {path}",
            )
            paths.add(path)
    require(history["notes"].keys() <= tasks.keys(), "unknown historical case")
    require(
        all(localized(history[k]) for k in ("overview", "pilots", "fixed_inputs")),
        "missing historical summary",
    )
    require(all(localized(n) for n in history["notes"].values()), "history requires translations")
    for task, row in history["paired"].items():
        require(task in history["notes"], f"missing history note: {task}")
        n, pt, jt, both = (row[k] for k in ("pairs", "pytorch", "jittor", "both"))
        require(
            all(type(x) is int and x >= 0 for x in (n, pt, jt, both))
            and n
            and both <= min(pt, jt)
            and pt + jt - both <= n,
            f"invalid outcome counts: {task}",
        )
    checks = results.get("checks", {})
    check_probes(checks, cases)
    registered = check_runs(results["runs"], cases, current)
    for task, probe in checks.items():
        key = task, probe["device"]
        if key in registered and probe["outcome"] != "passed":
            require(registered[key][1]["status"] != "verified", f"unresolved failure: {task}")
        if "points" in probe:
            require(key in registered and registered[key][1]["status"] in ("partial", "verified"),
                    f"unreviewed device comparison: {task}")
    if registered.get(("roboscope", "cuda"), (None, {}))[1].get("status") == "verified":
        cpu = registered.get(("roboscope", "cpu"), (None, {}))[1]
        require(set(cpu.get("passed_nodes", [])) == selected_nodes("roboscope"), "RoboScope contracts missing")
    return tasks, dict(scope, checks=checks), current, registered, history


def official(path, sha):
    view = "blob" if PurePosixPath(path).suffix else "tree"
    return f"https://github.com/starVLA/starVLA/{view}/{sha}/{path}"


def navigation(page):
    return f"[中文]({page}.md) · [English]({page}.en.md)"


def render(data, lang):
    tasks, scope, current, runs, history = data
    zh = lang == "zh"
    suffix = ".md" if zh else ".en.md"

    def tr(cn, en):
        return cn if zh else en

    def status(task, device):
        _, run = runs.get((task, device), (None, {}))
        return tr(*STATUS[run.get("status", "unverified")])

    sha = current["upstream"]["source_commit"]
    checks = scope.get("checks", {})
    compared = [item["points"] for item in checks.values() if "points" in item]
    header = "<!-- Generated by tools/support_matrix.py. Edit support/*.json and regenerate. -->"
    title = tr("功能与芯片支持", "Feature and hardware support")
    records = tr("验证记录", "Validation records")
    matrix = [
        header,
        "",
        "# " + title,
        "",
        navigation("support"),
        "",
        tr(
            "推理验证比较相同输入下 Jittor 与 PyTorch 的输出。表中推理项按张量检查点计数，闭环回合另计。"
            "点击结果查看仿真覆盖范围和整项验收状态。CPU 成绩列在项目名下。",
            "Inference checks compare Jittor and PyTorch on identical inputs and count tensor checkpoints. "
            "Select a result for rollout coverage and full device acceptance. CPU results appear under the item name.",
        ),
        "",
        f"[{records}](validation{suffix}) · "
        f"[{tr('验收标准与复现方法', 'Acceptance criteria and reproduction')}](testing{suffix}#acceptance-criteria)",
        "",
        "| " + " | ".join([tr("项目", "Item"), *(DEVICES[d] for d in SUPPORT_DEVICES)]) + " |",
        "|---" * (len(SUPPORT_DEVICES) + 1) + "|",
    ]
    details = [
        header,
        "",
        "# " + records,
        "",
        navigation("validation"),
        "",
        tr(
            "每项先列实际测试结果，再列设备验收状态。模型输出对比、闭环成败和训练收敛分别统计。",
            "Each section starts with test results, followed by device acceptance. "
            "Output agreement, rollout success and training convergence are assessed separately.",
        ),
        "",
        f"[{title}](support{suffix}) · [{tr('测试说明', 'Testing')}](testing{suffix}) · "
        f"[{tr('维护约定', 'Maintenance')}](../support/README{suffix}#validation-template) · "
        f"[{tr('闭环统计与补充实验', 'Rollouts and additional tests')}](#history)",
        "",
    ]
    if compared:
        total = sum(compared)
        text = tr(f"**{len(compared)} 个基准的推理验证通过**，抽测的 {total:,}/{total:,} 个张量检查点均在容差内。",
                  f"**Inference checks passed** for {total:,}/{total:,} sampled tensor checkpoints across "
                  f"{len(compared)} benchmarks.")
        identical = sum(item["exact"] for item in checks.values() if "points" in item)
        text += tr(f"其中 {identical:,} 个完全相同，{total - identical:,} 个有非零差异。",
                   f" Of these, {identical:,} were identical and {total - identical:,} differed within tolerance.")
        for lines in (details, matrix):
            lines[6:6] = [text, ""]
    cpu_summary = []
    cpu_links = {}
    for case in ("unit-tests", "openlambda", "umi-pretraining"):
        if (case, "cpu") in runs:
            run_id, row = runs[case, "cpu"]
            if row["status"] == "verified":
                n = len(row["passed_nodes"])
                caption = tr("UMI 自测", "UMI self-tests") if case == "umi-pretraining" else tasks[case][lang]
                cpu_summary.append(f"[{caption} {n}/{n}](#{case})")
                label = tr(f"CPU 测试通过 {n}/{n}", f"CPU tests passed {n}/{n}")
                cpu_links[case] = f"[{label}](validation{suffix}#execution-{run_id})"
    if cpu_summary:
        heading = tr("**CPU 测试通过**", "**CPU tests passed**") + " · "
        details.extend([heading + " · ".join(cpu_summary), ""])
    if not runs:
        details.extend([tr("尚未登记经复核的设备运行记录。",
                           "No reviewed device runs are registered."), ""])

    summaries = []
    for task, name in tasks.items():
        case = scope["cases"][task]
        source = f"testing{suffix}" if task == "unit-tests" else official(case["upstream"][0], sha)
        links = [f"[{name[lang]}]({source})"]
        if task in cpu_links:
            links[0] += "<br>" + cpu_links[task]
        check = checks.get(task)
        for device in SUPPORT_DEVICES:
            label = status(task, device)
            if check and check["device"] == device:
                label = table_cell(check["summary"][lang])
                # The matrix reports the tested output. Keep full device acceptance in the details.
                if "points" in check and (task, device) in runs:
                    n = check["points"]
                    label = tr(f"推理验证通过 {n}/{n}", f"Inference checks passed {n}/{n}")
                elif (task, device) in runs:
                    label += " · " + status(task, device)
            links.append(f"[{label}](validation{suffix}#{task})")
        matrix.append("| " + " | ".join(links) + " |")
        sources = [f"[`{p}`]({official(p, sha)})" for p in case["upstream"]]
        observations = []
        if task in checks:
            probe = checks[task]
            observations.extend([f"**{probe['summary'][lang]}**", "", probe["detail"][lang], ""])
            if "exact" in probe:
                exact, count = probe["exact"], probe["points"]
                observations.extend([tr(
                    f"完全相同 {exact}/{count}，非零差异在容差内 {count - exact}/{count}，超差 0。",
                    f"Exact matches {exact}/{count}, nonzero differences within tolerance {count - exact}/{count}, "
                    "outside tolerance 0."), ""])
        if task in history["paired"]:
            record = history["paired"][task]
            count, pt, jt = (record[k] for k in ("pairs", "pytorch", "jittor"))
            observations.extend([
                f"[{tr('独立闭环统计', 'Separate rollouts')}](#history) · "
                f"PyTorch {pt:,}/{count:,} · Jittor {jt:,}/{count:,}", ""
            ])
        details.extend(
            [
                f'<a id="{task}"></a>',
                "",
                "## " + name[lang],
                "",
                *observations,
                case["scope"][lang],
                "",
                " · ".join(sources),
                "",
                tr("| 设备 | 选定范围 | 整项验收 | 证据 | 未覆盖范围 |",
                   "| Device | Selected scope | Full acceptance | Evidence | Not covered |"),
                "|---|---|---|---|---|",
            ]
        )
        for device, label in DEVICES.items():
            run_id, run = runs.get((task, device), (None, {}))
            if device == "cpu" and not run:
                continue
            selected = evidence = "—"
            limits = run.get("limitations", {}).get(lang, "—")
            if not run and task in checks and checks[task]["device"] == device:
                selected = table_cell(checks[task]["summary"][lang])
                limits = tr("未达到整项验收条件。", "Full acceptance criteria not met.")
            if run.get("status") in ("verified", "partial"):
                count = len(run["passed_nodes"])
                selected = tr(f"{count} 个节点", f"{count} nodes") + " · " + run["hardware"]
                evidence = f"[{tr('执行摘要', 'Execution summary')}](#execution-{run_id})"
                if "selection" in run:
                    selected = table_cell(run["selection"][lang]) + " · " + run["hardware"]
                profile = case["profile"]
                summaries.extend([
                    f'<a id="execution-{run_id}"></a>',
                    "",
                    f"### [{name[lang]}](#{task}) · {label}",
                    "",
                    tr("| 通过 | 失败 | 跳过 | 预期失败 | 收集错误 | 回退增量 |",
                       "| Passed | Failed | Skipped | Xfail | Collection errors | Fallback delta |"),
                    "|---|---|---|---|---|---|",
                    f"| {count} | {run['failed']} | {run['skipped']} | {run['xfail']} | "
                    f"{run['collection_errors']} | {run['fallback_delta']} |",
                    "",
                    f"- {run['hardware']} · {profile['model']} · {profile['precision']}",
                    f"- {profile['input']}",
                    f"- {tr('整项验收目标', 'Full acceptance target')} · {profile['acceptance']}",
                    f"- Jittor SHA-256 `{run['raw_sha256']}`",
                ])
                if run.get("reference_sha256"):
                    summaries.append(f"- PyTorch SHA-256 `{run['reference_sha256']}`")
                summaries.extend(["", "<details>", f"<summary>{tr('已通过节点', 'Passed nodes')}</summary>", ""])
                summaries.extend(f"- `{node}`" for node in run["passed_nodes"])
                summaries.extend(["", "</details>", ""])
            fields = (label, selected, status(task, device), evidence, limits)
            details.append("| " + " | ".join(table_cell(value) for value in fields) + " |")
        details.append("")
    if summaries:
        details.extend(["## " + tr("执行摘要", "Execution summaries"), "", *summaries])
    details.extend(
        [
            '<a id="history"></a>',
            "",
            "## " + tr("闭环统计与补充实验", "Rollouts and additional tests"),
            "",
            tr(
                "以下为独立批次的实验汇总。上方抽测单独计数，不外推为全量复测。",
                "These results come from separate campaigns. The sample checks above do not count as full reruns.",
            ),
            "",
            history["overview"][lang],
            "",
            tr(
                "| 场景 | 配对数 | PyTorch 成功 | Jittor 成功 | 两端都成功 |",
                "| Scenario | Pairs | PyTorch success | Jittor success | Both successful |",
            ),
            "|---|---:|---:|---:|---:|",
        ]
    )
    for task in tasks:
        if task in history["paired"]:
            row = history["paired"][task]
            counts = " | ".join(f"{row[k]:,}" for k in ("pairs", "pytorch", "jittor", "both"))
            details.append(f"| [{tasks[task][lang]}](#{task}) | {counts} |")
    details.extend(
        [
            "",
            history["pilots"][lang],
            "",
            history["fixed_inputs"][lang],
            "",
            tr(
                "各项观察点不同。同输入比较合格仍可能出现独立轨迹和任务成败差异。",
                "Observation points vary by benchmark. Independent trajectories and task outcomes can differ even when same-input checks pass.",
            ),
            "",
        ]
    )
    for task in tasks:
        if task in history["notes"]:
            details.append(f"- **[{tasks[task][lang]}](#{task})** {history['notes'][task][lang]}")
    return {"support" + suffix: matrix, "validation" + suffix: details}


def generate(root=ROOT, update=False):
    data = load_data(root)
    outdated = []
    for lang in ("zh", "en"):
        for name, lines in render(data, lang).items():
            page = root / "docs" / name
            expected = "\n".join(lines).rstrip() + "\n"
            if update:
                page.parent.mkdir(exist_ok=True)
                page.write_bytes(expected.encode("utf-8"))
            elif not page.is_file() or page.read_text(encoding="utf-8") != expected:
                outdated.append(name)
    require(not outdated, "run python tools/support_matrix.py --update for " + ", ".join(outdated))
    return len(data[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update", action="store_true", help="Regenerate bilingual support and validation pages."
    )
    args = parser.parse_args()
    try:
        count = generate(update=args.update)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        print(f"Support matrix: {error}", file=sys.stderr)
        return 1
    print(f"Support matrix: {count} tasks, 4 pages {'generated' if args.update else 'checked'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
