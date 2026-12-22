"""Validate reviewed StarVLA evidence and render the four bilingual pages offline."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEVICES = {"cpu": "CPU", "cuda": "NVIDIA / CUDA", "rocm": "AMD / ROCm", "ascend": "Ascend"}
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
    return all(isinstance(pair.get(k), str) and pair[k].strip() for k in ("zh", "en"))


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
            nodes = run["passed_nodes"]
            require(
                isinstance(nodes, list) and nodes and all(isinstance(n, str) and n.strip() for n in nodes),
                f"missing official nodes: {run_id}",
            )
            require(run["adapter_sha256"] == adapter_digest(), f"adapter changed: {run_id}")
            require(len(set(nodes)) == len(nodes), f"duplicate nodes: {run_id}")
            if key[0] == "unit-tests":
                expected = unit_nodes()
                require(set(nodes) <= expected, f"unknown test nodes: {run_id}")
                require((set(nodes) == expected) == (status == "verified"), f"test coverage mismatch: {run_id}")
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
        require(
            re.fullmatch("[a-z0-9-]+", task) and localized(name) and localized(case["scope"]),
            f"invalid task or translation: {task}",
        )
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
    return tasks, scope, current, check_runs(results["runs"], cases, current), history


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
    version = current["version"]
    header = "<!-- Generated by tools/support_matrix.py. Edit support/*.json and regenerate. -->"
    title = tr("功能与芯片支持", "Feature and accelerator support")
    records = tr("验证记录", "Validation records")
    cpu_suites = []
    for (task, device), (_, run) in runs.items():
        if device == "cpu" and run["status"] == "verified":
            count = len(run["passed_nodes"])
            cpu_suites.append(tr(f"{count} 项{tasks[task][lang]}", f"{tasks[task][lang]} ({count})"))
    cpu_note = []
    if cpu_suites:
        names = tr("、", ", ").join(cpu_suites)
        cpu_note = [tr(f"已在 CPU 上通过 {names}。下表单列加速卡状态。",
                       f"CPU verification passed for {names}. The table covers accelerators separately."), ""]
    matrix = [
        header,
        "",
        "# " + title,
        "",
        navigation("support"),
        "",
        tr(
            f"按实施优先级列出 jittor-starvla {version} 的目标任务。点击任务查看上游源码，点击设备状态查看证据。",
            f"Target workflows for jittor-starvla {version} in priority order. Open a task for its upstream source or a device status for evidence.",
        ),
        "",
        tr(
            "仅本集成包在对应设备上实际执行并经复核的官方场景计入支持状态。早期项目的实验单独列出。",
            "Only reviewed upstream scenarios executed with this package on the specified device count toward support. Earlier project experiments are listed separately.",
        ),
        "",
        *cpu_note,
        f"[{records}](validation{suffix}) · [{tr('历史实验', 'Earlier experiments')}](validation{suffix}#history)",
        "",
        "| " + tr("任务", "Task") + " | NVIDIA / CUDA | AMD / ROCm | Ascend |",
        "|---|---|---|---|",
    ]
    details = [
        header,
        "",
        "# " + records,
        "",
        navigation("validation"),
        "",
        f"[{title}](support{suffix}) · [{tr('记录规则', 'Evidence rules')}](../support/README{suffix})",
        "",
        f"[`jittor-starvla {version}`](../compatibility.json) · [starVLA {current['upstream']['default_version']} `{sha[:12]}`](https://github.com/starVLA/starVLA/tree/{sha})",
        "",
    ]
    for label, key in (("Jittor", "commit"), ("jittor-compat", "compat_commit")):
        rev = current["framework_source"][key]
        details.append(f"- [{label} `{rev}`](https://github.com/Jittor/jittor/tree/{rev})")
    details.extend(
        [
            "",
            tr(
                "下列状态只说明所列官方场景的执行情况。数值一致性、训练收敛和仿真成功率需另行验证。CPU 仅列已选任务或已有证据的任务。",
                "Status covers execution of the listed upstream scenarios. Numerical parity, training convergence and simulation success need separate evidence. CPU is shown only for selected or recorded tasks.",
            ),
            "",
        ]
    )
    if not runs:
        details.extend(
            [
                tr(
                    "本版本尚未登记经复核的设备运行记录。",
                    "No reviewed device runs are registered for this version.",
                ),
                "",
            ]
        )
    for task, name in tasks.items():
        case = scope["cases"][task]
        links = [f"[{name[lang]}]({official(case['upstream'][0], sha)})"]
        for device in DEVICES:
            if device != "cpu":
                links.append(f"[{status(task, device)}](validation{suffix}#{task})")
        matrix.append("| " + " | ".join(links) + " |")
        sources = [f"[`{p}`]({official(p, sha)})" for p in case["upstream"]]
        details.extend(
            [
                f'<a id="{task}"></a>',
                "",
                "## " + name[lang],
                "",
                case["scope"][lang],
                "",
                " · ".join(sources),
                "",
            ]
        )
        profile = case["profile"]
        if profile["device"] != "pending":
            heading = (tr("本次验证配置", "Verified configuration")
                       if (task, "cpu") in runs and runs[task, "cpu"][1]["status"] == "verified"
                       and profile["device"] == "CPU"
                       else tr("计划配置（尚需按设备验收）", "Planned configuration, subject to device validation"))
            details.extend([heading,
                            "", f"- {profile['model']} · {profile['device']} · {profile['precision']}",
                            f"- {profile['input']}", f"- {profile['acceptance']}", ""])
        devices = [d for d in DEVICES if d != "cpu" or task in scope["cpu_cases"] or (task, d) in runs]
        details.extend([" · ".join(f"{DEVICES[d]} **{status(task, d)}**" for d in devices), ""])
        for d in devices:
            if (task, d) not in runs:
                continue
            run_id, run = runs[task, d]
            details.append(f"- {DEVICES[d]} [`{run_id}`](../support/results.json)")
            if run["status"] in ("partial", "verified"):
                details.append(f"  - {run['hardware']} · SHA-256 `{run['raw_sha256']}`")
                details.extend(f"  - `{node}`" for node in run["passed_nodes"])
            if run.get("limitations"):
                details.append("  - " + run["limitations"][lang])
            details.append("")
    details.extend(
        [
            '<a id="history"></a>',
            "",
            "## " + tr("早期项目实验", "Earlier project experiments"),
            "",
            f"{history['project']} · {history['date']}",
            "",
            tr(
                "以下摘要来自早期开发与发布入口的实验，没有用当前集成包重跑。数字不参与上面的设备支持判定。",
                "These summaries describe experiments with earlier development code and release scripts. They do not establish device support for this integration package.",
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
