"""Validate reviewed StarVLA evidence and render the four bilingual pages offline."""

import argparse
import hashlib
import json
import math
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


def matches_adapter(task, recorded, device=None):
    """Check historical digests only for reviewed, isolated changes."""
    current = adapter_digest()
    if recorded == current:
        return True
    # RoboScope CPU tests use the shared runner. Its CUDA policy does not.
    if task == "roboscope" and device != "cuda":
        return False
    # These entry points never call ds_grad.install. Only the audited change
    # from c8bf3a0 to the tested training tree is eligible for carry-forward.
    unaffected = {
        "roboscope", "discrete-diffusion",
        "policy-serving", "neural-vla", "libero", "libero-plus", "vla-arena", "metaworld",
        "simplerenv", "robotwin", "domino", "calvin", "robocasa-tabletop", "robocasa-365",
        "behavior", "evodexbench", "robodojo", "vln-ce",
    }
    # The removed CPU rand hook never ran in CUDA training. Require fresh
    # receipts for both pytest suites and reject any other source change.
    if current != "357e1f6732c0619dacf227766df8bf63eed634e73c451456571cdfe1a1c30ec7":
        return False
    if task == "qwenpi-training":
        return recorded == "887466f4e662f6fab1878b771fe0684c49056666476db40630c769d673bd4900"
    root = ROOT / "jittor_starvla"
    removed = root / "cpu_rand.py"

    def previous_digest(file):
        if file == removed:
            return bytes.fromhex("212145e9c034bbe44517cd776b8809d187e91b1150511b516ef61d9ccdbb4cb9")
        return hashlib.sha256(file.read_bytes()).digest()

    folder = root / "qwenpi_training"
    ds_grad = folder / "ds_grad.py"
    previous_grad = bytes.fromhex("6dc6af8958f2ebce4cbf913eff714dfd85932d9ef156b5ae698ef76f7da2b3e3")
    precision = folder / "precision.py"
    prior_precision = bytes.fromhex("13425f10a3f7856050e4555f8e0a70c92464ff380e3dfb92573a1edc37b5aaf0")

    def reviewed_hash(files, *, restore_precision=True):
        digest = hashlib.sha256()
        for file in files:
            digest.update(file.relative_to(ROOT).as_posix().encode() + b"\0")
            if file == ds_grad:
                digest.update(previous_grad)
            elif file == precision and restore_precision:
                digest.update(prior_precision)
            else:
                digest.update(previous_digest(file))
        return digest.hexdigest()

    tree = sorted([*root.rglob("*.py"), removed])
    before_zero2 = reviewed_hash(tree, restore_precision=False)
    if before_zero2 != "2bd93a77735ab2355d75e724603c4f7405fad1f850e8a1e87dc19f37b256f803":
        return False
    if recorded == before_zero2:
        return task in {"vlm-training", "vln-training", "cotrain"}
    before = reviewed_hash(tree)
    if before != "dbd5ea7d07f2ae0183d00f4b1a8383fe3bea89e07a003bd39872f2f601bad272":
        return False
    # Only the two Lambda0 servers use the optional CUDA profile.
    if task in ("simple", "humano"):
        return recorded == before
    old_files = [file for file in tree if file != root / "lambda_cuda.py"]
    if reviewed_hash(old_files) != "d66f366bf36ce614d75e598d76a6b508d8906cd8995ade87d9aa115cab44197b":
        return False
    # The Franka name alias is visible only with its own PYTHONPATH entry.
    franka = ROOT / "jittor_starvla/franka_client"
    added = {franka / "__init__.py", franka / "websocketclient.py"}
    files = [file for file in old_files if file not in added]
    parent = reviewed_hash(files)
    if parent != "31208572b2039035f74c9f333bfb2c49125d97fb16d4dca694415ebe33d706e9":
        return False
    if recorded == parent:
        return task == "robochallenge"
    # Only the optional UR5 launcher imports the added module.
    if task not in unaffected | {"vlm-training", "robotmanip", "cotrain"}:
        return False
    ur5 = ROOT / "jittor_starvla/ur5.py"
    previous = reviewed_hash(file for file in files if file != ur5)
    if previous != "55bf67a9d9b65649bd952927d75ad52282c20787ebe107ff58453d85d41bbe7c":
        return False
    if recorded == previous:
        return True
    if task not in unaffected:
        return False
    # Reconstruct the previous whole-tree digest using every unchanged byte
    # and the original digest of the single modified, training-only module.
    additions = {folder / (name + ".py") for name in (
        "frozen_language", "frozen_vision", "modulation", "paired_training",
        "precision", "step_one", "training_head",
    )}
    prior = hashlib.sha256()
    for file in files:
        if file == ur5 or file in additions:
            continue
        prior.update(file.relative_to(ROOT).as_posix().encode() + b"\0")
        if file == folder / "ds_grad.py":
            prior.update(bytes.fromhex("9ab74a16d63c502dad92170d45e89bbe774df3e228d3a114906f0c6210ed3263"))
        else:
            prior.update(previous_digest(file))
    return recorded == prior.hexdigest()


def openlambda_launchers():
    # These backend-specific bindings live outside the installable adapter.
    paths = ("run_upstream_tests", "run_openlambda", "lambda_projection", "lambda_crop", "lambda_attention")
    return {name: hashlib.sha256((ROOT / "tools" / (name + ".py")).read_bytes()).hexdigest()
            for name in paths}


def openlambda_nodes(commit):
    """Use the parametrized IDs from openlambda.expected_nodes even without a source checkout."""
    manifest = read(ROOT / "support/openlambda-nodes.json")
    require(manifest["upstream_commit"] == commit == read(ROOT / "upstream/lock.json")["commit"],
            "Stale OpenLambda test inventory")
    # Pin the source digest and expanded IDs independently of the submitted results.
    require(case_hash(manifest) == "fd0a49119d94d329c7fc58f2860b9b9e53c8999bfa345aca7c27785b87ff4232",
            "OpenLambda test inventory changed")
    return {f"{manifest['suite']}::{node}" for node in manifest["nodes"]}


def check_hardware(device, hardware, run_id):
    """Reject clear device contradictions while allowing unknown model names."""
    require(isinstance(hardware, str) and hardware.strip(), f"missing hardware: {run_id}")
    markers = {
        "cpu": r"\b(?:cpu|xeon|epyc|ryzen|threadripper|graviton|neoverse|intel(?:\(r\))?\s+core)\b",
        "cuda": r"\b(?:cuda|geforce|quadro|rtx|gtx|tesla)\b",
        "rocm": r"\b(?:rocm|radeon|instinct|mi\d{2,4}[a-z]*)\b",
        "ascend": r"\bascend(?=\d|\b)|昇腾",
    }
    matches = {key for key, pattern in markers.items() if re.search(pattern, hardware, re.I)}
    # A vendor label alone is ambiguous for CPUs such as NVIDIA Grace and AMD EPYC.
    if not matches and re.search(r"\bnvidia\b", hardware, re.I):
        matches.add("cuda")
    if not matches and re.search(r"\bgpu\b", hardware, re.I):
        matches.update(("cuda", "rocm"))
    require(not matches or device in matches, f"hardware mismatch for {device}: {run_id}")


def check_probes(probes, cases):
    """Output comparisons describe exactly what ran, separately from device acceptance."""
    for task, probe in probes.items():
        require(task in cases and probe["device"] in DEVICES, f"unknown output check: {task}")
        require(probe["scope_sha256"] == case_hash(cases[task]), f"changed check scope: {task}")
        require(matches_adapter(task, probe["adapter_sha256"], probe["device"]), f"changed check adapter: {task}")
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
        if "rollout_note" in run:
            require(localized(run["rollout_note"]) and "selection" in run
                    and run.get("reference_sha256") and run["device"] == "cuda",
                    f"missing paired rollout details: {run_id}")
        status = run["status"]
        require(status in STATUS and status != "unverified", f"invalid status: {run_id}")
        if "diagnostic_only" in run:
            require(run["diagnostic_only"] is True and status == "partial",
                    f"local diagnostics require partial evidence: {run_id}")
        if status != "verified":
            require(localized(run["limitations"]), f"missing limits: {run_id}")
        if status in ("verified", "partial"):
            require(run["engine"] == "jittor", f"wrong engine: {run_id}")
            check_hardware(key[1], run["hardware"], run_id)
            require(re.fullmatch("[0-9a-f]{64}", run["raw_sha256"]), f"invalid digest: {run_id}")
            if "reference_sha256" in run:
                require(re.fullmatch("[0-9a-f]{64}", run["reference_sha256"]),
                        f"invalid reference digest: {run_id}")
            nodes = run["passed_nodes"]
            require(
                isinstance(nodes, list) and nodes and all(isinstance(n, str) and n.strip() for n in nodes),
                f"missing official nodes: {run_id}",
            )
            require(matches_adapter(key[0], run["adapter_sha256"], key[1]), f"adapter changed: {run_id}")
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
            if key == ("discrete-diffusion", "cuda") and status == "verified":
                launcher = ROOT / "tools/check_discrete.py"
                require(run.get("launcher_sha256") == hashlib.sha256(launcher.read_bytes()).hexdigest(),
                        "Discrete diffusion launcher changed")
                require({node.split("::")[-1] for node in nodes} ==
                        {"predict_action", "predict_action_realtime", "MaskGIT"},
                        "Missing standard, real-time or action-head check")
            if key[0] == "openlambda":
                require(run.get("launcher_sha256") == openlambda_launchers(), f"OpenLambda code changed: {run_id}")
                expected = openlambda_nodes(current["upstream"]["source_commit"])
                require(key[1] == "cpu" and set(nodes) <= expected,
                        f"wrong OpenLambda test scope: {run_id}")
                require((set(nodes) == expected) == (status == "verified"),
                        f"OpenLambda coverage mismatch: {run_id}")
            for field in ("setup_ok", "teardown_ok", "device_resident", "reviewed"):
                require(run[field] is True, f"{field} required: {run_id}")
            for field in ("failed", "skipped", "xfail", "collection_errors", "fallback_delta"):
                require(type(run[field]) is int and run[field] == 0, f"{field} must be zero: {run_id}")
            require(run["full_scope"] is (status == "verified"), f"inconsistent scope: {run_id}")
        by_device[key] = (run_id, run)
    return by_device


def check_rollouts(batches, paired):
    """Reconcile the archived task breakdowns independently of current device runs."""
    expected = {
        "libero": (40, 50, ["requests", "rerun"]),
        "libero-plus": (28, None, ["first_diff"]),
        "vla-arena": (170, 10, ["first_diff", "pt_cost", "jt_cost"]),
        "metaworld": (50, 10, ["first_diff", "blocks"]),
    }
    require(batches.keys() == expected.keys(), "missing or unexpected rollout batch")
    for task, batch in batches.items():
        groups, size, extra = expected[task]
        columns = ["group", "episodes", "pt", "jt", "both", *extra]
        rows = batch["rows"]
        require(batch["columns"] == columns and len(rows) == groups, f"invalid breakdown: {task}")
        require(type(batch["reports"]) is int and batch["reports"] > 0
                and re.fullmatch("[0-9a-f]{64}", batch["sha256"]), f"missing report digest: {task}")
        seen = set()
        for row in rows:
            require(len(row) == len(columns), f"wrong column count: {task}")
            name, n, pt, jt, both, *values = row
            require(isinstance(name, str) and name.strip() and name not in seen, f"duplicate group: {task}")
            seen.add(name)
            require(all(type(x) is int and x >= 0 for x in (n, pt, jt, both)) and n
                    and (size is None or size == n) and both <= min(pt, jt) and pt + jt - both <= n,
                    f"invalid group counts: {task}")
            for key, value in zip(extra, values):
                if key.endswith("_cost"):
                    ok = type(value) in (float, int) and math.isfinite(value) and value >= 0
                else:
                    ok = type(value) is int and (0 <= value <= n if key in {"first_diff", "rerun"} else value > 0)
                require(ok, f"invalid {key}: {task}")
        for i, key in enumerate(("pairs", "pytorch", "jittor", "both"), 1):
            require(sum(r[i] for r in rows) == paired[task][key], f"rollout total mismatch: {task} {key}")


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
        aligned = row.get("aligned")
        require(type(aligned) is int and 0 <= aligned <= n and row.get("device") in DEVICES,
                f"invalid paired alignment: {task}")
        if "action_chunks" in row or "sampled_checks" in row:
            require(all(type(row.get(k)) is int and row[k] > 0 for k in ("action_chunks", "sampled_checks")),
                    f"invalid pilot counts: {task}")
    history["rollouts"] = read(root / "support/rollouts.json")
    check_rollouts(history["rollouts"], history["paired"])
    checks = results.get("checks", {})
    check_probes(checks, cases)
    registered = check_runs(results["runs"], cases, current)
    for (task, device), (_, run) in registered.items():
        if run.get("diagnostic_only"):
            require(checks.get(task, {}).get("device") == device, f"unpaired local diagnostic: {task}")
    for task, probe in checks.items():
        key = task, probe["device"]
        run = registered.get(key, (None, {}))[1]
        if "diagnostic_only" in probe or run.get("diagnostic_only"):
            require(probe.get("diagnostic_only") is True and run.get("diagnostic_only") is True,
                    f"unpaired local diagnostic: {task}")
            require(probe["outcome"] == "passed" and run["raw_sha256"] in probe["evidence"]
                    and "points" not in probe, f"unrelated or failed diagnostic: {task}")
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
    tasks, scope, current, all_runs, history = data
    # Keep local diagnostic evidence under review without counting it as an upstream example.
    runs = {key: value for key, value in all_runs.items() if not value[1].get("diagnostic_only")}
    zh = lang == "zh"
    suffix = ".md" if zh else ".en.md"

    def tr(cn, en):
        return cn if zh else en

    def status(task, device):
        _, run = runs.get((task, device), (None, {}))
        return tr(*STATUS[run.get("status", "unverified")])

    sha = current["upstream"]["source_commit"]
    checks = {task: probe for task, probe in scope.get("checks", {}).items() if not probe.get("diagnostic_only")}
    paired = history["paired"]
    measured = set(runs) | {(task, probe["device"]) for task, probe in checks.items()}

    def alignment(task):
        record = paired[task]
        count = f"{record['aligned']:,}/{record['pairs']:,}"
        unit = tr("序列", "sequences") if task == "calvin" else tr("回合", "episodes")
        mode = tr("同输入动作对齐", "Same-input actions within tolerance") if "action_chunks" in record else tr(
            "同输入数值对齐", "Same-input outputs within tolerance")
        return f"{mode} {count} {unit}"

    def breakdown(task):
        batch = history["rollouts"][task]
        group = {
            "libero": tr("套件 / 任务", "Suite / task"),
            "libero-plus": tr("套件 / 扰动", "Suite / perturbation"),
            "vla-arena": tr("场景 / 难度 / 任务", "Scenario / level / task"),
            "metaworld": tr("编号 / 任务", "ID / task"),
        }[task]
        labels = {
            "group": group, "episodes": tr("回合对数", "Pairs"), "both": tr("均成功", "Both"),
            "pt": tr("PyTorch 成功", "PyTorch successes"), "jt": tr("Jittor 成功", "Jittor successes"),
            "requests": tr("双端请求数", "Combined requests"), "rerun": tr("复跑替换", "Replacements"),
            "first_diff": tr("首输入不同", "First input differed"), "blocks": tr("去重输入", "Distinct inputs"),
            "pt_cost": "PyTorch cost", "jt_cost": "Jittor cost",
        }
        explanation = {
            "libero": tr("种子 7。每项任务覆盖初态 0–49。", "Seed 7. Each task covers initial states 0–49."),
            "libero-plus": tr("每项扰动任务只取回合 0。", "Only episode 0 of each perturbed task is counted."),
            "vla-arena": tr("种子 7。cost 为该行 10 回合的环境代价之和。",
                            "Seed 7. Each cost column sums the environment costs of the ten episodes in the row."),
            "metaworld": tr("每项任务取 10 回合，排除预筛。", "Ten episodes per task, excluding the pilot."),
        }[task]
        columns = batch["columns"]
        n = len(batch["rows"])
        lines = ["<details>", "<summary>" + tr(f"正式实验分项统计（{n} 组）", f"Original results by group ({n})")
                 + "</summary>", "", explanation, "",
                 "| " + " | ".join(labels[key] for key in columns) + " |", "|" + "---|" * len(columns)]
        for row in batch["rows"]:
            lines.append("| " + " | ".join(table_cell(str(value)) for value in row) + " |")
        count = batch["reports"]
        lines.extend(["", tr(f"{count:,} 份报告的合并摘要", f"Combined digest of {count:,} reports")
                      + f" · SHA-256 `{batch['sha256']}`", "", "</details>", ""])
        return lines

    def result_label(task, device):
        run = runs.get((task, device), (None, {}))[1]
        probe = checks.get(task)
        if probe and probe["device"] == device:
            if "points" in probe and run.get("status") in ("partial", "verified"):
                if task in paired and paired[task]["device"] == device:
                    if run["status"] == "verified" and "rollout_note" in run:
                        return alignment(task) + " · " + table_cell(run["selection"][lang])
                    return alignment(task)
                return tr("固定输入推理验证通过", "Fixed-input inference passed")
            return table_cell(probe["summary"][lang])
        if (task, device) == ("roboscope", "cpu") and run.get("status") == "partial":
            n = len(run["passed_nodes"])
            return tr(f"已计入单测的 {n} 项接口测试通过", f"{n} interface tests passed within the unit suite")
        if device == "cpu" and run.get("status") == "partial" and "selection" in run:
            return table_cell(run["selection"][lang])
        if device == "cpu" and run.get("status") == "verified":
            n = len(run["passed_nodes"])
            return tr(f"测试通过 {n}/{n}", f"Tests passed {n}/{n}")
        return status(task, device)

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
            "按 StarVLA 上游任务列出实测结果。点击结果可查看同输入对齐、仿真成功数及验证范围。",
            "Results are grouped by upstream StarVLA task. Select a result for same-input comparisons, "
            "task success counts and coverage.",
        ),
        "",
        f"[{records}](validation{suffix}) · "
        f"[{tr('验收标准与复现方法', 'Acceptance criteria and reproduction')}](testing{suffix}#acceptance-criteria)" " · "
        f"[{tr('SIMPLE 与 HUMANO 离线策略对照', 'SIMPLE and HUMANO offline policy checks')}]"
        f"(lambda-sim{suffix}#aligned-cuda) · "
        f"[{tr('其他离线实验', 'Other offline experiments')}](development{suffix}#offline-experiments)",
        "",
        tr("| 项目 | 实测设备与结果 |", "| Item | Device and result |"),
        "|---|---|",
    ]
    details = [
        header,
        "",
        "# " + records,
        "",
        navigation("validation"),
        "",
        tr(
            "同输入数值对齐按配对回合统计。仿真成功数由两个后端各自控制机器人得到。"
            "仓库整理后的回归抽查单独记录，不重复计入正式实验。",
            "Alignment counts paired episodes using the same inputs. Each backend controls its own rollout for task "
            "success. Post-reorganization regression checks are recorded separately and add no episodes.",
        ),
        "",
        f"[{title}](support{suffix}) · [{tr('测试说明', 'Testing')}](testing{suffix}) · "
        f"[{tr('维护约定', 'Maintenance')}](../support/README{suffix}#validation-template) · "
        f"[{tr('闭环统计', 'Rollout results')}](#history)",
        "",
    ]
    if not runs:
        details.extend([tr("尚未登记经复核的设备运行记录。",
                           "No reviewed device runs are registered."), ""])

    summaries = []
    for task, name in tasks.items():
        case = scope["cases"][task]
        source = f"testing{suffix}" if task == "unit-tests" else official(case["upstream"][0], sha)
        check = checks.get(task)
        observed = [device for device in DEVICES if (task, device) in measured]
        # Distinguish the offline policy from the untested external evaluator.
        # Neither the diagnostic nor its device counts as an upstream execution.
        offline = task in ("simple", "humano") and scope["checks"].get(task, {}).get("diagnostic_only")
        pending = (tr("合成输入策略对照通过 · 闭环未验证", "Synthetic policy check passed · Closed loop unverified")
                   if offline else tr("未验证", "Unverified"))
        navigation_check = task == "vln-training" and scope["checks"].get(task, {}).get("diagnostic_only")
        if navigation_check:
            pending = tr("替代数据短训通过 · 导航数据未验证",
                         "Short run passed on substitute data · Navigation data unverified")
        labels = [f"{DEVICES[d]} · {result_label(task, d)}" for d in observed] or [pending]
        links = "<br>".join(f"[{label}](validation{suffix}#{task})" for label in labels)
        matrix.append(f"| [{name[lang]}]({source}) | {links} |")
        sources = [f"[`{p}`]({official(p, sha)})" for p in case["upstream"]]
        observations = []
        if check and (task not in paired or "points" not in check):
            caption = check["summary"][lang]
            if task in paired:
                caption = tr("整理后回归检查", "Post-reorganization check") + " · " + caption
            elif "points" in check:
                caption = result_label(task, check["device"])
            observations.extend([f"**{caption}**", "", check["detail"][lang], ""])
            if "exact" in check:
                exact, count = check["exact"], check["points"]
                observations.extend([tr(
                    f"共检查 {count} 个张量，{exact} 个完全相同，{count - exact} 个有差异但在容差内，超差 0 个。",
                    f"Of {count} tensors, {exact} matched exactly and {count - exact} differed within tolerance. "
                    "None exceeded tolerance."), ""])
        if task in paired:
            record = paired[task]
            count, pt, jt, both = (record[k] for k in ("pairs", "pytorch", "jittor", "both"))
            prefix = tr("正式实验", "Original evaluation") + " · " if check and check["outcome"] != "passed" else ""
            observations.extend([f"**{prefix}{alignment(task)}**", "", history["notes"][task][lang], ""])
            if "action_chunks" in record:
                chunks, sampled = record["action_chunks"], record["sampled_checks"]
                observations.extend([tr(
                    f"核对了 {chunks:,} 个动作块，另抽查 {sampled:,} 个中间和输出张量。",
                    f"Compared {chunks:,} action chunks and sampled {sampled:,} intermediate and output tensors."
                ), ""])
            observations.extend([
                f"[{tr('独立仿真成功', 'Task success')}](#history) · PyTorch {pt:,}/{count:,} · "
                f"Jittor {jt:,}/{count:,} · {tr('两端均成功', 'Both')} {both:,}/{count:,}", ""
            ])
            followup = runs.get((task, record["device"]), (None, {}))[1]
            if "rollout_note" in followup:
                observations.extend([
                    "**" + tr("单独补测", "Separate follow-up") + " · " + followup["selection"][lang] + "**", "",
                    followup["rollout_note"][lang], "",
                ])
        elif task == "unit-tests" and ("unit-tests", "cpu") in runs:
            observations.extend([f"**CPU · {result_label(task, 'cpu')}**", ""])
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
            ]
        )
        if task in history["rollouts"]:
            details.extend(breakdown(task))
        if not observed:
            if navigation_check:
                details.extend([tr("替代数据的结果单列，不计入原始导航任务验收。",
                                    "The substitute data check does not certify the original navigation task."), ""])
            elif offline:
                details.extend([tr("离线检查未计入仿真回合。", "Offline checks do not count as simulator episodes."), ""])
            else:
                details.extend([tr("尚无设备验证记录。", "No device results recorded."), ""])
            continue
        regression = task in paired and check and "points" in check
        if regression:
            details.extend(["<details>", "<summary>" + tr(
                "仓库整理后的回归抽查与设备记录", "Post-reorganization regression and device records"
            ) + "</summary>", ""])
        details.extend([
            tr("| 设备 | 选定范围 | 整项验收 | 证据 | 未覆盖范围 |",
               "| Device | Selected scope | Full acceptance | Evidence | Not covered |"),
            "|---|---|---|---|---|",
        ])
        for device in observed:
            label = DEVICES[device]
            run_id, run = runs.get((task, device), (None, {}))
            selected = evidence = "—"
            limits = run.get("limitations", {}).get(lang, "—")
            if not run and task in checks and checks[task]["device"] == device:
                selected = table_cell(checks[task]["summary"][lang])
                limits = tr("未达到整项验收条件。", "Full acceptance criteria not met.")
            if run.get("status") in ("verified", "partial"):
                count = len(run["passed_nodes"])
                selected = tr(f"{count} 个用例", f"{count} cases") + " · " + run["hardware"]
                evidence = f"[{tr('执行摘要', 'Execution summary')}](#execution-{run_id})"
                if regression and run["status"] == "verified" and "selection" in run:
                    selected = table_cell(run["selection"][lang]) + " · " + run["hardware"]
                elif check and "points" in check and device == check["device"]:
                    selected = (tr("同输入推理回归通过", "Same-input regression passed") if regression
                                else result_label(task, device)) + " · " + run["hardware"]
                elif "selection" in run:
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
        if regression:
            details.extend(["</details>", ""])
    if summaries:
        details.extend(["## " + tr("执行摘要", "Execution summaries"), "", *summaries])
    details.extend(
        [
            '<a id="history"></a>',
            "",
            "## " + tr("闭环统计", "Rollout results"),
            "",
            history["overview"][lang],
            "",
            tr(
                "| 场景 | 配对数 | 同输入对齐 | PyTorch 成功 | Jittor 成功 | 两端都成功 |",
                "| Scenario | Pairs | Same-input passes | PyTorch success | Jittor success | Both successful |",
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for task in tasks:
        if task in history["paired"]:
            row = history["paired"][task]
            counts = " | ".join(f"{row[k]:,}" for k in ("pairs", "aligned", "pytorch", "jittor", "both"))
            details.append(f"| [{tasks[task][lang]}](#{task}) | {counts} |")
    details.extend(
        [
            "",
            history["pilots"][lang],
            "",
            tr(
                "各项观察点不同。同输入比较合格仍可能出现独立轨迹和任务成败差异。",
                "Observation points vary by benchmark. Independent trajectories and task outcomes can differ even when same-input checks pass.",
            ),
            "",
        ]
    )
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
