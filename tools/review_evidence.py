"""Audit an official CPU report against this checkout and produce a review candidate."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import run_upstream_tests as runner, support_matrix as support
else:
    import run_upstream_tests as runner
    import support_matrix as support


def candidate(data, hardware, digest):
    check = support.require
    root = runner.ROOT
    pins = support.pins(support.read(root / "compatibility.json"))
    scope = support.read(root / "support/scope.json")["cases"]["unit-tests"]
    index = runner.inventory.check()
    suites = runner.suite_files(index)
    expected = {node for item in index["entries"] for node in item.get("nodes", [])}
    check(data["backend"] == "jittor" and data["source_verified"] is True, "Missing Jittor/source proof")
    check(data["phase"] == "pytest" and data["exit_code"] == data["pytest_exit_code"] == 0,
          "Not a successful pytest run")
    check(data["device"] == data["requested_device"] == "cpu" and data["hardware"] == hardware,
          "CPU hardware mismatch")
    # Both backends can display torch.Tensor. Check the actual isinstance
    # probe, loaded shim location, entry point and installed revision together.
    check(data["jittor_var_verified"] is True and data["native_tensor_verified"] is False
          and data["torch_file"].replace(chr(92), "/").endswith("/compat/shim/resources/torch/__init__.py")
          and data["entry_point"] == "jittor_starvla:register",
          "Unverified adapter or tensor")
    check(data["adapter_sha256"] == runner.adapter_hash(), "Adapter code changed")
    for field in ("jittor_commit", "compat_commit"):
        target = pins["framework_source"]["commit" if field == "jittor_commit" else field]
        check(data[field] == target, f"Framework revision mismatch: {field}")
    check(data["source_commit"] == pins["upstream"]["source_commit"], "Wrong source")
    check(data["fallback_before"] == data["fallback_after"] and data["fallback_delta"] == 0,
          "Backend fallback changed")
    check(data["suite"] in suites and data["expected"] == len(expected), "Wrong test selection")
    target = {node for node in expected if node.split("::")[0] in suites[data["suite"]]}
    check(data["selection_size"] == len(target), "Wrong suite size")
    record = runner.Evidence()
    record.reports, record.collected = data["reports"], data["collected"]
    record.collection_errors = data["collection_errors"]
    actual = set(record.collected)
    check(actual <= target and (data["filter"] or actual == target), "Missing or unexpected nodes")
    outcome = record.results(expected, True)
    check(outcome["selection_passed"] and data["selection_passed"] is True
          and data["passed"] == outcome["passed"] and data["full_suite_passed"] is outcome["full_suite_passed"],
          "Incomplete or inconsistent setup, call or teardown records")
    complete = outcome["full_suite_passed"]
    row = dict(case="unit-tests", device="cpu", engine="jittor", hardware=hardware,
               status="verified" if complete else "partial", full_scope=complete, pins=pins,
               scope_sha256=support.case_hash(scope), raw_sha256=digest, adapter_sha256=data["adapter_sha256"],
               passed_nodes=sorted(actual), setup_ok=True, teardown_ok=True, device_resident=True,
               failed=0, skipped=0, xfail=0, collection_errors=0, fallback_delta=0, reviewed=False)
    if not complete:
        row["limitations"] = {"zh": f"仅验证 {len(actual)}/{len(expected)} 项 CPU 用例。",
                              "en": f"Only {len(actual)}/{len(expected)} CPU tests executed."}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--hardware", required=True, help="Independently confirmed CPU model")
    args = parser.parse_args()
    try:
        raw = args.report.read_bytes()
        print(json.dumps(candidate(json.loads(raw), args.hardware, hashlib.sha256(raw).hexdigest()),
                         ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
