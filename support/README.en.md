# Maintaining support records

[中文](README.md) · [Support matrix](../docs/support.en.md) · [Validation records](../docs/validation.en.md)

Edit the source data and run these commands from the repository root. Generation and checks work offline without loading a model.

```bash
python tools/support_matrix.py --update
python tools/support_matrix.py
python -m unittest discover -s tests -p "test_support*.py"
```

| Source | Purpose |
|---|---|
| [tasks.json](tasks.json) | Bilingual names in priority order, starting with `unit-tests`. IDs double as stable anchors. |
| [scope.json](scope.json) | Upstream paths, scope, devices and selected CPU tasks. |
| [results.json](results.json) | Current integration runs bound to [compatibility.json](../compatibility.json). Unlisted combinations are unverified. |
| [history.json](history.json) | Summary of earlier standalone experiments. These provide context only and never determine current status. |

## Recording a device run

1. Install the pinned sources and integration in isolation. Record actual hardware, official nodes or examples, residency, fallback counts and exit results. Keep raw artifacts outside Git. Repeat validation after revision or configuration changes.
2. After review, add a unique lower-case ID to `runs` in `results.json`. Keep one current record per case and device. Supply `case`, `device`, `status`, measured `pins` and `scope_sha256`. Compute the latter with `tools.support_matrix.case_hash` on the corresponding `scope.cases[case]`. Installation checks and earlier experiments never promote a status.
3. For `verified` and `partial`, record `jittor` as `engine`, the measured `hardware`, nonempty `passed_nodes` and the raw artifact digest `raw_sha256`. The flags `setup_ok`, `teardown_ok`, `device_resident` and `reviewed` must be true. Counters `failed`, `skipped`, `xfail`, `collection_errors` and `fallback_delta` must all be zero. Track failures as findings. Never drop failed nodes to claim complete coverage.
4. Use `verified` with `full_scope: true` only for full coverage of the declared case. Use `partial` with `full_scope: false` for a subset, `blocked` for an external blocker, or `n/a` for an inapplicable device. These last three require bilingual `limitations` describing the gap or prerequisites.
5. Regenerate and check all four pages. Review the sources, cases, device and outcome. The tool checks consistency of summaries. Human review of raw evidence remains necessary. An official run does not establish numerical, gradient or training parity. Compare separately against native PyTorch on the same device.

## Suite and evidence review

Use the [case template](case.template.json) for model, input, precision, hardware and acceptance criteria. The [suite manifest](upstream-suites.json) selects pinned upstream tests. Run `--suite all` for the full selection or `--suite model-tools` for model tools. The runner isolates launcher variables such as `CKPT` from the upstream missing-argument tests.

`python tools/review_evidence.py REPORT.json --hardware "CPU model"` checks the observed hardware, adapter digest, Jittor tensor probe, shim origin, fallback counters and all three pytest phases. It only prints an unreviewed candidate. Inspect both original reports before setting `reviewed` to `true` and updating [results.json](results.json). Retest after changing the implementation, revision or scope.

The OpenLambda CPU record covers 35 test nodes. Use `tools.support_matrix.openlambda_launchers()` to obtain the launcher and adapter file hashes. Compare each hash with the file used in the run before storing the mapping as `launcher_sha256`. Revalidate after changes or remove the outdated record.
