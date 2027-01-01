# Maintaining support records

The [OpenLambda node inventory](openlambda-nodes.json) lists the exact parameter combinations from the pinned suite. When updating that revision, check the suite hash with `jittor_starvla.openlambda.check_files`, expand its IDs with `tools.run_openlambda.expected_nodes` and review the manifest and its digest together. Offline validation rejects invented names, wrong parameter combinations and incomplete runs marked as verified.

The hardware check rejects obvious contradictions such as an EPYC CPU recorded as CUDA. Unrecognized model names still require manual review against the original device report. A matching label alone cannot establish device residency.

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
| [scope.json](scope.json) | Upstream paths, scope, devices and planned CPU tasks. |
| [results.json](results.json) | Current integration runs bound to [compatibility.json](../compatibility.json). Unlisted combinations are unverified. |
| [history.json](history.json) | Paired numerical checks, rollout outcomes and additional experiments. They do not change full device acceptance. |
| [rollouts.json](rollouts.json) | Per-task, perturbation or difficulty counts for the four original batches and combined report digests. The generator reconciles episode counts, each backend's successes and joint successes with the totals. |

<a id="validation-template"></a>

## Validation template

Follow the [JittorEcosystem support matrix specification](https://github.com/JittorEcosystem/jittor-dev-skills/blob/main/skills/jittor-ecosystem-workflow/references/support-template.md). Edit the source data and regenerate all four pages together. Maintain [acceptance criteria and reproduction steps](../docs/testing.en.md#acceptance-criteria) separately.

- Each `tasks.json` entry contains only `zh` and `en` names of up to 80 characters each. Task IDs must match the cases in `scope.json`. Reserve `history` and the `execution-` prefix for the generator.
- Keep `unit-tests` first. Order the remaining upstream tasks by priority, from core workflows through common extensions, scaling and specialized integrations. Place new tasks explicitly and preserve existing IDs, evidence and source coverage.
- Group model, launcher and device variants of each workflow. Link to a real directory or representative file at the pinned revision. Omit collection directories, internal tools and helpers. Track local examples separately without changing official task status.
- List each upstream task once and link each measured device and result to its validation record. Show “Unverified” when the task has no upstream test record.
- Set `diagnostic_only: true` on both the run and its matching check for local synthetic input diagnostics. The evidence still undergoes validation and remains available to [maintainers](../docs/development.en.md). It does not count toward upstream example coverage. Only paired partial checks qualify. Failures and mismatches must remain visible.
- Record the original `device`, episode count (`pairs`) and same-input passes (`aligned`) in `history.json`. Count episodes where both policies completed the task separately in `both`. Pilots also record `action_chunks` and `sampled_checks`.
- Show original alignment counts in the matrix only after a reviewed same-input regression passes on the same device. Failures take precedence. Validation sections distinguish original outcomes from the scope and limitations of the post-reorganization checks. Numerical alignment does not change full device acceptance.

## Recording sample checks and findings

Key `checks` in `results.json` by task ID. Supply the device, outcome, bilingual summary and scope. Use `passed` for the stated check, `mismatch` for an out-of-tolerance result and `error` for interrupted execution. Include adapter and scope digests and the ordered list of report hashes. For a combined digest, concatenate the hexadecimal SHA-256 values in record order, ending each line with LF, then hash the result with SHA-256.

Sample text and device acceptance are independent. Set `points` (total checkpoints) and `exact` (exact matches) only for reviewed, same-input device comparisons. Use `selection` on a run to describe the actual scope. RoboScope CPU contracts come from the upstream suite and real policy responses are checked separately.

## Recording a device run

1. Install the pinned sources and integration in isolation. Record actual hardware, official nodes or examples, residency, fallback counts and exit results. Keep raw artifacts outside Git. Repeat validation after revision or configuration changes.
2. After review, add a unique lower-case ID to `runs` in `results.json`. Keep one current record per case and device. Supply `case`, `device`, `status`, measured `pins` and `scope_sha256`. Compute the latter with `tools.support_matrix.case_hash` on the corresponding `scope.cases[case]`. Installation checks and earlier experiments never promote a status.
3. For `verified` and `partial`, record `jittor` as `engine`, the measured `hardware`, nonempty `passed_nodes` and the raw artifact digest `raw_sha256`. The flags `setup_ok`, `teardown_ok`, `device_resident` and `reviewed` must be true. Counters `failed`, `skipped`, `xfail`, `collection_errors` and `fallback_delta` must all be zero. Track failures as findings. Never drop failed nodes to claim complete coverage.
4. Use `verified` with `full_scope: true` only for full coverage of the declared case. Use `partial` with `full_scope: false` for a subset, `blocked` for an external blocker, or `n/a` for an inapplicable device. These last three require bilingual `limitations` describing the gap or prerequisites.
5. Regenerate and check all four pages. Review the sources, cases, device and outcome. The tool checks consistency of summaries. Human review of raw evidence remains necessary. An official run does not establish numerical, gradient or training parity. Compare separately against native PyTorch on the same device.

### Reviewed historical results

The pinned StarVLA builder uses `framework.module` to select QwenOFT and QwenPI. The previous OFT shortcut called the same registered class. On an RTX 4090, one LIBERO input passed all 60 block comparisons and all 56 action values with the simplified loader. VLA-Arena and SimplerEnv passed single-input checks of the equivalent module selection. Other tasks retain their previous results. These checks add no rollout episodes.

The revised frozen QwenPI launcher completed two steps and saved checkpoints on both backends. This run checked execution only. The ten-step numerical comparison remains tied to the original training code and inputs.

OpenLambda test discovery moved to the test launcher. After integrating the training entry points, PyTorch and Jittor each passed 64 upstream root tests and 35 OpenLambda tests on CPU. Neither Jittor run increased the fallback count. This move did not change model forward or training paths, so the existing GPU results retain their original scope.

Two-GPU QwenPI training uses DeepSpeed's gradient norm across shards. The single-GPU calculation is unchanged. The new `train-vlm` command loads its model bindings separately. We retain the original digests and scope of the single-GPU runs of ten QwenPI steps and twenty steps each for VLM and QwenOFT co-training. Short runs, two-GPU checks and weight reloads are recorded separately and add no steps to those results.

`matches_adapter` accepts a historical result only for the reviewed current package digest and a listed historical digest, device and task. Any package edit invalidates this mapping until the affected cases are reviewed again. Keep the original result digests unchanged.

The separate 20-step QwenPI extension failed. See the [failure details](../docs/development.en.md#qwenpi-ten-step). Its report does not count towards the ten-step pass. The `validation` flags in `compatibility.json` describe library-wide coverage. Device-specific results apply to the individual cases in the [support table](../docs/support.en.md).

## Suite and evidence review

Use the [case template](case.template.json) for model, input, precision, hardware and acceptance criteria. The [suite manifest](upstream-suites.json) selects pinned upstream tests. Run `--suite all` for the full selection or `--suite model-tools` for model tools. The runner isolates launcher variables such as `CKPT` from the upstream missing-argument tests.

`python tools/review_evidence.py REPORT.json --hardware "CPU model"` checks the observed hardware, adapter digest, Jittor tensor probe, shim origin, fallback counters and all three pytest phases. It only prints an unreviewed candidate. Inspect both original reports before setting `reviewed` to `true` and updating [results.json](results.json). Retest after changing the implementation, revision or scope.

The OpenLambda CPU record covers 35 test nodes. Use `tools.support_matrix.openlambda_launchers()` to obtain the launcher and adapter file hashes. Compare each hash with the file used in the run before storing the mapping as `launcher_sha256`. Revalidate after changes or remove the outdated record.
