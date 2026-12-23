# Testing and acceptance

[中文](testing.md) · [Documentation](index.en.md)

## 1. Check the adapter

Use a separate Python 3.11 environment for maintenance. Run these commands from the repository root.

```bash
python -m pip install -r requirements/host-test.txt -r requirements/build.txt
python tools/check_compatibility.py
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
```

The `tests/` suite checks registration, rollback, version rejection, CLI routing, sample inputs, protocol handling and links. Stand-ins keep model runtimes out of the host tests. Tests that require a missing checkout are reported as skipped. For full source coverage, run the following. The first command downloads sources if needed.

```bash
python tools/checkout.py
python tools/upstream_inventory.py --source "${STARVLA_DIR:-$PWD/.sources/starVLA}"
python run.py sim --check
python tools/run_host_tests.py
```

Inventory and path checks establish source availability only. Some benchmarks need external clients.

<a id="acceptance-criteria"></a>

## Acceptance criteria

An upstream suite passes when every expected case is collected and passes setup, execution and teardown with zero skips, failures and backend fallbacks. For numerical comparisons, use the same device, weights and inputs in two independent environments. Match shapes and dtypes, require finite outputs and check each value against the PyTorch reference `p` using `abs(j - p) <= atol + rtol * abs(p)`. For FP32 use `atol=1e-5` and `rtol=1.3e-6`. For BF16 use `atol=1e-5` and `rtol=0.016`. Compare integer and Boolean outputs exactly. Record simulation success separately.

### Reading episode and checkpoint counts

For [LIBERO](validation.en.md#libero), four suites of ten tasks with 50 initial states each give 2,000 paired episodes. Each backend runs independently. Both models then replay observations from both trajectories. An episode passes numerical alignment only if all required same-input comparisons pass. Task success is counted separately.

The support matrix reports the original paired episode counts when same-input regression checks pass after reorganization. Regression samples add no episodes and do not imply a full rerun. Fixed-input-only comparisons and regression failures are labeled separately.

Each checkpoint compares one entire tensor. An 8 × 7 action chunk counts as one checkpoint and passes only if all 56 values meet tolerance. LIBERO gripper decisions are also checked at its 0.5 threshold. Same-input predictions and independently controlled rollouts are assessed separately.

The RTX 4090 comparisons used separate processes with shared cuBLAS and cuBLASLt libraries from the PyTorch environment and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Stochastic policies received matched input noise. Check weights and inputs before comparison, then check parameter residency and the Jittor fallback counter. Repeat the sample if the math library or algorithm changes. Counts cover the observed tensors, not every internal operator.

**Passed** describes the named output or test. **Partial** means the device has passed a subset while other requirements, such as a full task suite or simulator runs, remain open. Training reports forward agreement and saved weights independently.

## 2. Run upstream tests

Prepare the two isolated model environments using the [quickstart](quickstart.en.md). Each command runs all 64 cases from the twelve files in the upstream StarVLA `tests/` directory.

StarVLA supplies the cases and assertions. Our [test runner](../tools/run_upstream_tests.py) disables CUDA for both backends and runs the suite on CPU. These results count toward CPU coverage only. See the [validation records](validation.en.md#libero) for GPU inference checks.

```bash
python run.py tests --backend pytorch
python run.py tests --backend jittor
```

Each invocation creates a separate JSON record in `.runtime/upstream-tests/`. Use `--report` for an explicit new file. Inspect `source_verified`, `backend`, `probe_type`, `passed` and `full_suite_passed`. Acceptance requires successful setup, execution and teardown of the full expected set. Use `-k` to select a subset.

Passing upstream assertions establishes their stated behavior. Numerical comparisons require identical inputs and weights. Closed-loop success also depends on subsequent observations. See [validation](validation.en.md) for the distinction. Remove local paths and review evidence before [updating support](../support/README.en.md).

### Additional upstream entry points

Run [loss, data and model self-tests](self-tests.en.md) independently. UMI acquisition checks require no model. See [benchmarks](benchmarks.en.md) for two aggregation formats and [evidence review](../support/README.en.md) for suite selection and report checks.

`python run.py tests --backend jittor --suite roboscope` selects the 19 new tests and `--suite baseline` selects the original 45. Together they form the 64-test root suite. The 35 [OpenLambda](openlambda.en.md) cases use a separate environment. [RoboScope](roboscope.en.md) policy inference requires the SDK and weights.

## 3. Check release archives

Use the maintenance environment from step 1 in a clean Git checkout.

```bash
out="$(mktemp -d)"
python -m build --no-isolation --outdir "$out"
python tools/check_package.py "$out"
```

The checker loads the wheel entry point in an isolated interpreter, checks for premature framework imports and verifies each tracked source file byte for byte. GitHub Actions covers host tests and packaging. Run device workloads separately on target hardware.

## 4. Check registration and rollback with the installed frontend

Use a disposable maintenance environment, the `out` directory from step 3 and the full StarVLA checkout from step 1. These commands mirror CI and install the built wheel and pinned compatibility frontend. Keep them out of inference and training environments.

```bash
sha=$(python -c 'import json; print(json.load(open("compatibility.json"))["framework_source"]["compat_commit"])')
python -I -m pip install --no-deps --no-build-isolation \
  "jittor-compat @ https://codeload.github.com/Jittor/jittor/tar.gz/$sha#subdirectory=compat" \
  "$out"/*.whl
python -I -B tools/check_frontend.py
```

The checker verifies the frontend installation source and skips native initialization and the native core version check. It loads the plugin through the installed `module_patcher` and transaction code and executes the pinned StarVLA `Registry` and `build_framework` definitions. Stand-ins replace model imports and construction. The host checks cover repeated registration, restoration, conflicting external writes and uninstall.
