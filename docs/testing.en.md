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

<a id="ee6d-vlm"></a>

### MiniCPM data and twenty consecutive VLM training steps

The two checks used separate experiment launchers. The following settings identify the inputs and upstream calls needed to repeat them. Raw data and experiment launchers are kept outside the repository.

**MiniCPM-RobotManip** used [a pinned LIBERO EE6D snapshot](https://huggingface.co/datasets/openbmb/MiniCPM-RobotManip-LIBERO/tree/4660b9fbcb06b948316ef639f0924a4232e71b8c). Run `train_files/install_modality.py` on copies of all four suites. Read each suite’s metadata and first Parquet shard. Check that the frame count matches the suite total. The four suites contained 261,872 frames.

1. Keep windows whose endpoints are 30 frames apart within one episode. Select starting indices from the valid list using `np.linspace(0, len(valid) - 1, 32, dtype=int)`.
2. Read the current state and the next 30 actions with `MiniCPMRobotManipLiberoEE6DConfig`. Call `_to_80d` on CPU and CUDA. Zero-based columns 7 through 16 must match the ten input dimensions exactly. The other columns must be zero and the mask must select only those ten columns.
3. Pass the squared differences between adjacent actions and the corresponding mask to `_reduce_qwenvla`. Compare the two backend results and check against a NumPy FP64 mean over the original ten dimensions. This check excludes model forward and backward passes.

**Twenty VLM training steps** used the DOMINO Qwen3-VL-4B-Instruct-Action backbone at step 100,000. Take the first frame from camera 0 of episode 0 for MT50 tasks 4, 0, 1, 2, 3, 5, 6, 7, 8, 9 and then 10 through 19 in that order, starting with `button-press-topdown-v3`. Pair each image with “What is the robot instructed to do?” and use the task instruction as the answer. Check 714 backbone weights and five preprocessing outputs across the two backends.

1. In the Jittor process, enter `vision_support()` before `ds_compat.verify()` and keep it active during model import. The previous order left a missing mapping in Transformers docstring generation. Apply the existing Qwen3 device adapters and `install_qwen3(core, jt, torch, navigation=False)`. Keep the [ordered RMSNorm](../jittor_starvla/oft/reductions.py) installed on the final layer and enable gradients on its FP32 weight.
2. Use single-process Accelerate, SDPA and batch size 1 with distributed DeepSpeed disabled. Freeze the BF16 backbone and train only the FP32 final RMSNorm. Call `train_starvlm.VLAMTrainer._train_step` twenty times with the same AdamW optimizer, learning rate `1e-5`, loss scale 0.1 and gradient clipping at 1.
3. At each step compare logits, both unscaled and scaled losses, the gradient read by AdamW, weights before and after the update and the update itself. Verify that the starting weights match the previous step’s final weights. The [20-step results](validation.en.md#vlm-training) cover 140 checks.

The Jittor launcher used the following binding before constructing the optimizer. Here `core` is the loaded, frozen Qwen3-VL backbone. A tracing wrapper must use this bound forward method.

```python
from jittor_starvla.bench_models.vision_language import install_qwen3
from jittor_starvla.oft.reductions import _ordered_norm2560

install_qwen3(core, jt, torch, navigation=False)
last = core.language_model.norm
assert getattr(last.forward, "func", None) is _ordered_norm2560
last.float()
last.weight.requires_grad_(True)
```

<a id="cotrain-step"></a>

### Twenty consecutive steps of joint language and action training

An external launcher applied the `CoTrainVLM` configuration to the LIBERO QwenOFT 50k checkpoint and called the upstream `train_starvla_cotrain.VLAMTrainer._train_step` twenty times with the same optimizer. Each of the MT50 examples above was paired with a two-camera LIBERO-Goal sample from `put the bowl on the plate` using one 8 × 7 action window per step. Start at frames 0, 8, …, 72 for the first ten steps and 4, 12, …, 76 for the next ten. Both groups come from the same episode and overlap by four frames. The single-GPU run used a language loss multiplier of 0.1, gradient clipping at 1 and AdamW learning rates of `1e-5` for the final language RMSNorm and `1e-4` for the action output layer.

The action branch reads features before the final normalization, so the RMSNorm gradient is absent after action backpropagation alone. Check it after the language branch runs. When tracing normalization outputs, capture `last.forward` after installing the adapter so the wrapper retains the ordered implementation. Jittor disabled autocast during image preprocessing and used ordered LayerNorm and fixed linear products only in the frozen action layers, preserving gradients in the final projection. Compare both outputs and losses, gradients before and after clipping, weights and updates. [Results](validation.en.md#cotrain) cover 400 checks over twenty steps. Full training remains untested.

Each experiment reports one combined digest per backend. Take the JSON and NPZ files for each step in order, followed by the backend summary JSON. Concatenate their lowercase hexadecimal SHA-256 digests with an LF after each line and hash the result with SHA-256.

<a id="vln-training"></a>

### Offline navigation training check

Run the VLN-CE navigation weights through the upstream `train_starvln.train` with SDPA on one RTX 4090, batch size 1 and a frozen BF16 backbone. Only the FP32 final RMSNorm is trainable. Use a constant learning rate of `1e-5` and gradient clipping at 1. Take frames 0, 4, 8, …, 76 from the first LIBERO-Goal episode in consecutive pairs, with a single handcrafted navigation question and answer. Keep visual rotary frequencies and trigonometric functions in FP32 and fix the sampler order. Each backend digest combines the summary JSON, forward trace JSONL and ten per-step NPZ files in that order.

**Effect of final normalization.** With the original final forward method, step 6 had 24 out-of-tolerance values in one token, despite identical vision and language block outputs. Retaining `_ordered_norm2560` from `install_qwen3` reproduced the same PyTorch logits at all ten steps. All 830 forward and 70 training checks passed. This function sums squares in a fixed order, converts the normalized values back to the input precision and finally multiplies by the trainable FP32 weight. All three experiments use this order with unchanged tolerances. Real navigation data and full model save and resume were outside this check.

<a id="training-repeat"></a>

### Ten-step repeats with fixed inputs

The table below refers to earlier independent ten-step repeats. Each used the original inputs and PyTorch reference. Steps 11–20 were not repeated. All original checks passed with zero backend fallbacks. The last column compares the two Jittor runs. Repeated inputs count only once toward coverage.

| Experiment | Repeat compared with PyTorch | Maximum absolute gradient difference between Jittor runs |
| --- | --- | --- |
| Vision-language navigation (substitute data) | 830/830 forward, 70/70 training | 1.86 × 10⁻⁹ |
| Vision-language training | 70/70 training | 1.16 × 10⁻¹⁰ |
| Joint training | 200/200 training | 4.66 × 10⁻¹⁰ |

Of 340 saved training tensors compared across Jittor runs, the only differences were in 50 final RMSNorm gradients, all within tolerance. Recorded logits, actions, losses, weights and updates matched exactly.

## 2. Run upstream tests

Prepare the two isolated model environments using the [quickstart](quickstart.en.md). Each command runs all 64 cases from the twelve files in the upstream StarVLA `tests/` directory.

StarVLA supplies the cases and assertions. Our [test runner](../tools/run_upstream_tests.py) disables CUDA for both backends and runs the suite on CPU. These results count toward CPU coverage only. See the [validation records](validation.en.md#libero) for GPU inference checks.

```bash
python run.py tests --backend pytorch
python run.py tests --backend jittor
```

Each invocation creates a separate JSON record in `.runtime/upstream-tests/`. Use `--report` for an explicit new file. Inspect `source_verified`, `backend`, `probe_type`, `passed` and `full_suite_passed`. Acceptance requires successful setup, execution and teardown of the full expected set. Use `-k` to select a subset.

Passing upstream assertions establishes their stated behavior. Numerical comparisons require identical inputs and weights. Closed-loop success also depends on subsequent observations. See [validation](validation.en.md) for the distinction. Remove local paths and review evidence before [updating support](../support/README.en.md).

### Run the original tests without the adapter

To isolate Jittor compatibility, start in the integration repository on Linux with Python 3.10. This separate environment skips both editable StarVLA installs. The official Jittor shim runs pytest from the pinned StarVLA checkout.

```bash
(
  set -e
  bash tools/setup_env.sh jittor --compat-only
  source .venv-jittor-compat/bin/activate
  export PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  export CUDA_VISIBLE_DEVICES="" JT_USE_CUDA=0 STARVLA_USE_DEEPSPEED=0 STARVLA_DISABLE_DEEPSPEED=1
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
  unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS PYTHONOPTIMIZE
  export JITTOR_TORCH_RUNTIME_ROOT="$VIRTUAL_ENV/runtime"
  jittor-torch-shim --target "$VIRTUAL_ENV/shim"
  jittor-torch-shim --target "$VIRTUAL_ENV/shim" --check
  cd "${STARVLA_DIR:-$PWD/.sources/starVLA}"
  export PYTHONPATH="$VIRTUAL_ENV/shim:$PWD"
  python -c "import importlib.util as u, torch, jittor as jt; assert u.find_spec('jittor_starvla') is None and isinstance(torch.tensor([1]), jt.Var)"
  python -m pytest -p no:cacheprovider -q tests
)
```

Check for 64 passes with no skips. This diagnostic omits the integration plugin, report collection and fallback checks. Use the regular test command above for release evidence.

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
