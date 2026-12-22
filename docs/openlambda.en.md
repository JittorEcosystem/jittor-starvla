# OpenLambda integration

[中文](openlambda.md) · [Upstream tests](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/OpenLambda/test_lambda0.py) · [Framework](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VLM4A/Lambda0.py)

The default CPU command runs the original `test_lambda0.py`. Its 24 functions expand to 35 test cases, separate from the root `tests/` suite. Upstream uses a reduced-size real λ₀ model and a processor fixture to check inputs, forward and backward passes, action sampling, one training step and checkpoints. No released weights are needed. Passing assertions apply to that backend and selection. Cross-framework layer parity, full training and closed-loop HUMANO or SIMPLE evaluations require separate experiments.

## 1. Install in isolated environments

Use Linux, Bash, Git and Python 3.11 or 3.12. Run these commands at the repository root with Python 3.11. The two fresh environments use Transformers 5.14.1 and Accelerate 1.14.0 from the [pinned OpenLambda release](https://github.com/LambdaHumanoid/openlambda/blob/7f7646937bd27245d56b9bc9be6b6cac6653ba1e/pyproject.toml). Keep them separate from the default inference and training environments. Install the frontends with `--no-deps`. Only the PyTorch reference gets native torch and torchvision.

```bash
python3.11 tools/checkout.py
python3.11 -m venv .venv-pytorch-openlambda
python3.11 -m venv .venv-jittor-openlambda
PT="$PWD/.venv-pytorch-openlambda/bin/python"
JT="$PWD/.venv-jittor-openlambda/bin/python"
for PY in "$PT" "$JT"; do
  "$PY" -m pip install pip==25.2 setuptools==80.9.0 wheel==0.45.1
  "$PY" -m pip install -c requirements/no-native-torch.txt -r requirements/openlambda-common.txt
  "$PY" -m pip install --no-deps -r requirements/openlambda-frontends.txt
  "$PY" -m pip install --no-deps --no-build-isolation -e .
done
"$PT" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
```

Jittor needs a C++ compiler and Python development headers. Set `JITTOR_SOURCE` to reuse a clean Git checkout at the pinned revision. These commands fetch sources only if the destination does not exist. Use another empty path if the revision or source check fails.

```bash
REV=$(python3.11 -c 'import json; print(json.load(open("compatibility.json"))["framework_source"]["commit"])')
JT_SRC="${JITTOR_SOURCE:-$PWD/.sources/jittor-openlambda}"
if [ ! -e "$JT_SRC" ]; then
  git init "$JT_SRC"
  git -C "$JT_SRC" fetch --depth=1 https://github.com/Jittor/jittor.git "$REV"
  git -C "$JT_SRC" checkout --detach FETCH_HEAD
fi
test "$(git -C "$JT_SRC" rev-parse HEAD)" = "$REV" &&
git -C "$JT_SRC" diff --quiet HEAD -- &&
"$JT" -m pip install -c requirements/no-native-torch.txt astunparse 'cloudpickle>=2.2' &&
"$JT" -m pip install -c requirements/no-native-torch.txt --no-build-isolation \
  --config-settings editable_mode=compat -e "$JT_SRC" -e "$JT_SRC/compat"
```

## 2. Run the tests

```bash
"$PT" run.py openlambda --backend pytorch
"$JT" run.py openlambda --backend jittor
```

Each command starts its own process. The Jittor path activates the compatibility layer before importing the torch API and λ₀, then checks that the backend probe is a `jt.Var`. Both paths check selected StarVLA and λ₀ source digests. Missing `lambda0-vla`, native torch in the Jittor environment or version mismatches cause a failure.

To focus on forward passes, gradients, optimizer updates and sampling in both action spaces, run the two targeted tests.

```bash
"$JT" run.py openlambda --backend jittor -k forward_gradients_and_upstream_prediction
```

Each run creates a JSON report in `.runtime/openlambda/`. Use `--report` to select a new path. Existing files are never overwritten. Inspect `phase`, `exit_code`, `passed` and `full_suite_passed`. Full success requires all 35 nodes to pass setup, call and teardown. Jittor also requires zero new backend fallbacks (`fallback_delta`). For filtered runs, inspect `selection_passed`. Dependency failures have no test count. Reports may include local paths. Keep them out of Git.

## 3. Optional local model execution

Set `CHECKPOINT` to a local directory containing configuration, weights and processor files. Set `BUNDLE` to a prepared training bundle containing `manifest.json`, `train/` and `stats/`. The default is `data_bundle/` inside the checkpoint. Some inference releases omit training metadata. Follow the [upstream guide](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/OpenLambda) to prepare it separately. The full model needs sufficient host memory.

```bash
"$JT" run.py openlambda --backend jittor --checkpoint "$CHECKPOINT" --bundle "$BUNDLE"
"$JT" run.py openlambda --backend jittor --checkpoint "$CHECKPOINT" --bundle "$BUNDLE" \
  --input "$OBSERVATION" --steps 10 --report outputs/lambda0-prediction.json
```

The first command calls upstream `build_framework` with an explicit `Lambda0Framework` module and loads the model. The second also calls `predict_action` and writes the 50-step normalized action output to the report. Set `OBSERVATION` to a pickle-free NPZ file containing `images` (uint8 RGB, views × height × width × 3), `state` (a flat FP32 vector normalized using the dataset statistics) and scalar `lang`, `action_space_id`, `embodiment_id` and `normalization`. Set the latter to `lambda0_q01_q99`. State width and identifiers must match the policy. To use PyTorch, switch to `"$PT"` and `--backend pytorch`.

## 4. Jittor compatibility

The initial tiny CPU run passed 35 cases on PyTorch and 29 on Jittor. The table groups failures by the first exception. The [OpenLambda runner](../tools/run_openlambda.py) installs these bindings after verifying the Jittor backend. The Jittor, StarVLA and OpenLambda source files remain unchanged.

| Initial failure | Cases | Cause and adapter behavior |
|---|---:|---|
| [Auxiliary image projection](../tools/lambda_projection.py) | 3 | Without auxiliary images the sequence has zero tokens. The batched matrix product uses `-1` to restore the output width, which cannot be inferred from zero elements. Apply the same Jittor Linear to a two-dimensional empty matrix and restore the known output width from the weight. Nonempty inputs keep the original path. |
| [HUMANO image augmentation](../tools/lambda_crop.py) | 1 | The frontend lacks `RandomCrop.get_params`. Sample crop offsets with Jittor and delegate PIL cropping, resizing and rotation to Jittor. Only the OpenLambda image module receives the new bindings. |
| [Tiny model training](../tools/lambda_attention.py) | 2 | The trainer requests CUDA BF16 autocast on CPU. CPU-only PyTorch disables it, whereas the shared precision setting in Jittor can leave attention inputs with different dtypes. Temporarily disable the outer CUDA autocast for the λ₀ CPU forward and keep the original attention operator. |

Run these six cases first for diagnosis. Remove `-k` and its argument to run all 35 cases.

```bash
"$JT" run.py openlambda --backend jittor -k 'forward_gradients_and_upstream_prediction or seed_reset_and_single_normalization or humano_parquet_video_to_training_batch or native_trainer_step_and_artifacts'
```

### Retest

All six previously failing cases passed in a focused run. In separate full runs, Jittor and PyTorch each passed **35/35** with no skips. Jittor reported zero new backend fallbacks. The native PyTorch training cases still warn about unavailable CUDA autocast on CPU and the order of scheduler and optimizer calls. The upstream trainer and assertions are unchanged.

For an input of shape `[1, 0, 24]` and an output width of 16, the original matrix product gave `[1, 0, 0]`. Adding a bias of shape `[16]` failed. The same layer on the two-dimensional input restored the intended `[1, 0, 16]` shape. The full suite includes single training steps on small HUMANO and SIMPLE fixtures. Closed-loop simulation, full-size checkpoints and layer-by-layer comparisons across backends remain outside this check.
