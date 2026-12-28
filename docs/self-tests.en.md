# StarVLA loss, data and model self-tests

[中文](self-tests.md) · [Installation](quickstart.en.md) · [Examples](upstream-guide.en.md) · [Testing](testing.en.md)

`python run.py tests` runs the upstream `tests/` directory. Each `selftest` invocation executes one standalone script's `__main__` from the [pinned revision](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733). Run these commands from the repository root on Linux, using the inference environments. Start a fresh process for every case. You can install and run either backend independently.

```bash
python tools/checkout.py
bash tools/setup_env.sh jittor
bash tools/setup_env.sh pytorch
python run.py selftest --list
```

For an existing clean Git checkout of this revision, pass `--source /path/to/starVLA` or set `STARVLA_DIR`. The `--dry-run` option prints the plan without checking sources, assets or runtimes. Actual runs disable debugger waits and Hugging Face network loading. Leave Python optimization off so the original assertions execute.

## Standalone UMI acquisition checks

On Windows or Linux, use the Python standard library with the pinned StarVLA checkout. No model backend is required.

```bash
python -B -S tools/run_umi_pipeline_tests.py
```

Use `--source /path/to/starVLA` for an existing checkout. The command runs [eight upstream cases](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/human2robots/UMI4Pretraining/tools/tests/test_umi_pipeline.py) covering source plans, recursive patterns, file sizes, download arguments, completion markers and partial file recovery. The tests use temporary files and mock the download command. No dataset is downloaded. On Windows only, the launcher supplies forward-slash relative paths inside `matches_exist` so patterns such as `task_001/**` match correctly. It restores the function on exit and leaves upstream sources and assertions intact. The eight results are counted separately from upstream root tests.

## CPU checks

The first three cases use synthetic data or configuration. They need no weights, real datasets or simulators.

```bash
for backend in pytorch jittor; do
  for test in masked-l1 umi-registry umi-loader; do
    python run.py selftest --backend "$backend" --case "$test"
  done
done
```

| Case | [Upstream UMI script](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/human2robots/UMI4Pretraining/train_files) | Pass criteria |
|---|---|---|
| `masked-l1` | `test_masked_l1.py` | L1 equals 2 with the mask and 51 without it. An empty mask must raise an error. |
| `umi-registry` | `test_registry.py` | Discover 24 UMI mixtures and 13 robot configurations. |
| `umi-loader` | `test_umi_dataloader.py` | Assertions cover dimensions, action masks, padding, text cleanup, invalid sample retries and collation. |

The registry and synthetic data checks primarily exercise configuration and data interfaces. The CPU launcher reuses the upstream test runner's backend probe and Jittor compatibility setup. Jittor synchronizes before returning and records parent-process fallback counts in `report.json`. A pass requires successful upstream assertions and a zero `fallback_delta`.

## NeuroVLA state history

Check the [two upstream examples](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/NeuralVLA) using a LIBERO simulator environment, both model environments and a copy of a LIBERO LeRobot v2 dataset. Set `LIBERO_PYTHON` to the simulation interpreter and `DATA` to the directory containing `meta/` and `data/`. Run on a node with EGL.

```bash
out="$(mktemp -d)"
"$LIBERO_PYTHON" tools/check_neurovla.py --backend libero --output "$out"
for backend in pytorch jittor; do
  ".venv-$backend/bin/python" tools/check_neurovla.py --backend "$backend" --dataset "$DATA" --output "$out"
done
python tools/check_neurovla.py --compare --output "$out"
```

The loader uses the preceding 16 states in the first trajectory and pads missing history with the first state. The upstream evaluation loop captures 32 windows on the first LIBERO-Goal task. A recorder stands in for the example's legacy `M1Inference` client and returns a fixed command. Both backends read the same simulation capture and check their CPU tensors against the inputs element by element. The last command compares shapes and digests. This validates 16 × 8 state windows. Policy training and task success are outside this check.

## Load real LIBERO data

```bash
python run.py selftest --backend jittor --case lerobot \
  --dataset-root /path/to/LEROBOT_LIBERO_DATA --data-mix libero_goal
```

Set `--dataset-root` to the parent of `libero_goal_no_noops_1.0.0_lerobot/`. Every subset needs `meta/`, `data/` and `videos/`. The default reads Goal only. With `--data-mix libero_all`, also provide Object, Spatial and 10. Use trusted local data. Jittor uses PyAV and PyTorch uses torchvision's AV interface.

The [upstream LeRobot script](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/dataloader/lerobot_datasets.py#L119) uses a batch size of 2 and one worker. Its loop counts up to four batches and may fetch more. Passing requires at least one counted batch and nonempty statistics. The launcher copies metadata without pickle caches and creates temporary symbolic links to the original data and videos. It rebuilds index and statistics caches in the copy. Statistics may scan multiple data files. The output retains `results/debug/dataset_statistics.json`. The temporary dataset directory is removed on exit, so use the original dataset root for reruns even though the saved YAML records the temporary path.

## CUDA model checks

Provide a BF16-capable NVIDIA GPU and the full Qwen3-VL-4B-Instruct backbone, including weight shards. Keep `Qwen3-VL` in the directory name. Omit `--assets-only` when downloading the full backbone.

```bash
vlm="$PWD/models/Qwen3-VL-4B-Instruct"
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1 \
  --base --directory "$vlm" --download
python run.py selftest --backend jittor --case qwen-oft --vlm "$vlm"
python run.py selftest --backend jittor --case qwen-gr00t --vlm "$vlm"
```

[QwenOFT](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VLM4A/QwenOFT.py#L353) and [QwenGR00T](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VLM4A/QwenGR00T.py#L281) use random images and action targets for a two-sample forward pass and single-sample action prediction. QwenOFT repeats both calls without state. Gradient recording is disabled. Neither backward propagation nor optimization runs. The scripts initialize action heads at model construction and require no LIBERO policy weights. Losses and normalized actions must be finite. The expected action shape is `[1, action_horizon, action_dim]`, by default `[1, 8, 7]`. Random inputs and initialization influence results. Passing independently with `--backend pytorch` and Jittor does not establish numerical agreement.

The model and LeRobot cases default to `examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml`. Use `--config` for a compatible local YAML. The launcher writes a copy with overrides to the output directory. Model overrides select the requested architecture, local backbone and SDPA. Jittor reuses the project's still-image processor, position indexing and vision-language backbone adaptations.

## Discrete diffusion inference comparison

Use the [upstream RoboTwin simulation configuration](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/DiscreteDiffusion). Prepare both inference environments, one BF16-capable NVIDIA GPU and about 20 GB of additional storage. Save one RoboTwin observation with `np.savez("observation.npz", image=views, lang=instruction)`. Supply three RGB images in model order as a uint8 array of shape `(3, 224, 224, 3)` and a nonempty string instruction.

```bash
out="$(mktemp -d)"
vlm="$PWD/models/Qwen2.5-VL-3B-Instruct"
mt="$PWD/models/mt50-la"
python run.py weights --benchmark MetaWorld --variant la_finetune --base --assets-only --directory "$vlm" --download
python run.py weights --benchmark MetaWorld --variant la_finetune --directory "$mt" --download
for backend in pytorch jittor; do
  ".venv-$backend/bin/python" tools/check_discrete.py --backend "$backend" --rtc \
    --vlm "$vlm" --checkpoint "$mt/checkpoints/steps_60000_pytorch_model.pt" \
    --input "$PWD/observation.npz" --output "$out" || break
done
```

Only the vision-language backbone comes from the MT50 checkpoint. PyTorch initializes the discrete action head with seed 42. Jittor loads that same initial state. Both backends widen features to FP32 at the head boundary and run eight zero-temperature MaskGIT rounds. In `jittor.json`, `aligned` requires matching inputs and weights, exact equality of all 224 normalized action values and zero fallbacks. The untrained head is for numerical checks only. Never use these outputs to control a robot.

With `--rtc`, the checker simulates consuming five actions, moves the remaining eleven to the start of the next chunk and calls upstream `predict_action_realtime` for five new actions. Both backends must preserve the eleven actions and run two decoding rounds. All 224 output values must match exactly. Omit `--rtc` on both runs for standard inference only. Use a fresh output directory for each comparison.

## Results

The launcher prints the new directory under `outputs/selftests/`. Alternatively, supply a new directory with `--output`, outside the source, model and data trees. The script's output goes to `stdout.log`. The `report.json` file records the script fingerprint, backend, device and outcome. Runtime exceptions set the status to `failed` and propagate to the caller. Argument and source checks can fail before the directory is created.
