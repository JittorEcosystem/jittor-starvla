# RoboScope Kit policies

[中文](roboscope.md) · [English](roboscope.en.md) · [Setup](quickstart.en.md) · [Models and tasks](upstream-guide.en.md) · [Upstream guide](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/README.md)

The launcher imports four original Policy classes from pinned StarVLA sources. The `--backend` option selects the model process backend. RoboScope Kit manages the simulator. The examples below use local CUDA BF16 models, one worker and one policy replica. The standard simulator launcher remains `python run.py sim`.

| Upstream Policy | `--benchmark` | Example suite | Model and actions |
|---|---|---|---|
| [LIBERO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/libero/roboscope_libero_policy.py) | `libero` | `libero_goal` | Qwen3-VL OFT 4-in-1 · 8 × 7 |
| [RoboTwin](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/robotwin/roboscope_robotwin_policy.py) | `robotwin` | `demo_clean` | Qwen3-VL OFT · 16 × 14 |
| [CALVIN](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/calvin/roboscope_calvin_policy.py) | `calvin` | `task_D_D` | QwenGR00T · 8 × 7 |
| [RoboDojo](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/robodojo/roboscope_robodojo_policy.py) | `robodojo` | `arx_x5` | Qwen3-VL OFT · first 16 × 14 of 50 steps |

Upstream image processing, state normalization and action postprocessing stay in place. CALVIN uses Qwen2.5-VL-3B-Instruct-Action and `franka` statistics. The other three use a Qwen3-VL-4B-Instruct processor and their own complete policies. Use `--execute-horizon` to change the RoboDojo execution length. Match checkpoint architecture, joints and statistics to the task.

## 1. One call with two images

Start in the repository root. Follow [setup](quickstart.en.md) for the model environment and source. Download the LIBERO Qwen3-VL OFT policy and processor using the [workflow guide](upstream-guide.en.md). The preview imports neither the model nor the SDK.

```bash
python run.py roboscope --backend jittor --once --dry-run
```

Installing the Kit CLI requires Python 3.11 or later. Keep Python 3.10 and its own numpy and msgpack in the model environment. A direct call can load the SDK from its pure Python wheel without installing a simulator.

```bash
python -m pip download --only-binary=:all: --no-deps --python-version 312 \
  roboscope-kit==0.12.1 -d .runtime/kit
sdk="$PWD/.runtime/kit/roboscope_kit-0.12.1-py3-none-any.whl"
python run.py roboscope --backend jittor --benchmark libero --once \
  --sdk-root "$sdk" --output outputs/kit-jittor.json
```

The defaults use the bundled front and wrist images. Supply `--primary`, `--wrist` and `--instruction` together for custom input. Use `--checkpoint` for an alternative policy file and `--vlm` for its processor directory. Choose a new output file when switching to `--backend pytorch`.

The `--once` path creates an SDK SessionContext and Observation, invokes upstream `load` and one `act`, and checks ActionChunk shape and values. The LIBERO policy maps gripper values above 0.5 to −1 and all others to +1. Account for this transformation when comparing with `predict`. No simulator state, scene initialization or closed-loop success metric is involved.

## 2. Launch the policy from the Kit CLI

Use a Linux host that supports the target simulator. Follow the upstream guide for conda or micromamba, assets and required permissions. The build downloads and prepares an isolated runtime. Install the CLI separately with Python 3.12 as shown below.

```bash
python3.12 -m venv .venv-roboscope
.venv-roboscope/bin/python -m pip install roboscope-kit==0.12.1
kit="$PWD/.venv-roboscope/bin/roboscope"
runtime="$PWD/.runtime/kit/libero"
"$kit" build libero "$runtime"
```

Kit passes its SDK and checkpoint to the model process using a socket and environment variables. Pass the complete model command as `--policy`. This example uses the prepared Jittor inference environment and requests one episode per task.

```bash
backend=jittor
ckpt="$PWD/models/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt"
vlm="$PWD/models/Qwen3-VL-4B-Instruct"
printf -v policy '%q ' "$PWD/.venv-$backend/bin/python" "$PWD/run.py" roboscope \
  --backend "$backend" --benchmark libero --vlm "$vlm"
"$kit" eval libero libero_goal --runtime "$runtime" --checkpoint "$ckpt" \
  --policy "$policy" --episodes 1 --concurrency 1 --replicas 1
```

To change benchmarks, update `build`, `eval`, `--benchmark`, the suite, runtime, processor and checkpoint together. Pass `--checkpoint` to `eval` only in this mode. Record the backend, weights, seed, environment and concurrency. Measure performance and success rates for this integration independently of the upstream figures.

## Verification for this revision

Both backends passed all 19 upstream RoboScope tests on a Linux compute node. The first run failed the missing-checkpoint case on both sides because the calling shell exported `CKPT`. The runner now isolates launch variables during tests. Neither the upstream launchers nor their assertions changed. With `CKPT` still set in the parent, the 19-case subset and all 64 root tests passed.

On one RTX 4090, both backends ran the original `Policy.act` once with RoboScope Kit 0.12.1, identical LIBERO camera inputs and the same 50k policy weights. Each produced 8 × 7 actions. Of 56 values, 32 matched exactly. Maximum absolute difference was 2.3842 × 10⁻⁷ and mean absolute difference was 3.6189 × 10⁻⁸. All values met `abs(j-p) <= 1e-5 + 1.3e-6 * abs(p)` against PyTorch. All eight gripper values matched exactly. This single-observation comparison covers final actions only. No closed-loop or layer-by-layer claim follows from it.
