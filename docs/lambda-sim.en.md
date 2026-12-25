# SIMPLE and HUMANO policy services

[中文](lambda-sim.md) · [Local OpenLambda setup](openlambda.en.md) · [Upstream model guide](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/OpenLambda)

Run from the repository root on Linux. Follow the setup guide for separate Python 3.11 or 3.12 model environments. The launcher selects `.venv-jittor-openlambda/bin/python` or `.venv-pytorch-openlambda/bin/python`. An explicit `LAMBDA0_PYTHON` overrides that selection. Change or unset it before switching backends. Each simulator needs its own Python environment and assets.

Add `--dry-run` before `--` to preview arguments without loading a policy, validating weights or starting a simulator. The GPU examples require CUDA. For PyTorch use CUDA builds of torch 2.6.0 and torchvision 0.21.0 in place of the CPU wheels in the setup guide. Use fresh output directories for each evaluation.

## Check the policy interface

```bash
for BACKEND in pytorch jittor; do
  python run.py sim SIMPLE --role server --backend "$BACKEND" --probe
  python run.py sim HUMANO --role server --backend "$BACKEND" --probe
done
```

The CPU probe uses the upstream tiny λ₀ model and text processor fixture. It calls SIMPLE's `/health` and `/act` endpoints or HUMANO's `reset` and `predict` in process. It checks finite actions of shape `[50, 36]` for SIMPLE and `[40, 78]` for HUMANO. Jittor also requires a zero increase in backend fallbacks. This check needs no released weights or simulator assets. It does not cover network transport, real vision encoding, layerwise numerical agreement or closed-loop success rates.

On Linux CPU, both backends passed both in-process probes. SIMPLE returned a finite 50 × 36 action array and HUMANO returned 40 × 78. Neither Jittor run increased the fallback counter. These checks do not compare the values across backends.

<a id="aligned-cuda"></a>

## Optional Jittor CUDA alignment

Add `--aligned-cuda` after the `--` in the server commands below and explicitly supply `--dtype bfloat16 --inference-steps 10`. Use a dedicated Jittor CUDA process with one request at a time. This option is limited to SIMPLE `xmove_pick` (embodiment 7, action space 3) and the HUMANO `basic` suite (`humano_basic__G1WholebodyGroundBoxPickTeleop`). The default launch path is unchanged.

| Policy | First input, 10 denoising steps | Final actions across four inputs |
| --- | --- | --- |
| SIMPLE | 255/255 passed | 4 × 50 × 36, all 7,200 values matched exactly |
| HUMANO | 255/255 passed | 4 × 40 × 78, all 12,480 values matched exactly |

Each offline comparison used the released weights and four synthetic observations with distinct images, states and initial noise. The first observation was traced. For each policy 245 checks matched exactly and 10 FP32 encoder inputs were within tolerance. An independent run repeated the first case without layer tracing. Another worker per backend processed three new requests in sequence. Both runs recorded zero backend fallbacks. Each backend digest combines the four output NPZ digests in this order. SIMPLE used in-process server calls and HUMANO used the policy’s `predict` method. The first case also passed through the actual `launch` and `_serve` entry points using `--aligned-cuda`. The test replaced the final network listeners with in-process callbacks and reproduced the same actions. This repeat adds no new observations. Network transport and external simulator episodes remain untested.

The experiment supplied identical initial action noise to both backends. The server flag does not control noise, and a shared seed alone cannot guarantee identical noise. The adapter uses Jittor cuBLASLt, fixes the normalization reduction order, handles attention masks and GELU precision, and multiplies velocity by the FP32 step size as in the reference. Direct division by the step count produced a rounding difference at step 8. Discard the model when the worker exits. Jittor and OpenLambda sources remain unchanged.

## SIMPLE

SIMPLE is a six-task humanoid benchmark distinct from SimplerEnv. Follow the [SIMPLE evaluation guide](https://github.com/LambdaHumanoid/openlambda/blob/7f7646937bd27245d56b9bc9be6b6cac6653ba1e/docs/simple_evaluation.md) for the simulator, task assets and pinned OpenLambda checkout. Download the matching task directory from [SIMPLE checkpoints](https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints), including the processor, weights and normalization statistics.

Start the model server in one terminal. The `xmove_pick` example uses the default embodiment 7 and action space 3 with RTC disabled.

```bash
CKPT=/absolute/path/lambda0-simple-checkpoints/xmove_pick
python run.py sim SIMPLE --role server --backend jittor --checkpoint "$CKPT" -- \
  --normalization "$CKPT/data_bundle/stats/psi_simple_task_03.json" \
  --inference-steps 10 --inference-seed 0 --device cuda --dtype bfloat16 \
  --port 8000 --output "$PWD/outputs/simple-server"
```

Run the upstream `scripts/eval_simple.py` in a second terminal on the same host. Set `OPENLAMBDA_ROOT` to the OpenLambda checkout at `7f7646937bd27245d56b9bc9be6b6cac6653ba1e`. The server uses the installed package by default or the pinned `scripts/serve.py` when this variable is set.

```bash
export OPENLAMBDA_ROOT=/absolute/path/openlambda
export SIMPLE_PYTHON=/absolute/path/SIMPLE/.venv/bin/python
python run.py sim SIMPLE --role client -- \
  --task xmove_pick --level level-0 --host 127.0.0.1 --port 8000 \
  --data-root /absolute/path/SIMPLE/data/evals/simple-eval/G1WholebodyXMovePickTeleop-v0/level-0 \
  --num-episodes 10 --output "$PWD/outputs/simple-client"
```

## HUMANO

Follow the [HUMANO guide](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/HUMANO) to provision the simulator environment and `$HUMANO_ROOT/data/eval/<condition>`. This example uses the `basic/` subdirectory of the [per-suite checkpoints](https://huggingface.co/lambda-humanoid/lambda0-humano-checkpoints), which require an explicit embodiment ID of 5. For the [joint checkpoint](https://huggingface.co/lambda-humanoid/lambda0-humano100-100k), use the download root. Choose a dataset key in the selected checkpoint's `data_bundle/manifest.json`. Tasks sharing a policy service must share normalization statistics and embodiment.

```bash
export HUMANO_ROOT=/absolute/path/HUMANO
export HUMANO_PYTHON="$HUMANO_ROOT/.venv/bin/python"
export EVAL_ROOT="$PWD/outputs/humano-jittor"
export LAMBDA0_CHECKPOINT=/absolute/path/lambda0-humano-checkpoints/basic
export LAMBDA0_DATASET=humano_basic__G1WholebodyGroundBoxPickTeleop
export LAMBDA0_EMBODIMENT_ID=5
python run.py sim HUMANO --role client --backend jittor -- basic id --num-episodes 1 --gpu-ids 0
```

The evaluator starts the server automatically. Use `ood/camera` in place of `id` for the camera condition. The defaults are seed 42 and 25 episodes per task. The example requests one episode per task. Results go to `$EVAL_ROOT/<condition>/<suite>/seed<seed>`.

To debug a standalone model server, run the following command separately.

```bash
python run.py sim HUMANO --role server --backend jittor --checkpoint "$LAMBDA0_CHECKPOINT" -- \
  --dataset "$LAMBDA0_DATASET" --suite basic --device cuda:0 --dtype bfloat16 --port 10093
```

HUMANO also has a [GR00T entry point](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/HUMANO/train_files/gr00t). Add `--variant gr00t` before `--` in the client command. Set `STARVLA_PYTHON` to the separate model interpreter, `CHECKPOINT_ROOT` to the parent of `<suite>/gr00t-starvla` and `GR00T_BACKBONE_PATH` to an authorized local backbone directory. The λ₀ probes do not cover this variant.
