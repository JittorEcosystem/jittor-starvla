# StarVLA workflows and upstream guides

[中文](upstream-guide.md) · [English](upstream-guide.en.md) · [Docs](index.en.md) · [Setup](quickstart.en.md) · [Testing](testing.en.md) · [Support](support.en.md) · [Validation](validation.en.md)

The examples use the pinned commit `db52b2ae` of [StarVLA 1.0.1](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/README.md). Run from the repository root on Linux with Bash and Python 3.10. Inference and training require a BF16-capable NVIDIA GPU.

## 1. Prepare the source and environment

On first use, `checkout.py` fetches a full checkout into `.sources/starVLA`. To reuse a clean Git checkout at this commit, set `STARVLA_DIR` to its absolute path first. Existing directories are verified. The [upstream snapshot](../upstream/README.md) contains selected tests, documentation and supporting files.

```bash
python tools/checkout.py
python tools/upstream_inventory.py --source "${STARVLA_DIR:-$PWD/.sources/starVLA}"
bash tools/setup_env.sh jittor
python run.py tests --backend jittor
```

The final command runs 64 upstream unit tests on CPU. For an offline inventory only, run `python tools/upstream_inventory.py`. For native PyTorch, also run `bash tools/setup_env.sh pytorch` and select `--backend pytorch` in model commands. `run.py` prefers the corresponding local environment.

## 2. Predict actions from two images

Preview the file list, then download the LIBERO 4-in-1 policy (about 9.8 GB) and processor files. Replace `--download` with `--verify` for existing files. Both backends can share these files.

```bash
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1 --base --assets-only \
  --directory "$PWD/models/Qwen3-VL-4B-Instruct" --download
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1 \
  --directory "$PWD/models/Qwen3-VL-OFT-LIBERO-4in1" --download
python run.py predict --backend jittor --output outputs/jittor-actions.json
```

The default uses the [two sample images](../examples/libero/) and a text instruction without a simulator. The JSON `actions` array has eight steps with six continuous controls and one gripper value each. Supply `--primary`, `--wrist` and `--instruction` together for custom input. Choose a new output file. Keep `config.yaml`, `dataset_statistics.json` and `checkpoints/` together in the policy directory.

## 3. Choose a simulation benchmark

Robotwin, DOMINO, EvoDexBench, RoboDojo and VLN-CE require external clients. The launcher lists their entry points. Install the selected evaluator and obtain its assets separately.

For SIMPLE and HUMANO, use the [Lambda0 environment and evaluator instructions](lambda-sim.en.md). The OpenLambda interpreter is separate from the Python 3.10 model environment.

```bash
python run.py sim --list
python run.py sim LIBERO --check
```

`--check` inspects routes, Python syntax and plan counts without running simulations. Follow the benchmark links for setup. The `weights --variant` column lists candidate weights from the [model manifest](../configs/models.json). Downloads exclude simulators and restricted datasets. See the [validation records](validation.en.md) for tested scope.

| Benchmark guide | `weights --variant` | Task and requirements |
|---|---|---|
| [LIBERO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/README.md) | `qwen3_oft_4in1` | Four standard suites. See the single-episode example below |
| [LIBERO-plus](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO-plus/README.md) | `qwen3_oft_4in1` | Robustness evaluation with the same LIBERO policy |
| [VLA-Arena](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/VLA-Arena/README.md) | `qwen3_oft` | Generalization tasks with separate policy and statistics |
| [MetaWorld](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/MetaWorld/README.md) | `la_finetune` | MT50 with `--mt50-vlm` and Qwen2.5-VL-3B |
| [SimplerEnv](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SimplerEnv/README.md) | `qwen3_oft` | Robot evaluation with `oxe_bridge` or `oxe_rt1` |
| [Robocasa_tabletop](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Robocasa_tabletop/README.md) | `qwen3_oft` | Tabletop manipulation using RoboCasa objects and scenes |
| [Robotwin](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Robotwin/README.md) | `qwen3_oft` | Bimanual tasks via the external RoboTwin evaluator |
| [DOMINO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/DOMINO/README.md) | `vlact_oft` | Moving objects. Requires an Action vocabulary and external evaluator |
| [calvin](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/calvin/README.md) | `gr00t_d_d_30000` | Language-conditioned sequences in scene D |
| [Robocasa_365](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Robocasa_365/README.md) | `qwenpi_seen34_50k` | Kitchen tasks with a third-party seen-34 checkpoint at step 50k |
| [Behavior](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Behavior/README.md) | `qwendual_taskall` | Supply the DINOv2 source via `--dino`. Client requires OmniGibson and authorized assets |
| [VLN-CE](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/VLN-CE/README.md) | `qwen3vl_navigation` | Use a complete model directory, external navigation evaluator and Matterport3D |
| [RoboDojo](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/RoboDojo/README.md) | `oft` | Full workflow requires external XPolicyLab and Isaac Sim |
| [EvoDexBench](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/EvoDexBench/README.md) | `qwenoft-single` | Dexterous manipulation. Dual-hand variant `qwenoft-dual`. External evaluation needs PartNet-Mobility |
| [SIMPLE](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SIMPLE/README.md) | [Manual](lambda-sim.en.md) · `xmove_pick` | OpenLambda client with task-specific weights and scenes |
| [HUMANO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/HUMANO/README.md) | [Manual](lambda-sim.en.md) · `basic` | External HUMANO suite with matching data and simulation environment |

### Example with one LIBERO Goal episode

Start the policy server in terminal one with the files from section 2. Select the backend on the model side only. A standalone `--` separates launcher options from upstream arguments.

```bash
python run.py sim LIBERO --role server --backend jittor \
  --oft-vlm "$PWD/models/Qwen3-VL-4B-Instruct" -- \
  --ckpt_path "$PWD/models/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt" \
  --port 10093 --use_bf16
```

In terminal two on the same host, start at the repository root and activate the simulator environment from the [LIBERO guide](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/README.md). If using `STARVLA_DIR`, set the same path in both terminals.

```bash
python run.py sim LIBERO --role client -- \
  --args.host 127.0.0.1 --args.port 10093 \
  --args.task-suite-name libero_goal --args.max-tasks 1 --args.num-trials-per-task 1 \
  --args.video-out-path "$PWD/outputs/libero"
```

For all 2,000 episodes, remove `--args.max-tasks 1`, set `--args.num-trials-per-task 50` and run `libero_goal`, `libero_spatial`, `libero_object` and `libero_10` separately. Other benchmarks use their own [evaluation protocols](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/eval_protocol.md), camera views, states and action normalization.

## 4. Train the QwenPI action head

Prepare a dedicated training environment, Qwen3.5-0.8B and LeRobot data. The short run needs Goal only. For the long schedule set `subsets=(goal spatial object 10)` before running the loop. Pass the parent of the subsets as `--dataset-root`.

```bash
backend=jittor
bash tools/setup_env.sh "$backend" --train
source ".venv-$backend-train/bin/activate"
model="$PWD/models/Qwen3.5-0.8B"
data="$PWD/datasets/LEROBOT_LIBERO_DATA"
star="${STARVLA_DIR:-$PWD/.sources/starVLA}"
hf download Qwen/Qwen3.5-0.8B --local-dir "$model"
subsets=(goal)
for name in "${subsets[@]}"; do
  subset="libero_${name}_no_noops_1.0.0_lerobot"
  hf download "IPEC-COMMUNITY/$subset" --repo-type dataset --local-dir "$data/$subset"
  cp -n "$star/examples/simBenchmarks/LIBERO/train_files/modality.json" "$data/$subset/meta/"
done
```

Preview the independent plans below. After obtaining a GPU, run one command without `--dry-run` using a new or empty output directory.

```bash
python run.py train --backend "$backend" --model "$model" --dataset-root "$data" \
  --data-mix libero_goal --steps 10 --logging-frequency 1 --eval-interval 100 \
  --save-interval 10000 --output "$PWD/runs/$backend-10steps" --dry-run
python run.py train --backend "$backend" --model "$model" --dataset-root "$data" \
  --data-mix libero_all --steps 80000 --logging-frequency 100 --eval-interval 100 \
  --save-interval 10000 --output "$PWD/runs/$backend-80000steps" --dry-run
```

Both plans freeze the vision-language backbone and default to one GPU, BF16, ZeRO-2 and batch size 1 per device. [Ten steps](validation.en.md#qwenpi-training) exercise forward, backward, updates and final saving. The first step has zero learning rate and the next nine update weights. A separate [20-step comparison](development.en.md#qwenpi-ten-step) failed. The longer command is a configuration preview. Use `--steps 2` for a shorter check. The longer plan uses the step count from the [upstream launcher](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh), which uses batch size 16 per device and an empty freeze list. Training-time action evaluation uses training data. Measure simulation success separately.

**Two local GPUs and checkpoint reload.** Check that `CUDA_VISIBLE_DEVICES` lists exactly the two GPUs assigned to you. Start one parent process. The entry point calls the selected framework's distributed launcher. The first run evaluates and saves at step 2 and ends at step 3. The second loads the step 2 checkpoint and runs only step 3 in a new directory.

```bash
pair=(--backend "$backend" --model "$model" --dataset-root "$data" --gpus 2
      --steps 3 --eval-interval 2 --save-interval 2)
out="$PWD/runs/$backend-pair"
python run.py train "${pair[@]}" --output "$out"
python run.py train "${pair[@]}" --output "$out-restart" \
  --resume-from "$out/checkpoints/steps_2_pytorch_model.pt"
```

Single-GPU runs also accept `--resume-from`. Load only a trusted `steps_N_pytorch_model.pt` from the same backend. The total target `--steps` must exceed N. The upstream trainer restores weights, step count and learning-rate schedule position. Optimizer state, random number generators and the data iterator start fresh.

[Training config](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml) · [Trainer](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/training/train_starvla.py) · [Example inventory](../upstream/catalog.json)

## 5. Vision-language and joint training

`train-vlm` uses the [default environment](quickstart.en.md) with Transformers 4.57.0 (omit `--train` during setup) and updates only the final RMSNorm weight in the Qwen3-VL language model. Joint training also updates the weight and bias of the action head's output layer. Prepare the following local files for your task.

| `--task` | `--model` | `--checkpoint` |
|---|---|---|
| `vlm` | Qwen3-VL-4B-Instruct-Action config and processor | DOMINO `steps_100000_pytorch_model.pt` |
| `oft` | Qwen3-VL-4B-Instruct config and processor from section 2 | LIBERO OFT `steps_50000_pytorch_model.pt` from section 2 |
| `gr00t` | Full Qwen3-VL-4B-Instruct Hugging Face directory including weights | Initial `.safetensors` for the entire action head matching the [upstream config](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml), with no `action_model.` prefix on keys |

Create `data.jsonl` in the repository root with one example per line. Image paths are relative to the JSONL file. The following line uses a bundled image for `vlm`.

```json
{"image":"examples/libero/primary.png","question":"What is the robot instructed to do?","answer":"Pick up the chocolate pudding and place it in the basket."}
```

For `oft` and `gr00t`, add the `primary` and `wrist` image paths, the `instruction` text and an `action` array to the same line. The array must contain 8 rows of 7 finite numbers and is used directly as the training target.

```bash
backend=jittor
model="$PWD/models/Qwen3-VL-4B-Instruct-Action"
policy="$PWD/models/VLAct_Qwen3OFT_Domino_Finetune"
python run.py weights --benchmark DOMINO --variant vlact_oft --base --assets-only --directory "$model" --download
python run.py weights --benchmark DOMINO --variant vlact_oft --directory "$policy" --download
python run.py train-vlm --backend "$backend" --task vlm --model "$model" \
  --checkpoint "$policy/checkpoints/steps_100000_pytorch_model.pt" \
  --data data.jsonl --output "$PWD/runs/$backend-vlm" --gpus 1 \
  --steps 3 --eval-interval 2 --save-interval 2
```

Set `backend=pytorch` for PyTorch. For two GPUs, follow the allocation instructions in section 4, set `--gpus 2` and provide at least two lines. Workers take alternating rows and cycle through their own examples, one per GPU per training step. Only joint training uses `--eval-interval` to evaluate actions. The main worker draws an extra sample from the training data for this check.

Use a new or empty output directory. Both `checkpoints/steps_2_model.safetensors` and `final_model/model.safetensors` contain only trainable parameters. For a new run, keep the original `--checkpoint` and pass either file from the same task as `--weights` to initialize those parameters. The step counter and optimizer start fresh.

## 6. Load the single-arm and dual-arm Franka clients

The [upstream Franka examples](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/realRobots/Franka/eval_files) import the client as `websocketclient`. The command below supplies this name only for the example process and resolves it to `WebsocketClientPolicy` in the same StarVLA checkout. The client is independent of the model backend and can talk to either a PyTorch or a Jittor policy server.

```bash
export STARVLA_DIR="${STARVLA_DIR:-$PWD/.sources/starVLA}"
PYTHONPATH="$PWD/jittor_starvla/franka_client:$PWD:$STARVLA_DIR" .venv-jittor/bin/python - <<'PY'
import os
from pathlib import Path
import runpy
import numpy as np

folder = Path(os.environ["STARVLA_DIR"]) / "examples/realRobots/Franka/eval_files"
for mode in ("single", "dual"):
    api = runpy.run_path(str(folder / f"inference_{mode}_example.py"))
    images = [np.zeros((224, 224, 3), dtype=np.uint8)]
    request = api["build_request"](images, "Pick up the cup")
    print(mode, request["examples"][0]["lang"])
PY
```

This snippet only builds requests locally. When using a policy server, use the example's `parse_response` and `unnormalize_actions` with the normalization statistics saved during training. Single-arm actions have 7 dimensions and dual-arm actions have 14. The upstream camera and robot controls are placeholders. Loading the client does not verify model training or hardware operation.
