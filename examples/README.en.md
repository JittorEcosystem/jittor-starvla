# Examples

[中文](README.md) · [English](README.en.md) · [Setup](../docs/quickstart.en.md) · [Workflows](../docs/upstream-guide.en.md) · [Benchmarks](../docs/benchmarks.en.md)

Run from the repository root. Discover upstream self-tests and simulation routes and preview the policy files without a GPU.

```bash
python run.py selftest --list
python run.py sim --list
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1
```

## Prediction and timing

Download the LIBERO policy and processor using the [workflow guide](../docs/upstream-guide.en.md). The [primary](libero/primary.png) and [wrist](libero/wrist.png) images feed one prediction of shape 8 × 7. The benchmark repeats inference with a resident model. To try native PyTorch, select `--backend pytorch` and use a new output file.

```bash
python run.py predict --backend jittor --output outputs/actions.json
python run.py benchmark --backend jittor --task LIBERO --output outputs/timing.json
```

For the [RoboChallenge self-test](../docs/benchmarks.en.md), supply a task-specific checkpoint. Observations are synthetic and there is no robot connection. Aggregation reads existing evaluation files.

```bash
python run.py benchmark --backend jittor \
  --checkpoint "$PWD/models/RoboChallenge/checkpoints/steps_100_pytorch_model.pt" \
  --output outputs/robochallenge.json
python run.py aggregate LIBERO-plus --input runs/plus --output outputs/plus.json
python run.py aggregate SimplerEnv --input runs/bridge --output outputs/bridge.json
```

## Single-GPU training

Use a separate training environment. Both scripts train the QwenPI action head with a frozen Qwen3.5-0.8B backbone. Set `steps` to 2 or 80000 for a preview, then remove `--dry-run` after preparing data and compute. The short run uses Goal. The 80,000-step schedule requires all four LIBERO subsets.

```bash
steps=2  # 2 or 80000
bash "examples/libero/train_${steps}steps.sh" --backend jittor \
  --model "$PWD/models/Qwen3.5-0.8B" --dataset-root "$PWD/datasets/LEROBOT_LIBERO_DATA" \
  --output "$PWD/runs/jittor-$steps" --dry-run
```

[Upstream example inventory](../upstream/catalog.json) · [Validation](../docs/validation.en.md)
