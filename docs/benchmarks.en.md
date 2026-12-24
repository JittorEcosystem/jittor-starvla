# Inference latency and evaluation reports

[中文](benchmarks.md) · [English](benchmarks.en.md) · [Docs](index.en.md) · [Setup](quickstart.en.md) · [Validation](validation.en.md)

Run from the repository root. The commands below collect new results. Timing requires a prepared backend environment, pinned source and a BF16-capable NVIDIA GPU. Append `--dry-run` to preview without loading weights. Choose a new output file each time.

## RoboChallenge Table30v2

The default path runs the upstream [local_self_test.py](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/realRobots/RoboChallenge_table30v2/eval_files/local_self_test.py). It uses synthetic camera images and a zero joint state, with no robot connection or network service. Supply a local Table30v2 policy, its training configuration and `dataset_statistics.json`. Ensure its configured backbone is available offline. A LIBERO checkpoint has the wrong action width.

```bash
ckpt="$PWD/models/RoboChallenge/checkpoints/steps_100_pytorch_model.pt"
python run.py benchmark --backend jittor --checkpoint "$ckpt" \
  --robot-tag ur5 --prompt "shred the paper" --seed 0 \
  --n-warmup 1 --n-runs 5 --output outputs/rc-jittor.json
```

For the other robot specification use `--robot-tag arx5` and matching weights. The launcher temporarily resolves an outdated import left by the upstream move from `simBenchmarks` to `realRobots`. The seed fixes only the synthetic images. Upstream measures `run_policy` with `time.time()`, including PNG decoding, state normalization, inference and action unnormalization. The default action shape is 8 × 8.

<a id="ur5-qwen35"></a>

### Paired UR5 self-test

Use [Travor278’s 100-step paper-shredding checkpoint](https://huggingface.co/Travor278/starvla-qwen35-08b-shred-scrap-paper-100step/tree/a5e3af48a61f50d1f969d71cbb0de9120a697ee6) and Transformers 5.3.0. Point the training configuration to the local Qwen3.5-0.8B backbone and keep the accompanying statistics file. `--ur5-qwen35` checks the weight digest and requires the default prompt, seed 0 and eight UR5 steps. Use matching cuBLAS libraries and [CUDA settings](testing.en.md#acceptance-criteria) in both environments.

```bash
ckpt="$PWD/models/RoboChallenge/checkpoints/steps_100.safetensors"
for backend in pytorch jittor; do
  python run.py benchmark --backend "$backend" --checkpoint "$ckpt" --ur5-qwen35 \
    --n-warmup 1 --n-runs 3 --output "outputs/ur5-$backend.json"
done
python - <<'PY'
import json
from pathlib import Path
pt, jt = [json.loads(Path(f"outputs/ur5-{b}.json").read_bytes()) for b in ("pytorch", "jittor")]
assert jt["fallback_delta"] == 0
assert len(pt["action_sha256"]) == 3 and pt["action_sha256"] == jt["action_sha256"]
print("UR5 3/3")
PY
```

Jittor uses antialiased bicubic resizing on CPU. The 217 input tokens pad to four 64-token chunks, using the existing three-chunk scan in two overlapping groups. The action head uses ordered FP32 normalization and linear operations. The bindings apply only to this offline test. Each digest covers one little-endian FP32 action block. The three timed calls use the same observation and include action checks. Warmup is excluded. [Results and scope](validation.en.md#robochallenge)

## LIBERO two-view inference

Prepare the 4-in-1 policy and processor using the [workflow guide](upstream-guide.en.md). The resident model uses the same example images and instruction as [predict](../tools/predict.py). Each measurement starts before `predict_action` and ends at host list conversion for an 8 × 7 action chunk. Model loading, image file reads and simulation are excluded.

```bash
for backend in pytorch jittor; do
  python run.py benchmark --task LIBERO --backend "$backend" \
    --n-warmup 2 --n-runs 20 --output "outputs/libero-$backend.json"
done
```

Both modes exclude warmup. JSON records individual latencies, mean, median and nearest-rank P95 in milliseconds. Use the same task, hardware, driver, model, input and warmup count across backends. Timing boundaries differ between tasks. Measure network latency at the client and report task success separately.

### End-to-end process time

Optionally use GNU time on Linux to measure each fresh process in seconds. Report initial compilation separately. Use a fresh directory for each experiment.

```bash
out=$(mktemp -d)
for backend in pytorch jittor; do
  for i in 1 2 3 4 5; do
    /usr/bin/time -f '%e' -o "$out/$backend-$i.time" \
      python run.py predict --backend "$backend" > "$out/$backend-$i.json"
  done
done
echo "$out"
```

## Aggregate existing results

Aggregate local results without starting a policy or simulation. Choose a new report outside the input directory and upstream checkout. Original logs and previous reports stay intact.

```bash
python run.py aggregate LIBERO-plus --input runs/plus --output outputs/plus.json
python run.py aggregate LIBERO-plus --input runs/parallel --parallel --output outputs/parallel.json
python run.py aggregate SimplerEnv --input runs/bridge --output outputs/bridge.json
```

- **LIBERO-plus** runs the [official script](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO-plus/eval_files/aggregate_results.py) on temporary copies. Supply `libero_10.json`, `libero_goal.json`, `libero_object.json` and `libero_spatial.json` or use [parallel mode](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO-plus/eval_files/parallel_eval/aggregate_results.py) with `logs/<suite>/*.json` for all four suites. Both pool successes and counts.
- **SimplerEnv WidowX** reads `steps_*_pytorch_model_infer_*-v0.log.runN` under `checkpoints/` or the supplied directory, each with a single `Average success` score. Use an environment with pandas and matplotlib. The [official script](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SimplerEnv/eval_files/auto_eval_scripts/auto_collect_results/plot_widowx_results.py) averages runs within each task and training step, then averages available tasks equally. The command returns JSON.
- **SimplerEnv JSON** alternatively accepts an [upstream evaluator](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SimplerEnv/eval_files/start_simpler_env.py) `--results-file` or a dedicated directory of those JSON files. This path validates the episode flags and totals and pools counts across episodes. Keep only distinct records for one policy and checkpoint, separate from logs.
