# CPU checks with fixed model inputs

[中文](model-smoke.md) · [Installation](quickstart.en.md) · [Other self-tests](self-tests.en.md)

## Framework inventory

The pinned source declares 29 classes under 32 registry names. List them without importing model code. Then run each backend in its own inference environment. Pass a new file for each report.

```bash
python tools/checkout.py
python run.py models --list
python run.py models --backend pytorch --report /tmp/models-pt.json
python run.py models --backend jittor --report /tmp/models-jt.json
```

Each report records import errors and registration mismatches separately. A failure returns a nonzero exit code after remaining classes have been checked. No model is instantiated and no weights are loaded.

## Fixed-input predictions

These developer checks run the pinned upstream forward paths using synthetic FP32 weights. No pretrained checkpoint, dataset, simulator or GPU is required. Each invocation runs one case in a fresh process. To compare outputs, use both inference environments from [installation](quickstart.en.md), then run from the project root on Linux.

```bash
python tools/checkout.py
out=$(mktemp -d)
echo "$out"
for model in DiffusionPolicy QwenDiscreteDiffusionHead; do
  .venv-pytorch/bin/python -B tools/model_smoke.py \
    --model "$model" --backend pytorch --report "$out/$model-pt.json" &&
  .venv-jittor/bin/python -B tools/model_smoke.py \
    --model "$model" --backend jittor --report "$out/$model-jt.json" \
    --reference "$out/$model-pt.json"
done
```

Check both Jittor reports. The loop continues to the next model if one case fails. Set `STARVLA_DIR` or pass `--source` to use an existing clean checkout of the pinned StarVLA revision. Use new file names on every run. Omitting `--reference` runs the selected backend alone and leaves numerical agreement untested.

| Case | What runs | Compared values |
|---|---|---|
| [DiffusionPolicy](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VM4A/DiffusionPolicy.py) | Upstream `predict_action` with two frames per camera, two 32 × 32 RGB cameras and 8-D state. The compact U-Net uses widths 32, 64 and 128, two DDPM steps and fixed initial and variance noise. | 64 normalized action values of shape `[1, 8, 8]` |
| [QwenDiscreteDiffusionHead](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/modules/action_model/LayerwiseDiscreteDiffusion_ActionHeader.py) | Upstream action head, two fixed synthetic VLM feature tensors of shape `[1, 12, 128]` and a 7-D state. The all-mask path uses `use_simple_max=True`. This excludes the Qwen backbone and iterative MaskGIT decoding. | 7,168 logits of shape `[1, 4, 7, 256]` and 28 normalized actions of shape `[1, 4, 7]` |

The runner initializes parameters by name and verifies their FP32 values after copying. For DiffusionPolicy, it initializes the EMA model used for inference, retaining the upstream identity normalizer. Jittor's pinned frontend uses `adapt_class` to expose native ResNet18 through `torch.nn.Module`. The runner constructs GroupNorm directly with 16 channels per group as specified by StarVLA, wraps the compatible image normalizer as a module and attaches StarVLA's own identity normalizer. These changes apply only to this check.

## Reading the reports

A comparison requires the same source revision, configuration, input and weight hashes and parameter count. Jittor must pass the backend probe without increasing the fallback counter. Look for `phase="complete"`, `exit_code=0` and `comparison.passed=true`. Each finite FP32 output must satisfy `abs(jittor - pytorch) <= 1e-5 + 1.3e-6 * abs(pytorch)`. The report separates exact matches (`exact`) from all values within tolerance (`within`). The head reports statistics separately for logits and actions. On failure check `phase`, `error` and the traceback.

The comparison covers only these outputs for the specified inputs. It does not evaluate individual layers, training, pretrained policy quality or closed-loop task success.

On Linux CPU, the discrete diffusion head returned 28 identical action values. All 7,168 logits were within the stated FP32 tolerance. Of these, 437 were exactly equal, with a maximum absolute difference across all logits of 1.43 × 10⁻⁶. Jittor recorded zero additional fallbacks. This result covers the isolated action head only.
