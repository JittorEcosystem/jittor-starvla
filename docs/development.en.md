# Development and maintenance

[中文](development.md) · [Documentation](index.en.md) · [Testing](testing.en.md) · [Upstream source](upstream-guide.en.md)

This repository owns StarVLA model selection, input and output protocols, and launch settings. The [version lock](../compatibility.json) pins StarVLA and Jittor. The [support matrix](support.en.md) lists measured results for upstream tasks. [Rollout results](validation.en.md#history) separate numerical alignment from task success.

## Model inventory and registration

The pinned StarVLA source declares 29 classes under 32 registry names. `--list` only reads the source. Follow the [installation guide](quickstart.en.md) to prepare both inference environments, then check CPU imports and registration separately. Use a new report path for each run.

```bash
python tools/checkout.py
python run.py models --list
out=$(mktemp -d)
python run.py models --backend pytorch --report "$out/models-pt.json"
python run.py models --backend jittor --report "$out/models-jt.json"
```

Each report lists import errors, missing dependencies and registration mismatches by architecture. If a check fails, the tool checks the remaining classes before returning a nonzero exit code. This check does not instantiate models or load weights.

## From entry point to model

1. **Check the source.** [`_pins.py`](../jittor_starvla/_pins.py) checks the StarVLA version and selected file digests. It also checks the commit when Git metadata is available. Run from a separate full source tree. The snapshot under `upstream/starVLA/` holds tests and documentation. Runtime checks for Jittor and its compatibility layer read distribution versions. Reproduction also requires checking source revisions.
2. **Select the backend.** Run native PyTorch and Jittor in separate processes. Importing `jittor_starvla` only exports the registration function. Jittor uses `jittor.module_patches` to register a [framework discovery callback](../jittor_starvla/registration.py). For listed models, each build imports only the selected module. Other models retain upstream discovery. `release()` reverts changes owned by this callback. Start a fresh process when switching backends to avoid reusing random factory or trainer state.
3. **Run a task.** The [prediction](../tools/predict.py) and [simulation](../tools/run_sim_benchmark.py) launchers select model adapters. [`sim_eval/`](../jittor_starvla/sim_eval) handles backend startup and serving. [`bench_models/`](../jittor_starvla/bench_models) and [`oft/`](../jittor_starvla/oft) specialize model execution. External simulator clients use their own environments. Record action prediction and completed rollouts separately. See [benchmarks](benchmarks.en.md).

## Version-specific adaptations

[Framework findings and retests](framework-review.en.md) separates failures on the pinned version, changes already present upstream and remaining compatibility questions.

The last column describes proposed upstream work. On each upgrade, rerun fixed inputs with the upstream implementation before retiring a local adapter.

| Location | Current behavior and limits | Proposed upstream work |
|---|---|---|
| CPU sampling | The official tests and CPU policy servers use the default Jittor compatibility layer. The private FP32 sampler was removed. | Reuse the same input tensors for cross-framework comparisons. Check generator state separately. |
| [`oft/warp.py`](../jittor_starvla/oft/warp.py) | The adapter reads Jittor’s CUDA Softmax template at runtime and locally raises the warp cutoff from 256 to 1024 for FP32 scores with 257–1024 columns. Inputs with fewer than 4096 rows are padded and sliced back. Reduction order affects later BF16 rounding. | Offer a reproducible reduction choice in core. Check accuracy and performance at widths 256, 257, 1024 and 1025. |
| [`vision_prefix.py`](../jittor_starvla/vision_prefix.py) | Vision LayerNorm uses an explicit FP32 reduction for widths 1024 and 4096. QKV projection binds the cuBLASLt template locally with a 1 MiB workspace and one candidate algorithm. | Expose reduction and matrix multiplication algorithm choices in core. Keep model shape restrictions here. |
| [`qwenpi_training/`](../jittor_starvla/qwenpi_training) | Selected models explicitly schedule linear, attention, normalization and activation operations. The short training launcher uses `ds_mask` for variable-length image placeholders and `ds_grad` to restore action-head training and gradients during training steps. Each entry point enables only the relevant helpers. | Isolate forward and backward differences in core tests. Route shared gradient-mode semantics to the compatibility layer. Keep freeze policy and head scheduling here. |
| [`ds_compat.py`](../jittor_starvla/qwenpi_training/ds_compat.py) | Before importing DeepSpeed, the adapter checks version 0.16.9 and registers a callback. The callback validates the target file digest and reports Elastic as unavailable. It accepts one or two static workers on a single host and rejects Elastic launches. | Coordinate version guards and capability detection with the DeepSpeed integration. Elastic training and full training state restoration require separate validation. |

## Frozen-backbone QwenPI training

The launcher calls [prepare](../jittor_starvla/qwenpi_training/paired_training.py) after checking the frozen modules. The bindings apply to that training model instance. Vision uses a fixed order for normalization and projection. The language path retains the Transformers 5.3.0 recurrence and adjusts normalization and reductions in process. The head sets explicit BF16 and FP32 boundaries and accumulates shared-input gradients in V, K, Q order. The last change removed small residuals from five tensors expected to be entirely zero on step two. Jittor and upstream sources are unchanged.

The [single-GPU ten-step comparison](validation.en.md#qwenpi-training) fixed initial parameters, examples, processor outputs, noise and timesteps across backends with the same cuBLAS libraries and math SDPA. The normal launcher samples its own inputs and does not load those fixtures. Losses from independent launches are not directly comparable. This check covers a short single-GPU run. Long-run convergence and numerical agreement on two GPUs require separate evaluation.

**Why the gradient order matters.** Before the fix, step 5 met elementwise tolerances but failed the all-zero check for the FP32 updates to `attn1.to_k.bias` in blocks 0, 8 and 21. Replaying the two sets of gradients in the same PyTorch AdamW implementation reproduced both update patterns. In [precision.py](../jittor_starvla/qwenpi_training/precision.py), a Jittor function now rounds the gradient of each of the two expanded `future_tokens` copies to BF16 before summing in FP32 and returning BF16. The original expansion remains in use for other repeat counts and dtypes. All five steps now pass the same checks, including the zero pattern test.

<a id="qwenpi-ten-step"></a>

### QwenPI ten-step acceptance and twenty-step extension

**Initial discrepancy.** In single-GPU ZeRO-2 training with a frozen backbone, ten FP32 updates to `attn1.to_k.bias` at steps 7–10 were all zero on only one backend. The largest affected difference was 1.46 × 10⁻¹¹. The additional all-zero criterion failed.

**Independent checks.** With the same PyTorch reference, guarding norm precision alone or changing only accumulation and square root precision left all ten discrepancies. Setting `fused=False, foreach=False` on Jittor AdamW alone passed ten steps. The first pre-clipping norm still differed by 1.91 × 10⁻⁶. Applying both changes matched the first norm and clipped gradients exactly.

The [training adapter](../jittor_starvla/qwenpi_training/ds_grad.py) confines the settings to the worker’s ZeRO-2 instance. It requires one parameter group, no CPU offload and no expert layers. On one GPU, Jittor operations exclude trailing padding, sum squares of 360 action-head gradients in FP64 and take the square root after casting to FP32. DeepSpeed handles nonfinite values. On two GPUs, DeepSpeed performs its native global norm reduction across shards. The native PyTorch path is unchanged.

**Passing scope.** In the [ten-step comparison](validation.en.md#qwenpi-training), 495 of 500 forward checks matched exactly. Five scalar losses each differed by 1.19 × 10⁻⁷. Gradients and both weight update precisions met the elementwise and all-zero criteria at every step. An independent run of the normal launcher also completed ten steps and saved a checkpoint.

**Failed extension.** Both backends restarted from scratch for 20 steps. Each reproduced its previous updated weights for the first ten steps. All 1,000 forward checks passed, 764 exactly. The table lists every out-of-tolerance gradient element in the action head’s `transformer_blocks` using zero-based indices.

| Step | Parameter | Flat index | PyTorch | Jittor | Absolute difference |
| ---: | --- | ---: | ---: | ---: | ---: |
| 11 | `0.ff.net.2.weight` | 3338221 | −0.0013681611 | −0.0013782955 | 1.01344 × 10⁻⁵ |
| 15 | `2.ff.net.2.weight` | 3902520 | −0.0015011814 | −0.0014907565 | 1.04249 × 10⁻⁵ |

At steps 11–20, 32 FP32 updates to `attn1.to_k.bias` were all zero on only one backend. All 29 differing saved weight elements met tolerance, with a maximum absolute difference of 3.81 × 10⁻⁶. The extension failed overall. The cause remains open and acceptance criteria are unchanged.

The extension report `summary.json` has SHA-256 `58f77105ea26f0607f476b8974b3e7cc5adcb68370ec8ae0e11d983f7ff630ac`.

<a id="offline-experiments"></a>

## Offline adaptation experiments

The following RTX 4090 experiments used external scripts. Counts refer to diagnostic checks. They do not certify simulator episodes or physical robot operation. See the [SIMPLE and HUMANO CUDA profile](lambda-sim.en.md#aligned-cuda) for the adapter included in this repository.

| Component | Input and scope | Result and limits |
| --- | --- | --- |
| Realman | Synthetic input, gradients enabled, FP32 with TF32 off. Only the final diffusion policy Conv1d with 2,056 parameters was trainable. | All 60 checks passed across five AdamW steps, 17 exactly. No real robot data. |
| [Vision-language navigation](testing.en.md#vln-training) | Ten ordered LIBERO frame pairs and a handcrafted navigation question and answer. Only the final RMSNorm was trainable. | All 830 forward checks passed, 826 exactly. All 70 training checks passed, 39 exactly. No R2R or RxR data. |
| EgoVLA | Synthetic inputs to the projector and six-layer trajectory head only, in FP32 and BF16 | All 76 checks passed, 40 exactly. The complete robot policy was not evaluated. |
| Unitree G1 | Four MT50 image and instruction pairs, synthetic 72-dimensional states, identically initialized action heads and FP32 rotary embeddings | All 180 checks matched exactly. Physical control remains untested. |
| MiniCPM-V | Two images, explicit index placement, antialiased bicubic interpolation and per-sample execution of the frozen language model | All 59 vision and language checks matched exactly. No closed-loop LIBERO action evaluation. |
| Gemma 4 | The upstream two-example VLM input with rotary frequencies computed using the standalone SLEEF 3.5.1 vector power implementation on x86 AVX2/FMA | All 96 recorded checks matched exactly, including all 34 language block outputs. This experimental dependency is external to the package. No LIBERO rollout. |
| MiniCPMPI and Gemma4PI | Upstream action examples, one image and instruction per model, matching randomly initialized heads and four denoising steps | MiniCPMPI passed 168/168 checks and Gemma4PI passed 249/249. Each returned 56/56 actions within tolerance, with maximum absolute differences of 3.69 × 10⁻⁷ and 5.96 × 10⁻⁷ respectively. These examples do not test trained policies. |

## Source and licenses

The [StarVLA snapshot](../upstream/README.md) retains its [original license](../upstream/starVLA/LICENSE). Setup installs Jittor and compat separately under the [Jittor license](../licenses/Jittor.txt). The adapter runs in the current process and leaves dependency files intact.

- The [DeepSpeed capability check](../jittor_starvla/qwenpi_training/ds_compat.py) adapts a check from an [earlier Jittor adapter](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters/jittor_adapters/deepspeed/bootstrap.py).
- The CUDA reduction in [OFT normalization](../jittor_starvla/oft/ordered_norm.py) follows the forward LayerNorm algorithm in PyTorch 2.6.
- [Transform setup](../tools/install_transforms.py) extracts the required pure Python PyTorch3D transformations and license from a pinned source archive. Weights, data and simulators have separate terms.

## Add a task and contribute

1. Branch from the latest `main` as `task/<slug>`. Identify the official entry point in the pinned source and record a native PyTorch baseline in isolation. For a new benchmark, check the [catalog](../configs/catalog.json), [model configuration](../configs/models.json) and client protocol.
2. Cover normal operation, version rejection and rollback. Follow the [evidence rules](../support/README.en.md) to add the same ID to `tasks.json` and `scope.json`, with unit tests first. Reserve `results.json` for reviewed device records at the current pins.
3. Run the following from the repository root. Use the first command only after changing support metadata. Before submitting, follow the [testing guide](testing.en.md) for package checks and affected workloads.

```bash
python tools/support_matrix.py --update
python tools/support_matrix.py
python tools/upstream_inventory.py
python tools/run_host_tests.py
```

Open a PR to this repository’s `main`. Report source revisions, hardware, executed cases, skips and limitations. Submit shared core or compatibility fixes from a personal fork to [Jittor](https://github.com/Jittor/jittor/blob/2.0-refactor/AGENTS.md). After merge, update pins, dependencies and source checks, then rerun affected tasks. Preserve upstream licenses and keep weights, raw logs and private paths outside Git.
