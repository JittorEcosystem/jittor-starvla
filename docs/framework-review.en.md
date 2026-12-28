# Framework findings and retests

[中文](framework-review.md) · [Development](development.en.md) · [Acceptance criteria](testing.en.md#acceptance-criteria)

StarVLA 1.0.1 stays at [db52b2a](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/pyproject.toml). The [runtime lock](../compatibility.json) pins Jittor and compat to `5825968`. Jittor `b070cc7` was tested in isolation. Compare Git revisions even when package versions match.

Following the [ms-swift version entry point](https://github.com/JittorEcosystem/jittor-ms-swift/blob/78fa1e49737ab0c54d7f3cc739fd1ec09cd6c1c2/jittor_ms_swift/__init__.py) and its [scoped training evidence](https://github.com/JittorEcosystem/jittor-ms-swift/blob/78fa1e49737ab0c54d7f3cc739fd1ec09cd6c1c2/docs/cuda-evidence/agent-hermes-lora-cuda.md), this project owns registry integration, action formats, camera order and freezing policy. The [framework rules](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/docs/development/compatibility/principles.md#L29-L45) assign operations and gradients to core and public Torch behavior to compat. Route private Transformers or DeepSpeed integration to the corresponding adapter.

## Pinned evidence

The [35 OpenLambda cases](openlambda.en.md) are separate from the 64 root cases. CPU baseline results were PyTorch 35/35 and Jittor 29/35. Both passed 35/35 with three compatibility changes. Both Jittor runs had zero additional fallbacks. Each row groups cases by their first error. Enabling all three changes together does not establish individual necessity.

| Failed cases | Pinned observation | Review and removal criteria |
| --- | --- | --- |
| Three auxiliary image projections | `Linear(24,16)` on `[1,0,24]` had width zero before bias addition. Flattening and restoring the width produced `[1,0,16]`. | [Matrix multiplication](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/python/jittor/nn/functional/matrix.py#L487-L495) now restores the explicit width. The biased empty output and all three cases passed upstream without [projection](../tools/lambda_projection.py). |
| One HUMANO augmentation | The first failure was a missing `RandomCrop.get_params`. | [New source](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/compat/shim/resources/stubs/torchvision/__init__.py#L659-L687) implements that method. The [registry](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/compat/shim/resources/stubs/torchvision/__init__.py#L987-L1018) still lacks `resized_crop` and `RandomRotation`. The proposed PIL change passed the affected case without [crop](../tools/lambda_crop.py). |
| Two CPU training cases | Attention reported different Q, K and V dtypes inside a CUDA BF16 context. | [AMP device selection](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/compat/torch/amp.py#L230-L248) still involves shared state. The pinned build passed 33/35 when only the [local precision scope](../tools/lambda_attention.py) was disabled. |

## Retest after removing the sampler

Both backends passed all 64 root tests, 35 OpenLambda tests and three UMI self-tests on CPU. The Jittor parent processes reported zero additional fallbacks in both pytest suites. Model registration, two small model checks and the SIMPLE and HUMANO CPU probes also ran. The probes check shapes and finite values. They do not measure simulator success.

| Isolated Jittor configuration | OpenLambda on CPU | Remaining failures |
| --- | --- | --- |
| Pinned, without local changes | 29/35 | Three projections, one augmentation and two training cases |
| Pinned, with projection, crop and AMP scope | 35/35 | None |
| Upstream `b070cc7`, unmodified | 32/35 | One augmentation and two training cases |
| Upstream with the proposed PIL change | 33/35 | Two training cases |
| Same PIL change with the local AMP scope | 35/35 | None |

In both Jittor versions a CUDA BF16 region changed CPU projections to BF16. Explicit FP32 queries and keys then disagreed with BF16 values. PyTorch 2.6.0 kept all three in FP32 on CPU. Keep the three local changes for the pinned framework. Results from modified framework copies are diagnostic only.

The upstream copy with only the PIL change passed 7/7 image tests and 74/74 AMP tests. A separate experiment suppressed CUDA register changes globally on CPU-only builds. OpenLambda passed 35/35 and the new CPU projection test passed, but seven of the 74 original AMP cases failed. Keep the local scope to preserve behavior for other callers.

## Independent checks

- The [upstream seed test](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/tests/test_simpler_env_evaluation_utils.py#L12-L25) checks reseeding within each backend. The [test runner](../tools/run_upstream_tests.py) and [CPU server](../tools/lambda_server.py) now use the default sampler. Reseeding alone does not ensure the same random inputs across frameworks.
- On an RTX 4090, both framework revisions passed all 11 isolated CUDA checks with zero additional fallbacks. [Boolean indexing](../jittor_starvla/qwenpi_training/ds_mask.py) on BF16 data gave the correct initial and synchronized sizes for 0, 128 and 180 selected rows. The other eight checks compared FP32 outputs and input gradients for Softmax, LayerNorm, GELU and SiLU. These checks cover isolated operations only.
- Separate Softmax, LayerNorm, RMSNorm, GELU, SiLU and AdamW rounding from execution failures. Isolate forward, gradients and updates with public operations on identical inputs. Report reproducible contract violations or failures of applicable tolerances with standalone examples. Model-specific bitwise matching alone does not establish a framework defect.
- The [distributed integration](../jittor_starvla/qwenpi_training/ds_compat.py) uses DeepSpeed 0.16.9. QwenPI training uses Transformers 5.3.0. Check the function signatures and active branches before reusing adapters for other versions.
