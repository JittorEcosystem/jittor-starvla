# Jittor StarVLA

[中文](README.md) · [Documentation](docs/index.en.md)

Run the pinned **StarVLA** APIs with **Jittor + jittor-compat**. The `run.py` launcher selects Jittor or native PyTorch for upstream tests, `predict_action`, simulation and QwenPI action-head training.

## Versions and status

| Component | Paired version |
|---|---|
| StarVLA | 1.0.1 (`starVLA_dev`) at [db52b2a](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) |
| Jittor / jittor-compat | 2.0.2 at [5825968](https://github.com/Jittor/jittor/tree/5825968f1e669d9dcedac25c77790b415d5fb1dd) |
| This adapter | 2.0.0.dev2 (development) |

On Linux x86_64 with an AMD EPYC 7763 CPU, Jittor and native PyTorch each passed **64/64 upstream tests** and **35/35 OpenLambda small-model tests**. On an RTX 4090, **1,851/1,851 same-input checks passed** for sampled policies across 12 simulation benchmarks. LIBERO also passed a sample rollout. After two QwenPI training steps, saved weights met tolerance but some forward outputs did not. See [feature and device support](docs/support.en.md).

## Getting started

1. Follow [installation and setup](docs/quickstart.en.md) to enable the Jittor frontend and run the StarVLA unit tests on CPU without downloading model weights.
2. Follow the [upstream guide and examples](docs/upstream-guide.en.md) to fetch model files and predict actions from the sample images.
3. Use the [benchmark guide](docs/benchmarks.en.md) to measure latency, action outputs and simulation outcomes.

## Documentation

| Goal | Guide |
|---|---|
| Install and run | [Quickstart](docs/quickstart.en.md) |
| Check feature and device coverage | [Support matrix](docs/support.en.md) |
| Run tests and inspect acceptance criteria | [Testing](docs/testing.en.md) |
| Review selected configurations and evidence | [Validation](docs/validation.en.md) |
| Compare latency and throughput | [Benchmarking](docs/benchmarks.en.md) |
| Upgrade or contribute | [Development](docs/development.en.md) |

## Repository layout

```text
jittor_starvla/  StarVLA adapter and plugin entry point
upstream/        Pinned tests, examples and source inventory
tests/           Adapter contracts
examples/        LIBERO camera inputs and training recipes
support/         Scope, historical runs and current evidence
tools/           Setup, launch, testing and maintenance tools
docs/            User and maintainer guides
```

This repository maintains the StarVLA integration. Shared operator fixes belong in Jittor and shared Torch API behavior in compat. Obtain weights, datasets and simulators separately.

[License](LICENSE.txt) · [Official StarVLA](https://github.com/starVLA/starVLA)
