# Jittor StarVLA

[中文](README.md) · [Documentation](docs/index.en.md)

Run a pinned **StarVLA** revision with **Jittor + jittor.compat**. Select Jittor or native PyTorch with `run.py` to run upstream tests, predict actions, start simulation evaluations or train a QwenPI action head.

## Versions and status

| Component | Paired version |
|---|---|
| StarVLA | 1.0.1 at [db52b2a](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) |
| Jittor / jittor-compat | 2.0.2 at [5825968](https://github.com/Jittor/jittor/tree/5825968f1e669d9dcedac25c77790b415d5fb1dd) |
| This adapter | 2.0.0.dev2 (development) |

On Linux CPUs, Jittor and native PyTorch each passed **64/64 upstream root tests** (including 19 [RoboScope Kit](docs/roboscope.en.md) cases) and **35/35 [OpenLambda small-model tests](docs/openlambda.en.md)**. The `sim` command now exposes all 16 upstream benchmarks, including [SIMPLE and HUMANO](docs/lambda-sim.en.md). Entry points alone do not establish closed-loop performance. See [model checks](docs/model-smoke.en.md) for registry and CPU prediction checks. See [support](docs/support.en.md) and [validation](docs/validation.en.md) for measured coverage.

## Getting started

1. Follow [installation and setup](docs/quickstart.en.md) to create isolated environments and run the upstream tests without weights.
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

[License](LICENSE.txt) · [Official StarVLA](https://github.com/starVLA/starVLA) · [Jittor](https://github.com/Jittor/jittor)
