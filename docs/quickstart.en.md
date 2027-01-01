# Installation and setup

[中文](quickstart.md) · [Documentation](index.en.md)

Use Linux x86_64 with CPython 3.10, venv, Git and Bash. Jittor needs a C++ compiler, Python development headers and a writable cache. GPU inference requires an NVIDIA driver, the complete CUDA toolkit, cuBLAS, cuDNN and a BF16-capable device. DeepSpeed training also needs NCCL. Run all commands from the repository root.

Clone the adapter first. The wheel contains the plugin. The launcher, examples, configurations and validation tools live in this repository.

```bash
git clone https://github.com/JittorEcosystem/jittor-starvla.git
cd jittor-starvla
```

Use the setup script below. It checks out StarVLA 1.0.1 at `db52b2a` from `starVLA_dev`. The upstream release tag `starVLA-v1.6` has the same package version and a different source tree. The commit determines which tests and examples are available.

## 1. Inspect tasks and setup commands

```bash
python3.10 run.py sim --list
python3.10 tools/upstream_inventory.py
bash tools/setup_env.sh jittor --dry-run
```

These commands require no weights and perform no downloads or installations. Initial setup needs access to GitHub and package indexes. Set these variables in advance to reuse existing sources.

| Variable | Default | Purpose |
|---|---|---|
| `STARVLA_PYTHON` | `python3.10` | Interpreter for environment creation |
| `STARVLA_DIR` | `.sources/starVLA` | Clean Git checkout of the [pinned StarVLA revision](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) |
| `JITTOR_SOURCE` | `src/jittor` under the selected environment | [Jittor 5825968](https://github.com/Jittor/jittor/tree/5825968f1e669d9dcedac25c77790b415d5fb1dd) checkout including `compat/` |

Setup fetches missing defaults using the [version manifest](../compatibility.json). Use absolute paths for existing trees. Launchers require complete sources for upstream scripts and configuration. The `upstream/starVLA/` snapshot contains selected originals for verification.

## 2. Create an environment and run StarVLA unit tests on CPU

### Jittor

```bash
bash tools/setup_env.sh jittor
source .venv-jittor/bin/activate
python run.py tests --backend jittor
```

Setup installs matching editable Jittor and jittor-compat revisions and registers the adapter through `jittor.module_patches`. Keep native torch, torchvision and torchaudio in a separate environment. Tests require no simulator, weights or GPU. Initial compilation may take several minutes.

### PyTorch (optional)

In another terminal, enter this checkout and run the following.

```bash
bash tools/setup_env.sh pytorch
source .venv-pytorch/bin/activate
python run.py tests --backend pytorch
```

The reference environment uses PyTorch 2.6.0 and torchvision 0.21.0 from the cu124 index. On Linux, `run.py` prefers the local environment matching `--backend`. Simulator clients use the current interpreter.

## 3. Prepare for inference or training

```bash
python run.py sim --check
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1
```

The first command checks launch paths. The second previews model files. See [examples](upstream-guide.en.md) for downloads, prediction and simulator setup. `train-vlm` uses the default environment. QwenPI (`train`) uses a separate environment. Run `bash tools/setup_env.sh jittor --train` or `bash tools/setup_env.sh pytorch --train` to keep Transformers versions separate.

The source distribution includes `run.py`, `tools/`, examples and tests. The wheel provides the adapter and plugin entry point. Deployment still requires the matched environment and sources described above. For revision errors, run `python tools/checkout.py --check` and prepare a clean checkout in another directory to preserve your existing work.
