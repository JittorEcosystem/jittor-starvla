# 安装与运行

[English](quickstart.en.md) · [文档首页](index.md)

在 Linux x86_64 上使用 CPython 3.10、venv、Git 和 Bash。Jittor 首次运行需 C++ 编译器、Python 开发头文件和可写的编译缓存。GPU 推理需要 NVIDIA 驱动、完整 CUDA 工具链、cuBLAS、cuDNN 和支持 BF16 的设备。DeepSpeed 训练还需 NCCL。以下命令从本仓根目录执行。

先克隆适配仓库。wheel 仅包含插件，启动器、示例、配置和验证工具随仓库提供。

```bash
git clone https://github.com/JittorEcosystem/jittor-starvla.git
cd jittor-starvla
```

使用下方安装脚本。脚本从 `starVLA_dev` 检出固定提交 `db52b2a`。上游标签 `starVLA-v1.6` 的包版本同为 1.0.1，两者的测试和示例有差异，运行前须核对提交。

## 1. 查看任务与安装计划

```bash
python3.10 run.py sim --list
python3.10 tools/upstream_inventory.py
bash tools/setup_env.sh jittor --dry-run
```

上面三条命令无需模型权重，不会下载或安装依赖。首次安装需要访问 GitHub 和软件源。可以预先设置下列变量，使用已有的本地源码。

| 变量 | 默认值 | 用途 |
|---|---|---|
| `STARVLA_PYTHON` | `python3.10` | 创建环境的解释器 |
| `STARVLA_DIR` | `.sources/starVLA` | [StarVLA 固定提交](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) 的干净 Git 工作区 |
| `JITTOR_SOURCE` | 当前后端虚拟环境的 `src/jittor` | [Jittor 5825968](https://github.com/Jittor/jittor/tree/5825968f1e669d9dcedac25c77790b415d5fb1dd) 工作区，包含 `compat/` |

未设置路径时，安装脚本会按[版本清单](../compatibility.json)拉取源码。指定已有源码时请使用绝对路径。启动器需要完整源码，以便找到上游脚本和配置。`upstream/starVLA/` 仅保存核验所需的原件。

## 2. 创建环境并在 CPU 上运行 StarVLA 单元测试

### Jittor

```bash
bash tools/setup_env.sh jittor
source .venv-jittor/bin/activate
python run.py tests --backend jittor
```

脚本按同一提交安装 Jittor、jittor-compat，并以可编辑模式注册本项目的 `jittor.module_patches` 入口。请让原生 torch、torchvision 和 torchaudio 留在独立环境。测试用例无需仿真器、权重或 GPU，首次编译可能需要几分钟。

### PyTorch（可选）

在另一个终端进入本仓运行。

```bash
bash tools/setup_env.sh pytorch
source .venv-pytorch/bin/activate
python run.py tests --backend pytorch
```

原生参考环境使用 PyTorch 2.6.0 和 torchvision 0.21.0 的 cu124 版本。Linux 下 `run.py` 优先选择与 `--backend` 匹配的本地虚拟环境。仿真客户端沿用当前解释器。

## 3. 准备推理或训练

```bash
python run.py sim --check
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1
```

第一条核对仿真入口，第二条预览文件清单。按[运行示例](upstream-guide.md)下载模型、预测动作和配置模拟器。`train-vlm` 复用默认环境。QwenPI 的 `train` 使用独立环境，运行 `bash tools/setup_env.sh jittor --train` 或 `bash tools/setup_env.sh pytorch --train`，以免混用两套 Transformers 版本。

仓库中的 `run.py`、`tools/`、示例和测试随源码分发。wheel 提供适配模块与插件入口。部署时仍需本页列出的上游源码与配套环境。若遇到版本不符，请用 `python tools/checkout.py --check` 检查源码，在新目录准备正确提交，保留原工作区。
