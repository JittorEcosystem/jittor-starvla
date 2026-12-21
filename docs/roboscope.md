# RoboScope Kit 策略接入

[中文](roboscope.md) · [English](roboscope.en.md) · [安装](quickstart.md) · [权重与任务](upstream-guide.md) · [上游指南](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/README.md)

项目从固定版本的 StarVLA 源码加载四个上游 Policy。`--backend` 选择模型进程中的张量后端，模拟器由 RoboScope Kit 管理。以下示例使用本地 CUDA BF16 模型，建议单个工作进程和策略副本起步。原生仿真入口仍为 `python run.py sim`。

| 上游 Policy | `--benchmark` | 套件示例 | 模型与动作 |
|---|---|---|---|
| [LIBERO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/libero/roboscope_libero_policy.py) | `libero` | `libero_goal` | Qwen3-VL OFT 4-in-1 · 8 × 7 |
| [RoboTwin](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/robotwin/roboscope_robotwin_policy.py) | `robotwin` | `demo_clean` | Qwen3-VL OFT · 16 × 14 |
| [CALVIN](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/calvin/roboscope_calvin_policy.py) | `calvin` | `task_D_D` | QwenGR00T · 8 × 7 |
| [RoboDojo](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/RoboScope-Kit/robodojo/roboscope_robodojo_policy.py) | `robodojo` | `arx_x5` | Qwen3-VL OFT · 从 50 步中执行前 16 × 14 |

保留上游的图像处理、状态归一化和动作后处理。CALVIN 使用 Qwen2.5-VL-3B-Instruct-Action 和 `franka` 统计，另外三项使用 Qwen3-VL-4B-Instruct 处理器和各自的完整策略。RoboDojo 可以通过 `--execute-horizon` 设置执行步数。权重必须匹配模型类型、关节和统计信息。

## 1. 仅用两张图片调用一次

先在仓库根目录依照[安装说明](quickstart.md)准备模型环境与源码。按[运行指南](upstream-guide.md)下载 LIBERO 的 Qwen3-VL OFT 策略及处理器。预览命令不导入模型或 SDK。

```bash
python run.py roboscope --backend jittor --once --dry-run
```

Kit CLI 的安装要求为 Python 3.11 及以上。策略环境保留 Python 3.10 和本地 numpy、msgpack。仅做单次推理时，可以使用纯 Python SDK wheel，不安装模拟器。

```bash
python -m pip download --only-binary=:all: --no-deps --python-version 312 \
  roboscope-kit==0.12.1 -d .runtime/kit
sdk="$PWD/.runtime/kit/roboscope_kit-0.12.1-py3-none-any.whl"
python run.py roboscope --backend jittor --benchmark libero --once \
  --sdk-root "$sdk" --output outputs/kit-jittor.json
```

默认使用本仓主相机和腕部相机样图。可一起传入 `--primary`、`--wrist` 和 `--instruction`。另存权重时，传 `--checkpoint` 策略文件与 `--vlm` 处理器目录。切换为 `--backend pytorch` 时另选新输出文件。

`--once` 构造 SDK 的 SessionContext 和 Observation，调用上游 `load` 和一次 `act`，再检查 ActionChunk 形状及数值。LIBERO 夹爪值大于 0.5 时上游返回 −1，否则返回 +1。和 `predict` 对比时要先统一夹爪表示。该调用不含模拟器状态、场景初始化或闭环成功率。

## 2. 从 Kit CLI 启动完整策略进程

在支持所选仿真的 Linux 主机上操作。按上游指南准备 conda 或 micromamba、仿真资产和必要授权。构建命令会下载并建立独立运行环境。以下例子在单独的 Python 3.12 环境中安装 CLI。

```bash
python3.12 -m venv .venv-roboscope
.venv-roboscope/bin/python -m pip install roboscope-kit==0.12.1
kit="$PWD/.venv-roboscope/bin/roboscope"
runtime="$PWD/.runtime/kit/libero"
"$kit" build libero "$runtime"
```

Kit 通过套接字和环境变量为模型进程提供 SDK 与检查点。将完整模型命令作为 `--policy` 参数交给 Kit。下例使用已安装的 Jittor 推理环境，限制每个任务一个回合。

```bash
backend=jittor
ckpt="$PWD/models/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt"
vlm="$PWD/models/Qwen3-VL-4B-Instruct"
printf -v policy '%q ' "$PWD/.venv-$backend/bin/python" "$PWD/run.py" roboscope \
  --backend "$backend" --benchmark libero --vlm "$vlm"
"$kit" eval libero libero_goal --runtime "$runtime" --checkpoint "$ckpt" \
  --policy "$policy" --episodes 1 --concurrency 1 --replicas 1
```

切换基准时，同时修改 `build`、`eval`、`--benchmark`、套件名、运行目录、处理器与权重。Kit 模式下 `--checkpoint` 由 `eval` 接收，策略端无需重复传入。请分别记录后端、权重、种子、环境和并发设置。上游公布的速度及成功率不能直接用于本适配版本。

## 本版复测

在同一台 Linux 计算节点上，PyTorch 和 Jittor 各通过 RoboScope 的 19 项上游测试。首次两端各有一个失败。外层进程提供了 `CKPT`，使上游验证缺少权重路径的用例意外获得有效参数。现在仅在测试进程中清理该变量及相关启动选项，原始脚本和断言保持不变。复测时外层仍设置 `CKPT`，两端的 19 项及完整 64 项都通过。

在一张 RTX 4090 上，用 RoboScope Kit 0.12.1、同一组 LIBERO 双相机图片和 50k 策略权重分别调用一次原始 `Policy.act`。输出均为 8 × 7。56 个值中 32 个完全相同，最大绝对差 2.3842 × 10⁻⁷，平均绝对差 3.6189 × 10⁻⁸。以 PyTorch 为参考，所有元素满足 `abs(j-p) <= 1e-5 + 1.3e-6 * abs(p)`，8 个夹爪值完全相同。这次检查只覆盖一个输入的动作输出，未运行闭环仿真或逐层数值检查。
