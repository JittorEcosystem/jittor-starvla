# StarVLA 的损失、数据和模型自测

[English](self-tests.en.md) · [安装](quickstart.md) · [运行示例](upstream-guide.md) · [测试说明](testing.md)

`python run.py tests` 运行上游 `tests/`。`selftest` 则每次运行[固定提交](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733)中一个独立脚本，直接执行其 `__main__`。下列命令在 Linux 仓库根目录执行，使用推理环境。每次启动一个新进程。两个后端可单独安装和运行。

```bash
python tools/checkout.py
bash tools/setup_env.sh jittor
bash tools/setup_env.sh pytorch
python run.py selftest --list
```

已有对应提交的干净 Git 工作区时可传 `--source /path/to/starVLA`，或设置 `STARVLA_DIR`。`--dry-run` 只打印计划，跳过源码、资产与运行时检查。实际运行会关闭上游调试器等待和 Hugging Face 联网加载。为保留原始断言，请勿使用 Python `-O`。

## 独立检查 UMI 数据获取工具

在 Windows 或 Linux 上，准备好固定的 StarVLA 源码后即可用 Python 标准库运行。无需选择模型后端。

```bash
python -B -S tools/run_umi_pipeline_tests.py
```

可用 `--source /path/to/starVLA` 指向已有工作区。此命令独立运行[上游的 8 个用例](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/human2robots/UMI4Pretraining/tools/tests/test_umi_pipeline.py)，覆盖数据清单、递归路径、文件大小、下载命令参数、完成标记和断点文件恢复。测试使用临时文件并模拟下载命令，不下载数据。仅在 Windows 上，启动器让 `matches_exist` 使用正斜杠格式的相对路径，保证其能匹配 `task_001/**`。退出后恢复原函数，保留上游源码和断言。结果单独计数，不并入上游根目录的测试。

## CPU 自测

前三项使用合成输入或配置，不需要权重、真实数据和仿真器。

```bash
for backend in pytorch jittor; do
  for test in masked-l1 umi-registry umi-loader; do
    python run.py selftest --backend "$backend" --case "$test"
  done
done
```

| 用例 | [UMI 上游入口](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/human2robots/UMI4Pretraining/train_files) | 通过条件 |
|---|---|---|
| `masked-l1` | `test_masked_l1.py` | 有掩码时 L1 为 2，无掩码时为 51。空掩码应抛异常。 |
| `umi-registry` | `test_registry.py` | 发现 24 个 UMI 数据组合及 13 种机器人配置。 |
| `umi-loader` | `test_umi_dataloader.py` | 断言覆盖维度、动作掩码、补齐、文本清理、无效样本重试和组批。 |

注册表和合成数据检查主要验证配置与数据接口。CPU 入口复用上游测试运行器的后端探测与 Jittor 兼容环境。Jittor 在返回前同步计算，并在 `report.json` 中记录父进程的回退次数。只有上游断言通过且 `fallback_delta` 为 0 时才标记为通过。

## NeuroVLA 历史状态窗口

使用[上游两个示例文件](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/NeuralVLA)检查历史状态。准备可运行 LIBERO 的仿真环境、两个模型环境和一份 LIBERO LeRobot v2 数据副本。将 `LIBERO_PYTHON` 指向仿真环境的 Python，`DATA` 指向包含 `meta/` 和 `data/` 的数据集目录。在支持 EGL 的计算节点执行。

```bash
out="$(mktemp -d)"
"$LIBERO_PYTHON" tools/check_neurovla.py --backend libero --output "$out"
for backend in pytorch jittor; do
  ".venv-$backend/bin/python" tools/check_neurovla.py --backend "$backend" --dataset "$DATA" --output "$out"
done
python tools/check_neurovla.py --compare --output "$out"
```

训练侧读取第一条轨迹的前 16 步历史，开头缺失的部分用首帧补齐。评测侧运行上游评测循环，在 LIBERO-Goal 的首个任务采集 32 个窗口。示例仍引用旧的 `M1Inference`，检查器在该进程内用记录器接收状态并返回固定控制指令。两端读取同一份仿真记录，逐元素核对各自的 CPU 张量和输入，最后比较形状及摘要。验收范围为 16 × 8 窗口的构造和传递，不含策略训练或操作成功率。

## 读取真实 LIBERO 数据

```bash
python run.py selftest --backend jittor --case lerobot \
  --dataset-root /path/to/LEROBOT_LIBERO_DATA --data-mix libero_goal
```

`--dataset-root` 指向 `libero_goal_no_noops_1.0.0_lerobot/` 的父目录。每份数据需有 `meta/`、`data/` 和 `videos/`。默认只读 Goal，`--data-mix libero_all` 还要求 Object、Spatial 和 10。使用可信的本地数据。Jittor 选择 PyAV，PyTorch 选择 torchvision 的 AV 接口。

[上游 LeRobot 脚本](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/dataloader/lerobot_datasets.py#L119) 使用每批 2 个样本和 1 个工作进程，循环最多计入 4 批，可能预取更多。要求读到至少 1 批且统计文件非空。启动器复制元数据并排除 pickle 缓存，通过临时目录中的符号链接读取原始数据和视频。索引及统计缓存只在副本中重建，统计可能扫描多个数据文件。输出目录保留 `results/debug/dataset_statistics.json`，临时数据目录退出后移除。保存的 YAML 记录运行时路径，重跑时仍传原始数据根目录。

## CUDA 模型自测

需要支持 BF16 的 NVIDIA GPU 和完整的 Qwen3-VL-4B-Instruct 底座，含模型分片。目录名称需包含 `Qwen3-VL`。准备完整底座时请省略 `--assets-only`。

```bash
vlm="$PWD/models/Qwen3-VL-4B-Instruct"
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1 \
  --base --directory "$vlm" --download
python run.py selftest --backend jittor --case qwen-oft --vlm "$vlm"
python run.py selftest --backend jittor --case qwen-gr00t --vlm "$vlm"
```

[QwenOFT](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VLM4A/QwenOFT.py#L353) 和 [QwenGR00T](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VLM4A/QwenGR00T.py#L281) 均用随机图像及动作标签做双样本前向和单样本动作预测。QwenOFT 还会去掉状态再跑一次。自测关闭梯度记录，无反向传播或参数更新。动作头在构造模型时初始化，无需 LIBERO 策略权重。执行成功要求损失和归一化动作均有限，动作形状为 `[1, action_horizon, action_dim]`，默认 `[1, 8, 7]`。随机样本和初始权重会影响结果，切换 `--backend pytorch` 分别通过也无法证明两端数值对齐。

模型和 LeRobot 默认读 `examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml`，支持 `--config` 指定兼容的本地配置。启动器在输出目录写入应用覆盖项的副本。模型选择指定架构、本地底座和 SDPA。Jittor 复用项目的静态图像处理器、位置索引和视觉语言主干适配。

## 离散扩散推理对照

使用[上游 RoboTwin 仿真配置](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/DiscreteDiffusion)。需要两个推理环境、一张支持 BF16 的 NVIDIA GPU 和约 20 GB 的额外存储。将自己的一组 RoboTwin 观测保存为 `observation.npz`。用 `np.savez("observation.npz", image=views, lang=instruction)` 写入三张按模型顺序排列的 RGB 图像和一条非空指令。`views` 为形状 `(3, 224, 224, 3)` 的 uint8 数组，`instruction` 为字符串。

```bash
out="$(mktemp -d)"
vlm="$PWD/models/Qwen2.5-VL-3B-Instruct"
mt="$PWD/models/mt50-la"
python run.py weights --benchmark MetaWorld --variant la_finetune --base --assets-only --directory "$vlm" --download
python run.py weights --benchmark MetaWorld --variant la_finetune --directory "$mt" --download
for backend in pytorch jittor; do
  ".venv-$backend/bin/python" tools/check_discrete.py --backend "$backend" --rtc \
    --vlm "$vlm" --checkpoint "$mt/checkpoints/steps_60000_pytorch_model.pt" \
    --input "$PWD/observation.npz" --output "$out" || break
done
```

仅从 MT50 策略载入视觉语言主干。PyTorch 以种子 42 初始化离散动作头，Jittor 读取同一份初始权重。两端都在动作头入口将特征转成 FP32，使用零温度完成 8 轮 MaskGIT 解码。`jittor.json` 中的 `aligned` 要求输入、权重一致，224 个归一化动作值逐值相同且回退为零。动作头没有经过训练，输出只用于数值检查，不能用于控制机器人。

加上 `--rtc` 后，程序模拟已经执行前 5 步，将剩余 11 步移到下一块开头，再调用上游 `predict_action_realtime` 补出 5 步。两端都必须保留这 11 步，完成 2 轮解码，且新动作块的 224 个值逐值相同。只检查常规推理时，在两端都省略 `--rtc`。每次对照使用新的输出目录。

## 查看结果

运行时会打印一个 `outputs/selftests/` 下的新目录，也可用 `--output` 指定尚不存在的目录。请放在源码、模型和数据目录之外。`stdout.log` 保存脚本输出，`report.json` 记录入口指纹、后端、设备和结果。运行阶段异常会将状态记为 `failed` 并向上抛出。参数或源码预检失败时可能尚未创建目录。
