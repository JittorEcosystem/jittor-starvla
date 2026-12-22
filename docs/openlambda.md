# OpenLambda 集成

[English](openlambda.en.md) · [上游测试](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/OpenLambda/test_lambda0.py) · [模型入口](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VLM4A/Lambda0.py)

默认在 CPU 上执行上游原始 `test_lambda0.py`。24 个测试函数参数化为 35 条用例，独立于根目录 `tests/`。上游用缩小的真实 λ₀ 模型和测试处理器检查输入、前向、梯度、动作采样、训练一步和检查点。无需下载发布权重。通过这些断言只能说明该后端通过所选用例，跨框架逐层对照、完整训练、HUMANO 和 SIMPLE 闭环另计。

## 1. 独立安装

使用 Linux、Bash、Git 和 Python 3.11 或 3.12。以下在本仓根目录执行，示例选用 3.11。两个全新环境使用 [OpenLambda 固定版本](https://github.com/LambdaHumanoid/openlambda/blob/7f7646937bd27245d56b9bc9be6b6cac6653ba1e/pyproject.toml) 的 Transformers 5.14.1 和 Accelerate 1.14.0。不要混用常规推理或训练环境。前端依赖通过 `--no-deps` 安装，只有 PyTorch 对照环境安装原生 torch 和 torchvision。

```bash
python3.11 tools/checkout.py
python3.11 -m venv .venv-pytorch-openlambda
python3.11 -m venv .venv-jittor-openlambda
PT="$PWD/.venv-pytorch-openlambda/bin/python"
JT="$PWD/.venv-jittor-openlambda/bin/python"
for PY in "$PT" "$JT"; do
  "$PY" -m pip install pip==25.2 setuptools==80.9.0 wheel==0.45.1
  "$PY" -m pip install -c requirements/no-native-torch.txt -r requirements/openlambda-common.txt
  "$PY" -m pip install --no-deps -r requirements/openlambda-frontends.txt
  "$PY" -m pip install --no-deps --no-build-isolation -e .
done
"$PT" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
```

Jittor 需要可用的 C++ 编译器和 Python 开发头文件。可提前设置 `JITTOR_SOURCE` 指向锁定版本的干净 Git 工作区。以下命令只在目标目录不存在时下载源码。若版本或源码检查失败，请使用另一空目录。

```bash
REV=$(python3.11 -c 'import json; print(json.load(open("compatibility.json"))["framework_source"]["commit"])')
JT_SRC="${JITTOR_SOURCE:-$PWD/.sources/jittor-openlambda}"
if [ ! -e "$JT_SRC" ]; then
  git init "$JT_SRC"
  git -C "$JT_SRC" fetch --depth=1 https://github.com/Jittor/jittor.git "$REV"
  git -C "$JT_SRC" checkout --detach FETCH_HEAD
fi
test "$(git -C "$JT_SRC" rev-parse HEAD)" = "$REV" &&
git -C "$JT_SRC" diff --quiet HEAD -- &&
"$JT" -m pip install -c requirements/no-native-torch.txt astunparse 'cloudpickle>=2.2' &&
"$JT" -m pip install -c requirements/no-native-torch.txt --no-build-isolation \
  --config-settings editable_mode=compat -e "$JT_SRC" -e "$JT_SRC/compat"
```

## 2. 执行测试

```bash
"$PT" run.py openlambda --backend pytorch
"$JT" run.py openlambda --backend jittor
```

每个命令运行在独立进程中。Jittor 侧先激活兼容层，再导入 torch 接口和 λ₀，检查探针是否为 `jt.Var`。两端都检查 StarVLA 和 λ₀ 的关键源码摘要。缺少 `lambda0-vla`、后端混装或版本不一致会直接失败。

可用以下命令仅检查两种动作空间的前向、梯度、优化器更新和采样。

```bash
"$JT" run.py openlambda --backend jittor -k forward_gradients_and_upstream_prediction
```

每次默认在 `.runtime/openlambda/` 创建独立 JSON。用 `--report` 指定新文件，避免覆盖已有记录。核对 `phase`、`exit_code`、`passed`、`full_suite_passed`。完整通过要求 35 个节点均完成准备、执行和清理。Jittor 测试还要求运行期间的后端回退增量 `fallback_delta` 为 0。筛选结果看 `selection_passed`。依赖失败时没有测试通过数。报告可能包含本机路径，请留在仓外。

## 3. 可选的本地模型调用

将 `CHECKPOINT` 设为含配置、权重和处理器的本地目录。`BUNDLE` 指向已准备的训练数据描述目录，包含 `manifest.json`、`train/` 和 `stats/`。省略 `--bundle` 时使用检查点内的 `data_bundle/`。部分纯推理发布包缺少训练元数据，需按[上游说明](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/OpenLambda)另备。加载全尺寸模型需要足够的主机内存。

```bash
"$JT" run.py openlambda --backend jittor --checkpoint "$CHECKPOINT" --bundle "$BUNDLE"
"$JT" run.py openlambda --backend jittor --checkpoint "$CHECKPOINT" --bundle "$BUNDLE" \
  --input "$OBSERVATION" --steps 10 --report outputs/lambda0-prediction.json
```

第一条通过上游 `build_framework` 显式选择 `Lambda0Framework`，只加载模型。第二条还调用 `predict_action`，将 50 步归一化动作写入报告。`OBSERVATION` 是无 pickle 的 NPZ 文件，包含 `images`（uint8 RGB，视角数 × 高 × 宽 × 3）、`state`（按该数据集统计量归一化的 FP32 一维向量）以及标量 `lang`、`action_space_id`、`embodiment_id`、`normalization`。最后一项须为 `lambda0_q01_q99`。状态宽度和标识符须与模型匹配。使用 PyTorch 时将解释器改为 `"$PT"`，后端改为 `pytorch`。

## 4. Jittor 兼容处理

在固定版本的 CPU 小模型测试里，PyTorch 首轮通过 35 项，Jittor 通过 29 项。下表按最先出现异常的位置归类。以下适配由 [OpenLambda 启动器](../tools/run_openlambda.py) 在 Jittor 后端验证完成后加载，不改动 Jittor、StarVLA 或 OpenLambda 的源文件。

| 首轮失败位置 | 用例数 | 原因与处理 |
|---|---:|---|
| [辅助图像投影](../tools/lambda_projection.py) | 3 | 没有辅助图像时，序列长度为零。Jittor 的批量矩阵乘法用 `-1` 恢复输出宽度，无法从零个元素推断宽度。用同一个 `Linear` 处理二维空矩阵，再按权重的输出通道数恢复形状。非空序列走原路径。 |
| [HUMANO 图像增强](../tools/lambda_crop.py) | 1 | 兼容层没有提供上游使用的 `RandomCrop.get_params`。通过 Jittor 随机数接口选取裁剪坐标，调用 Jittor 的 PIL 裁剪、缩放和旋转，仅替换此模块使用的图像接口。 |
| [小模型训练](../tools/lambda_attention.py) | 2 | 训练器在 CPU 上也请求 CUDA BF16 自动混合精度。原生 CPU 版 PyTorch 会禁用它，而 Jittor 的共享精度设置可能使注意力输入类型不一致。在 λ₀ 的 CPU 前向中临时关闭外层 CUDA 自动混合精度，保留原始注意力算子。 |

可先复跑受影响的 6 项，再去掉 `-k` 运行全部 35 项。筛选运行只用于定位故障。

```bash
"$JT" run.py openlambda --backend jittor -k 'forward_gradients_and_upstream_prediction or seed_reset_and_single_normalization or humano_parquet_video_to_training_batch or native_trainer_step_and_artifacts'
```

### 复测结果

原先失败的 6 项单独复测全部通过，随后在独立进程中运行完整套件。Jittor 和 PyTorch 均通过 **35/35**，无跳过。Jittor 后端回退计数增量为 0。原生 PyTorch 训练用例仍会提示 CPU 不启用 CUDA 自动混合精度，以及学习率调度与优化器的调用顺序。上游训练器和测试断言均保留原样。

在最小复现中，输入形状为 `[1, 0, 24]`，输出宽度为 16。原路径的矩阵乘法产生 `[1, 0, 0]`，与 `[16]` 的偏置相加时报错。使用同一层的二维路径后，输出恢复为 `[1, 0, 16]`。这个测试检查空序列的形状语义。完整套件另有两项单步训练检查，覆盖 HUMANO 和 SIMPLE 的小型样例。闭环仿真、全尺寸权重和跨框架逐层对比不在本次范围内。
