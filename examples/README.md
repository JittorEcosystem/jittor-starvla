# 运行示例

[中文](README.md) · [English](README.en.md) · [准备环境](../docs/quickstart.md) · [运行指南](../docs/upstream-guide.md) · [测速与汇总](../docs/benchmarks.md)

从仓库根目录执行。以下命令列出上游自测和仿真入口，并预览权重清单。无需 GPU。

```bash
python run.py selftest --list
python run.py sim --list
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1
```

## 从单次预测到测速

按[运行指南](../docs/upstream-guide.md)下载 LIBERO 策略和处理器。`predict` 使用[主相机](libero/primary.png)和[腕部相机](libero/wrist.png)图像输出一个 8 × 7 动作块。`benchmark` 可在同一个常驻模型中重复推理。切换至原生 PyTorch 时将 `--backend` 换为 `pytorch`，另选输出文件。

```bash
python run.py predict --backend jittor --output outputs/actions.json
python run.py benchmark --backend jittor --task LIBERO --output outputs/timing.json
```

用 RoboChallenge 专用检查点执行[官方自测](../docs/benchmarks.md)时，默认生成模拟观测，不连接机器人。汇总基准结果只读已有文件。

```bash
python run.py benchmark --backend jittor \
  --checkpoint "$PWD/models/RoboChallenge/checkpoints/steps_100_pytorch_model.pt" \
  --output outputs/robochallenge.json
python run.py aggregate LIBERO-plus --input runs/plus --output outputs/plus.json
python run.py aggregate SimplerEnv --input runs/bridge --output outputs/bridge.json
```

## 单卡训练

使用独立训练环境。两个脚本均训练 QwenPI 动作头，冻结 Qwen3.5-0.8B 主干。将 `steps` 设置为 2 或 80000 预览参数。准备好数据和算力后去掉 `--dry-run`。两步使用 Goal，80,000 步计划需要四个 LIBERO 子集。

```bash
steps=2  # 2 or 80000
bash "examples/libero/train_${steps}steps.sh" --backend jittor \
  --model "$PWD/models/Qwen3.5-0.8B" --dataset-root "$PWD/datasets/LEROBOT_LIBERO_DATA" \
  --output "$PWD/runs/jittor-$steps" --dry-run
```

[上游示例索引](../upstream/catalog.json) · [已验证的范围](../docs/validation.md)
