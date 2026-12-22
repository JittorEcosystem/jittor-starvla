# 固定输入的 CPU 模型检查

[English](model-smoke.en.md) · [安装说明](quickstart.md) · [其他自测](self-tests.md)

## 架构清单与注册检查

固定上游版本声明了 29 个架构类、32 个注册名。第一条查询只读源码。后两次运行分别使用已安装的推理环境，报告文件须使用新路径。

```bash
python tools/checkout.py
python run.py models --list
python run.py models --backend pytorch --report /tmp/models-pt.json
python run.py models --backend jittor --report /tmp/models-jt.json
```

每个架构分别记录导入报错、缺失依赖与注册差异。单项出错后工具继续检查其余架构，最后返回非零退出码。导入检查不实例化模型或加载权重。

## 固定输入前向检查

本工具使用合成的 FP32 权重运行固定版本 StarVLA 的前向代码。无需下载预训练权重、数据集或仿真器，也不需要 GPU。每次启动只运行一个用例。要对比两端输出，先按[安装说明](quickstart.md)建立两个推理环境，再在 Linux 项目根目录执行以下命令。

```bash
python tools/checkout.py
out=$(mktemp -d)
echo "$out"
for model in DiffusionPolicy QwenDiscreteDiffusionHead; do
  .venv-pytorch/bin/python -B tools/model_smoke.py \
    --model "$model" --backend pytorch --report "$out/$model-pt.json" &&
  .venv-jittor/bin/python -B tools/model_smoke.py \
    --model "$model" --backend jittor --report "$out/$model-jt.json" \
    --reference "$out/$model-pt.json"
done
```

请分别检查两份 Jittor 报告。某个用例失败后，循环继续执行下一个用例。已有干净的固定版本 StarVLA 检出目录时，可设置 `STARVLA_DIR` 或传入 `--source`。每次运行需使用新的报告文件名。省略 `--reference` 可单独运行一个后端，此时不会判断两端是否数值一致。

| 用例 | 运行范围 | 比较对象 |
|---|---|---|
| [DiffusionPolicy](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/framework/VM4A/DiffusionPolicy.py) | 将两个相机各两帧 32 × 32 RGB 图和 8 维状态送入上游 `predict_action`。U-Net 通道数缩小为 32、64、128。DDPM 去噪两步，固定初始噪声和方差噪声。 | 形状为 `[1, 8, 8]` 的 64 个归一化动作值 |
| [QwenDiscreteDiffusionHead](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/model/modules/action_model/LayerwiseDiscreteDiffusion_ActionHeader.py) | 将两组形状为 `[1, 12, 128]` 的固定合成视觉语言特征和 7 维状态送入上游动作头。所有动作位置均掩码，使用 `use_simple_max=True` 单次解码。未运行 Qwen 主干和 MaskGIT 迭代采样。 | 形状为 `[1, 4, 7, 256]` 的 7,168 个 logits 和形状为 `[1, 4, 7]` 的 28 个归一化动作值 |

工具按参数名称生成初值，写入后读回核对 FP32 数值。DiffusionPolicy 使用推理时的 EMA 模型权重，保留上游的恒等归一化。Jittor 端使用固定版本兼容层的 `adapt_class` 将原生 ResNet18 接入 `torch.nn.Module` 接口。构造时按上游的规则直接指定 GroupNorm，每组 16 个通道。工具还将兼容层的图像归一化算子包装为模块，并直接挂接 StarVLA 构造的恒等归一化对象。上述调整仅用于这项检查。

## 如何判断结果

两端的源码版本、配置、输入摘要、权重摘要和参数量都要相同。Jittor 必须通过后端检查，运行期间后端回退计数不得增加。对比通过的报告同时满足 `phase="complete"`、`exit_code=0` 和 `comparison.passed=true`。每个 FP32 输出都要是有限值，并满足 `abs(jittor - pytorch) <= 1e-5 + 1.3e-6 * abs(pytorch)`。报告分别统计完全相等的数量 `exact` 和容差内的总数 `within`。动作头会分别统计 logits 和动作。如运行失败，可检查 `phase`、`error` 和终端中的错误栈。

结论仅限表中给定输入和对应输出。逐层一致性、训练、预训练策略效果及闭环仿真成功率都需要另行验证。

在 Linux CPU 上，离散扩散动作头的 28 个动作值完全一致，7,168 个 logits 均在上述 FP32 容差内，其中 437 个完全相等，最大绝对差为 1.43 × 10⁻⁶。Jittor 回退次数增量为 0。该结果仅覆盖独立动作头。
