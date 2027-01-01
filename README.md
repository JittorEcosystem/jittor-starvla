# Jittor StarVLA

[English](README.en.md) · [使用文档](docs/index.md)

通过 **Jittor + jittor-compat** 运行固定版本的 **StarVLA**。用 `run.py` 选择 Jittor 或原生 PyTorch，运行上游测试、调用官方 `predict_action` 接口或启动仿真。训练入口包括 QwenPI 动作头（`train`）以及 Qwen3-VL 末层训练和 QwenOFT、QwenGR00T 联合训练（`train-vlm`）。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| StarVLA | 1.0.1（`starVLA_dev`），固定在 [db52b2a](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) |
| Jittor / jittor-compat | 2.0.2，固定在 [5825968](https://github.com/Jittor/jittor/tree/5825968f1e669d9dcedac25c77790b415d5fb1dd) |
| 本 adapter | 2.0.0.dev2（开发版） |

在 CPU 上，Jittor 和原生 PyTorch 各通过 **64/64 项 StarVLA 单元测试**和 **35/35 项 OpenLambda 小模型测试**。

在 RTX 4090 上，[冻结主干的 QwenPI 训练](docs/validation.md#qwenpi-training)通过了连续 10 步的前向、梯度、权重更新及保存检查。[20 步扩测](docs/development.md#qwenpi-ten-step)的梯度和部分偏置更新未通过。另两项末层短训分别通过了 [20 步视觉语言训练](docs/validation.md#vlm-training)和 [20 步联合训练](docs/validation.md#cotrain)的数值检查。

**此前的仿真结果。** [LIBERO](docs/validation.md#libero) 2,000 对、[LIBERO-plus](docs/validation.md#libero-plus) 10,030 对、[VLA-Arena](docs/validation.md#vla-arena) 1,700 对和 [MetaWorld](docs/validation.md#metaworld) 500 对回合均通过同输入检查。[功能与芯片支持](docs/support.md)链接到各项正式记录和固定版本下单独进行的回归抽查。

## 开始使用

1. 按[安装与运行](docs/quickstart.md)启用 Jittor 前端，在 CPU 上运行 StarVLA 单元测试，无需下载模型权重。
2. 按[官方教程与运行示例](docs/upstream-guide.md)准备模型，使用两张样例图预测动作，或在单卡、同机双卡上进行短训。
3. 按[测速指南](docs/benchmarks.md)记录推理时间、动作输出与仿真表现。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装并尝试运行 | [安装与运行](docs/quickstart.md) |
| 查询某功能、某芯片是否支持 | [功能与芯片支持](docs/support.md) |
| 运行测试、查看当前验收 | [测试与验证](docs/testing.md) |
| 查看已选配置与验证证据 | [验证记录](docs/validation.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 升级适配或贡献代码 | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_starvla/  StarVLA 专属适配代码与插件入口
upstream/        固定版本的官方测试、示例与来源校验
tests/           adapter 自身测试
examples/        LIBERO 双相机输入与训练脚本
support/         支持声明、历史实验与当前验证记录
tools/           安装、运行、测试和维护工具
docs/            使用者与维护者文档
```

本仓独立维护 StarVLA 的接入代码。通用算子问题反馈至 Jittor，Torch 公共接口问题反馈至 compat。模型权重、数据集与仿真器按需另行准备。

[许可证](LICENSE.txt) · [官方 StarVLA](https://github.com/starVLA/starVLA)
