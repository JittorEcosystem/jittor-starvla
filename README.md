# Jittor StarVLA

[English](README.en.md) · [使用文档](docs/index.md)

让固定版本的 **StarVLA** 通过 **Jittor + jittor.compat** 运行。使用 `run.py` 选择 Jittor 或原生 PyTorch，运行上游测试、预测机器人动作、启动仿真评测或训练 QwenPI 动作头。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| StarVLA | 1.0.1，固定在 [db52b2a](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) |
| Jittor / jittor-compat | 2.0.2，固定在 [5825968](https://github.com/Jittor/jittor/tree/5825968f1e669d9dcedac25c77790b415d5fb1dd) |
| 本 adapter | 2.0.0.dev2（开发版） |

在 Linux CPU 上，Jittor 和原生 PyTorch 各通过 **64/64 项上游根目录测试**（含 19 项 [RoboScope Kit](docs/roboscope.md) 用例）和 **35/35 项 [OpenLambda 小模型测试](docs/openlambda.md)**。`sim` 已提供上游 16 个仿真基准的入口，包括 [SIMPLE 与 HUMANO](docs/lambda-sim.md)。入口接通与真实闭环评测分别记录。[模型检查](docs/model-smoke.md)提供架构清单、导入检查和固定输入对比。实测边界见[功能与芯片支持](docs/support.md)和[验证记录](docs/validation.md)。

## 开始使用

1. 按[安装与运行](docs/quickstart.md)创建独立环境，先运行无需权重的官方测试。
2. 按[官方教程与运行示例](docs/upstream-guide.md)准备模型，使用两张样例图预测动作。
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

[许可证](LICENSE.txt) · [官方 StarVLA](https://github.com/starVLA/starVLA) · [Jittor](https://github.com/Jittor/jittor)
