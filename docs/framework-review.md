# 框架问题与复测记录

[English](framework-review.en.md) · [开发与维护](development.md) · [验收标准](testing.md#acceptance-criteria)

StarVLA 1.0.1 固定为 [db52b2a](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/pyproject.toml)。[项目锁](../compatibility.json)中的 Jittor 和 compat 为 `5825968`。下文在独立副本中复测 Jittor `b070cc7`，未更换运行依赖。版本号相同也要核对提交号。

参照 [ms-swift 的版本入口](https://github.com/JittorEcosystem/jittor-ms-swift/blob/78fa1e49737ab0c54d7f3cc739fd1ec09cd6c1c2/jittor_ms_swift/__init__.py)和[带补丁的训练记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/78fa1e49737ab0c54d7f3cc739fd1ec09cd6c1c2/docs/cuda-evidence/agent-hermes-lora-cuda.md)，模型注册、动作格式、相机顺序和冻结范围归本仓。按[框架分工](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/docs/development/compatibility/principles.md#L29-L45)，算子和梯度问题归核心，公共 Torch 行为归 compat。只有 Transformers 或 DeepSpeed 私有调用触发的问题，交对应集成库复核。

## 固定版证据

[OpenLambda 的 35 项](openlambda.md)与上游根目录 64 项分别统计。前者在 CPU 上首轮 PyTorch 35/35、Jittor 29/35。加入三处兼容处理后两端均为 35/35，Jittor 两次回退增量均为 0。下表按每项首次报错归类，三处同时启用的结果不能证明每处均不可缺少。

| 失败范围 | 锁定版观察 | 主仓复核与移除条件 |
| --- | --- | --- |
| 辅助图像投影 3 项 | `[1,0,24]` 经过 `Linear(24,16)`，偏置相加前宽度为 0。将输入展平再显式恢复宽度可得到 `[1,0,16]`。 | [矩阵乘法](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/python/jittor/nn/functional/matrix.py#L487-L495)已显式保留宽度。主仓的有偏置输出正确，停用 [projection](../tools/lambda_projection.py) 后三项均通过。 |
| HUMANO 图像增强 1 项 | 首次报错为 `RandomCrop.get_params` 缺失。 | [新版源码](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/compat/shim/resources/stubs/torchvision/__init__.py#L659-L687)已提供该方法。[接口注册表](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/compat/shim/resources/stubs/torchvision/__init__.py#L987-L1018)仍缺 `resized_crop` 和 `RandomRotation`。主仓副本补齐两个 PIL 接口后，可不加载 [crop](../tools/lambda_crop.py)。 |
| CPU 训练 2 项 | CUDA BF16 上下文中，注意力报告 Q、K、V 类型不一致。 | [AMP 设备选择](https://github.com/Jittor/jittor/blob/b070cc7625cce82dad57c6e61e2d3741c87d3e27/compat/torch/amp.py#L230-L248)仍涉及共享状态。在锁定版中仅关掉 [局部精度处理](../tools/lambda_attention.py) 时，另两项处理仍在，结果为 33/35。 |

## 删除私有采样函数后的复测

CPU 上两端分别通过根目录 64 项、OpenLambda 35 项和 UMI 3 项自测。两套 pytest 中 Jittor 父进程回退增量均为 0。模型注册、两个小模型和 SIMPLE、HUMANO 的 CPU 探针也已运行。服务探针只检查形状与有限值，不代表仿真成功率。

| Jittor 独立配置 | OpenLambda CPU | 剩余失败 |
| --- | --- | --- |
| 锁定版，不加项目处理 | 29/35 | 投影 3、增强 1、训练 2 |
| 锁定版，保留投影、裁剪与精度处理 | 35/35 | 无 |
| 主仓 `b070cc7` 原样 | 32/35 | 增强 1、训练 2 |
| 主仓加 PIL 候选补丁 | 33/35 | 训练 2 |
| 上述 PIL 补丁加项目的局部精度处理 | 35/35 | 无 |

两个版本的 Jittor 都在 CUDA BF16 上下文中将 CPU 投影降为 BF16。Q、K 显式转回 FP32 后，与 BF16 的 V 类型不一致。PyTorch 2.6.0 在纯 CPU 环境下三者都保持 FP32。锁定版仍保留三处处理，独立副本的结果仅用于定位问题。

主仓副本只加 PIL 补丁后，图像接口测试 7/7、AMP 测试 74/74 通过。另试过在无 CUDA 时全局跳过 CUDA 精度设置。虽然 OpenLambda 35/35 通过，但原有 74 项 AMP 测试中有 7 项失败，新增的 CPU 投影测试通过。保留局部处理以免改变其他调用方。

## 独立检查

- [上游种子测试](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/tests/test_simpler_env_evaluation_utils.py#L12-L25)检查同一后端重置种子的可重复性。[单测](../tools/run_upstream_tests.py)与 [CPU 服务](../tools/lambda_server.py)均已改用默认采样。两框架即使设置相同种子也可能产生不同输入。
- 在 RTX 4090 上，两个版本各通过 11 项独立 CUDA 检查，回退增量均为 0。[布尔索引](../jittor_starvla/qwenpi_training/ds_mask.py)选中 0、128、180 行 BF16 数据时，首次和同步后元素数均正确。另 8 项比较了 Softmax、LayerNorm、GELU、SiLU 的 FP32 前向输出和输入梯度。该结果限于独立算子。
- Softmax、LayerNorm、RMSNorm、GELU、SiLU 和 AdamW 的舍入差异单列。先复用公开算子，在相同输入下隔离前向、梯度和权重更新。能稳定复现越界或违反接口契约时，附最小例子交给主仓。模型特定的逐位对齐实验保留原始范围，不能外推为框架缺陷。
- [分布式训练接入](../jittor_starvla/qwenpi_training/ds_compat.py)使用 DeepSpeed 0.16.9，QwenPI 训练使用 Transformers 5.3.0。跨版本复用之前要核对目标函数和实际调用分支。
