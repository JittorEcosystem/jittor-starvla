# 开发与维护

[English](development.en.md) · [文档首页](index.md) · [测试](testing.md) · [上游源码](upstream-guide.md)

本仓维护 StarVLA 专属的模型选择、输入输出协议与运行配置。[版本锁](../compatibility.json) 固定上游和框架提交。[支持表](support.md) 列出上游任务的实测结果，[闭环统计](validation.md#history) 分别列出数值对齐和任务成功数。

维护适配代码时可用[模型注册与合成输入检查](model-smoke.md)排查问题。这些本仓诊断不计入上游示例的验证结果。

## 从入口到模型

1. **确认源码。** [`_pins.py`](../jittor_starvla/_pins.py) 检查 StarVLA 版本和关键文件摘要，有 Git 元数据时还核对提交号。执行时使用独立的完整源码目录。`upstream/starVLA/` 是测试和文档快照。Jittor 与兼容层的运行时检查读取发行版本，复现实验还需核实源码提交。
2. **选定后端。** 原生 PyTorch 和 Jittor 分进程运行。导入 `jittor_starvla` 只导出注册函数。Jittor 通过 `jittor.module_patches` 注册[框架发现回调](../jittor_starvla/registration.py)。对已列出的模型，只在本次构建时导入选定模块。其他模型沿用上游发现逻辑。`release()` 释放该回调管理的修改。切换后端时另启进程，避免复用随机数工厂或训练器状态。
3. **执行任务。** [预测入口](../tools/predict.py) 与[仿真入口](../tools/run_sim_benchmark.py) 调用模型侧适配。[`sim_eval/`](../jittor_starvla/sim_eval) 负责后端和服务，[`bench_models/`](../jittor_starvla/bench_models) 与 [`oft/`](../jittor_starvla/oft) 处理特定模型。外部仿真客户端使用自己的环境。模型能返回动作与完成闭环分开记录。详见[基准说明](benchmarks.md)。

## 需要随版本复核的适配

下表列出当前代码与后续移交建议。升级框架时先用固定输入复核原生实现，确认等价后再移除局部适配。

| 位置 | 当前行为和边界 | 建议交给上游的部分 |
|---|---|---|
| [`cpu_rand.py`](../jittor_starvla/cpu_rand.py) | 单测入口在激活兼容层后复用 Jittor 源码中的私有采样函数，按调用顺序执行 CPU FP32 `rand`，与 `randn` 共享状态。其他重载保留原实现。 | 在通用兼容层验证固定种子下交替采样、重置和重载行为，为核心随机数生成器提供公开入口。 |
| [`oft/warp.py`](../jittor_starvla/oft/warp.py) | 局部复用 Jittor 的 CUDA Softmax 模板，将 warp 路径宽度上限从 256 扩至 1024。仅处理 257–1024 列的 FP32 分数。行数不足 4096 时补行再裁回。归约顺序会影响后续 BF16 舍入。 | 给核心提供可复现的归约选择，并在 256、257、1024、1025 列分别验证精度和性能。 |
| [`vision_prefix.py`](../jittor_starvla/vision_prefix.py) | 为宽度 1024 和 4096 的视觉 LayerNorm 显式安排 FP32 归约。QKV 投影局部绑定 cuBLASLt 模板，使用 1 MiB 工作区和一个候选算法。 | 由核心提供可配置的归约与矩阵乘算法选择。模型形状约束留在本仓。 |
| [`qwenpi_training/`](../jittor_starvla/qwenpi_training) | 部分模型显式选择线性层、注意力、归一化与激活的计算顺序。短训入口另用 `ds_mask` 处理可变长度图像占位，用 `ds_grad` 在训练步内恢复动作头训练模式及梯度。各入口只启用所需逻辑。 | 对能独立复现的前反向数值差异补核心回归。公共梯度模式语义归兼容层，冻结范围及动作头调度留在本仓。 |
| [`ds_compat.py`](../jittor_starvla/qwenpi_training/ds_compat.py) | 导入 DeepSpeed 前核对版本 0.16.9 并注册回调。回调核对目标文件摘要后，将 Elastic 能力探测结果设为关闭。仅允许静态单进程，拒绝多进程或 Elastic 启动。 | 与 DeepSpeed 集成维护者协调版本守卫和能力探测。当前路径没有验证弹性训练或多卡恢复。 |

## QwenPI 冻结主干短训

单卡训练入口在检查冻结范围后调用 [prepare](../jittor_starvla/qwenpi_training/paired_training.py)。它仅绑定到本次训练的模型实例。视觉编码器固定归一化和投影的计算顺序，语言模块沿用 Transformers 5.3.0 的递推逻辑，在进程内调整归一化和求和顺序。动作头明确 BF16 与 FP32 的转换位置，按 V、K、Q 的顺序累加共享输入的反向梯度。最后一项消除了第二步 5 个本应全零的张量中出现的微小残差。未改动 Jittor 或上游源码。

[两步对照](validation.md#qwenpi-training)固定两端的初始参数、样本、预处理输出、噪声和时间步，使用相同的 cuBLAS 库和数学版 SDPA。正常训练入口自行采样，不会读取对照用的张量。独立运行时不能直接比较两次损失。这里没有验证长训收敛或多卡训练。

## 代码来源与许可

[StarVLA 公开源码](../upstream/README.md)保留[原许可证](../upstream/starVLA/LICENSE)。Jittor 和 compat 随环境独立安装，适用 [Jittor 许可证](../licenses/Jittor.txt)。本仓没有打包完整框架。适配在当前进程中生效，不覆盖依赖的源码文件。

- [DeepSpeed 能力判断](../jittor_starvla/qwenpi_training/ds_compat.py)移植自 [Jittor 的历史适配器](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters/jittor_adapters/deepspeed/bootstrap.py)。
- [OFT 归一化](../jittor_starvla/oft/ordered_norm.py)的 CUDA 归约顺序参考 PyTorch 2.6 的 LayerNorm 前向算法。
- [变换安装工具](../tools/install_transforms.py)从固定源码包中提取所需的 PyTorch3D 纯 Python 变换和许可声明。权重、数据和模拟器各有独立的使用条款。

## 添加任务和提交变更

1. 从最新 `main` 创建 `task/<slug>`。在固定版本的上游找到官方入口，先在独立原生 PyTorch 环境记录基线。新基准检查 [任务目录](../configs/catalog.json)、[模型配置](../configs/models.json) 和对应客户端协议。
2. 为适配补充正常路径、版本拒绝和撤销测试。按[支持记录维护规则](../support/README.md) 在 `tasks.json` 和 `scope.json` 登记同一任务 ID，保持单测首行。只有当前版本已复核的设备记录才能进入 `results.json`。
3. 在仓库根目录运行以下命令。仅在修改支持数据后执行第一条。提交前另按[测试说明](testing.md) 检查打包及受影响的真实场景。

```bash
python tools/support_matrix.py --update
python tools/support_matrix.py
python tools/upstream_inventory.py
python tools/run_host_tests.py
```

向本仓 `main` 提交 PR，写清上游提交、设备、实际运行范围、跳过项和已知限制。通用核心或兼容层修复从个人 fork 提交至 [Jittor 主仓](https://github.com/Jittor/jittor/blob/2.0-refactor/AGENTS.md)。合入后同步版本锁、依赖与源码检查，再重跑受影响的任务。保留上游许可，权重、原始日志与私有路径留在仓外。
