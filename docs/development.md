# 开发与维护

[English](development.en.md) · [文档首页](index.md) · [测试](testing.md) · [上游源码](upstream-guide.md)

本仓维护 StarVLA 专属的模型选择、输入输出协议与运行配置。[版本锁](../compatibility.json) 固定上游和框架提交。[支持表](support.md) 列出上游任务的实测结果，[闭环统计](validation.md#history) 分别列出数值对齐和任务成功数。

## 模型清单与注册检查

固定版 StarVLA 声明了 29 个架构类、32 个注册名。`--list` 只读取源码。按[安装说明](quickstart.md)准备两个推理环境后，可分别检查 CPU 导入和注册。每次运行需使用新的报告路径。

```bash
python tools/checkout.py
python run.py models --list
out=$(mktemp -d)
python run.py models --backend pytorch --report "$out/models-pt.json"
python run.py models --backend jittor --report "$out/models-jt.json"
```

报告逐个列出导入错误、缺失依赖和注册差异。即使某个架构失败，工具也会检查其余架构，最后返回非零退出码。检查不实例化模型或加载权重。

## 从入口到模型

1. **确认源码。** [`_pins.py`](../jittor_starvla/_pins.py) 检查 StarVLA 版本和关键文件摘要，有 Git 元数据时还核对提交号。执行时使用独立的完整源码目录。`upstream/starVLA/` 是测试和文档快照。Jittor 与兼容层的运行时检查读取发行版本，复现实验还需核实源码提交。
2. **选定后端。** 原生 PyTorch 和 Jittor 分进程运行。导入 `jittor_starvla` 只导出注册函数。Jittor 通过 `jittor.module_patches` 注册[框架发现回调](../jittor_starvla/registration.py)。对已列出的模型，只在本次构建时导入选定模块。其他模型沿用上游发现逻辑。`release()` 释放该回调管理的修改。切换后端时另启进程，避免复用随机数工厂或训练器状态。
3. **执行任务。** [预测入口](../tools/predict.py) 与[仿真入口](../tools/run_sim_benchmark.py) 调用模型侧适配。[`sim_eval/`](../jittor_starvla/sim_eval) 负责后端和服务，[`bench_models/`](../jittor_starvla/bench_models) 与 [`oft/`](../jittor_starvla/oft) 处理特定模型。外部仿真客户端使用自己的环境。模型能返回动作与完成闭环分开记录。详见[基准说明](benchmarks.md)。

## 需要随版本复核的适配

[框架问题与复测记录](framework-review.md)区分固定版本的失败、主仓已有改动和仍待验证的兼容需求。

下表列出当前代码与后续移交建议。升级框架时先用固定输入复核原生实现，确认等价后再移除局部适配。

| 位置 | 当前行为和边界 | 建议交给上游的部分 |
|---|---|---|
| CPU 随机数 | 已删除私有 FP32 采样函数，单测和 CPU 策略服务直接使用 Jittor 兼容层。 | 跨框架比较共用输入张量，随机状态推进单独核对。 |
| [`oft/warp.py`](../jittor_starvla/oft/warp.py) | 局部复用 Jittor 的 CUDA Softmax 模板，将 warp 路径宽度上限从 256 扩至 1024。仅处理 257–1024 列的 FP32 分数。行数不足 4096 时补行再裁回。归约顺序会影响后续 BF16 舍入。 | 给核心提供可复现的归约选择，并在 256、257、1024、1025 列分别验证精度和性能。 |
| [`vision_prefix.py`](../jittor_starvla/vision_prefix.py) | 为宽度 1024 和 4096 的视觉 LayerNorm 显式安排 FP32 归约。QKV 投影局部绑定 cuBLASLt 模板，使用 1 MiB 工作区和一个候选算法。 | 由核心提供可配置的归约与矩阵乘算法选择。模型形状约束留在本仓。 |
| [`qwenpi_training/`](../jittor_starvla/qwenpi_training) | 部分模型显式选择线性层、注意力、归一化与激活的计算顺序。短训入口另用 `ds_mask` 处理可变长度图像占位，用 `ds_grad` 在训练步内恢复动作头训练模式及梯度。各入口只启用所需逻辑。 | 对能独立复现的前反向数值差异补核心回归。公共梯度模式语义归兼容层，冻结范围及动作头调度留在本仓。 |
| [`ds_compat.py`](../jittor_starvla/qwenpi_training/ds_compat.py) | 导入 DeepSpeed 前核对版本 0.16.9 并注册回调。回调核对目标文件摘要后，将 Elastic 能力探测结果设为关闭。允许同机一个或两个静态工作进程，拒绝 Elastic 启动。 | 与 DeepSpeed 集成维护者协调版本守卫和能力探测。弹性训练和完整训练状态恢复仍需单独验证。 |

## QwenPI 冻结主干短训

训练入口在检查冻结范围后调用 [prepare](../jittor_starvla/qwenpi_training/paired_training.py)。它仅绑定到本次训练的模型实例。视觉编码器固定归一化和投影的计算顺序，语言模块沿用 Transformers 5.3.0 的递推逻辑，在进程内调整归一化和求和顺序。动作头明确 BF16 与 FP32 的转换位置，按 V、K、Q 的顺序累加共享输入的反向梯度。最后一项消除了第二步 5 个本应全零的张量中出现的微小残差。未改动 Jittor 或上游源码。

[单卡 10 步对照](validation.md#qwenpi-training)固定两端的初始参数、样本、预处理输出、噪声和时间步，使用相同的 cuBLAS 库和数学版 SDPA。正常训练入口自行采样，不会读取对照用的张量。独立运行时不能直接比较两次损失。该对照只覆盖单卡短训，长训收敛及双卡数值一致性须分别评估。

**为什么要调整梯度求和顺序？** 修正前第 5 步的逐元素误差满足容差，但第 0、8、21 号动作块的 `attn1.to_k.bias` 的 FP32 更新未通过全零一致性检查。用同一个 PyTorch AdamW 分别回放两端梯度，可以复现两种更新结果。[precision.py](../jittor_starvla/qwenpi_training/precision.py) 使用 Jittor 自定义反向传播，先将 `future_tokens` 两个重复分支的梯度各自舍入到 BF16，再转成 FP32 相加并返回 BF16。其他重复次数或数据类型仍使用原有展开逻辑。修正后 5 步均通过原有检查，包括全零检查。

<a id="qwenpi-ten-step"></a>

### QwenPI 的十步验收与二十步扩测

**原始差异。** 在冻结主干的 QwenPI 单卡 ZeRO-2 训练中，第 7 至 10 步有 10 次 `attn1.to_k.bias` 的 FP32 更新仅在一端全零。虽然最大绝对差仅为 1.46 × 10⁻¹¹，仍未通过额外的全零一致性检查。

**分开验证两项调整。** 在同一份 PyTorch 参考下，仅对梯度范数启用精度保护，或仅调整其累加与开方精度，均留下上述 10 处差异。仅将 Jittor AdamW 设置为 `fused=False, foreach=False` 就通过了十步检查。首步裁剪前的范数仍相差 1.91 × 10⁻⁶。启用两项调整后，首步范数和裁剪后的梯度均与参考相同。

[训练适配](../jittor_starvla/qwenpi_training/ds_grad.py)仅调整当前工作进程的 ZeRO-2 实例，要求单个参数组、无 CPU 卸载或专家层。单卡时用 Jittor 算子排除尾部填充，对 360 个动作头梯度以 FP64 累加平方和，转回 FP32 开方，沿用 DeepSpeed 的非有限值处理。双卡时保留 DeepSpeed 跨分片的全局范数归约。原生 PyTorch 入口不变。

**已通过的范围。** [10 步对照](validation.md#qwenpi-training)的 500 项前向检查中，495 项逐值相同，5 个损失值各相差 1.19 × 10⁻⁷。每步都对梯度和两种精度的权重更新执行逐元素与全零检查。另一次独立运行正常训练入口，完成 10 步并保存模型。

**未通过的扩测。** 两端从头运行 20 步，前十步的更新后权重分别复现之前的结果。1,000 项前向检查均达标，764 项完全相同。下表列出动作头 `transformer_blocks` 中全部超差的梯度元素，索引从 0 开始。

| 步数 | 参数 | 展平索引 | PyTorch | Jittor | 绝对差 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 11 | `0.ff.net.2.weight` | 3338221 | −0.0013681611 | −0.0013782955 | 1.01344 × 10⁻⁵ |
| 15 | `2.ff.net.2.weight` | 3902520 | −0.0015011814 | −0.0014907565 | 1.04249 × 10⁻⁵ |

第 11 至 20 步还有 32 次 `attn1.to_k.bias` 的 FP32 更新仅在一端全零。最终保存的权重中有 29 个不同元素，最大绝对差 3.81 × 10⁻⁶，均在容差内。扩测整体未通过，原因尚待定位。未调整验收标准。

扩测报告 `summary.json` 的 SHA-256 为 `58f77105ea26f0607f476b8974b3e7cc5adcb68370ec8ae0e11d983f7ff630ac`。

<a id="offline-experiments"></a>

## 离线适配实验

以下检查在 RTX 4090 上用独立实验脚本完成，脚本保存在仓外。表中的数字按检查项统计，不计入上游仿真回合或真机验收。可直接使用的 [SIMPLE 与 HUMANO CUDA 适配](lambda-sim.md#aligned-cuda)单独说明。

| 对象 | 输入和实现范围 | 结果与限制 |
| --- | --- | --- |
| Realman | 合成输入，开启训练梯度，使用 FP32 并关闭 TF32，只训练扩散策略末层 Conv1d 的 2,056 个参数 | 连续 5 步 AdamW 的 60 项检查全部达标，其中 17 项完全一致。未使用真机数据。 |
| [视觉语言导航](testing.md#vln-training) | 固定 10 对 LIBERO 图像的顺序，使用人工导航问答，只训练末层 RMSNorm。 | 830 项前向检查均达标，826 项完全相同。70 项训练检查均达标，39 项完全相同。未使用 R2R 或 RxR 数据。 |
| EgoVLA | 合成输入，仅覆盖投影器和 6 层轨迹头，分别检查 FP32、BF16 | 76 项达标，40 项完全一致。未运行完整真机策略。 |
| Unitree G1 | 4 组 MT50 图像与指令、合成的 72 维状态和相同初始化的动作头。旋转位置编码使用 FP32。 | 180 项完全一致。未验证真机控制。 |
| MiniCPM-V | 双图输入，显式指定索引设备，使用抗锯齿双三次插值，逐样本运行冻结的语言模块 | 59 项完全一致，覆盖视觉和语言输出。尚未进行 LIBERO 动作闭环。 |
| Gemma 4 | 上游 VLM 示例的双条图文输入，在 x86 AVX2/FMA 上用独立的 SLEEF 3.5.1 向量幂计算旋转位置编码频率 | 96 项检查完全一致，包含全部 34 个语言块的输出。该额外依赖未纳入安装包，未验证 LIBERO 回合。 |
| MiniCPMPI 和 Gemma4PI | 上游动作推理示例，各一组图文输入，两端共享随机初始化的动作头权重，去噪 4 轮 | MiniCPMPI 通过 168/168 项，Gemma4PI 通过 249/249 项。两者各 56 个动作值均在容差内，最大绝对差分别为 3.69 × 10⁻⁷ 和 5.96 × 10⁻⁷。未测试训练好的动作策略。 |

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
