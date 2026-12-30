# 测试与验证

[English](testing.en.md) · [文档首页](index.md)

## 1. 检查适配代码

建议新建独立的 Python 3.11 环境进行维护测试。在本仓根目录执行以下命令。

```bash
python -m pip install -r requirements/host-test.txt -r requirements/build.txt
python tools/check_compatibility.py
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
```

`tests/` 检查注册与撤销、版本拒绝、命令分发、样例输入、协议及文档。测试使用替代对象，不加载设备模型。缺少固定上游工作区时，相关测试会报告跳过。进一步执行以下命令，第一条会按需下载 StarVLA 源码。

```bash
python tools/checkout.py
python tools/upstream_inventory.py --source "${STARVLA_DIR:-$PWD/.sources/starVLA}"
python run.py sim --check
python tools/run_host_tests.py
```

目录检查通过只说明上游文件和启动路径存在。部分基准需要外部客户端。

<a id="acceptance-criteria"></a>

## 验收标准

官方测试须收集全部预期用例，每项均通过准备、执行和清理，且无跳过、失败或后端回退。数值对比使用相同设备、权重和输入，在独立环境运行两端。要求形状和类型一致、输出有限。以 PyTorch 输出 `p` 为准，逐元素检查 `abs(j - p) <= atol + rtol * abs(p)`。FP32 使用 `atol=1e-5`、`rtol=1.3e-6`，BF16 使用 `atol=1e-5`、`rtol=0.016`。整数和布尔量须完全相同。闭环仿真成功率另行统计。

### 如何读回合数和检查点数

以 [LIBERO](validation.md#libero) 为例，4 套 × 10 个任务 × 50 个初态得到 2,000 个配对回合。两个后端各自运行，再把两条轨迹的观测分别交给两个模型。该回合所有规定的同输入检查都合格，才计为一个数值对齐回合。独立仿真能否完成任务另计。

支持表列正式实验的配对回合数。整理仓库后，同输入推理抽查通过的项目沿用正式实验结果。抽查不增加回合数，也不表示重新执行了全部回合。仅有固定输入对照的项目标明测试范围，抽查遇到的问题单独列出。

一个检查点对应一次完整张量比较。比如一个 8 × 7 的动作块有 56 个数，只有全部满足容差，这个检查点才通过。夹爪开合还按 LIBERO 的 0.5 阈值单独核对。相同输入的动作预测和两个策略各自控制的闭环回合分开验收。

RTX 4090 上的配对测试使用独立进程，二者加载同一套 CUDA 数学库（来自 PyTorch 环境的 cuBLAS 和 cuBLASLt），并设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。噪声驱动的策略共享输入噪声。比较前核对权重和输入，比较后核对模型参数所在设备和 Jittor 回退计数。更换数学库或算法后应重新抽测。这里的计数覆盖实际采集的张量，不代表检查了所有内部算子。

**测试通过**只针对列明的输出或用例。**部分验证**表示该设备已有通过记录，仍有其他验收条件，例如全部任务或真实环境闭环。训练单列前向结果和保存的权重，单项通过不能覆盖另一项的超差。

<a id="ee6d-vlm"></a>

### MiniCPM 数据与 VLM 连续 20 步训练的验证范围

这两项使用独立的实验启动脚本。下面列出重现实验需要的输入、设置与上游调用点。原始数据与实验脚本保留在仓外。

**MiniCPM-RobotManip** 使用 [固定提交的 LIBERO EE6D 数据](https://huggingface.co/datasets/openbmb/MiniCPM-RobotManip-LIBERO/tree/4660b9fbcb06b948316ef639f0924a4232e71b8c)。在四个套件各自的副本上运行 `train_files/install_modality.py`。读取元数据和首个 Parquet 分片，核对帧数与各套件总数，四套合计 261,872 帧。

1. 只保留同一回合内帧号相差 30 的起止帧。在合格起点中按 `np.linspace(0, len(valid) - 1, 32, dtype=int)` 取样。
2. 通过 `MiniCPMRobotManipLiberoEE6DConfig` 读取当前状态及未来 30 步动作。分别用 CPU 和 CUDA 调用 `_to_80d`，校验第 7 至 16 列（从 0 开始）与原 10 维输入完全相同，其他列为零，掩码只标记这 10 列。
3. 把相邻动作差的平方和对应掩码传给 `_reduce_qwenvla`。检查两端结果，并以 NumPy FP64 计算的原始 10 维均值为独立参考。此项不涉及模型前向或反向传播。

**VLM 连续 20 步训练** 使用 DOMINO 第 100,000 步的 Qwen3-VL-4B-Instruct-Action 主干。依次取 MT50 任务 4、0、1、2、3、5、6、7、8、9，再按编号取任务 10 至 19。每项使用第 0 个回合、相机 0 首帧，第一项为 `button-press-topdown-v3`。用图像和问题 “What is the robot instructed to do?” 构造输入，任务原文作为监督答案。两端核对 714 项主干权重与五项预处理输出。

1. Jittor 进程在调用 `ds_compat.verify()` 前进入 `vision_support()`，并保持到模型导入完成。旧顺序下 Transformers 构建模型文档时读取到空映射。对 Qwen3 使用现有设备适配和 `install_qwen3(core, jt, torch, navigation=False)`。保留该函数绑定的末层 [有序 RMSNorm](../jittor_starvla/oft/reductions.py)，将末层权重设为 FP32 并打开梯度。
2. 使用单进程 Accelerate、SDPA、批量 1，关闭分布式 DeepSpeed。冻结 BF16 主干，只训练 FP32 末层 RMSNorm。调用 `train_starvlm.VLAMTrainer._train_step` 连续 20 次，AdamW 学习率为 `1e-5`，损失乘以 0.1，梯度裁剪上限为 1。
3. 分别比较 logits、缩放前后的损失、优化器读取的梯度、更新前后权重及更新量。保留同一个优化器，每一步的起始权重须与上一步的结束权重一致。[20 步结果](validation.md#vlm-training) 共 140 项。

Jittor 实验在创建优化器前保留以下绑定。`core` 为已加载并冻结的 Qwen3-VL 主干。跟踪输出时也要调用绑定后的前向函数。

```python
from jittor_starvla.bench_models.vision_language import install_qwen3
from jittor_starvla.oft.reductions import _ordered_norm2560

install_qwen3(core, jt, torch, navigation=False)
last = core.language_model.norm
assert getattr(last.forward, "func", None) is _ordered_norm2560
last.float()
last.weight.requires_grad_(True)
```

<a id="cotrain-step"></a>

### 图文与动作联合训练的连续 20 步检查

独立实验脚本将 `CoTrainVLM` 配置用于 LIBERO QwenOFT 50k 权重，调用上游 `train_starvla_cotrain.VLAMTrainer._train_step` 连续 20 次，保留优化器状态。依次将上文 20 个 MT50 图文样本与 LIBERO-Goal 的 `put the bowl on the plate` 双相机样本配对，每步使用一个 8 × 7 动作窗口。前十步的起始帧为 0、8、…、72，后十步为 4、12、…、76。两组窗口来自同一回合，起点错开 4 帧，组间有重叠。单卡运行，语言损失乘以 0.1，梯度裁剪上限为 1。AdamW 对语言末层 RMSNorm 和动作输出层分别使用 `1e-5`、`1e-4` 的学习率。

动作分支读取末层归一化之前的特征，单独反传时该 RMSNorm 没有梯度。图文分支反传后再检查语言梯度。若跟踪归一化输出，用安装适配后的 `last.forward`，避免回调到旧实现。Jittor 在图像预处理时关闭自动混合精度，在冻结的动作头前段复用有序 LayerNorm 和固定线性计算，保留末层梯度。分别比较两路输出和损失、裁剪前后的梯度、权重和更新量。[结果](validation.md#cotrain) 覆盖 20 步共 400 项检查，未执行完整训练。

两项实验分别为每个后端计算合并摘要。按步号依次取每步 JSON、NPZ，最后取该后端的汇总 JSON。将各文件的小写 SHA-256 十六进制值逐行拼接，每行以 LF 结束，再计算一次 SHA-256。

<a id="vln-training"></a>

### 导航训练的离线检查

使用 VLN-CE 导航权重和上游 `train_starvln.train`，在单张 RTX 4090 上运行 SDPA，批量为 1，冻结 BF16 主干。只训练 FP32 末层 RMSNorm，学习率固定为 `1e-5`，梯度裁剪上限为 1。用 LIBERO-Goal 第一个回合中帧号 0、4、8、…、76 的图像按顺序两两配对，组成 10 组输入，使用同一条人工导航问答。实验将视觉旋转位置编码的频率和三角函数保留在 FP32，显式固定采样次序。每端的合并摘要依次使用后端汇总 JSON、前向跟踪 JSONL 和 10 份逐步 NPZ。

**末层归一化的影响。** 首轮的原始前向计算在第 6 步产生了 24 个超差值，集中在一个词元。此前的视觉层和语言块输出完全一致。保留 `install_qwen3` 安装的 `_ordered_norm2560` 后，同一 PyTorch 参考下的 10 步 logits 全部相同，830 项前向和 70 项训练检查均达标。这个函数按固定顺序累加平方和，归一化后转换回输入精度，最后乘以可训练的 FP32 权重。三项实验均使用这个计算顺序，未调整容差。此处未使用真实导航数据，也未验证完整模型的保存与恢复。

<a id="training-repeat"></a>

### 相同输入下的十步复跑

以下记录来自此前的 10 步独立复跑。三项实验均固定各自的输入和 PyTorch 参考，未重复运行新增的后 10 步。复跑仍通过原有检查，后端回退为零。下表最后一列比较两次 Jittor 运行，同一批输入只计一次。

| 实验 | 复跑与 PyTorch 的对照 | 两次 Jittor 运行的梯度最大绝对差 |
| --- | --- | --- |
| 视觉语言导航（替代数据） | 前向 830/830，训练 70/70 | 1.86 × 10⁻⁹ |
| 视觉语言训练 | 训练 70/70 | 1.16 × 10⁻¹⁰ |
| 联合训练 | 训练 200/200 | 4.66 × 10⁻¹⁰ |

对比两次 Jittor 运行保存的 340 项训练张量，只有 50 项末层 RMSNorm 梯度出现差异，均在容差内。记录的 logits、动作、损失、权重和更新量均逐值相同。

## 2. 验证官方用例

按[安装说明](quickstart.md)单独准备两个模型环境。以下命令分别运行 StarVLA 上游 `tests/` 中 12 个文件的全部 64 项用例。

测试用例和断言来自 StarVLA。本仓的[测试启动器](../tools/run_upstream_tests.py)为两个后端统一关闭 CUDA，在 CPU 上运行这些用例。单测成绩只计入 CPU，GPU 推理结果见[验证记录](validation.md#libero)。

```bash
python run.py tests --backend pytorch
python run.py tests --backend jittor
```

默认在 `.runtime/upstream-tests/` 写入独立 JSON 记录。也可用 `--report` 指定一个新文件。核对 `source_verified`、`backend`、`probe_type`、`passed` 与 `full_suite_passed`。仅当完整集合的准备、执行和清理都成功，才记为整套通过。`-k` 可筛选用例。

官方断言只覆盖上游规定的行为。数值一致性需要在相同输入和权重下另做对照，闭环成功率还取决于后续观测。按[验证记录](validation.md)区分这些结果。记录可能包含本机路径，请先脱敏、复核后再[更新支持状态](../support/README.md)。

### 直接运行原版单测，排除适配包的影响

在 Linux 上用 Python 3.10 从生态仓根目录执行。独立环境跳过 StarVLA 和 jittor-starvla 的可编辑安装，通过 Jittor 官方兼容层在固定版本的 StarVLA 源码目录运行 pytest。

```bash
(
  set -e
  bash tools/setup_env.sh jittor --compat-only
  source .venv-jittor-compat/bin/activate
  export PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  export CUDA_VISIBLE_DEVICES="" JT_USE_CUDA=0 STARVLA_USE_DEEPSPEED=0 STARVLA_DISABLE_DEEPSPEED=1
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
  unset PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS PYTHONOPTIMIZE
  export JITTOR_TORCH_RUNTIME_ROOT="$VIRTUAL_ENV/runtime"
  jittor-torch-shim --target "$VIRTUAL_ENV/shim"
  jittor-torch-shim --target "$VIRTUAL_ENV/shim" --check
  cd "${STARVLA_DIR:-$PWD/.sources/starVLA}"
  export PYTHONPATH="$VIRTUAL_ENV/shim:$PWD"
  python -c "import importlib.util as u, torch, jittor as jt; assert u.find_spec('jittor_starvla') is None and isinstance(torch.tensor([1]), jt.Var)"
  python -m pytest -p no:cacheprovider -q tests
)
```

核对是否有 64 项通过且无跳过。此对照省去了适配插件、报告生成和回退检查。正式验收仍使用上面的测试命令。

### 其他上游入口

[损失、数据和模型自测](self-tests.md)独立运行。UMI 数据获取检查不依赖模型。在 [评测和计时](benchmarks.md) 中可以检查两类汇总文件。命名套件、报告复核见[记录规范](../support/README.md)。

`python run.py tests --backend jittor --suite roboscope` 只执行新加的 19 个用例，`--suite baseline` 只执行此前的 45 个。两者合计 64 个。[OpenLambda](openlambda.md) 的 35 个参数化用例在单独的环境中运行，独立计数。[RoboScope](roboscope.md) 的真实策略调用还需 SDK 和权重。

## 3. 检查发布包

在干净的本仓 Git 工作区使用第 1 步的维护环境。

```bash
out="$(mktemp -d)"
python -m build --no-isolation --outdir "$out"
python tools/check_package.py "$out"
```

检查器在隔离解释器中加载 wheel 入口，确认没有提前导入框架，并逐字节比对源码包中的 Git 文件。GitHub Actions 执行主机测试和打包检查。设备实测须在目标机器另行运行。

## 4. 用真实兼容层检查入口和回滚

在独立的临时维护环境中执行，沿用上一步的 `out`，并先准备好第 1 步的完整 StarVLA 工作区。以下命令与 CI 一致，使用已构建的 wheel 和固定提交的兼容层。请勿在推理或训练环境中执行。

```bash
sha=$(python -c 'import json; print(json.load(open("compatibility.json"))["framework_source"]["compat_commit"])')
python -I -m pip install --no-deps --no-build-isolation \
  "jittor-compat @ https://codeload.github.com/Jittor/jittor/tar.gz/$sha#subdirectory=compat" \
  "$out"/*.whl
python -I -B tools/check_frontend.py
```

检查器核对兼容层安装来源，跳过原生初始化和原生核心版本检查，以实际安装的 `module_patcher` 和事务代码加载插件。它直接使用固定源码中的 `Registry` 和 `build_framework` 函数体，以替代对象模拟模型导入与构造，检查重复注册、恢复、外部覆盖冲突和卸载。该结果只覆盖主机端的插件行为。
