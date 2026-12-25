# SIMPLE 与 HUMANO 策略服务

[English](lambda-sim.en.md) · [本仓 OpenLambda 安装](openlambda.md) · [上游模型说明](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/modelExtensions/OpenLambda)

从仓库根目录执行。按安装说明在 Linux 上用 Python 3.11 或 3.12 分别准备两套模型环境。默认使用 `.venv-jittor-openlambda/bin/python` 或 `.venv-pytorch-openlambda/bin/python`。指定 `LAMBDA0_PYTHON` 会覆盖上述路径，切换后端前请同步修改或取消该变量。仿真器使用独立的 Python 和资源目录。

在 `--` 前加 `--dry-run` 可以预览参数，不会启动策略、检查权重或运行仿真。以下 GPU 示例要求已配置 CUDA，PyTorch 侧需用匹配 CUDA 的 torch 2.6.0 和 torchvision 0.21.0 替换安装说明中的 CPU 包。每次评测请换用新的输出目录。

## 先检查服务接口

```bash
for BACKEND in pytorch jittor; do
  python run.py sim SIMPLE --role server --backend "$BACKEND" --probe
  python run.py sim HUMANO --role server --backend "$BACKEND" --probe
done
```

`--probe` 无需发布权重或仿真资源。它使用上游测试的小型 λ₀ 和文本处理器样例，在同一进程内调用 SIMPLE 的 `/health`、`/act` 或 HUMANO 的 `reset`、`predict`。输出检查包含有限值和动作形状，SIMPLE 为 `[50, 36]`，HUMANO 为 `[40, 78]`。Jittor 还要求回退计数增量为零。该检查不经过网络，不覆盖真实视觉编码、跨框架逐层对比和闭环成功率。

Linux CPU 上两个后端均通过以上探测。SIMPLE 返回 50 × 36、HUMANO 返回 40 × 78 的有限动作值，两次 Jittor 运行的回退次数增量均为 0。该探测不比较两端的动作数值。

<a id="aligned-cuda"></a>

## 可选的 Jittor CUDA 数值对齐

需要复用下表中的计算方式时，在下方服务端命令的 `--` 后加入 `--aligned-cuda`，并显式指定 `--dtype bfloat16 --inference-steps 10`。使用独立的 Jittor CUDA 工作进程，每次处理一条请求。该选项只适用于 SIMPLE 的 `xmove_pick`（具身编号 7、动作空间 3）和 HUMANO 的 `basic` 套件（`humano_basic__G1WholebodyGroundBoxPickTeleop`）。默认启动方式保持不变。

| 策略 | 首组的 10 轮去噪检查 | 四组输入的最终动作 |
| --- | --- | --- |
| SIMPLE | 255/255 达标 | 4 × 50 × 36，7,200 个值完全相同 |
| HUMANO | 255/255 达标 | 4 × 40 × 78，12,480 个值完全相同 |

每个策略用发布的权重、4 组不同的合成图像、状态与初始噪声进行离线对照。首组跟踪中，每个策略有 245 项逐值相同，另 10 项 FP32 编码器输入在容差内。关闭逐层跟踪后，独立复跑了首组，再让每端分别在同一进程内连续处理另外 3 组请求，均未发生后端回退。每个后端按此顺序合并 4 份输出 NPZ 的摘要。SIMPLE 在进程内调用服务接口，HUMANO 调用策略的 `predict`。首组还通过 `--aligned-cuda` 调用实际的 `launch` 和 `_serve` 入口，将最后的网络监听替换为进程内回调，复现了相同动作。这次复跑不增加样本数。未验证网络传输和外部仿真回合。

实验脚本给两端提供相同的初始动作噪声。服务端选项本身不会固定噪声，单独设置相同种子也不能保证两端生成相同的噪声。适配复用 Jittor cuBLASLt，固定归一化的归约顺序，处理注意力掩码及 GELU 的精度，并按参考实现用 FP32 步长乘以速度。直接除以步数在第 8 轮出现了舍入差异。进程退出时丢弃该模型。无需修改 Jittor 或 OpenLambda 源码。

## SIMPLE

SIMPLE 有六个人形机器人任务，和 SimplerEnv 是两个独立基准。按 [SIMPLE 评测说明](https://github.com/LambdaHumanoid/openlambda/blob/7f7646937bd27245d56b9bc9be6b6cac6653ba1e/docs/simple_evaluation.md) 安装仿真环境、任务资源和固定版本 OpenLambda 源码。下载 [SIMPLE 权重](https://huggingface.co/lambda-humanoid/lambda0-simple-checkpoints) 中对应任务的完整子目录，保留处理器、权重及配套统计量。

在第一个终端启动模型服务。这里选择 `xmove_pick`，默认身体编号为 7、动作空间编号为 3，关闭 RTC。

```bash
CKPT=/absolute/path/lambda0-simple-checkpoints/xmove_pick
python run.py sim SIMPLE --role server --backend jittor --checkpoint "$CKPT" -- \
  --normalization "$CKPT/data_bundle/stats/psi_simple_task_03.json" \
  --inference-steps 10 --inference-seed 0 --device cuda --dtype bfloat16 \
  --port 8000 --output "$PWD/outputs/simple-server"
```

在同一主机的另一个终端调用上游 `scripts/eval_simple.py`。将 `OPENLAMBDA_ROOT` 设为 OpenLambda 提交 `7f7646937bd27245d56b9bc9be6b6cac6653ba1e` 的源码目录。模型服务可直接调用安装包中的入口，设置该变量后则使用同一提交的 `scripts/serve.py`。

```bash
export OPENLAMBDA_ROOT=/absolute/path/openlambda
export SIMPLE_PYTHON=/absolute/path/SIMPLE/.venv/bin/python
python run.py sim SIMPLE --role client -- \
  --task xmove_pick --level level-0 --host 127.0.0.1 --port 8000 \
  --data-root /absolute/path/SIMPLE/data/evals/simple-eval/G1WholebodyXMovePickTeleop-v0/level-0 \
  --num-episodes 10 --output "$PWD/outputs/simple-client"
```

## HUMANO

按 [HUMANO 说明](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/HUMANO) 准备独立的仿真环境和 `$HUMANO_ROOT/data/eval/<condition>`。以下使用 [分套件权重](https://huggingface.co/lambda-humanoid/lambda0-humano-checkpoints) 的 `basic/` 目录，需显式指定身体编号 5。换用 [联合权重](https://huggingface.co/lambda-humanoid/lambda0-humano100-100k) 时直接指向下载根目录。根据所选检查点的 `data_bundle/manifest.json` 设置数据集名称。同一策略服务下各任务须共用归一化参数和身体编号。

```bash
export HUMANO_ROOT=/absolute/path/HUMANO
export HUMANO_PYTHON="$HUMANO_ROOT/.venv/bin/python"
export EVAL_ROOT="$PWD/outputs/humano-jittor"
export LAMBDA0_CHECKPOINT=/absolute/path/lambda0-humano-checkpoints/basic
export LAMBDA0_DATASET=humano_basic__G1WholebodyGroundBoxPickTeleop
export LAMBDA0_EMBODIMENT_ID=5
python run.py sim HUMANO --role client --backend jittor -- basic id --num-episodes 1 --gpu-ids 0
```

此命令由评测器自动启动模型服务，无需另外启动。把 `id` 换为 `ood/camera` 可选择相机变化条件。默认种子为 42，默认每任务 25 回合，示例仅请求 1 回合。输出目录为 `$EVAL_ROOT/<condition>/<suite>/seed<seed>`。

如需单独调试模型服务，可以改为运行下列命令。

```bash
python run.py sim HUMANO --role server --backend jittor --checkpoint "$LAMBDA0_CHECKPOINT" -- \
  --dataset "$LAMBDA0_DATASET" --suite basic --device cuda:0 --dtype bfloat16 --port 10093
```

HUMANO 也提供 [GR00T 入口](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/HUMANO/train_files/gr00t)。在客户端命令的 `--` 前加 `--variant gr00t`，指定独立的 `STARVLA_PYTHON`、包含 `<suite>/gr00t-starvla` 的 `CHECKPOINT_ROOT` 及已授权的 `GR00T_BACKBONE_PATH`。该路径不使用 λ₀，不能用前面的探针判断其可用性。
