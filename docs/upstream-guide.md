# StarVLA 任务与上游教程

[中文](upstream-guide.md) · [English](upstream-guide.en.md) · [文档目录](index.md) · [安装](quickstart.md) · [测试](testing.md) · [支持范围](support.md) · [验证记录](validation.md)

本页使用 [StarVLA 1.0.1](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/README.md) 的固定提交 `db52b2ae`。以下命令在 Linux 仓库根目录执行，使用 Bash 和 Python 3.10。推理和训练需要支持 BF16 的 NVIDIA GPU。

## 1. 准备源码和环境

首次运行 `checkout.py` 会把完整源码放入 `.sources/starVLA`。已有该提交的干净 Git 工作区时，先把 `STARVLA_DIR` 设为它的绝对路径。启动器会验证已有目录。[upstream/](../upstream/README.md) 仅含测试和文档等原件。

```bash
python tools/checkout.py
python tools/upstream_inventory.py --source "${STARVLA_DIR:-$PWD/.sources/starVLA}"
bash tools/setup_env.sh jittor
python run.py tests --backend jittor
```

最后一条在 CPU 上运行 64 项上游单元测试。只想看仓库内容可直接运行 `python tools/upstream_inventory.py`。需要原生 PyTorch 时单独执行 `bash tools/setup_env.sh pytorch`，再将模型命令的 `--backend` 换为 `pytorch`。`run.py` 会优先使用对应的本地虚拟环境。

## 2. 用两张图片预测动作

先预览，再下载约 9.8 GB 的 LIBERO 4-in-1 策略和底座处理器文件。已有文件时把 `--download` 换成 `--verify`。两个后端可共用同一组文件。

```bash
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1 --base --assets-only \
  --directory "$PWD/models/Qwen3-VL-4B-Instruct" --download
python run.py weights --benchmark LIBERO --variant qwen3_oft_4in1 \
  --directory "$PWD/models/Qwen3-VL-OFT-LIBERO-4in1" --download
python run.py predict --backend jittor --output outputs/jittor-actions.json
```

默认使用 [示例双相机图片](../examples/libero/) 和英文指令，无需仿真器。JSON 中的 `actions` 为 8 步，每步含 6 个连续控制量和 1 个夹爪值。换图时同时传 `--primary`、`--wrist`、`--instruction`。输出文件名需未被使用。保留策略目录中的 `config.yaml`、`dataset_statistics.json` 和 `checkpoints/` 结构。

## 3. 选择仿真基准

Robotwin、DOMINO、EvoDexBench、RoboDojo 和 VLN-CE 的完整评测依赖外部客户端。`sim --list` 可查对应入口。请按任务另行安装评测器、准备仿真资源。

SIMPLE 与 HUMANO 使用独立的 OpenLambda 解释器，环境和命令见 [Lambda0 策略与评测器](lambda-sim.md)。

```bash
python run.py sim --list
python run.py sim LIBERO --check
```

`--check` 核对入口、Python 语法和计划计数，不启动模拟器。点击名称查看固定版本的安装说明。`weights --variant` 为权重候选，完整列表见[模型清单](../configs/models.json)。下载模型不会安装仿真器或获取受限数据。实际验证范围见[记录](validation.md)。

| 基准与官方说明 | `weights --variant` | 任务与额外要求 |
|---|---|---|
| [LIBERO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/README.md) | `qwen3_oft_4in1` | 四套标准任务，以下提供单回合命令 |
| [LIBERO-plus](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO-plus/README.md) | `qwen3_oft_4in1` | 鲁棒性评测，默认可复用 LIBERO 策略 |
| [VLA-Arena](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/VLA-Arena/README.md) | `qwen3_oft` | 场景泛化，需独立策略和统计文件 |
| [MetaWorld](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/MetaWorld/README.md) | `la_finetune` | MT50，服务端使用 `--mt50-vlm` 与 Qwen2.5-VL-3B |
| [SimplerEnv](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SimplerEnv/README.md) | `qwen3_oft` | 实物场景仿真，请求选 `oxe_bridge` 或 `oxe_rt1` |
| [Robocasa_tabletop](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Robocasa_tabletop/README.md) | `qwen3_oft` | 桌面操作，需 RoboCasa 物体与场景 |
| [Robotwin](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Robotwin/README.md) | `qwen3_oft` | 双臂任务，由外部 RoboTwin 评测器执行 |
| [DOMINO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/DOMINO/README.md) | `vlact_oft` | 动态物体，需 Action 词表底座和外部评测器 |
| [calvin](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/calvin/README.md) | `gr00t_d_d_30000` | D 场景的连续语言指令 |
| [Robocasa_365](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Robocasa_365/README.md) | `qwenpi_seen34_50k` | 厨房任务，示例选第三方 seen-34 的 50k 检查点 |
| [Behavior](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/Behavior/README.md) | `qwendual_taskall` | 服务端另传 `--dino` 源码目录，客户端需 OmniGibson 及授权资产 |
| [VLN-CE](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/VLN-CE/README.md) | `qwen3vl_navigation` | 传完整模型目录，另需外部导航评测器与 Matterport3D |
| [RoboDojo](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/RoboDojo/README.md) | `oft` | 完整流程依赖外部 XPolicyLab 与 Isaac Sim |
| [EvoDexBench](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/EvoDexBench/README.md) | `qwenoft-single` | 灵巧手，双手用 `qwenoft-dual`，外部评测依赖 PartNet-Mobility |
| [SIMPLE](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SIMPLE/README.md) | [手动准备](lambda-sim.md) · `xmove_pick` | OpenLambda 客户端，按任务选择权重和场景 |
| [HUMANO](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/HUMANO/README.md) | [手动准备](lambda-sim.md) · `basic` | 外部 HUMANO 套件，需要匹配的数据与仿真环境 |

### LIBERO Goal 单回合示例

在终端一使用第 2 节的模型启动服务。只有模型端需要选择后端。独立的 `--` 将启动器选项与上游程序参数分开。

```bash
python run.py sim LIBERO --role server --backend jittor \
  --oft-vlm "$PWD/models/Qwen3-VL-4B-Instruct" -- \
  --ckpt_path "$PWD/models/Qwen3-VL-OFT-LIBERO-4in1/checkpoints/steps_50000_pytorch_model.pt" \
  --port 10093 --use_bf16
```

在同机终端二进入仓库根目录，激活按照 [LIBERO 教程](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/README.md) 准备的仿真环境。若自定义了 `STARVLA_DIR`，两个终端需设置相同路径。

```bash
python run.py sim LIBERO --role client -- \
  --args.host 127.0.0.1 --args.port 10093 \
  --args.task-suite-name libero_goal --args.max-tasks 1 --args.num-trials-per-task 1 \
  --args.video-out-path "$PWD/outputs/libero"
```

评测全部 2,000 回合时，去掉 `--args.max-tasks 1`，将每任务回合数设为 50，分别运行 `libero_goal`、`libero_spatial`、`libero_object`、`libero_10` 四套。其他基准须按各自的[评测协议](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/eval_protocol.md)和相机、状态、动作归一化配置启动。

## 4. QwenPI 动作头训练

准备独立训练环境、Qwen3.5-0.8B 和 LeRobot 数据。短训只下载 Goal。长训需要将数组改成 `subsets=(goal spatial object 10)` 再执行循环。`--dataset-root` 指向四个子集共同的父目录。

```bash
backend=jittor
bash tools/setup_env.sh "$backend" --train
source ".venv-$backend-train/bin/activate"
model="$PWD/models/Qwen3.5-0.8B"
data="$PWD/datasets/LEROBOT_LIBERO_DATA"
star="${STARVLA_DIR:-$PWD/.sources/starVLA}"
hf download Qwen/Qwen3.5-0.8B --local-dir "$model"
subsets=(goal)
for name in "${subsets[@]}"; do
  subset="libero_${name}_no_noops_1.0.0_lerobot"
  hf download "IPEC-COMMUNITY/$subset" --repo-type dataset --local-dir "$data/$subset"
  cp -n "$star/examples/simBenchmarks/LIBERO/train_files/modality.json" "$data/$subset/meta/"
done
```

以下两条命令预览独立计划。获得 GPU 后，选择一条，去掉 `--dry-run` 并指定空目录或新目录。

```bash
python run.py train --backend "$backend" --model "$model" --dataset-root "$data" \
  --data-mix libero_goal --steps 10 --logging-frequency 1 --eval-interval 100 \
  --save-interval 10000 --output "$PWD/runs/$backend-10steps" --dry-run
python run.py train --backend "$backend" --model "$model" --dataset-root "$data" \
  --data-mix libero_all --steps 80000 --logging-frequency 100 --eval-interval 100 \
  --save-interval 10000 --output "$PWD/runs/$backend-80000steps" --dry-run
```

以上命令默认单卡、BF16、ZeRO-2、每卡批量 1，冻结视觉语言主干。[10 步短训](validation.md#qwenpi-training)用于检查前向、反向、更新和最终保存。第 1 步学习率为 0，后 9 步更新权重。另一次 [20 步对照](development.md#qwenpi-ten-step)未通过，长训命令只用于配置预览。也可用 `--steps 2` 做更短的检查。长训沿用[上游启动脚本](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh)的步数，原脚本每卡批量为 16，冻结列表为空。训练内动作评估使用训练数据，仿真成功率需另测。

**同机双卡与权重重载。** 确认 `CUDA_VISIBLE_DEVICES` 仅包含已分配的两张卡。只启动一个父进程，入口会调用所选框架的分布式启动器。第一条训练命令在第 2 步评估并保存权重，训练到第 3 步。第二条从第 2 步重载，在新目录中只执行第 3 步。

```bash
pair=(--backend "$backend" --model "$model" --dataset-root "$data" --gpus 2
      --steps 3 --eval-interval 2 --save-interval 2)
out="$PWD/runs/$backend-pair"
python run.py train "${pair[@]}" --output "$out"
python run.py train "${pair[@]}" --output "$out-restart" \
  --resume-from "$out/checkpoints/steps_2_pytorch_model.pt"
```

单卡也可用 `--resume-from`。只加载同一后端生成且可信的 `steps_N_pytorch_model.pt`，目标总步数 `--steps` 必须大于 N。上游训练器恢复模型权重、步数和学习率进度。优化器状态、随机数状态和数据迭代位置会重新初始化。

[上游训练配置](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml) · [训练器](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/starVLA/training/train_starvla.py) · [全部示例目录](../upstream/catalog.json)

## 5. 视觉语言与联合训练

`train-vlm` 使用[快速开始](quickstart.md)的默认环境（Transformers 4.57.0，安装时省略 `--train`），仅更新 Qwen3-VL 语言模型末端的 RMSNorm 权重。联合训练还更新动作头输出层的权重和偏置。按任务准备以下本地文件。

| `--task` | `--model` | `--checkpoint` |
|---|---|---|
| `vlm` | Qwen3-VL-4B-Instruct-Action 配置和处理器 | DOMINO 的 `steps_100000_pytorch_model.pt` |
| `oft` | 第 2 节的 Qwen3-VL-4B-Instruct 配置和处理器 | 第 2 节 LIBERO OFT 的 `steps_50000_pytorch_model.pt` |
| `gr00t` | Qwen3-VL-4B-Instruct 完整 Hugging Face 目录，含权重 | 与[上游配置](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml)匹配的完整动作头初始权重 `.safetensors`，键名不带 `action_model.` 前缀 |

在仓库根目录创建 `data.jsonl`，每行一个样本。图片路径相对于该文件所在目录。以下单行可搭配仓库样例图运行 `vlm`。

```json
{"image":"examples/libero/primary.png","question":"What is the robot instructed to do?","answer":"Pick up the chocolate pudding and place it in the basket."}
```

`oft` 和 `gr00t` 还需在同一行加入 `primary` 和 `wrist` 两张图片的路径、文本指令 `instruction` 及动作标签 `action`（8 行 × 7 列的有限数值数组，直接作为训练目标）。

```bash
backend=jittor
model="$PWD/models/Qwen3-VL-4B-Instruct-Action"
policy="$PWD/models/VLAct_Qwen3OFT_Domino_Finetune"
python run.py weights --benchmark DOMINO --variant vlact_oft --base --assets-only --directory "$model" --download
python run.py weights --benchmark DOMINO --variant vlact_oft --directory "$policy" --download
python run.py train-vlm --backend "$backend" --task vlm --model "$model" \
  --checkpoint "$policy/checkpoints/steps_100000_pytorch_model.pt" \
  --data data.jsonl --output "$PWD/runs/$backend-vlm" --gpus 1 \
  --steps 3 --eval-interval 2 --save-interval 2
```

使用 PyTorch 时将 `backend` 设为 `pytorch`。双卡按第 4 节分配设备，改用 `--gpus 2` 并提供至少两行样本。各进程按行号交替取样，循环使用各自的样本，每卡每步训练一条。`--eval-interval` 仅在联合训练中触发动作评估，主进程会从训练数据中额外取样。

输出目录须为新目录或空目录。`checkpoints/steps_2_model.safetensors` 和 `final_model/model.safetensors` 只保存可训练参数。新一轮训练保留原始 `--checkpoint`，用 `--weights` 指定同一任务的任一保存文件作为初始值。步数和优化器状态从头开始。

## 6. 加载 Franka 单臂与双臂客户端

[上游 Franka 示例](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/realRobots/Franka/eval_files) 以 `websocketclient` 为模块名导入客户端。下列命令只为当前进程提供这个名称，指向同一份 StarVLA 源码中的 `WebsocketClientPolicy`。客户端与模型后端无关，可以配合 PyTorch 或 Jittor 策略服务。

```bash
export STARVLA_DIR="${STARVLA_DIR:-$PWD/.sources/starVLA}"
PYTHONPATH="$PWD/jittor_starvla/franka_client:$PWD:$STARVLA_DIR" .venv-jittor/bin/python - <<'PY'
import os
from pathlib import Path
import runpy
import numpy as np

folder = Path(os.environ["STARVLA_DIR"]) / "examples/realRobots/Franka/eval_files"
for mode in ("single", "dual"):
    api = runpy.run_path(str(folder / f"inference_{mode}_example.py"))
    images = [np.zeros((224, 224, 3), dtype=np.uint8)]
    request = api["build_request"](images, "Pick up the cup")
    print(mode, request["examples"][0]["lang"])
PY
```

这段代码只在本机构造请求。接入策略服务时，使用示例中的 `parse_response` 和 `unnormalize_actions` 处理返回值，并使用训练时保存的归一化统计。单臂动作有 7 维，双臂有 14 维。上游相机与机器人控制代码是占位示例，加载客户端不代表已完成模型训练或实机验证。
