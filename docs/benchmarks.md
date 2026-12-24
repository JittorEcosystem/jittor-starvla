# 推理测速与评测汇总

[中文](benchmarks.md) · [English](benchmarks.en.md) · [文档目录](index.md) · [安装](quickstart.md) · [验证记录](validation.md)

从仓库根目录执行。以下命令说明如何采集新结果。测速需要已配置的对应模型环境、固定版本源码和支持 BF16 的 NVIDIA GPU。追加 `--dry-run` 仅预览，不加载权重。输出路径必须是新文件。

## RoboChallenge Table30v2

默认执行上游 [local_self_test.py](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/realRobots/RoboChallenge_table30v2/eval_files/local_self_test.py)。脚本仅生成模拟相机图像和零关节状态，不连接真实机器人，不启动网络服务。准备该任务的本地策略文件、训练配置和 `dataset_statistics.json`，确保配置引用的底座可离线加载。LIBERO 策略的动作维度不匹配。

```bash
ckpt="$PWD/models/RoboChallenge/checkpoints/steps_100_pytorch_model.pt"
python run.py benchmark --backend jittor --checkpoint "$ckpt" \
  --robot-tag ur5 --prompt "shred the paper" --seed 0 \
  --n-warmup 1 --n-runs 5 --output outputs/rc-jittor.json
```

模仿另一台机械臂时使用 `--robot-tag arx5` 和匹配的策略。启动器临时纠正该提交中示例由 `simBenchmarks` 移到 `realRobots` 后遗留的导入路径。`--seed` 只固定输入图像。保留上游 `time.time()` 对 `run_policy` 的逐次计时，包含 PNG 解码、状态归一化、推理与动作反归一化。默认返回 8 × 8 动作。

<a id="ur5-qwen35"></a>

### UR5 固定权重对照

使用 [Travor278 的 100 步碎纸策略](https://huggingface.co/Travor278/starvla-qwen35-08b-shred-scrap-paper-100step/tree/a5e3af48a61f50d1f969d71cbb0de9120a697ee6) 和 Transformers 5.3.0。将训练配置中的底座指向已准备的本地 Qwen3.5-0.8B 目录，保留配套的统计文件。`--ur5-qwen35` 会先检查权重摘要，只接受默认指令、种子 0 和 8 步 UR5 输出。两个环境使用相同的 cuBLAS 库与 [CUDA 设置](testing.md#acceptance-criteria)。

```bash
ckpt="$PWD/models/RoboChallenge/checkpoints/steps_100.safetensors"
for backend in pytorch jittor; do
  python run.py benchmark --backend "$backend" --checkpoint "$ckpt" --ur5-qwen35 \
    --n-warmup 1 --n-runs 3 --output "outputs/ur5-$backend.json"
done
python - <<'PY'
import json
from pathlib import Path
pt, jt = [json.loads(Path(f"outputs/ur5-{b}.json").read_bytes()) for b in ("pytorch", "jittor")]
assert jt["fallback_delta"] == 0
assert len(pt["action_sha256"]) == 3 and pt["action_sha256"] == jt["action_sha256"]
print("UR5 3/3")
PY
```

Jittor 在 CPU 执行抗锯齿双三次缩放。217 个语言输入 token 补齐为四块，每块 64 个 token，分块累加复用已有的三块实现。动作头以 FP32 执行有序归一化与线性计算。适配只作用于本次离线自测。每次输出按小端 FP32 计算 SHA-256，预热不计入三次正式结果。该模式计时包含动作检查，三个请求使用同一份观测。[结果与范围](validation.md#robochallenge)

## LIBERO 双图推理

按[运行指南](upstream-guide.md)准备 4-in-1 策略与处理器。下面的常驻模型使用 [predict](../tools/predict.py) 的示例图和指令。每次从 `predict_action` 调用前计时至结果转成主机端列表，包含 8 × 7 的动作块，不包含模型加载、图片文件读取或仿真。

```bash
for backend in pytorch jittor; do
  python run.py benchmark --task LIBERO --backend "$backend" \
    --n-warmup 2 --n-runs 20 --output "outputs/libero-$backend.json"
done
```

两种测速都排除预热，JSON 包含单次耗时、平均值、中位数及最近秩 P95，单位为毫秒。比较后端时保持任务、设备、驱动、模型、输入及预热次数一致。两种任务的计时范围不同。网络往返延迟需另在客户端计时，动作延迟也不能换算为任务成功率。

### 含加载的总耗时

可选用 Linux 上的 GNU time 记录单个新进程用时，单位为秒。首次编译单列，重复测量时使用新目录。

```bash
out=$(mktemp -d)
for backend in pytorch jittor; do
  for i in 1 2 3 4 5; do
    /usr/bin/time -f '%e' -o "$out/$backend-$i.time" \
      python run.py predict --backend "$backend" > "$out/$backend-$i.json"
  done
done
echo "$out"
```

## 汇总已有结果

只处理本地文件，不启动模型或仿真。指定新的输出文件，放在输入与上游源码目录之外。原始日志和既有报告都会保留。

```bash
python run.py aggregate LIBERO-plus --input runs/plus --output outputs/plus.json
python run.py aggregate LIBERO-plus --input runs/parallel --parallel --output outputs/parallel.json
python run.py aggregate SimplerEnv --input runs/bridge --output outputs/bridge.json
```

- **LIBERO-plus** 在临时副本运行[官方汇总脚本](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO-plus/eval_files/aggregate_results.py)。普通输入目录包含 `libero_10.json`、`libero_goal.json`、`libero_object.json`、`libero_spatial.json`。[并行模式](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/LIBERO-plus/eval_files/parallel_eval/aggregate_results.py)从 `logs/<suite>/*.json` 读取四套分片。两者都按成功数和总次数合计。
- **SimplerEnv WidowX** 从 `checkpoints/` 或直接指定的目录读取 `steps_*_pytorch_model_infer_*-v0.log.runN`。每个文件须包含一个 `Average success`。在已安装 pandas、matplotlib 的环境下运行[官方脚本](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SimplerEnv/eval_files/auto_eval_scripts/auto_collect_results/plot_widowx_results.py)，先按步数和任务对多次运行取平均，再对有记录的任务等权平均。结果以 JSON 返回。
- **SimplerEnv JSON** 也可以传[官方评测器](https://github.com/starVLA/starVLA/blob/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733/examples/simBenchmarks/SimplerEnv/eval_files/start_simpler_env.py)的 `--results-file` 输出或单独存放这些 JSON 的目录。此路径按回合数加权，核对逐回合标记和总数。请只放同一策略和检查点的非重复记录，避免和日志混放。
