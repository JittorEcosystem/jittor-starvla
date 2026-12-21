# 常用任务测速

[English](benchmarks.en.md) · [文档首页](index.md)

按[运行示例](upstream-guide.md)准备两个后端及同一套 LIBERO 权重。使用相同 GPU、图像、指令与精度，记录驱动、代码提交和权重版本。以下为复测方法，当前版本尚无可发布的测速结果。

## 单次动作预测

在安装 GNU time 的 Linux 主机上使用空的输出目录。每个进程预测一个 8 × 7 的动作块。

```bash
mkdir -p outputs
for backend in pytorch jittor; do
  for i in 1 2 3 4 5; do
    /usr/bin/time -f '%e' -o "outputs/$backend-$i.time" \
      python run.py predict --backend "$backend" > "outputs/$backend-$i.json"
  done
done
```

`.time` 记录从启动进程到输出 JSON 的总秒数，包含模型加载。首轮可能还包含 Jittor 编译，单独记录。其余四轮可列出中位数与范围。保留动作文件以检查输出有限且形状相同。重复执行前请使用新的输出目录。

## 常驻模型与仿真

| 指标 | 采集方式 |
|---|---|
| 单请求延迟 | 使用[模型服务](upstream-guide.md)，预热后从客户端发送固定观测到收到完整动作块计时。注明请求数和并发数，报告中位数及 P95。 |
| 吞吐 | 完成的动作块数除以持续请求的总秒数。记录动作块长度与实际执行步数。 |
| 仿真成功率 | 固定任务、初态、种子和步数上限，分别记录两端成功数、共同成功数、超时与运行错误。 |

加载耗时、动作响应时间和完整回合耗时分开统计。逐层对照另行采集，避免额外同步影响测速。
