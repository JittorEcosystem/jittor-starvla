# 维护支持记录

[OpenLambda 节点清单](openlambda-nodes.json)列出锁定版本的全部参数组合。升级时用 `jittor_starvla.openlambda.check_files` 核对测试文件摘要，再用 `tools.run_openlambda.expected_nodes` 展开用例，联合复核清单及其摘要。离线检查会拒绝虚构的测试名称、错误的参数组合和覆盖不全却标记为整项通过的记录。

硬件检查会拒绝把 EPYC CPU 填为 CUDA 设备等明显矛盾。遇到无法识别的设备名，仍需人工核对采集报告。名称匹配本身不能证明张量实际驻留在指定设备。

[English](README.en.md) · [支持表](../docs/support.md) · [验证记录](../docs/validation.md)

只改源数据，在仓库根目录运行以下命令。生成和检查文档都可以离线完成，不需要加载模型。

```bash
python tools/support_matrix.py --update
python tools/support_matrix.py
python -m unittest discover -s tests -p "test_support*.py"
```

| 源文件 | 用途 |
|---|---|
| [tasks.json](tasks.json) | 按人工优先级排列的中英文任务名。首项固定为 `unit-tests`，任务 ID 同时用作稳定锚点。 |
| [scope.json](scope.json) | 每项的上游路径、验证范围、设备清单及 CPU 验证计划。 |
| [results.json](results.json) | 与 [compatibility.json](../compatibility.json) 绑定的当前集成包记录。未登记的组合均为未验证。 |
| [history.json](history.json) | 正式配对实验的同输入数值对齐、闭环成败和补充记录。它们不改变当前设备的整项验收状态。 |
| [rollouts.json](rollouts.json) | 四个正式批次按任务、扰动或难度拆分的统计与原报告合并摘要。生成器按分组重算回合总数、两端各自成功数和共同成功数。 |

<a id="validation-template"></a>

## 验证模板约定

遵循 [JittorEcosystem 支持矩阵规范](https://github.com/JittorEcosystem/jittor-dev-skills/blob/main/skills/jittor-ecosystem-workflow/references/support-template.md)。只编辑源数据，四份生成页由同一工具同步更新。[验收标准和复现方法](../docs/testing.md#acceptance-criteria)单独维护。

- `tasks.json` 仅保存 `zh`、`en` 两个名称，每种语言最多 80 个字符。任务 ID 与 `scope.json` 的场景一一对应，保留 `history` 和 `execution-` 前缀供生成器使用。
- `unit-tests` 首行固定。其余官方任务按常用工作流、主流扩展、规模化和专项集成的优先级手工排序。新增任务时明确选择位置，保留原有任务 ID、证据和来源覆盖。
- 同一工作流的模型、启动器和设备变体合并。链接到锁定提交中真实的目录或代表文件。集合目录、内部工具和辅助脚本不单列。本地示例单独记录，不能提升官方任务的状态。
- 支持表按上游任务排列，每行只列该任务实测的设备与结果。没有上游实测记录时显示“未验证”。设备名称链接到对应的验证记录。
- 本仓合成输入诊断在 `runs` 和对应的 `checks` 中同时标记 `diagnostic_only: true`。保留证据校验和[维护说明](../docs/development.md)，不计入上游示例。该标记只接受有配对证据的局部检查，不能隐藏失败或超差。
- 在 `history.json` 中按正式实验填入设备 `device`、配对总数 `pairs` 和同输入合格数 `aligned`。两端都完成仿真的数量单独填入 `both`。小批量实验另记动作块数 `action_chunks` 和抽查张量数 `sampled_checks`。
- 仅在相同设备有复核过的同输入回归结果且抽查通过时，支持表才引用正式实验的对齐回合数。抽查失败优先显示问题。验证页保留正式实验结果，并单列整理后回归的设备记录和局限。数值对齐不改变整项设备验收状态。

## 登记抽测与问题

在 `results.json` 的 `checks` 下按任务 ID 填写设备、结论、中英文摘要与检查范围。用 `passed` 表示所述检查通过，`mismatch` 表示已比较且超差，`error` 表示运行中断。提交适配器与范围摘要、原报告摘要列表。多份文件的合并摘要按记录顺序拼接各文件的十六进制 SHA-256，每行以 LF 结束，再计算一次 SHA-256。

抽测文字和设备验收独立。只有通过设备复核的同输入比较才能填 `points`（检查点总数）与 `exact`（完全一致数）。`runs` 中可用 `selection` 标明实际通过的范围。RoboScope 的 CPU 接口子集来自单测清单，设备策略调用须另查真实响应。

## 记录一次设备验证

1. 在隔离环境安装当前锁定的源码和集成包，记录实际硬件、上游测试节点或示例、设备驻留、回退计数和退出结果。原始产物保留在仓外。新版本或新配置须重新验证。
2. 复核后在 `results.json` 的 `runs` 中以唯一小写 ID 登记，当前每项每设备最多一份。填入 `case`、`device`、`status`、本次实测的 `pins` 和 `scope_sha256`。后者由 `tools.support_matrix.case_hash` 对对应的 `scope.cases[case]` 计算。工具不会从安装成功或早期实验自动推断状态。
3. `verified` 与 `partial` 需要 `engine` 为 `jittor`、具体 `hardware`、非空 `passed_nodes`、原始证据摘要 `raw_sha256`。仅当 `setup_ok`、`teardown_ok`、`device_resident`、`reviewed` 全为真，且 `failed`、`skipped`、`xfail`、`collection_errors`、`fallback_delta` 全为零时才接受。失败记录应保留在问题跟踪中，不能只删去失败节点再报告全量通过。
4. 只有完整覆盖所列范围时才填 `full_scope: true` 和 `verified`。覆盖子集用 `full_scope: false` 和 `partial`。外部条件阻塞用 `blocked`，设备确实不适用才用 `n/a`。后三种均须填写中英文 `limitations`，注明缺口或解除条件。
5. 重新生成并检查四个页面，复核来源、任务、设备和结果。工具只核对记录一致性，原始证据须人工复核。官方场景能运行不代表数值、梯度或训练轨迹一致。跨框架对照须另用同设备的独立原生 PyTorch 环境。

### 历史记录的复核范围

固定版 StarVLA 通过 `framework.module` 选择 QwenOFT 和 QwenPI。原 OFT 入口直接调用的类与注册表选中的类相同。在 RTX 4090 上，精简后的加载器通过 LIBERO 单帧的 60 个块输出和 56 个动作值对比。VLA-Arena 和 SimplerEnv 各用一个输入验证了等效的模块选择方式。其他任务沿用此前记录，本次抽测不增加仿真回合数。

精简后的 QwenPI 冻结主干训练入口在两端均完成两步并保存权重。此项仅检查运行流程，10 步数值记录仍对应原先实测的训练代码和输入。

OpenLambda 的测试收集逻辑已移到测试启动器。与短训入口合并后在 CPU 上重跑，PyTorch 和 Jittor 各通过上游根目录 64 项和 OpenLambda 35 项，Jittor 的回退计数均未增加。这次迁移不影响模型前向和训练路径，保留原 GPU 记录。

QwenPI 的双卡路径使用 DeepSpeed 的跨分片梯度范数，单卡保留原来的计算方式。新增的 `train-vlm` 入口单独加载模型适配。单卡 QwenPI 10 步、VLM 和 QwenOFT 联合训练各 20 步的历史记录保留原始摘要和范围。新入口的短训、双卡及权重重载分别记录，不计入这些步数。

`matches_adapter` 仅在当前包摘要与复核时相同，且历史摘要、设备和任务三者都在核准范围内时接受历史记录。适配包发生变化后，须重新复核受影响的用例。保留原始结果摘要。

单独的 20 步扩测未通过，见[问题记录](../docs/development.md#qwenpi-ten-step)。该报告不计入 10 步通过记录。`compatibility.json` 中的 `validation` 表示整库覆盖情况。各设备的实测结论仅限于[支持表](../docs/support.md)中对应项目。

## 测试套件与验收

[场景模板](case.template.json)用于整理模型、输入、精度、设备及验收条件。[套件清单](upstream-suites.json)只选择固定提交的原始测试。`--suite all` 执行全量，`--suite model-tools` 仅执行模型工具测试。运行器隔离启动器相关变量，防止外层 `CKPT` 干扰上游缺少参数的用例。

`python tools/review_evidence.py REPORT.json --hardware "CPU 型号"` 对照真实设备名、适配器摘要、Jittor 张量类型探针、兼容层来源、回退计数和每项测试的三个阶段。工具仅输出待审核候选。人工核对两端原始报告后，才可将 `reviewed` 置为 `true` 并更新 [results.json](results.json)。切换后端代码、版本或验收范围后重新测试。

OpenLambda 小模型测试的 CPU 记录单独核对 35 个测试节点。用 `tools.support_matrix.openlambda_launchers()` 取得启动器与适配文件的 SHA-256，逐一核对实际运行的文件后写入 `launcher_sha256`。后续修改这些文件须重新验证，或移除已过期的记录。
