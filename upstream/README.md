# 固定上游测试 / Pinned upstream tests

本目录只保存测试、配置和示例原件。以下两次上游提交分别保留来源链接，完整历史见 StarVLA。

This directory holds selected upstream originals. Follow each commit for authorship and history.

- [快照提交 / Snapshot · db52b2a](https://github.com/starVLA/starVLA/commit/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733)
- [直接父提交 / Parent · eb45118](https://github.com/starVLA/starVLA/commit/eb4511803ed87c3f85b3791160d3005e6c0d9c2b)

[starVLA/](starVLA/) 保存 StarVLA 1.0.1 在 [db52b2ae](https://github.com/starVLA/starVLA/tree/db52b2aeb2e2732f90e7a52cb30587a6ebdc7733) 的 50 份原件，包括完整 `tests/`、[原许可证](starVLA/LICENSE)、根配置、依赖清单、评测协议、各示例的说明和测试引用的三个示例文件。[lock.json](lock.json) 记录每份原件的 SHA-256。[catalog.json](catalog.json) 静态列出 12 个文件中的 64 个测试、16 个仿真基准以及 14 个其他示例。目录条目初始状态均为未验证。

The 50 original files include every upstream test, the original license, root metadata, requirements, the evaluation protocol, representative example documentation and three example files referenced by the tests. The SHA-256 inventory covers the original Git blobs. The discovery index identifies 64 cases in twelve files, 16 simulation benchmarks and 14 other examples. Discovery alone supplies no acceptance evidence.

## 核验 / Verification

在项目根目录执行。首条命令仅使用本地快照和 Python 标准库。第二条还检查完整源码的提交、工作区和 Git 原始字节。可通过 `--export NEW_DIRECTORY` 在新目录重建快照，不会覆盖现有目录。

Run from the project root. The first command works offline with the Python standard library. The second additionally checks the full checkout's revision, tracked changes and original Git bytes. Append `--export NEW_DIRECTORY` to recreate a snapshot in a fresh directory.

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --source .sources/starVLA
```

## 运行 / Execution

分别在已配置的 PyTorch 和 Jittor 环境执行对应命令。每次启动一个新 Python 进程。使用 Linux 与 Bash。执行器直接运行快照测试，工作目录和模块来自固定提交的独立完整源码。默认查找 `STARVLA_DIR` 或项目根目录的 `.sources/starVLA`，可用 `--source PATH` 指定。Jittor 环境要求从固定 Git 源码以 editable 方式安装 Jittor、compat 和本适配包。

Use separate prepared native PyTorch and Jittor environments on Linux with Bash. Start a fresh Python process per command. The original snapshot tests run against a separate, clean full checkout. Resolve it with `--source PATH`, `STARVLA_DIR` or `.sources/starVLA` in that order. The Jittor path requires editable installations of the pinned Jittor and compat sources and this integration package.

```bash
python tools/run_upstream_tests.py --backend pytorch
python tools/run_upstream_tests.py --backend jittor
```

默认 JSON 报告保存在 `.runtime/upstream-tests/`。可用 `--report PATH` 指定新文件，或用 `-k EXPRESSION` 选取部分用例。仅在所有预期节点均收集并通过准备、执行与清理时，`full_suite_passed` 才为真。后端探针只检查主进程。该结果不验证逐层数值、子进程算子归属、GPU 性能或完整仿真。

JSON reports default to `.runtime/upstream-tests/`. Use `--report PATH` for a new file or `-k EXPRESSION` for focused runs. A full pass requires all expected nodes to pass setup, call and teardown. The backend probe covers the parent process. The suite does not establish per-layer parity, worker operator ownership, GPU performance or end-to-end simulation success.
