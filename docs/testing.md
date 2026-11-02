# 测试与验证

[English](testing.en.md) · [文档首页](index.md) · [支持范围](support.md)

## 验证基线

vLLM 0.29.0 的 85 个选定官方节点在 Jittor 与独立 PyTorch 环境中均通过，零失败、零跳过。验收绑定以下源码基线；安装版本见首页。

| 组件 | 验证提交 |
|---|---|
| Jittor 核心与兼容层 | [`10eee84`](https://github.com/Jittor/jittor/commit/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e) |
| vLLM 集成 | [`ee603d7`](https://github.com/JittorEcosystem/jittor-vllm/commit/ee603d7a49a892d9abac2beb2e057236f387d694) |

| 场景 | 用例数 | 覆盖范围 |
|---|---:|---|
| 采样参数 | 11 | 参数有效性，不是完整生成 |
| 请求输出对象 | 1 | 新增字段兼容 |
| logprob 数据结构 | 7 | 创建、追加、访问 |
| trace replay 参数 | 12 | 参数、克隆和非法输入 |
| 请求输入边界 | 24 | 输入数量与去重等边界 |
| 标量类型 | 12 | min/max 元数据 |
| 注意力后端注册 | 4 | 注册契约，不是注意力运算 |
| 输出转换与采样掩码 | 13 | 混合 CPU 数据结构与 CUDA 运算 |
| 比较计数 | 1 | CUDA 输入与字面预期结果 |

对应八个完整测试文件和第九个文件的一个节点，不能推导全部 1,468 个测试文件通过。实际设备为 Linux x86_64 / RTX 4090；两边独立执行相同断言，不代表完整中间张量数值对拍。当前节点与版本证据维护在 [执行摘要](validation.md#execution-results)，字段说明见 [support 目录说明](../support/README.md)。历史结果使用 Git 查看，不建立按日期堆积的报告。

## 三类测试

- adapter 自测：注册、版本、生命周期和安装边界。
- 官方测试：直接运行固定快照中的原件，保留 conftest 和断言。
- 真实运行：模型、服务、设备和性能分别验收，不能用导入成功代替。

## 运行

先完成[环境配置](quickstart.md)。测试记录、模型和缓存放在仓外 `$STATE` 中。候选与原生 PyTorch 使用独立环境，不共享可变 site-packages，不让参考环境继承 shim 路径。

```bash
python -m pip install -r requirements/upstream-smoke.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite host-contracts --evidence "$STATE/host.json" -- -q
python tools/run_upstream_tests.py --backend jittor --device cuda \
  --suite output-contracts --evidence "$STATE/outputs.json" -- -q
```

在参考环境将 backend 改为 `torch`。选择其他官方文件时，不传 `--suite`，而在 `--` 后传真实 `tests/...` 路径。当前执行器仅接入 CPU/CUDA；ROCm、Ascend 需要补充相应环境、设备探针和真实验收，不能仅改支持表。

执行器核对父进程 Tensor 归属、设备探针及 Jittor 回退计数，并保留收集错误与各测试阶段结果。探针不是每个测试、子进程或模型的设备证明。证据文件不可覆盖。Inductor 缓存隔离明确未实现，导入可用不代表调用可用。

自测和维护检查：

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python tools/upstream_inventory.py
python tools/support_matrix.py
```

CI 执行 host 与打包检查；当前未配置远端 GPU nightly。硬件支持以实际记录为准。

支持表将官方单测合并为一项。详细范围见[原始测试](../upstream/vllm/tests)和[验证明细](validation.md#unit-tests)，实际执行范围保留在[执行结果](validation.md#execution-results)中。

## 示例的代表配置

运行任务前选定脚本与配置：具体模型/checkpoint、输入规模、dtype、芯片、目标验收等级和容差，并使用相同配置的原生参考进行比较。选择当前硬件能跑的小模型即可；更大模型放不下，不算已选配置的运行失败。

分别记录通过、失败、阻塞和未验证的配置，以及实际命令和证据。选定配置满足对应等级即可完成该范围的验收，不要求目录内所有脚本都跑完。其他模型、精度和芯片组合继续标为未验证；支持表的“部分”覆盖标签不否定代表配置的验收结果。身份检查或仅节点断言的证据仍不能替代目标等级要求的数值/训练验证。

[验证记录](validation.md)按任务与芯片记录选定范围和实际证据。本页只说明如何复现与验收，不再维护第二份状态表。
