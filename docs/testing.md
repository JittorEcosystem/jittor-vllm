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

<a id="acceptance-criteria"></a>

## 什么才算验证通过？

“未验证”表示缺少与功能、版本、模型/输入、dtype、芯片及所需验收深度匹配的证据：可能未运行、仅有 host 测试、数值覆盖不足，或旧证据需要重验。它不等于“未支持”。运行不报错最多证明 L1。

| 深度 | 通过标准 |
|---|---|
| Host 契约 | 工具、注册和受控 fixture 的断言通过，不授予模型或设备支持。 |
| L1：可运行 | 真实官方 API 在实际设备完成指定工作负载，并检查输出、shape、dtype；仅导入或收集不足。 |
| L2：数值一致 | 与独立原生 PyTorch 对拍：相同上游版本、checkpoint、全部参数/buffer、输入、seed、dtype 和设备。比较前向输出/logits/loss；声明可微或训练能力时，还需比较所有相关输入梯度与参数梯度。 |
| L3：可训练 | 在 L2 上增加多步优化，比较 loss、参数和优化器状态轨迹；声称支持保存/恢复时还需检查 checkpoint。仅 loss 下降不够。 |
| L4：性能验收 | 先满足正确性；在真实尺寸、batch 和相同配置下，对指定基线比较同步、预热后的延迟/吞吐及峰值显存，事先声明达标阈值。仅记录耗时不算性能达标。 |

数值“一致”使用事先声明的 dtype/工作负载对应 atol、rtol 和误差统计，同时检查缺失梯度（None 与零梯度）、NaN/Inf 分布及有限值；默认不要求逐位相同。离散输出、mask、shape 等另作精确断言。纯推理或不可微功能可说明原因后将反向标为不适用，不能因此声称反向已支持。vLLM 按场景比较 logits/logprobs、缓存和状态转换；只看生成文本相同不够。

每一级都必须确认真实设备执行、无静默 fallback，不把设备验证放到最后才做。CPU 对原生 CPU；每种加速卡对同一硬件上的原生后端。父进程探针不能证明 worker 或每个测试节点的放置；CUDA、ROCm、Ascend 独立验收，声称多卡时还需注明拓扑。

新增支持前，应明确目标等级、测试节点、模型/输入尺寸、dtype、容差、硬件、版本/源码身份和限制。数值推理通常需 L2，训练需 L3，性能声明另需 L4。这是验收要求，不表示相应 harness 已实现或已执行。

| 页面状态 | 含义 |
|---|---|
| 通过 / supported / bounded_pass | 仅记录的断言在记录硬件上通过。旧行不自动升级为 L2、L3 或完整模型支持，需查看原证据与限制。 |
| 部分 | 仅明确列出的子集通过，需列出剩余缺口。 |
| 未验证 | 缺少所需组合或深度的充分证据。 |
| 未支持 | 已确认缺少能力，需有原因或复现。 |
| 阻塞 / 运行失败 | 单独记录环境前置或失败断言，均不能计为通过。 |
| 不适用 | 该检查不适用于所声明功能，需解释原因；不算通过。 |
