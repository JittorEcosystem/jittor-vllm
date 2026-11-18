# 测试与验证

[English](testing.en.md) · [文档首页](index.md) · [支持范围](support.md)

## 部署验收与 CPU 回归

公开支持表面向 CUDA、ROCm 和 Ascend。CPU 契约与数值回归用于内部检查，已有 CPU 结果保留在[验证记录](validation.md)，仅在有配置或结果时显示 CPU 项。每个示例可直接在目标加速卡上验收，无需先完成该示例的 CPU 验收；仍须与同设备的独立原生后端对拍，检查相关数值、梯度及零回退。

## 图模式数值回归

`tools/validate_graph_generation.py` 在真实 CUDA 上运行本地 Qwen3 FP32 检查点，覆盖相同形状更换 prompt、混合长度、batch 8/4/1 和返回旧形状。保存 8 个场景、56 份完整词表 logits；按请求序号和序列状态对齐，逐元素检查 `atol=1e-4, rtol=1e-5`、非有限值和完整生成 token。Jittor 端必须实际进入 prefill、decode CUDA 图重放且零 fallback。

先在独立原生 PyTorch 环境收集参考，再用已配置的 Jittor 环境运行测试。`MODEL_DIR` 必须指向同一份本地权重，`STATE` 指向仓库外的新目录；两侧使用不同的编译缓存。原生环境清除 shim，验证工具也会检查原生扩展身份。两侧数值对照均设置 `TRITON_F32_DEFAULT=ieee`；性能对照仍使用原生默认精度与 FULL CUDA Graph，另行预热和交替测速，不使用 logits 观测进程计时。

```bash
env -u JITTOR_TORCH_SHIM -u PYTHONPATH VLLM_PLUGINS='' \
  TRITON_F32_DEFAULT=ieee "$NATIVE_PYTHON" tools/validate_graph_generation.py \
  --backend torch --model "$MODEL_DIR" --output "$STATE/reference.json"

export JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=1
export JITTOR_VLLM_NATIVE_METADATA_ANY=1 JITTOR_VLLM_ATTN_KEY_WARPS=0
export JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1 JITTOR_VLLM_PREFILL_REPLAY=1
export JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=1
export VLLM_MOE_SKIP_PADDING=0 TRITON_F32_DEFAULT=ieee
export JITTOR_SOURCE_ROOT JITTOR_VLLM_ADAPTER_ROOT
JITTOR_VLLM_TEST_MODEL="$MODEL_DIR" \
JITTOR_VLLM_GRAPH_REFERENCE="$STATE/reference.json" \
JITTOR_VLLM_GRAPH_OUTPUT="$STATE/candidate.json" \
python -m pytest --adapter-suite runtime -q \
  tests/test_graph_generation.py::test_prefill_and_decode_match_native_full_logits
```

`JITTOR_SOURCE_ROOT` 与 `JITTOR_VLLM_ADAPTER_ROOT` 指向实际运行的源码 checkout，用于记录提交身份。其余引擎与解码开关按[开发说明](development.md)配置。这是集成仓库的回归测试，未声明执行了官方示例原件；也不代表其他模型、精度、芯片或服务并发已经验收。


## BF16 工作负载的图回归

用[负载工具](benchmarks.md)在独立原生 Torch 环境收集四份未插桩的记录，分别命名为 `chat.json`、`agent.json`、`long-answer.json` 和 `mixed.json`。两边固定本地模型、vLLM 版本和 KV 容量。CUDA 回归按记录固定生成历史，逐元素比较 Jittor eager 与图重放选定位置的全词表 logits。四项均须实际重放解码图，聊天和长回答还须实际重放短 prefill 图。与原生的对照单独记录对齐后的误差和 greedy token 差异。

```bash
export JITTOR_VLLM_ATTN_KEY_WARPS=16 JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1
export JITTOR_VLLM_WORKLOAD_TRACES="$STATE/native-traces"
export JITTOR_VLLM_WORKLOAD_OUTPUT_DIR="$STATE/bf16-gate"
export JITTOR_VLLM_TEST_MODEL="$MODEL_DIR" JITTOR_VLLM_WORKLOAD_KV_MIB=512
python -m pytest --adapter-suite runtime -q tests/test_bf16_graph_workloads.py
```

Qwen3-0.6B 使用 512 MiB KV 容量，记录中的 Qwen3-8B 单卡配置使用 896 MiB。其余 Jittor 开关沿用上面的图模式设置。

## 历史验证基线

以下 85 个选定官方节点曾在 Jittor 与独立 PyTorch 环境中均通过，零失败、零跳过。记录绑定原始源码基线，不能自动授予当前安装版本通过状态。升级核心或运行时后，旧记录保留原始身份，受影响的当前状态回到未验证，直到重新执行。

| 组件 | 验证提交 |
|---|---|
| Jittor 核心与兼容层 | [`10eee84`](https://github.com/Jittor/jittor/commit/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e) |
| vLLM 集成 | [`ee603d7`](https://github.com/JittorEcosystem/jittor-vllm/commit/ee603d7a49a892d9abac2beb2e057236f387d694) |

| 场景 | 用例数 | 覆盖范围 |
|---|---:|---|
| 采样参数 | 11 | 参数有效性 |
| 请求输出对象 | 1 | 新增字段兼容 |
| logprob 数据结构 | 7 | 创建、追加、访问 |
| trace replay 参数 | 12 | 参数、克隆和非法输入 |
| 请求输入边界 | 24 | 输入数量与去重等边界 |
| 标量类型 | 12 | min/max 元数据 |
| 注意力后端注册 | 4 | 后端注册契约 |
| 输出转换与采样掩码 | 13 | 混合 CPU 数据结构与 CUDA 运算 |
| 比较计数 | 1 | CUDA 输入与字面预期结果 |

覆盖八个完整测试文件和第九个文件的一个节点，执行设备为 Linux x86_64 / RTX 4090。节点与版本见[执行摘要](validation.md#execution-results)，记录字段见 [support 目录说明](../support/README.md)。

## 三类测试

- adapter 自测：注册、版本、生命周期和安装边界。
- 官方测试：直接运行固定快照中的原件，保留 conftest 和断言。
- 真实运行：模型、服务、设备和性能分别验收，逐项记录验收结果。

## 运行

先完成[环境配置](quickstart.md)。测试记录、模型和缓存放在仓外 `$STATE` 中。候选与原生 PyTorch 使用独立环境，不共享可变 site-packages，不让参考环境继承 shim 路径。

```bash
python -m pip install -r requirements/upstream-smoke.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite host-contracts --evidence "$STATE/host.json" -- -q
python tools/run_upstream_tests.py --backend jittor --device cuda \
  --suite output-contracts --evidence "$STATE/outputs.json" -- -q
```

在参考环境将 backend 改为 `torch`。选择其他官方文件时，不传 `--suite`，而在 `--` 后传真实 `tests/...` 路径。当前执行器仅接入 CPU/CUDA；ROCm、Ascend 需要补充相应环境、设备探针和真实验收。

执行器核对父进程 Tensor 归属、设备探针及 Jittor 回退计数，并保留收集错误与各测试阶段结果。逐 worker 设备验证与 Inductor 缓存隔离尚未实现。每次执行写入新的证据文件。

自测和维护检查：

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python tools/upstream_inventory.py
python tools/support_matrix.py
```

CI 执行 host 与打包检查；远端 GPU nightly 尚未配置。

支持表将官方单测合并为一项。详细范围见[原始测试](../upstream/vllm/tests)和[验证明细](validation.md#unit-tests)，实际执行范围保留在[执行结果](validation.md#execution-results)中。

## 示例的代表配置

选择当前硬件能运行的代表配置，注明脚本、模型/checkpoint、输入规模、dtype、芯片、目标验收等级和容差，并与相同配置的原生参考比较。

在[验证记录](validation.md)中记录每个选定配置的状态、实际命令和证据。其他配置保持未验证。

<a id="acceptance-criteria"></a>

## 什么才算验证通过？

“未验证”表示缺少与功能、版本、模型/输入、dtype、芯片或验收深度匹配的充分证据。

| 深度 | 通过标准 |
|---|---|
| Host 契约 | 工具、注册和受控 fixture 的断言通过。 |
| L1：可运行 | 真实官方 API 在实际设备完成指定工作负载，并检查输出、shape、dtype。 |
| L2：描述性数值审计 | 与独立原生 PyTorch 在相同上游版本、checkpoint、全部参数/buffer、输入、seed、dtype 和设备上对拍。保存任务相关的真实前向输出/logits/logprobs/loss；声明可微或训练能力时，还需采集所有相关输入梯度与参数梯度。完整记录误差、离散输出和异常，不以误差非零自动判失败。 |
| L3：可训练 | 在 L2 上增加多步优化，比较 loss、参数和优化器状态轨迹；声称支持保存/恢复时还需检查 checkpoint。 |
| L4：性能验收 | 先满足正确性；在真实尺寸、batch 和相同配置下，对指定基线比较同步、预热后的延迟/吞吐及峰值显存，事先声明达标阈值。 |

描述性 L2 完成要求：相同模型与权重、输入、dtype 和可比配置的 Native/Jittor 原始输出；Max Abs、Mean Abs、P99、RMSE 及适用的相对误差；离散输出一致率、首次 Token 分歧、NaN/Inf、异常、fallback、退出码、源码/设备身份及原始产物哈希。各 dtype 和计算阶段分开报告，缺失输出标记 NOT_COLLECTED。描述性审计完成不等于 L1 通过或数值容差通过；没有维护者批准的 atol/rtol 时，不宣布数值阈值 PASS，也不以 Raw Logits Max Abs≤1e-3 作统一门槛。后续若设定容差，应先冻结独立验收工作负载。缺失梯度（None 与零梯度）、离散输出、mask、shape 和缓存/状态转换须按功能分别作精确断言。纯推理或不可微功能可说明原因后将反向标为不适用。

每一级都必须确认真实设备执行、无静默 fallback。CPU 对原生 CPU；每种加速卡对同一硬件上的原生后端。记录 worker 与测试节点的设备放置；CUDA、ROCm、Ascend 独立验收，声称多卡时还需注明拓扑。

新增支持前，应明确目标等级、官方示例或测试节点、模型/输入尺寸、dtype、硬件、版本/源码身份、适用的误差统计和限制。仅当维护者冻结定量容差后才填写 atol/rtol。数值推理通常需描述性 L2，训练需 L3，性能声明另需 L4。

| 页面状态 | 含义 |
|---|---|
| 通过 / supported / bounded_pass | 仅记录的断言在记录硬件上通过。详见对应验收记录。 |
| 部分 | 仅明确列出的子集通过，需列出剩余缺口。 |
| 未验证 | 缺少所需组合或深度的充分证据。 |
| 未支持 | 已确认缺少能力，需有原因或复现。 |
| 阻塞 / 运行失败 | 单独记录环境前置或失败断言。 |
| 不适用 | 该检查不适用于所声明功能，需解释原因。 |
