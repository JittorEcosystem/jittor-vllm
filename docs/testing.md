# 测试与验证

[English](testing.en.md) · [文档首页](index.md) · [支持范围](support.md)

## 部署验收与 CPU 回归

公开支持表面向 CUDA、ROCm 和 Ascend。CPU 契约与数值回归用于内部检查，已有 CPU 结果保留在[验证记录](validation.md)，仅在有配置或结果时显示 CPU 项。每个示例可直接在目标加速卡上验收，无需先完成该示例的 CPU 验收；仍须与同设备的独立原生后端对拍，检查相关数值、梯度及零回退。

## 验证基线

vLLM 0.29.0 的 85 个选定官方节点在 Jittor 与独立 PyTorch 环境中均通过，零失败、零跳过。验收绑定以下源码基线；安装版本见首页。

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

<a id="ngram-audit"></a>

## N-gram 独立复现与测速

本轮使用 Qwen3-0.6B、BF16、单张 RTX 4090、TP1、eager 和 2 个候选 token。原始官方示例在两个独立环境中均完成了 4 条输入、共 256 个输出 token。另有 15 条冻结请求，各执行两轮，覆盖自然文本、混合输出长度、EOS、batch 缩小和更换上下文。[配置与执行记录](validation.md#examples-features-speculative-decoding)

原始依赖下，Jittor 的候选数量、接受数量及输出复现了历史记录。补验修复了普通 V1 解码的 NumPy 元数据写入，并在独立 compat 补丁中补齐 logprobs 所需的 `torch._dynamo.decorators.mark_unbacked` eager 标记。Jittor 核心仍为 `0a23c24`，adapter 运行代码为 `e247e4e`，最终 compat 为 `0616074`。补丁源码、原始和修复后的 wheel 均随证据包保存。

逐步检查通过了目标 logits 对应的贪心接受／拒绝、下一步 token 历史、终止条件、重复运行与零回退。BF16 开关 N-gram 的完整序列一致率为 Native 28/30、Jittor 22/30。首次分歧位置及对应 logits 已记录，严格逐 token 无损尚未达成。受控数值对照核对了全部 226 个参数和 113 个已注册 buffer，显式使用相同初始 buffer 值。原始 buffer 运行也完整保留。

性能采用 A/B/A/B 四个进程窗口，每个窗口完整预热一次、测量五次。各版本合计十次，预先设定的目标为总耗时中位数至少下降 5%，同时优化前后输出完全一致。

| 负载 | 优化前中位数 / 秒 | 优化后中位数 / 秒 | 耗时下降 |
|---|---:|---:|---:|
| 官方随机输入 | 3.2532 | 2.9230 | 10.15% |
| 自然文本 | 2.8710 | 2.5729 | 10.38% |
| 混合输出长度 | 0.5217 | 0.4702 | 9.87% |
| 更换上下文 | 1.9752 | 1.7696 | 10.41% |
| 每轮完整负载 | 8.6159 | 7.7352 | 10.22% |

优化复用了 Triton `JITFunction` 已保存的函数签名。优化前后 1,324 个验证位置、201,163,264 个 Raw logits 和返回的 logprobs 逐值一致，所有输出 token 一致。50 ms 间隔采样的进程显存峰值均为 2,613,051,392 字节。逐元素 KV 内容、随机采样及其他模型仍未覆盖。

### 证据与重跑

仓外 `ngram-audit-kit` 包含原始日志、退出码、每步 logits 数组、token 历史、完整输出、环境版本、源码与权重哈希、补丁、wheel、冻结输入及采集脚本。具体文件及 SHA256 由 `support/results.json` 的 `ngram_*` 记录定位。模型和已安装环境保留在实验机器的状态目录，证据包以模型文件哈希标识权重。

在保留的状态目录中选择可用 GPU，并使用新的输出名称重跑。`launch.py` 会保存命令、日志和退出码，已有结果目录会拒绝覆盖。

```bash
export NGRAM_GPU=<allocated-gpu>
cd "$NGRAM_STATE"
native/bin/python launch.py jittor recheck-ngram -- python run_case.py \
  --backend jittor --model models/Qwen3-0.6B \
  --output evidence/recheck-ngram --workload frozen-correctness.json \
  --mode ngram --audit --logprobs 5 --repetitions 2 \
  --buffer-snapshot evidence/native-buffer-export-001/buffers
```

测速去掉 `--audit --logprobs 5 --buffer-snapshot ...`，使用 `--warmup 1 --repetitions 5`。原生参考选择 `launch.py native` 和 `--backend native`。普通解码选择 `--mode baseline`。原始官方入口及全部实际命令保存在每个 `*-receipt.json` 中。
