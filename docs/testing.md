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

原始依赖下，Jittor 的候选数量、接受数量及输出复现了历史记录。补验修复了普通 V1 解码的 NumPy 元数据写入，并在独立 compat 补丁中补齐 logprobs 所需的 `torch._dynamo.decorators.mark_unbacked` eager 标记。该轮 Jittor 核心为 `0a23c24`，adapter 运行代码为 `e247e4e`，最终 compat 为 `0616074`。补丁源码、原始和修复后的 wheel 均随证据包保存。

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

### 更新核心后的 eager 对比

在独立环境中将核心和 compat 更新至远端 `648e6484e`，保留 adapter 的 V1 元数据修复，先复测未改动的上游。Qwen3-0.6B、BF16、TP1、N-gram k=2、同一张 RTX 4090、输入与 eager 配置均保持一致。旧环境复测中位数为 7.7942 秒，最新上游为 7.8851 秒；仅更新依赖未带来提速。上游仍缺少 logprobs 使用的 eager 标记，后续对照保留先前两项 compat 修复。

深入检查还复现了编译缓存的正确性缺陷：缓存用 `id(jitfn)` 作键却未持有对应对象；Python 重用地址后可能命中另一内核的 cubin。真实 CUDA 循环第 38 次调用本应执行加 2，却执行了旧的加 1。`90557b3fd` 修复缓存对象所有权，并验证清除缓存会释放持有关系。新增 CPU/CUDA 回归修复前均失败、修复后均通过；真实 CUDA 连续 64 次未再出现错误。本轮性能改动在 `21389f631`，最终 compat 为 `90557b3fd`，核心没有自定义修改。

最终测速将这项正确性修复同时应用于基线和优化版，避免混淆正确性修复与性能改动。之前的 6.62% 结果保留在原始记录中，最终采用下面的重新测量。

| 配置 | 完整负载中位数 / 秒 | 实际输出 token / 轮 | 吞吐 / token/s | 测量轮数 |
|---|---:|---:|---:|---:|
| 最新上游，无新增补丁（首轮复测） | 7.8851 | 536 | 68.0 | 10 |
| 最新上游 + 既有兼容修复 + 缓存正确性修复 | 7.8638 | 536 | 68.2 | 10 |
| 同一正确性基线 + 参数绑定及发射内检查优化 | 7.4473 | 536 | 72.0 | 10 |
| 独立原生 PyTorch，最终复测 | 3.4384 | 533 | 155.0 | 5 |

优化使用 Python 参数解析器绑定固定签名，并在一次发射中复用张量分类和同步选项。每次调用仍读取当次的张量、地址、设备与类型；计算内核、dtype 和 eager 模式保持不变。A/B/A/B 窗口每个版本合计十次，完整负载耗时中位数下降 **5.30%**，优化后范围为 7.4216–7.4805 秒。全部慢样本和失败尝试均保留。Jittor 耗时仍约为原生的 **2.17 倍**；两侧输出长度存在差异，不能将该结果外推为通用框架比值。

两轮受控审计的全部 30 条请求、完整返回 logprob 字典（含 token 集和 rank）、1,324 个位置的 201,163,264 个原始 logits、输入历史及采样 token 在优化前后完全一致。缓存修复也未改变这些模型输出。最新环境重新执行了未经修改的官方示例，两后端各生成 256 个 token，输出分别与此前记录一致。模型参数在 CUDA，记录的 fallback_count 为零。

另行补测 FP32；其结果不参与 BF16 速度比较。两个后端各自开关 N-gram、以及跨后端完整序列均为 30/30 一致。FP32 数值审计核对了相同的 226 个参数、113 个初始 buffer，并只比较 token 历史相同的位置：

| dtype | 跨后端完整序列一致 | 匹配历史位置 | logits MaxAbs | MeanAbs | P99Abs | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 20/30 | 1,098 | 0.9375 | 0.0560068 | 0.234375 | 0.0759995 |
| FP32 | 30/30 | 1,336 | 0.0252056 | 0.00139407 | 0.00604153 | 0.00190193 |

均未发现 NaN/Inf。FP32 logits 仍非跨后端逐位一致；没有新设数值验收阈值，以上为描述性审计。BF16 的 Jittor 开关 N-gram 一致率仍为 22/30，严格逐 token 无损未达成，支持状态保持 partial。

设备剖析显示主要时间在主机端：官方随机输入的带监测运行耗时约 3.466 秒，GPU 忙碌约 0.140 秒；Python 构图和执行器提交占据主要时间。另做十轮 CPU 时间、GC 与 GPU 时钟采样；GC 仅占毫秒级，先前约 0.65 秒的慢样本未复现，其原因没有被确定。剖析有额外开销，不用其时间代替速度表。三个试验均数值对拍通过，但未采用：原生 Triton 调度加输出回写慢 10.25%；限定新输出的重绑定慢 4.98%；移除未使用的 scale 输入无收益（慢 0.21%）。

验证包括 23 项绑定/同步/缓存所有权契约、46 项双卡 CUDA 检查（无跳过）、329 项 CPU core 测试（另有 45 项分类跳过、1 项 xfail），以及 404 项 adapter host 检查。全结构检查为 1,664 通过、4 跳过、1 失败；剩余失败是服务器 Git 2.34.1 的目录信任断言，同一未修改断言在本地 Git 2.54.0 通过。服务器全结构门禁仍非全绿。最终 wheel/sdist 已检查，并核对已安装运行文件与 wheel 内容一致。

全部原始日志、负面结果、逐步数值、各版本 wheel、源码 bundle/补丁、冻结输入和脚本保存在 `ngram-latest-eager-kit`；摘要与文件 SHA256 见 `support/results.json` 的 `ngram_latest_eager`。默认依赖锁不变，新实验组合不替代原有组合的验收记录。模型、随机采样、其他芯片和整库覆盖均未扩大。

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

### BF16 解码精度复验

精度修复位于 adapter `0c36e270`，复验使用 core `648e6484`、compat `90557b3f` 和 vLLM `98dff2a8`。Qwen3-0.6B、TP1、eager、贪心、RTX 4090 和 TRITON_ATTN 保持一致。正式复验让两端各自加载模型并生成缓存，226 份参数与 113 个初始 buffer 的数值哈希全部相同。旧默认依赖缺少公共 Triton kernel frontend，继续走已记录的旧路径。

| BF16 对照 | 完整序列 | 相同历史的验证行 | 逐位一致的原始 logits |
|---|---:|---:|---:|
| N-gram，15 条请求各运行两次 | 30/30 | 1,326 | 201,467,136 |
| 普通解码，相同负载 | 30/30 | 1,066 | 161,963,776 |
| N-gram，另选 4 条输入，最长提示 471 tokens | 4/4 | 116 | 17,624,576 |

修复前，第一层 RMSNorm 的输入相同，524,288 个输出中有 135,693 个不同。vLLM 的低精度 CUDA 实现在 FP32 中乘上权重后才舍入。仅修正舍入时机仍有 4 个值不同，按上游顺序归约平方和后首层对齐。解码阶段使用同一份上游 Triton 分段归约，通过公共 `triton_call` 保留按实参特化的编译行为，并写回调用方的输出视图。长输入又暴露了位置编码初始化的差异。采用 CUDA FP32 幂后，40,960 × 128 的整个 BF16 RoPE 表与独立原生表一致。正式复验没有使用原生 buffer 覆盖。

主负载返回了 1,066 个 token，每一步的前五候选集合与停止原因都对齐。logprobs 的最大绝对差为 2.38419e-6，416 个排名差异全部落在相同原始分数的并列区间。相同引擎开关 N-gram 时，原生和 Jittor 各自均为 28/30。官方脚本按默认后端运行时原生选择 FLASH_ATTN，Jittor 选择 TRITON_ATTN，完整输出为 2/4 一致；在同一官方脚本上显式选择原生 TRITON_ATTN 后为 4/4。FP32 独立复测为 30/30，原始 logits 最大绝对差 0.0252056，沿用原有部分验证状态。

同一 GPU 的两轮交替比较，每个版本先预热，再测 10 个整轮样本。整轮中位耗时从 7.375 秒变为 7.718 秒，增加 4.6%。原生 PyTorch 同配置 5 次的中位数为 3.445 秒。计时运行关闭逐层观察和 logits 采集。机器记录见 `support/results.json` 的 `maintenance_regressions.ngram_bf16_precision`。证据包内 `reproduce.sh` 重跑主对照，`seal.py verify` 校验原始文件。

### FP32 logits、公开 logprobs 与严格解码

adapter `ba98568dd` 配合核心 `48bffd5ea` 和 vLLM 0.29.0，在单张 RTX 4090 上复验 Qwen3-0.6B。两个引擎各自从 checkpoint 初始化，使用相同 TRITON_ATTN 和贪心参数。主负载是 15 条请求各重复两次，另有四条独立输入，最长提示 471 tokens。

| 对照 | 完整序列 | 原始 logits 数量 | logits 最大绝对差 | 返回 logprob 最大绝对差 | 候选排名差异数 |
|---|---:|---:|---:|---:|---:|
| BF16 N-gram | 30/30 | 201,467,136 | 0 | 0 | 0 |
| FP32 N-gram | 30/30 | 202,986,496 | 0 | 0 | 0 |
| 严格 BF16 N-gram | 30/30 | 202,378,752 | 0 | 0 | 0 |
| 严格 BF16 普通解码 | 30/30 | 162,875,392 | 0 | 0 | 0 |
| 严格 FP32 N-gram | 30/30 | 202,986,496 | 0 | 0 | 0 |
| 严格 FP32 普通解码 | 30/30 | 162,875,392 | 0 | 0 | 0 |
| 独立长短输入 BF16 | 4/4 | 17,624,576 | 0 | 0 | 0 |
| 独立长短输入 FP32 | 4/4 | 17,624,576 | 0 | 0 | 0 |

FP32 的首个偏差可以在相同的输入上复现。第一层 RMSNorm 原有 94,195/524,288 个输出不同。按原生 CUDA 的向量宽度、平方和累加及 FMA 顺序计算后，归一化和旋转均对齐。宽词表 log-softmax 的 CUDA 实现按 float4 分组，处理未对齐前缀与标量尾部，再归约线程束部分和。在同一批 1,367,424 个测试值上，原有 134,497 个差异，修复后为零。推理 CUDA top-k 按 tile 选择候选，然后用原生小规模排序的顺序处理并列值。除完整生成外，定向对照覆盖 k=1/5/17/32、密集并列、NaN、无穷、正负零及跨步输入。

默认 eager 与显式严格模式分别测量。需要同一引擎开关 N-gram 的输出也一致时，在启动原生或 Jittor 进程前设置 `VLLM_BATCH_INVARIANT=1`，同时选择 `attention_config={"backend": "TRITON_ATTN"}`。这一模式在固定批次归约、分段计算和 sampler 中使用上游的 batch-invariant 算法。BF16 原生／Jittor 开关对照的完整公开记录分别为 30/30 和 30/30，FP32 分别为 30/30 和 30/30。原生官方脚本默认选 FLASH_ATTN、Jittor 默认选 TRITON_ATTN 的对照仍是 2/4；显式统一 TRITON_ATTN 为 4/4。

常规 BF16 每版两轮交替计时，各十个整轮样本。变更前／后中位数为 7.776/7.747 秒，原生中位数 3.435 秒。Jittor 严格 BF16 为 14.318 秒（五次）。这些计时不采集 logits/logprobs。其他芯片、其他模型和默认 FlashAttention 的数值一致性不在本次验证范围，支持表继续标记部分验证。完整记录见 `maintenance_regressions.ngram_fp32_logprobs`；证据包中的 `reproduce.sh` 可重跑。

在真实词表 logits 上同步测量 log-softmax 加 top-k=5，一次调用的中位数从 1.132 ms 降至 0.173 ms，原生为 0.108 ms。CUDA 核心专项 10 项、adapter 精度专项 6 项均通过。CPU 核心回归 329 通过，结构回归 1,665 通过、4 跳过。CPU 检查使用仅含当前 checkout 的私有 Git 配置，在 q1 的 Git 2.34.1 和本机 Git 2.54 上均执行了隔离断言。

复核这组结果时，从[已验证的核心提交](https://github.com/Mo-ZheHan/jittor/commit/83d94e547fd5136629b191327a6b722106e4e33f) 构建 `jittor` 和 `jittor-compat`，并使用本节记录的 adapter。此处报告对应之前的安装组合；当前默认核心与兼容层固定为已合并的 `2e46cfc37`。证据包 `fp32-logprob-evidence.tar.gz` 含 21,244 个文件；下载后可对照 `support/results.json` 中的 `archive_verification.sha256`，再用包内的 `seal.py verify` 核对逐文件清单。验收记录命令中的 `${NGRAM_STATE}` 表示实验根目录。

### 默认依赖安装复验

从合并后的 adapter 源码 `2ce116ab0` 在空环境中安装，pip 直接解析核心与 compat 的上游归档 `2e46cfc37`。候选端与独立原生 vLLM 0.29.0 的 `pip check` 均通过。两端各自初始化 Qwen3-0.6B 的 226 个参数与 113 个缓存，未复制参考端的运行状态。

同一张 RTX 4090、TRITON_ATTN、TP1、eager 贪心：常规 BF16、FP32 的 N-gram 各 30/30 条完整记录一致。严格模式下两个精度、两个引擎开关 N-gram 均为 30/30；另选四条长短输入，两种精度均为 4/4。八个跨框架对照合计 1,170,818,816 个原始 logits，逐文件相同，公开 logprobs、并列排名和停止原因全部对齐，候选端回退次数为零。原始官方示例按各自默认注意力后端是 2/4，显式统一 TRITON_ATTN 为 4/4。

机器结果和各自的实际源码基线见 `maintenance_regressions.ngram_merged_default`。旧运行只计入各自记录的版本。仓外证据包 `ngram-default-install.tar.gz` 的 SHA256 为 `5d7cef5b003e1e043eb368456c26673e559cdef24bcfb4a8c128bfa69c11a85e`。

q34 在相同核心提交上运行完整 CPU smoke。固定 `PYTHONHASHSEED=0`，使用热缓存、单 worker 和串行编译，独立 PyTorch 2.11.0+cpu 与 Jittor 兼容入口分开加载，另装 Accelerate 1.10.1 和 Triton 3.9.0。原生阶段 4,797 项通过、3,315 项跳过、5 项预期失败，Torch 兼容阶段 6,304 项通过、2,526 项跳过，两个阶段均返回 0。早期并行运行遇到拼接超时和逆矩阵二阶导的有限差分偏差。后续复验记录保留了缺少依赖和导入路径冲突的失败日志。命令及仓外 CPU 证据包校验值见同一记录的 `cpu_smoke`。
