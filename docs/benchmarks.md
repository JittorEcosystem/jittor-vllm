# 常用任务测速

[English](benchmarks.en.md) · [文档首页](index.md)

先启动要测的模型服务。以下三个场景复用现有 HTTP 测速工具，无需理解或编辑 JSON 配置。

| 场景 | 命令参数 | 默认负载 |
|---|---|---|
| 短回答 | `--scenario short-answer` | 10 请求，单并发，最多输出 64 token |
| 长文本摘要 | `--scenario summarization` | 固定重复测试材料，10 请求，单并发，最多输出 256 token |
| 并发请求 | `--scenario concurrent` | 32 请求，8 并发，最多输出 128 token |

这三个场景测量固定负载下的服务延迟与吞吐。摘要输入长度由 tokenizer 决定；服务需支持对应上下文与输出长度，原有 128 上下文的演示配置不适用于摘要场景。

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario short-answer --output "$STATE/short-answer.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario summarization --output "$STATE/summarization.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario concurrent --output "$STATE/concurrent.json"
```

可用 `--requests`、`--concurrency`、`--max-tokens` 覆盖场景默认值；`--prompt` 可替换输入。默认预热一次，预热不计入测速。

输出记录首段非空文本延迟（TTFT）、完成延迟 p50/p95、输出 token/s 和失败请求。token 数来自服务 usage。任何实测请求失败，整组主要性能指标即无效。结果 JSON 保存在仓外运行目录。

比较 Jittor 与 PyTorch 时，固定模型及 revision、精度、硬件、并发、输入、输出上限和服务参数。记录显存、冷启动/编译成本和软件版本；显存、冷启动和后端身份需要单独采集。ROCm/Ascend 可在对应服务完成真实验收后使用相同客户端，但本仓尚无这些平台的测速结论。

## Qwen3.5-4B 单卡离线生成

实验依赖 [Jittor #18559](https://github.com/Jittor/jittor/pull/18559)，验证时尚未合入上游。复现时请使用[实测核心提交](https://github.com/Mo-ZheHan/jittor/commit/ef3f6e59ce561c605345289d2e4e298b7c3baa6a)构建核心和兼容层。默认安装不启用该路径。

在同一张 NVIDIA GPU 上串行运行两个独立环境。使用 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) 的完整本地快照，设置 `MODEL_DIR`。脚本校验两个权重分片、索引、模型配置、分词器文件和对话模板。只测纯文本、未量化 BF16、TP1、vLLM 0.29.0 V2 单进程离线生成。该实验不扩大正式支持范围。

需要含 [开发说明](development.md) 所列内核接口的 Jittor 源码。当前默认依赖固定在旧版。将 `JITTOR_SRC` 指向包含配套改动的源码根目录，用同一份源码构建核心和 compat。按[安装说明](quickstart.md)准备 Linux、Python 3.11、CUDA 13 工具链和空的外部目录 `STATE`。从本仓根目录运行，原生环境中不得预设 Jittor 的 shim 或导入路径。

### 单张 RTX 4090 实测对照

配套实验版本与原生 PyTorch 2.13.0 在同卡串行运行。每条请求输入 128 个 token，贪心生成 64 个，忽略 EOS。两轮交换顺序，每个配置每轮启动新进程，预热 5 批、计时 7 批。吞吐量为单批输出 token 数除以全部 14 批同步生成时间的中位数，包含预填充与解码，排除启动、编译和预热。

| 并发请求 | Jittor | PyTorch | Jittor token/s | PyTorch token/s | 吞吐变化 | 相同回答 |
|---:|---|---|---:|---:|---:|---:|
| 4 | 图重放 | 自动编译 + Triton | 459.58 | 351.91 | +30.59% | 42/56 |
| 4 | 图重放 | 解码图 + Triton | 459.58 | 317.83 | +44.60% | 56/56 |
| 4 | Eager | Eager | 437.65 | 136.28 | +221.13% | 56/56 |
| 1 | 图重放 | 自动编译 + Triton | 120.71 | 99.58 | +21.22% | 14/14 |
| 1 | 图重放 | 解码图 + Triton | 120.71 | 89.47 | +34.91% | 14/14 |
| 1 | Eager | Eager | 108.77 | 36.21 | +200.38% | 14/14 |

原生对照共四种，含自动选择注意力的编译版。实测最快的是自动编译加 Triton。四请求时该组按生成长度相同比较，原生编译和原生 Eager 的输出有差异。增幅按未取整的吞吐量计算。单请求与四请求另行对照原生 Eager，合计 79,462,400 个词表分数逐位相同，设备回退为 0。Jittor 图重放与 PyTorch 编译加 Triton 的进程显存采样峰值，四请求分别为 16,158 和 9,866 MiB，单请求分别为 14,364 和 9,782 MiB。构建版本与证据摘要见[测量记录](../support/results.json)中的 `maintenance_regressions.qwen35_text_generation`。

另测 `--workload natural` 的四条中文问题，输入保留原长 25、48、68、100 个 token，各生成 64 个。预热 5 批后计时 5 批，Jittor 图重放为 468.78 token/s，三种原生配置中最快的 PyTorch 编译加 Triton 为 352.15 token/s。1,280 个输出 token 全部一致，吞吐提高 33.12%。六组负载另行核对 1,008 个生成位置的 250,306,560 个全词表分数，与原生 Eager 或解码图逐位相同。

### 复现步骤

在 RTX 4090 上，配套版本默认按并发上限和显存预算选择约 5.89 GiB 的完整布局、约 4.36 GiB 的部分布局或不缓存。关闭缓存后可用相同配置测量内存开销和速度的变化。核对每组输出中 `worker.plan.projection_layout`、`projection_bytes`、`vector_reduction` 和图重放计数，以实际运行模式为准。

```bash
: "${JITTOR_SRC:?}" "${STATE:?}" "${MODEL_DIR:?}" "${CUDA_HOME:?}"
mkdir -p "$STATE/wheels" "$STATE/tmp" "$STATE/jit"
python3.11 -m venv "$STATE/native"
python3.11 -m venv "$STATE/candidate"
PT="$STATE/native/bin/python"
JT="$STATE/candidate/bin/python"
C=requirements/engine-0.29.0.constraints.txt
"$PT" -m pip install -c "$C" vllm==0.29.0
"$JT" -m pip wheel --no-deps -w "$STATE/wheels" "$JITTOR_SRC" "$JITTOR_SRC/compat" .
"$JT" -m pip install -c "$C" vllm==0.29.0 "$STATE"/wheels/jittor-*.whl "$STATE"/wheels/jittor_compat-*.whl
"$JT" -m pip install --no-deps "$STATE"/wheels/jittor_vllm-*.whl
"$JT" -m pip check
"$JT" -m jittor.compat.shim.deploy --target "$STATE/shim"
export PATH="$CUDA_HOME/bin:$PATH" TMPDIR="$STATE/tmp" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
native_qwen35() (
  export PATH="$STATE/native/bin:$PATH"
  "$PT" tools/benchmark_qwen35.py --model "$MODEL_DIR" --backend native "$@"
)
jittor_qwen35() (
  export PATH="$STATE/candidate/bin:$PATH" PYTHONPATH="$STATE/shim"
  export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" JITTOR_CUDA_WHEEL_DISABLE=1
  export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
  export JT_USE_CUDA=1 JT_BACKEND=cuda JITTOR_HOME="$STATE/jit"
  export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
  "$JT" tools/benchmark_qwen35.py --model "$MODEL_DIR" --backend jittor "$@"
)
native_qwen35 --mode graph --repetitions 7 --output "$STATE/pt-graph"
jittor_qwen35 --mode graph --repetitions 7 --output "$STATE/jt-graph"
"$PT" tools/compare_qwen35.py "$STATE/pt-graph" "$STATE/jt-graph"
JITTOR_VLLM_QWEN35_PACKED=0 jittor_qwen35 --mode graph --repetitions 7 --output "$STATE/jt-dense"
"$PT" tools/compare_qwen35.py "$STATE/pt-graph" "$STATE/jt-dense"
native_qwen35 --mode eager --audit --repetitions 1 --output "$STATE/pt-audit"
jittor_qwen35 --mode graph --audit --repetitions 1 --output "$STATE/jt-audit"
"$PT" tools/compare_qwen35.py "$STATE/pt-audit" "$STATE/jt-audit"
native_qwen35 --mode auto --repetitions 7 --output "$STATE/pt-compile"
native_qwen35 --mode auto --attention auto --repetitions 7 --output "$STATE/pt-auto"
```

默认同时发出 4 个 128 token 的请求，每条贪心生成 64 个 token。关闭前缀缓存，保留分块预填充与异步调度。预热 5 轮后，在 GPU 同步之间测量完整 `LLM.generate`，每批实际输出 token 总数除以批次耗时中位数。另用全新输出目录逆序复跑，保存每轮时长和 token。两边均可用 `--mode eager` 关闭图重放，`--workload refresh` 每批换问题，`--workload long-answer` 将输出延长到 256 个 token。将两边的 `--batch` 同时改为 1 或 2 可检查其他并发数。

`graph` 在 PyTorch 上使用解码 CUDA Graph，在 Jittor 上使用显式捕获。两边固定 Triton 注意力。`auto` 让原生 vLLM 自行编译，配合 `--attention auto` 时也自行选择注意力实现。编译和注意力实现可能改变浮点归约顺序。比较脚本默认拒绝设备、输入、生成历史或结束原因不同的配对。自动编译对照可用 `--throughput-only` 单看吞吐量，要求每条输出等长并报告完整回答一致的条数。该选项不能用于 logits 审计。

`--audit` 单独保存所有步的完整词表 logits，不产生速度结论。比较工具核验请求编号、历史长度、逐 token 输出和逐字节 logits。每个环境的标准审计约占 243 MiB，请将结果保存在仓库之外。

### 不同输入长度与输出上限

| 负载 | 请求数 | 各请求输入 token 数 | 各请求贪心输出 token 数 |
|---|---:|---|---|
| `natural` | 4 | 中文问题使用原模板，不补齐，依次为 25 / 48 / 68 / 100 | 64 |
| `mixed` | 4 | 128 / 256 / 384 / 512 | 16 / 32 / 64 / 128 |
| `agent` | 2 | 每条 2048 个工具上下文 token | 32 |

这三组负载自行确定批量。`agent` 在两端使用 2 GiB KV 预算，其余为 1 GiB。比较器按每步尚未完成的请求还原原始顺序，再比较 logits。`agent` 只测给定工具上下文的生成过程，不调用外部工具。

```bash
"$PT" tools/compare_qwen35.py "$STATE/pt-auto" "$STATE/jt-graph" --throughput-only
native_qwen35 --mode graph --workload mixed --output "$STATE/pt-mixed"
jittor_qwen35 --mode graph --workload mixed --output "$STATE/jt-mixed"
"$PT" tools/compare_qwen35.py "$STATE/pt-mixed" "$STATE/jt-mixed"
```

检查单行和动态缩批时，在两端对同一组输入分别运行 `--batch 1` 和 `--workload mixed`。加上 `--audit --repetitions 1` 核对完整词表得分。每组运行使用全新的输出目录，常规计时去掉审计选项。

```bash
native_qwen35 --batch 1 --mode graph --repetitions 7 --output "$STATE/pt-one"
jittor_qwen35 --batch 1 --mode graph --repetitions 7 --output "$STATE/jt-one"
"$PT" tools/compare_qwen35.py "$STATE/pt-one" "$STATE/jt-one"
native_qwen35 --batch 1 --mode auto --repetitions 7 --output "$STATE/pt-one-compile"
"$PT" tools/compare_qwen35.py "$STATE/pt-one-compile" "$STATE/jt-one" --throughput-only
```
