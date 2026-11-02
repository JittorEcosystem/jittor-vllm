# 安装并使用官方 vLLM 入口

[English](quickstart.en.md) · [核心前置](framework-prerequisites.md)

固定 vLLM 0.29.0，与 adapter 和 Jittor Torch 前端配套使用。已有引擎/HTTP 实测配置为
Linux x86_64、Python3.11、Transformers5.13.0、单卡 CUDA、float32/eager/TP1/TRITON_ATTN，
使用 RTX4090 和完整 CUDA13.0.88 工具链。官方命令入口的验收与既有包装器结果分开记录。

## 1. 安装与前端配置

在本仓 checkout 内执行；正常 pip 安装会按元数据自动取得固定提交的 Jittor 核心与前端
2.0.2，以及 vLLM 0.29.0，无需手动打补丁或指定 wheel。
[核心集成](framework-prerequisites.md) 已通过 PR #18059 合入主仓；以下安装流程自动取得配套核心版本。
`ENV` 为独立候选环境，
`STATE` 为仓外状态目录，`CUDA_HOME` 指向完整 SDK。真实 PyTorch 参考使用另一个环境，
不继承候选的 PYTHONPATH。

```bash
python3.11 -m venv "$ENV"
"$ENV/bin/python" -m pip install -c requirements/engine-0.29.0.constraints.txt .
export PATH="$ENV/bin:$CUDA_HOME/bin:$PATH"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export JITTOR_CUDA_WHEEL_DISABLE=1
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_VISIBLE_DEVICES=<allocated-gpu>
export JITTOR_HOME="$STATE/jittor-home"
export TMPDIR="$STATE/tmp"
mkdir -p "$TMPDIR"
python -m pip check

python -m jittor.compat.shim.deploy --target "$STATE/shim-site"
export PYTHONPATH="$STATE/shim-site${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export JT_BACKEND=cuda JT_USE_CUDA=1
export JITTOR_VLLM_EXPERIMENTAL_ENGINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_PLUGINS=jittor_vllm_runtime_guard
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
```

shim 部署在独立目录，通过 PYTHONPATH 优先解析 `import torch`，同时提供配套可选库
stubs；不会覆盖已安装的原生 Torch 文件。父进程和 spawn 子进程使用相同的前端。
`jittor.module_patches` 自动发现 adapter；只安装 adapter、不配置 Jittor 前端是不够的。
实验环境变量承认当前有限的准入范围，不是另一套 CLI。

constraints 保存已实测 Linux/Python3.11 依赖闭包，不是跨平台安装锁。Jittor JIT 另需完整
NVCC13.0.88 SDK，包含 runtime、CRT、NVVM/libdevice、CCCL、数学库与 cuDNN；
`nvcc --version` 成功不足以证明齐全。示例禁用自动 CUDA 组件发现与扩展扫描构建。

维护者可使用 `jittor-vllm doctor --device cuda` 查看元数据，使用
`jittor-vllm doctor --runtime --device cuda` 执行 CUDA 契约。诊断工具不是推理入口。

## 2. 官方 Python API 离线生成

模型为 `Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`。
`MODEL_DIR` 包含 config、tokenizer 和完整权重；权重 SHA256 为
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。
本仓不保存或自动下载权重。

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 python examples/offline_inference.py \
  --model "$MODEL_DIR" --prompt "The capital of France is" \
  --max-tokens 12 --seed 7 --max-model-len 128 \
  --kv-cache-memory-bytes 134217728
```

[示例源码](../examples/offline_inference.py) 使用官方 `from vllm import LLM, SamplingParams`
和 `LLM.generate()`，保留官方参数语义。vLLM 0.29.0 没有 `vllm generate` 子命令；
`vllm run-batch` 虽然存在，本仓尚未验收。离线样例显式关闭 EngineCore 多进程，
服务则开启，避免两种启动方式混用。

## 3. 官方 OpenAI 服务

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --dtype float32 --tensor-parallel-size 1 --pipeline-parallel-size 1 \
  --data-parallel-size 1 --api-server-count 1 --enforce-eager \
  --compilation-config '{"mode":0}' \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --max-model-len 128 --max-num-seqs 1 --max-num-batched-tokens 128 \
  --no-enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling \
  --disable-custom-all-reduce --gpu-memory-utilization 0.5 \
  --kv-cache-memory-bytes 134217728 --seed 7 \
  --worker-extension-cls jittor_vllm_adapters.worker.RuntimeEvidenceExtension
```

这是 vLLM 自己安装的 `vllm` 命令，模型位置参数、HTTP 生命周期及请求处理均由上游拥有。
`--worker-extension-cls` 是官方扩展接口，用于维护者读取 worker 证据，不替换 worker。
官方入口不具备旧包装器自动写出 `--evidence-output` 文件的约定；健康检查也不能单独证明
参数由 Jittor 在 CUDA 上执行，仍需验收中的 worker 身份与回退证据。

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
python examples/chat_client.py --model qwen3-jittor --message "法国首都是哪里？" --stream
```

首次 JIT 可能较慢。客户端示例关闭 Qwen3 thinking 模板，以便简短输出。
Ctrl-C 结束服务；维护者验收应确认子进程也已退出。

## 4. 测量和证据边界

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model qwen3-jittor --prompt "The capital of France is" \
  --warmup 1 --requests 4 --concurrency 2 --max-tokens 16 \
  --output "$STATE/benchmark.json"
```

TTFT 按首个非空文本计，token 数来自服务端 usage；预热不入统计，失败请求不会被丢弃。
结果包含排队和网络开销，不是 kernel 时间或速度优势声明。

[既有验证](validation.md) 通过维护者包装器运行真实引擎和 HTTP：completion/chat、SSE、
批量 prompt、logprobs 等已经验收。该结果保留其原入口，不能自动授予上述直接官方入口
相同结论。旧 `jittor-vllm generate/serve` 仅保留为历史验证工具。

2026-11-01 官方入口复验已通过：直接 API 回归 1 项、HTTP 回归 7 项，生成前后均确认 Jittor CUDA 参数归属和零回退。见[验证记录](validation.md)。

当前 2.0.2 前置已完成限定范围的[官方测试验收](official-tests-2026-11-02.md)；模型/服务示例保留历史 2.0.1 证据，不重标为本轮完整模型验收。
