# 安装、生成与服务

[English](quickstart.en.md) · [核心前置](framework-prerequisites.md)

当前验收配置：Linux x86_64、Python3.11、vLLM0.29.0、Transformers5.13.0、单张CUDA卡、
float32/eager/TP1/TRITON_ATTN。验证使用RTX4090与完整CUDA13.0.88工具链；不承诺其他
设备/精度/模型组合已通过。

## 1. 准备独立候选环境

先取得[配套核心wheel](framework-prerequisites.md)。候选环境会把`import torch`切换到
Jittor；独立PyTorch参考应使用另一环境，并清除候选PYTHONPATH。

```bash
python3.11 -m venv "$ENV"
"$ENV/bin/python" -m pip install -c requirements/engine-0.29.0.constraints.txt vllm==0.29.0
"$ENV/bin/python" -m pip install --no-deps "$CORE_WHEEL" "$COMPAT_WHEEL"
"$ENV/bin/python" -m pip install --no-deps .
```

constraints保存已实测Python3.11/Linux依赖闭包，不是跨平台万能安装锁。Jittor JIT编译器
和vLLM的Python依赖分开配置；本次验证显式使用完整NVCC13.0.88 SDK，包含runtime、CRT、
NVVM/libdevice、CCCL、数学库和cuDNN。仅能运行`nvcc --version`不足以证明工具链完整。

```bash
export PATH="$ENV/bin:$CUDA_HOME/bin:$PATH"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export JITTOR_CUDA_WHEEL_DISABLE=1   # 此配方使用完整SDK目录，不混合自动发现的组件栈
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_VISIBLE_DEVICES=<allocated-gpu>
export JITTOR_HOME="$STATE/jittor-home"
export TMPDIR="$STATE/tmp"
mkdir -p "$TMPDIR"

# 使用frontend提供的可选导入表面；不加载原生Torchvision的PyTorch ABI扩展。
STUBS=$("$ENV/bin/python" -c 'import importlib.metadata as m; print(m.distribution("jittor-torch").locate_file("jittor/compat/shim/resources/stubs"))')
export PYTHONPATH="$STUBS${PYTHONPATH:+:$PYTHONPATH}"
"$ENV/bin/python" -m pip check
jittor-vllm doctor --device cuda
jittor-vllm doctor --runtime --device cuda
```

`STATE`、编译缓存和输出均应在仓外。默认doctor不触发JIT；`--runtime`会实际运行CUDA。
服务中的一般插件与worker RPC会再次检查身份，避免子进程改用了真实PyTorch。

## 2. 固定本地模型并生成

实测模型为`Qwen/Qwen3-0.6B`，revision
`c1899de289a04d12100db370d81485cdf75e47ca`。快照需包含config、tokenizer和完整权重；
`model.safetensors` SHA256为`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。
本仓不保存或自动下载权重。

```bash
jittor-vllm generate --experimental --model "$MODEL_DIR" \
  --prompt "The capital of France is" --max-tokens 12 --seed 7 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728 \
  --output "$STATE/generation.json"
```

也可使用`--prompt-token-ids 1,7,13,5`运行无tokenizer的小测试模型；这与预训练语言模型是
不同场景。`--logprobs N`输出实际logprobs，`-1`请求全词表，适合tiny数值验证。

## 3. 官方OpenAI服务

```bash
jittor-vllm serve --experimental --model "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728 --seed 7 \
  --evidence-output "$STATE/worker.json"
```

服务使用官方async engine/HTTP实现，spawn独立EngineCore；worker的Jittor身份、CUDA参数、
前置契约与回退计数通过之后才进入ready。模型保持加载，重复请求不会重新加载。
首次JIT可能较慢；worker文件的`phase=worker_verified`不代替HTTP健康检查。

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
python examples/chat_client.py --model qwen3-jittor \
  --message "请用一句话回答：法国首都是哪里？" --stream
```

Qwen3示例关闭thinking模板，以便简短输出。已验收completion/chat、流式、批量prompt和
logprobs；未把官方列出的所有路由都当作已验收功能。Ctrl-C结束服务并释放worker。

## 4. 测量与回归

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model qwen3-jittor --prompt "The capital of France is" \
  --warmup 1 --requests 4 --concurrency 2 --max-tokens 16 \
  --output "$STATE/benchmark.json"
```

TTFT按首个非空文本计，token数来自服务端usage；预热不入统计，失败请求不会被悄悄删除。
这组数据是客户端端到端测量，含排队与网络开销，不能解释为设备kernel时间。
