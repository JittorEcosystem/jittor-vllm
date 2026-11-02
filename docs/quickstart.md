# 安装与运行

[English](quickstart.en.md) · [文档首页](index.md)

本文使用 Linux、Python 3.11 和单张 CUDA 设备。运行前请查看[功能与芯片支持](support.md)：当前已验收部分契约，完整模型服务仍处于试验阶段。

## 1. 准备目录

以下命令在本仓库目录、同一个终端中执行。变量未设置时使用默认值；需要修改时，提前 `export` 自己的值即可。

| 变量 | 默认值 | 用途 |
|---|---|---|
| `CUDA_HOME` | `/usr/local/cuda` | 完整 CUDA 13.0.88 SDK，包含 cuDNN |
| `JITTOR_GPU` | 沿用 `CUDA_VISIBLE_DEVICES`，否则为 `0` | 本进程可见的设备 |
| `MODEL_DIR` | `$STATE/models/Qwen3-0.6B` | 本地模型目录 |

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-vllm}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export JITTOR_GPU="${JITTOR_GPU-${CUDA_VISIBLE_DEVICES-0}}"
export MODEL_DIR="${MODEL_DIR:-$STATE/models/Qwen3-0.6B}"
VENV_DIR="$STATE/venv"
export JITTOR_HOME="$STATE/jittor"
export TMPDIR="$STATE/tmp"
mkdir -p "$JITTOR_HOME" "$TMPDIR"
```

默认值只指定位置，不会安装 CUDA 或下载模型。请将第 4 节指定的模型放到 `MODEL_DIR`，或将它指向已有模型目录。共享机器上请使用分配给你的设备。继续前确认以下路径可用：

```bash
"$CUDA_HOME/bin/nvcc" --version
ls "$MODEL_DIR/config.json"
```

`STATE` 将本地产物集中放在仓库外；需要换位置时，修改它即可：

```text
$STATE/
├── venv/       Python 环境
├── jittor/     Jittor 运行文件与编译缓存
├── tmp/        临时文件
├── models/     本地模型的默认位置
└── shim/       Torch 兼容入口
```

`JITTOR_HOME` 指定 Jittor 的运行根目录，Jittor 会在其中创建自己的缓存子目录。目录名没有特殊要求，也不会改变用户的 HOME。独立测试和测速任务应使用各自的 `STATE`，避免共享编译缓存。

## 2. 安装依赖

```bash
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install -c requirements/engine-0.29.0.constraints.txt .
export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
python -m pip check
```

安装会自动取得固定提交的 Jittor、jittor-compat 2.0.2 和 vLLM 0.29.0，无需手动给核心打补丁。constraints 文件用于这里的 Linux/Python 3.11 配方。

## 3. 启用 Jittor 前端

先配置 CUDA 编译和设备：

```bash
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export JITTOR_CUDA_WHEEL_DISABLE=1
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_VISIBLE_DEVICES="${JITTOR_GPU:?set JITTOR_GPU to an allocated GPU}"
```

再部署 Torch 兼容入口，配置运行参数：

```bash
python -m jittor.compat.shim.deploy --target "$STATE/shim"
export PYTHONPATH="$STATE/shim${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export JT_BACKEND=cuda JT_USE_CUDA=1
export JITTOR_VLLM_EXPERIMENTAL_ENGINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_PLUGINS=jittor_vllm_runtime_guard
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
```

shim 让父进程和 spawn 子进程中的 `import torch` 都使用 Jittor 前端，不覆盖原生 Torch 文件。adapter 通过 `jittor.module_patches` 自动发现。

上述参数选择当前单卡试验路径。JIT 需要完整 SDK，包含 runtime、CRT、NVVM/libdevice、CCCL、数学库与 cuDNN。与 PyTorch 对比时，请使用另一套环境，不继承这里的 shim 配置。

## 4. 官方 Python API 离线生成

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

## 5. 官方 OpenAI 服务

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
  --worker-extension-cls jittor_vllm.worker.RuntimeEvidenceExtension
```

这是 vLLM 自己安装的 `vllm` 命令，模型位置参数、HTTP 生命周期及请求处理均由上游拥有。
`--worker-extension-cls` 是官方扩展接口，用于维护者读取 worker 证据，不替换 worker。
设备身份与验收方法见[测试说明](testing.md)。

服务启动后，在另一个已完成前述环境配置的终端中发送请求：

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
python examples/chat_client.py --model qwen3-jittor --message "法国首都是哪里？" --stream
```

首次 JIT 可能较慢。客户端示例关闭 Qwen3 thinking 模板，以便简短输出。
Ctrl-C 结束服务；维护者验收应确认子进程也已退出。

更多用法见[官方教程](upstream-guide.md)，常用负载见[测速指南](benchmarks.md)，设备身份和验收方法见[测试说明](testing.md)。

## 6. 环境诊断

```bash
jittor-vllm doctor --device cuda
jittor-vllm doctor --runtime --device cuda
```

第一条检查安装元数据；第二条在所选设备上执行 CUDA 契约。两者均使用前面配置的环境。
