# Installation and usage

[中文](quickstart.md) · [Documentation](index.en.md)

This guide uses Linux, Python 3.11 and a single CUDA device. Check [feature and hardware support](support.en.md) before running: current acceptance covers selected contracts; complete model serving remains experimental.

## 1. Prepare directories

Run these commands from the repository checkout in the same shell. Defaults apply when variables are unset; export your own values first to override them.

| Variable | Default | Meaning |
|---|---|---|
| `CUDA_HOME` | `/usr/local/cuda` | Complete CUDA 13.0.88 SDK, including cuDNN |
| `JITTOR_GPU` | Existing `CUDA_VISIBLE_DEVICES`, otherwise `0` | Devices exposed to this process |
| `MODEL_DIR` | `$STATE/models/Qwen3-0.6B` | Local model directory |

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

Defaults select paths; they do not install CUDA or download model weights. Place the model described in section 4 at `MODEL_DIR`, or point it to an existing copy. On a shared machine, use the assigned device. Before proceeding, confirm these paths resolve:

```bash
"$CUDA_HOME/bin/nvcc" --version
ls "$MODEL_DIR/config.json"
```

`STATE` keeps local files outside the checkout. Change it if you want a different location:

```text
$STATE/
├── venv/       Python environment
├── jittor/     Jittor runtime files and compilation cache
├── tmp/        Temporary files
├── models/     Default location for local models
└── shim/       Torch compatibility entry
```

`JITTOR_HOME` selects Jittor's runtime root, where Jittor creates its own cache subdirectories. The directory name is arbitrary and does not change your user HOME. Use separate `STATE` directories for independent test or benchmark runs.

## 2. Install dependencies

```bash
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install -c requirements/engine-0.29.0.constraints.txt .
export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
python -m pip check
```

Installation resolves the pinned Jittor and jittor-compat 2.0.2 source archives and vLLM 0.29.0. No manual core patch is required. The constraints apply to this Linux/Python 3.11 recipe.

## 3. Enable the Jittor frontend

Configure the CUDA build and device first:

```bash
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export JITTOR_CUDA_WHEEL_DISABLE=1
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_VISIBLE_DEVICES="${JITTOR_GPU:?set JITTOR_GPU to an allocated GPU}"
```

Then deploy the Torch compatibility entry and configure the runtime:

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

The shim gives `import torch` the Jittor frontend in both parent and spawned child processes, without overwriting native Torch files. The adapter is discovered automatically through `jittor.module_patches`.

These settings select the current single-device experimental path. JIT needs the complete SDK, including runtime, CRT, NVVM/libdevice, CCCL, math libraries and cuDNN. Use a separate environment for PyTorch comparisons without these shim settings.

## 4. Offline generation with the official Python API

Use `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`.
`MODEL_DIR` must contain config, tokenizer and complete weights. Weight SHA256:
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
The repository does not store or automatically download weights.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 python examples/offline_inference.py \
  --model "$MODEL_DIR" --prompt "The capital of France is" \
  --max-tokens 12 --seed 7 --max-model-len 128 \
  --kv-cache-memory-bytes 134217728
```

The [example](../examples/offline_inference.py) uses upstream `from vllm import LLM, SamplingParams`
and `LLM.generate()` with their official argument semantics. vLLM 0.29.0 has no `vllm generate`
subcommand. `vllm run-batch` exists but is not accepted here. The offline recipe explicitly disables
EngineCore multiprocessing while serving enables it.

## 5. Official OpenAI server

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

This is the `vllm` executable installed by upstream; upstream owns its model positional argument,
HTTP lifecycle and request processing. `--worker-extension-cls` is the official extension interface
for maintainer worker evidence, not a replacement worker. Device verification is described in the [testing guide](testing.en.md).

Once the server is running, send requests from another terminal with the environment above configured:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
python examples/chat_client.py --model qwen3-jittor --message "What is the capital of France?" --stream
```

Cold JIT may take time. The client disables Qwen3 thinking for short answers. Stop serving with
Ctrl-C; maintainer acceptance should also verify child-process exit.

More usage examples: [official tutorials](upstream-guide.en.md). Benchmark workloads: [benchmarks](benchmarks.en.md). Device identity and acceptance: [testing](testing.en.md).

## 6. Diagnostics

```bash
jittor-vllm doctor --device cuda
jittor-vllm doctor --runtime --device cuda
```

The first command checks installation metadata; the second runs CUDA contracts on the selected device. Both use the environment configured above.
