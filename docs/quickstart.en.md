# Installation and usage

[中文](quickstart.md) · [Documentation](index.en.md)
Before installing this repository, existing users should run `python -m pip uninstall jittor-vllm-adapters`. The distribution is now `jittor-vllm` and its Python module is `jittor_vllm`; removing the old distribution prevents duplicate plugin registration.

In an existing environment, run `python -m pip uninstall jittor-torch` before installing this repository’s dependencies. The distribution is now `jittor-compat`; do not retain both packages because they own the same files. Python imports are unchanged.


This is a single-CUDA experimental recipe for Linux/Python 3.11 and a complete CUDA 13.0 toolkit. The current [support table](support.en.md) accepts selected contracts, not complete model serving. Other chips need their own validated recipes. Set ENV and STATE to external directories, CUDA_HOME to the SDK, and JITTOR_GPU to your allocated device.

## 1. Installation and frontend configuration

Run from this repository checkout. Normal pip installation resolves the pinned source archives
for Jittor core/frontend 2.0.2 and vLLM 0.29.0 automatically, without manual patches or wheel paths.
`ENV` is an isolated
candidate environment, `STATE` an external state directory, and `CUDA_HOME` the complete SDK.
Use a separate real-PyTorch reference environment without the candidate PYTHONPATH.

```bash
python3.11 -m venv "$ENV"
"$ENV/bin/python" -m pip install -c requirements/engine-0.29.0.constraints.txt .
export PATH="$ENV/bin:$CUDA_HOME/bin:$PATH"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export JITTOR_CUDA_WHEEL_DISABLE=1
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_VISIBLE_DEVICES="${JITTOR_GPU:?set JITTOR_GPU to an allocated GPU}"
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

Deploying the shim into a separate directory gives it precedence for `import torch` through
PYTHONPATH and includes optional-library stubs. Native Torch files are not overwritten. Both the
parent and spawned child use the same frontend. `jittor.module_patches` discovers the adapter;
installing the adapter without configuring the frontend is insufficient. The experimental
variable acknowledges the limited admission scope rather than defining another CLI.

Constraints capture the observed Linux/Python3.11 dependency closure, not a cross-platform lock.
Jittor JIT also needs the complete NVCC13.0.88 SDK with runtime, CRT, NVVM/libdevice, CCCL, math
libraries and cuDNN. `nvcc --version` is not a completeness check. This recipe disables automatic
CUDA component discovery and extension builds.

Maintainers can run `jittor-vllm doctor --device cuda` for metadata and
`jittor-vllm doctor --runtime --device cuda` for actual CUDA contracts. Diagnostics are not the
application's inference entry point.

## 2. Offline generation with the official Python API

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

## 3. Official OpenAI server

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
for maintainer worker evidence, not a replacement worker. The upstream command does not inherit
the old wrapper's `--evidence-output` file contract. Health alone cannot establish that Jittor CUDA
owns the model parameters; acceptance still requires worker identity and fallback evidence.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
python examples/chat_client.py --model qwen3-jittor --message "What is the capital of France?" --stream
```

Cold JIT may take time. The client disables Qwen3 thinking for short answers. Stop serving with
Ctrl-C; maintainer acceptance should also verify child-process exit.

More usage examples: [official tutorials](upstream-guide.en.md). Benchmark workloads: [benchmarks](benchmarks.en.md). Device identity and acceptance: [testing](testing.en.md).
