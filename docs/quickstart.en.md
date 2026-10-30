# Setup, generation and serving

[中文](quickstart.md) · [Framework prerequisites](framework-prerequisites.en.md)

Validated configuration: Linux x86_64/Python3.11, vLLM0.29.0, Transformers5.13.0, one CUDA GPU,
float32/eager/TP1/TRITON_ATTN. Testing used RTX4090 and a complete NVCC13.0.88 toolkit.
Other device/precision/model combinations are not accepted by this result.

## Environment

Obtain the companion core/frontend wheels first. The candidate environment redirects `import torch`
to Jittor. Keep a separate real-PyTorch reference environment without the candidate PYTHONPATH.

```bash
python3.11 -m venv "$ENV"
"$ENV/bin/python" -m pip install -c requirements/engine-0.29.0.constraints.txt vllm==0.29.0
"$ENV/bin/python" -m pip install --no-deps "$CORE_WHEEL" "$COMPAT_WHEEL"
"$ENV/bin/python" -m pip install --no-deps .
export PATH="$ENV/bin:$CUDA_HOME/bin:$PATH"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export JITTOR_CUDA_WHEEL_DISABLE=1
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_VISIBLE_DEVICES=<allocated-gpu>
export JITTOR_HOME="$STATE/jittor-home"
export TMPDIR="$STATE/tmp"
mkdir -p "$TMPDIR"
STUBS=$("$ENV/bin/python" -c 'import importlib.metadata as m; print(m.distribution("jittor-torch").locate_file("jittor/compat/shim/resources/stubs"))')
export PYTHONPATH="$STUBS${PYTHONPATH:+:$PYTHONPATH}"
"$ENV/bin/python" -m pip check
jittor-vllm doctor --device cuda
jittor-vllm doctor --runtime --device cuda
```

Constraints describe the observed Linux/Python3.11 dependency closure. The Jittor compiler is
configured separately: this recipe uses a complete NVCC13.0.88 SDK including runtime, CRT,
NVVM/libdevice, CCCL, math libraries and cuDNN, with automatic component discovery disabled.
`nvcc --version` alone does not establish completeness. Keep state/artifacts outside the checkout.
Default doctor is metadata-only; `--runtime` performs real CUDA work.

## Model and generation

Validated snapshot: `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`.
It needs config/tokenizer/weights. Weight SHA256:
`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
Weights are not stored or automatically downloaded by this repository.

```bash
jittor-vllm generate --experimental --model "$MODEL_DIR" \
  --prompt "The capital of France is" --max-tokens 12 --seed 7 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728 \
  --output "$STATE/generation.json"
```

Token-ID inputs support tokenizer-free tiny fixtures. `--logprobs N` returns actual probabilities;
`-1` requests the full vocabulary for small parity cases. Synthetic fixtures are distinct from
pretrained-language-model validation.

## Official OpenAI server

```bash
jittor-vllm serve --experimental --model "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728 --seed 7 \
  --evidence-output "$STATE/worker.json"
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
python examples/chat_client.py --model qwen3-jittor \
  --message "What is the capital of France?" --stream
```

The official async engine/HTTP stack spawns EngineCore. Real worker identity, CUDA parameters,
contracts and fallback checks precede readiness. Repeated requests reuse the loaded model.
Cold JIT can take time; worker_verified evidence alone does not replace an HTTP health check.
The Qwen3 client example disables thinking for short answers. Completion/chat, streaming, batched
prompts and logprobs were exercised; other listed upstream routes are not automatically accepted.
Ctrl-C stops the service and worker.

## Measurement

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model qwen3-jittor --prompt "The capital of France is" \
  --warmup 1 --requests 4 --concurrency 2 --max-tokens 16 \
  --output "$STATE/benchmark.json"
```

TTFT starts at the first nonempty text, token counts come from usage, warmup is excluded and
failed requests are not silently dropped. Metrics are end-to-end client observations including
queue/network time, not kernel timings.
