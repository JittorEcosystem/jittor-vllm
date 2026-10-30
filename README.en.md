# Jittor vLLM Adapters

[中文](README.md) · [Setup](docs/quickstart.en.md) · [Validation](docs/validation.en.md)

Run real vLLM on the Jittor Torch frontend. Development release **2.0.0.dev2** has been exercised
with Qwen3-0.6B on single-device CUDA, including the official OpenAI-compatible server.
This repository owns vLLM integration only.

| Capability | Delivered surface |
|---|---|
| Diagnostics | `doctor` checks installation/plugin/model metadata; `--runtime` executes device, memory, cumsum, KV-view and fallback checks |
| Offline generation | Local checkpoints, text/token prompts, length, seed, logprobs and JSON output |
| OpenAI API | Official async engine and HTTP stack, with real spawned-worker verification before serving |
| Exercised endpoints | Health, models, completion, chat, SSE, batched prompts, logprobs and unknown-model rejection |
| Client example | [Official OpenAI SDK client](examples/chat_client.py) |
| Measurement | [HTTP benchmark](tools/benchmark_http.py): TTFT, latency percentiles and server-reported token throughput |
| Maintenance | Layered contracts/integration tests, source/version matrix and artifact checks |

**Requires companion Jittor core fixes.** The validated core revision is
`40d4414f45b89b7cb7f5efdc06ca622b674d772a`, currently on a local branch, not merged/pushed upstream.
An older wheel carrying version 2.0.0 alone is insufficient. See [framework prerequisites](docs/framework-prerequisites.en.md).

After [setup](docs/quickstart.en.md), select a pinned local Qwen3-0.6B snapshot and external state:

```bash
jittor-vllm doctor --runtime --device cuda
jittor-vllm generate --experimental --model "$MODEL_DIR" \
  --prompt "The capital of France is" --max-tokens 12 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728
jittor-vllm serve --experimental --model "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728 \
  --evidence-output "$STATE/worker.json"
python examples/chat_client.py --model qwen3-jittor \
  --message "What is the capital of France?" --stream
python tools/benchmark_http.py --model qwen3-jittor \
  --prompt "The capital of France is" --warmup 1 --requests 4 \
  --concurrency 2 --max-tokens 16 --output "$STATE/benchmark.json"
```

Observed completion: `Paris. The capital of Italy is Rome...`. The same verified worker handled
multiple HTTP requests with one model load.

Validated configuration: Linux/Python3.11, pinned vLLM0.29.0, single CUDA, float32, eager, TP1,
TRITON_ATTN and the companion core fixes. Tiny Qwen3 tokens match independent PyTorch, with
maximum full-vocabulary logprob error `4.77e-7`. See [validation](docs/validation.en.md).
Multidevice, NPU, quantization, LoRA and production throughput are not accepted here. The legacy
FlashAttention adapter does not match this 0.29 KV layout. Benchmark results describe measured
requests without claiming a speed advantage.

The `jittor_vllm_adapters` package uses the `jittor_vllm` entry in `jittor.module_patches`: before-import
setup and after-import adaptation share public transaction ownership/rollback. Serving additionally
uses a `vllm.general_plugins` worker guard. General framework implementation remains upstream.

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Real integration tests require explicit model/server prerequisites. Wheels carry implementation
only; source archives retain tests/examples/docs. General tensor/Torch fixes remain in core.
[Matrix](compatibility.json) · [Design](docs/repository-design.en.md) · [Migration](docs/migration.en.md)
· [License](LICENSE.txt)
