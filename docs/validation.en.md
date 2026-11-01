# Runtime validation

[中文](validation.md) · [Machine record](validation.json) · [Recipe](../profiles/qwen3-0.6b-cuda-eager.json)

- Date: 2026-10-30.
- Status: single-CUDA functional validation, not whole-library/model-family/production acceptance.
- Adapter: 2.0.0.dev2 development code; framework code `40d4414f45b89b7cb7f5efdc06ca622b674d772a`.
- Upstream: vLLM0.29.0 at `98dff2a81d747d1dba01a47f939f48c3526d4206`, Transformers5.13.0.
- Environment: Python3.11, RTX4090, NVCC13.0.88, CUDA runtime13.0.96, Triton3.7.1; dependency checks passed.
- Owner: repository maintainers. Revalidate on framework/private API, environment, model, hardware or protocol changes.

| Scenario | Observed result |
|---|---|
| Runtime doctor | Real frontend/CUDA, memory query, int32 cumsum, strided dtype-view pointers/writeback and zero fallback passed |
| Tiny Qwen3 reference | Same weights/input `[1,7,13,5]`; Jittor and binary PyTorch2.13.0+cu130 produce `[96,63,84]`; all128 logprobs across three steps differ by at most `4.76837158203125e-7` |
| Pretrained Qwen3-0.6B | 596,049,920 parameters are Jittor Vars on CUDA; 12 generated tokens, fallback delta0 |
| Official HTTP | A distinct spawned worker is checked before serving; repeated requests reuse one model load |
| HTTP cases | Health/models, repeated completion, Chinese chat, SSE, two-prompt batch, finite logprobs and unknown-model404 passed |
| Official SDK | Real streamed client returned `法国首都是巴黎。` |
| Benchmark | One warmup, four measured requests, concurrency2,16 tokens/request;64 output tokens, four successes, no failures |

Observed completion of `The capital of France is`:
`Paris. The capital of Italy is Rome. The capital of`.
Model revision: `Qwen/Qwen3-0.6B` / `c1899de289a04d12100db370d81485cdf75e47ca`;
weight SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
The synthetic tiny checkpoint is separate; its parity result does not establish full pretrained-model parity.

The small HTTP sample measured3.78 output tokens/s, TTFT p50/p95 1.20/1.64s, total-latency
p50/p95 2.54/12.89s. It includes queue, eager and client costs. Performance remains unoptimized;
this is not evidence of a speed advantage.

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
# Configure the shim/environment from quickstart first.
JITTOR_VLLM_TEST_MODEL="$TINY_MODEL_DIR" \
  python -m pytest -q --adapter-suite runtime tests/test_generation_integration.py
JITTOR_VLLM_TEST_BASE_URL=http://127.0.0.1:8000 SERVED_MODEL=qwen3-jittor \
  python -m pytest -q --adapter-suite runtime tests/test_server_integration.py
```

Selected integration tests fail when prerequisites are missing. The generation fixture uses
small-model token inputs and16MiB KV cache; do not apply that capacity to large models.
`JITTOR_VLLM_TEST_USE_INSTALLED=1` uses `-I` for the legacy wrapper; the upstream API test retains the shim, removes checkout paths and runs in a temporary directory. Seven real HTTP
integration cases passed. Host contracts, functional integration and numerical references are distinct.

Core validation:327 CPU core passes,45 skips, one expected failure; relevant structure checks
passed after corrections. CUDA:11 dtype-view,3 memory,4 cuFFT,5 softmax checks; full Triton file
23 passes/3 multidevice skips with only one allocated GPU. Framework fixes remain local/unmerged.

The [record](validation.json) includes artifact and wheel digests. The core/frontend wheels were
compared against1166/182 payload files of the framework source. Raw artifacts remain unversioned
under `$JITTOR_LAB_ROOT/_state/vllm-product/20261030/`.

Unverified: other accelerators, multidevice, quantization, LoRA, speculative decoding, training,
all upstream HTTP routes and production throughput. HTTP readiness measures initialization fallback;
offline generation additionally checks counters after decoding. These scopes are not conflated.

## Installed-package recheck (2026-10-31)

The installed wheel was run with `-I` outside the checkout: one real generation integration and seven HTTP integration cases passed. The official SDK again returned “法国首都是巴黎。” All16 runtime Python payloads match the current source. The host run had278 passes; after restoring the README plugin-boundary description, the one failed check passed on targeted rerun:279 host contracts in total,18 runtime cases deselected and15 runtime/integration files excluded before host collection.


## Official entry-point recheck (2026-11-01)

Status: passed within the bounded CUDA recipe above. Adapter code commit:
`4369cfcc75821180c11c5764eadc6b605396a1b9`. Framework/upstream baselines, ownership and review triggers remain as recorded above.

- Official `LLM.generate()`: one real regression passed, importing vLLM directly without a
  generation wrapper. All 656,256 tiny-model parameters were Jittor CUDA Vars; tokens
  `[96,63,84]` matched the existing independent reference. Worker RPC reported fallback 0
  before and after generation and correctly identified in-process execution.
- Official `vllm serve`: the installed distribution ran outside the checkout through
  `vllm.entrypoints.cli.main:main`; seven HTTP regressions passed. The separate spawn worker
  held 596,049,920 Jittor CUDA parameters. Fallback remained 0 after all requests and extra
  generation. The 12-token completion matched the previous result; Chinese chat answered
  “法国首都是巴黎。”.
- Evidence used the official worker extension and collective RPC, with a loopback development
  endpoint enabled only for validation. This is not a required user setting and does not add
  the legacy wrapper's pre-readiness handshake to the upstream launcher. The server and its
  worker were stopped after validation.
- All 285 host contracts and metadata/artifact checks passed. All 16 installed runtime files
  matched source; wheel/sdist boundaries passed.

The first server attempt was rejected by upstream memory admission while another workload used
GPU memory; validation completed on an idle device of the same model. Broken temporary CUDA
links were restored to the complete 13.0.88 toolchain. Raw artifact digests are recorded under
`upstream_entrypoints_recheck` in [validation.json](validation.json); October evidence retains
its original entry points.
