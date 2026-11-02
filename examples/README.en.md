# Upstream API and command examples

[中文](README.md) · [Setup](../docs/quickstart.en.md)

Install adapter 2.0.0.dev4 normally as described in setup. Pip automatically resolves vLLM 0.29.0
and the pinned Jittor / jittor-torch 2.0.2 source archives; then configure the Torch shim.
No manual patches are needed. Core integration PR #18059 is merged; installation needs no manual patches.

- Offline: [offline_inference.py](offline_inference.py) directly uses upstream `LLM`, `SamplingParams` and `LLM.generate()`; see setup for the command.
- Serving: official `vllm serve "$MODEL_DIR"`; setup lists the complete CUDA/eager arguments.
- [chat_client.py](chat_client.py): official OpenAI SDK, regular/streaming chat, thinking disabled for Qwen3.
- [HTTP benchmark](../tools/benchmark_http.py): real SSE, usage and failure records.

This version has no `vllm generate`. `vllm run-batch` exists but is not validated here. The repository
does not define a separate inference CLI. Old `jittor-vllm generate/serve` commands remain available
for reproducing historical evidence rather than recommended application use.

Existing single-CUDA/float32/Qwen3-0.6B evidence came from maintainer tools calling the real upstream
engine and HTTP implementation. Direct upstream entry points passed a separate recheck on 2026-11-01, recorded below.
Existing evidence retains its original core baseline; the new dependency identity needs separate revalidation. Multidevice, quantization and untested models are outside
acceptance. Synthetic checkpoints test numerical regression, not pretrained-language capability.

Official entry-point revalidation on 2026-11-01 passed: one direct API regression and seven HTTP regressions; Jittor CUDA ownership and zero fallback were checked before and after generation. See [validation](../docs/validation.en.md).

Official tutorials and feature index: [pinned upstream guide](../docs/upstream-guide.en.md). Support scope and evidence template: [support policy](../docs/support-scope.en.md).

[Feature support matrix](../docs/support-matrix.en.md)

The current 2.0.2 prerequisite has bounded [official-test acceptance](../docs/official-tests-2026-11-02.en.md); the model/service examples retain historical 2.0.1 evidence and are not relabeled as a new full-model acceptance.
