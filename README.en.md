# Jittor vLLM Adapters

[中文](README.md) · [Setup](docs/quickstart.en.md) · [Validation](docs/validation.en.md)

A `jittor.compat` adapter for pinned **vLLM 0.29.0**. Applications retain upstream
`vllm serve` and Python `LLM.generate()`. This repository does not replace the `vllm` command
or define a separate inference product. The adapter release is **2.0.0.dev4**;
each downstream project has its own adapter repository.

| Maintained here | Interface or validation |
|---|---|
| vLLM-specific integration | Installed plugin discovered by the Jittor Torch frontend |
| Version admission | Require `vllm==0.29.0` before activation; source digests guard private import changes |
| Offline example | [offline_inference.py](examples/offline_inference.py), using upstream `LLM.generate()` |
| OpenAI serving | Official `vllm serve` with the limited runtime recipe |
| Client example | [Official OpenAI SDK client](examples/chat_client.py) |
| Diagnostics and measurement | `jittor-vllm doctor`, [HTTP benchmark](tools/benchmark_http.py) |
| Maintenance | Host/runtime/integration layers, version matrix and packaging checks |

**Normal installation automatically installs Jittor core and frontend 2.0.2; no manual patches are needed.**
Dependencies pin source archives at official repository commit `10eee84f7f7ab6af26f0e96415297dc40ed3ab9e`.
[Core integration PR #18059](https://github.com/Jittor/jittor/pull/18059) is merged into `2.0-refactor`.
Normal upgrades and 85 official tests were rechecked on 2.0.2; historical API/service evidence retains its 2.0.1 baseline.
See [prerequisites](docs/framework-prerequisites.en.md).

## Upstream interfaces

Complete [setup](docs/quickstart.en.md) first: pinned dependencies, Jittor Torch shim, complete
CUDA toolkit and local model. Installing this adapter alone does not switch an arbitrary existing
PyTorch environment to Jittor.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 python examples/offline_inference.py \
  --model "$MODEL_DIR" --prompt "The capital of France is" --max-tokens 12 \
  --max-model-len 128 --kv-cache-memory-bytes 134217728

VLLM_ENABLE_V1_MULTIPROCESSING=1 vllm serve "$MODEL_DIR" \
  --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 \
  --dtype float32 --enforce-eager --compilation-config '{"mode":0}' \
  --attention-config '{"backend":"TRITON_ATTN"}' \
  --tensor-parallel-size 1 --pipeline-parallel-size 1 --data-parallel-size 1 \
  --api-server-count 1 --max-num-seqs 1 --max-num-batched-tokens 128 \
  --no-enable-chunked-prefill --no-enable-prefix-caching --no-async-scheduling \
  --disable-custom-all-reduce --max-model-len 128 \
  --kv-cache-memory-bytes 134217728 --seed 7
```

Version 0.29.0 has no `vllm generate` subcommand: use `LLM.generate()` offline.
Its `vllm run-batch` command is not validated here. Historical `jittor-vllm generate/serve`
commands remain validation tools, not application entry points or replacements for upstream.

## Existing evidence

Maintainer tools previously exercised the real vLLM engine and official HTTP implementation with
single CUDA, float32, eager, TP1, TRITON_ATTN and Qwen3-0.6B. Observed completion:
`Paris. The capital of Italy is Rome...`; Chinese chat returned `法国首都是巴黎。`.
Tiny Qwen3 full-vocabulary logprobs differed from independent PyTorch by at most `4.77e-7`.
See [validation](docs/validation.en.md).

A separate 2026-11-01 recheck passed one direct API and seven HTTP regressions, with Jittor CUDA
ownership and zero fallback verified before and after generation. Multidevice, NPU,
quantization, LoRA, all-model coverage and production throughput remain unvalidated. The legacy
FlashAttention adaptation does not match the 0.29 KV layout; this recipe uses TRITON_ATTN.

The package uses `jittor_vllm` in `jittor.module_patches`: before-import extension preparation and
after-import adaptation use public transaction ownership/rollback. `vllm.general_plugins` supplies
the runtime guard. General tensor and Torch semantics remain in Jittor / jittor.compat.

## Development

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Wheels contain adapter implementation; source archives retain tests/examples/docs. Keep raw logs,
models and caches outside the checkout. [Matrix](compatibility.json) · [Design](docs/repository-design.en.md)
· [Migration](docs/migration.en.md) · [License](LICENSE.txt)

Official tutorials and feature index: [pinned upstream guide](docs/upstream-guide.en.md). Support scope and evidence template: [support policy](docs/support-scope.en.md).

[Feature support matrix](docs/support-matrix.en.md)

Current round: [85 official test results](docs/official-tests-2026-11-02.en.md).
