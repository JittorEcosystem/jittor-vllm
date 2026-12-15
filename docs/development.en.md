# Development and maintenance

[中文](development.md) · [Documentation](index.en.md)

## Code ownership

Each downstream library has an independently released adapter. General operators, storage and devices belong in Jittor; public Torch APIs and semantics belong in compat. This repository owns vLLM-specific integration.

`jittor.module_patches` supplies before-import / after-import registration through public ownership/rollback transactions. `vllm.general_plugins` supplies worker runtime checks. Do not mutate framework namespaces to simulate support.

## Attention backend and graph replay

vLLM 0.29's FlashAttention backend stores the KV cache as
`[blocks, kv_heads, block_size, 2*head_dim]`, while this adapter's paged
attention reads `[blocks, 2, block_size, kv_heads, head_dim]`. The two are not
the same memory order, so the default backend is `TRITON_ATTN`. Triton kernels
are opaque to Jittor's automatic graph replay (a trace containing a Triton
launch is refused), so every decode step rebuilds the model graph. That is the
current limit on offline generation performance.

Do not enable automatic graph replay for vLLM serving. The attention metadata
(block table, slot mapping, sequence lengths) lives in the forward context
rather than in the module call's arguments, so a replay freezes the first
captured metadata and then decodes from stale cache positions; the measured
output degrades to repeated phrases. The experimental Jittor decode path
(`JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1`) likewise requires
`JT_AUTO_GRAPH_REPLAY=0` at launch; it refuses to install while replay is on.
Once prompt processing is over, that path keeps one contiguous mirror of the
per-layer cache: the cache vLLM hands over is a strided view, and Jittor's
advanced-index write and gather transpose the whole page table around it; the
mirror turns both into ordinary copies (offline generation batch1 19.3 to
26.1 tok/s and batch8 136.1 to 175.3 tok/s, with token ids identical to the
path without it). `JITTOR_VLLM_DECODE_MIRROR=0` disables the mirror. Decode attention is likewise one CUDA kernel per layer now (the paged
gather, layout change, masked softmax and both matmuls in a single launch;
`JITTOR_VLLM_FUSED_ATTN=0` disables it): offline generation batch1 30.0 to
33.5 and batch8 195.9 to 220.6 tok/s, with token ids identical to the
unfused path. Qwen3's q/k RMSNorm and RoPE likewise fuse into one CUDA kernel per half (`JITTOR_VLLM_QK_FUSED=0` disables it; the KV write reuses one block/offset split per step's slot mapping (`JITTOR_VLLM_SPLIT_CACHE=0` disables it), worth about 3% in a same-job A/B): batch1 33.5 to 42.9 and batch8 220.6 to 275.6 tok/s, ids unchanged. When the attention result already has the output buffer's shape the identity reshape is skipped (alternating A/B: about 7% less wall time at batch1 and 2.5% at batch8). When the shapes match the result buffer is swapped in instead (`output.swap`, `JITTOR_VLLM_OUT_SWAP=0` disables it), a further 3.4% at batch1 and 3% at batch8 in alternating A/B. Since this copies the whole per-layer mirror, it is only taken when that mirror is at most 16 MiB and float32 (tunable via `JITTOR_VLLM_COPY_SCATTER_MAX_BYTES`); larger caches keep the in-place write and its sync. The attention result is written back by rebinding the buffer instead of assigning through a slice (`JITTOR_VLLM_OUT_ASSIGN=0` disables it): about 3% less wall time at both batches in an alternating same-process A/B. Decode KV writes are a functional copy-scatter (the kernel returns the updated mirror, so the graph tracks the dependency and the per-layer setitem + assign + sync disappear; `JITTOR_VLLM_COPY_SCATTER=0` disables it): alternating same-process A/B gives batch1 1.288 to 1.064 s (+17%) and batch8 1.562 to 1.280 s (+18%), ids unchanged. That copy-scatter and the decode attention now run as one two-output kernel: a single launch returns both the updated mirror and the step's attention result (the current position's K/V come straight from the kernel inputs), saving one launch per layer; alternating A/B gives batch1 1.096 to 1.059 s and batch8 1.295 to 1.270 s (+2.0%), ids unchanged. `JITTOR_VLLM_FUSED_ATTN_COPY=0` disables it and restores the two-launch copy-scatter followed by attention. Later decode steps write that cache in place by passing it as an explicit `jt.code` output (the first step per layer still materializes a native mirror through the copy path; after that only the step's R rows are written; `JITTOR_VLLM_INPLACE_UPDATE=0` disables it): alternating A/B gives batch8 1.2895 to 1.2726 s (+1.3%), ids unchanged. The decode kernels no longer bake request or token counts into their source; the counts come from the input shapes at run time. The JIT cache is keyed by source and shapes, so an inlined count compiled a fresh kernel for every batch size the server saw (about 3.3 s each); with `in0_shape0` one kernel serves every count (3.3 s on the first call, under 1 ms afterwards), ids unchanged. The packed-qkv split and the q/k norm+rope now run as one three-output kernel (`JITTOR_VLLM_QKV_FUSED=0` disables it): batch1 46.7 to 49.0 and batch8 301.5 to 323.8 tok/s, ids unchanged.

## Using this repository as a template

Reuse directory responsibilities, test layers, record schemas and checks. Replace package names, entry points and pinned upstream versions, and generate the support table from the new project’s test results.

| Content | Maintained location |
|---|---|
| Installation versions and source constraints | `pyproject.toml`, `compatibility.json` (checked by CI) |
| Original upstream files and identity | `upstream/vllm/`, `upstream/lock.json` |
| Discovered capabilities | `upstream/catalog.json` |
| Feature × hardware claims | `support/scope.json` |
| Current accepted nodes and versions | `support/results.json` |
| Readable support table | Generated `docs/support.md` / `support.en.md` |
| Logs, caches, models and benchmark output | External run directories |

Record fields: [support guide](../support/README.en.md).

## Updating

1. Synchronize the remote while preserving local work and record the baseline.
2. Pin the upstream version/commit. Preserve original assertions, fixtures and licenses when refreshing the snapshot; verify per-file hashes.
3. Reproduce minimally and fix the responsible repository. Separate caches across backends and serialize initial JIT compilation.
4. Run real tests on the target chip with an independent native reference. Record the hardware and actual device placement.
5. Update current results and matching backend claims with hardware, versions and nodes.
6. Run the checks below and commit; Git retains historical results.

```bash
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/check_compatibility.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Wheels contain runtime implementation only; sdists retain tests, documentation and support configuration. Adding a backend requires evidence schemas, tables, execution probes and negative tests.

The support table groups unit tests and example tasks. Configuration details and device evidence are in the validation records.

[Ascend ACL single-repository candidate](ascend.en.md) describes stock-framework operator scope and model blockers.

## Explicit CPU dense GEMM

With the real CPU profile (`JT_BACKEND=cpu`, `JITTOR_VLLM_PLATFORM=cpu`), `JITTOR_VLLM_CPU_UNQUANTIZED_GEMM=1` selects public `torch.nn.functional.linear` for the pinned vLLM unquantized weight postprocessor. The existing Jina CPU profile uses the same implementation. This path preserves actual Parameters and does not advertise AMX, oneDNN, or packed weights; subsequent Parameter replacement remains visible to execution. Retired meta parameters retain upstream's metadata-only operator registration without reading or materializing storage. Actual dense parameters must be CPU FP32/FP16/BF16 matrices.

This is a weight-postprocessing and CPU GEMM integration, not acceptance of the original CPUWorker, an AsyncMP service, or an accelerator. The original CPUWorker placeholder stream/event shim is outside this integration.

## Explicit CPU pooling worker

`JITTOR_VLLM_CPU_POOLING_ENGINE=1`, together with the Jina profile and public `worker_cls=jittor_vllm.cpu_pooling_worker.CPUPoolingWorker`, connects the original V1 GPUModelRunner model loading, complete profile/warmup, request scheduling and pooling. The worker owns real CPU synchronization and singleton MPI lifecycles. Admission requires the pinned pretrained Jina weights, synchronous eager execution, the uni executor and complete noncausal requests; prefix caching, chunking, quantization, distributed and speculative configurations are refused. CPU FP32, FP16 and BF16 admission is separate from actual model acceptance at each precision.

The CPU metadata provider preserves real sequence boundaries. NumPy buffers hold writable allocation leases from the public native DataView. The upstream CPUWorker placeholder stream/event shim is not imported; ACL/CUDA branches retain their behavior. Preserve the original model revision, dtype, dimensions and normalization contract: development FP32 runs do not replace acceptance of the default auto entry point. Original HTTP/AsyncMP and device acceptance each require their own execution evidence.

## Explicit CPU causal worker

`JITTOR_VLLM_CPU_CAUSAL_ENGINE=1`, `JITTOR_VLLM_CPU_UNQUANTIZED_GEMM=1`, and both CPU backend flags select the public `CPUCausalPlatform` / `CPUCausalWorker` for the real V1 runner with unquantized OPT-125m. Include the platform entry point in `VLLM_PLUGINS=jittor_vllm_runtime_guard,jittor_vllm_acl`; do not also set `VLLM_TARGET_DEVICE=cpu`, which bypasses platform plugins. The actual CPU Core must match its sources, with `JT_AUTO_GRAPH_REPLAY=0`. This does not claim ACL or V2 support.

Original loading, profiling, complete warmup, scheduling and sampling remain intact. The worker supplies real CPU synchronization, singleton MPI lifecycle and writable KV storage. CPU attention uses `[blocks, heads, tokens, K||V]`, current metadata and independent block snapshots. Only real `auto` / `tensorizer` weight loading is admitted; dummy loading, quantization, multiple ranks, asynchronous scheduling, chunking, prefix caching and graph capture are refused. The original Tensorizer loader does not restore CPU callable attributes. The worker invokes original unquantized Linear/Embedding postprocessing to register verified `F.linear`, preserving loaded Parameters.

Defaults are applied before original EngineArgs resolves optional values. CPU request/batch defaults apply only when absent; explicit unsupported features are refused, while model length, dtype, sampling and KV budgets remain unchanged. CPU defaults are eager execution, two concurrent sequences and a 256 MiB KV budget. Original profiling and actual available Host memory checks precede allocation. Original examples, real HTTP/AsyncMP and numerical acceptance require separate complete execution evidence; component tests do not replace them.

The original V1 slot-mapping registry retains registration and key expansion; its CPU warmup executes the same exact Host-metadata provider used by requests, including split KV blocks. Startup failures release only the worker-owned groups and preserve the original exception.
## Complete ACL vocabulary weight loading

For single-rank unquantized ACL vocabularies, loading assembles the original loader’s valid shard rows and zero padding, then writes the complete owning weight once through public `Parameter.copy_`. The tied embedding/LM head keeps the same Parameter identity, avoiding writes to detached `.data` copies of materialized ACL slices. Quantized, packed, multi-rank and other layer types retain the original loader. General Framework view semantics are unchanged. Host numerical regression is separate from ACL and full workflow acceptance.

This repairs loading from the original checkpoint; it cannot recover an old vocabulary already serialized as zeros. Preserve the old Tensorizer archive and its results. Regenerate through the original public serialization entry, then verify valid vocabulary rows and zero padding before full-model acceptance.

The original Tensorizer auxiliary-artifact stage can explicitly select `JITTOR_VLLM_CPU_TENSORIZER_METADATA_ONLY=1`. This requires the CPU causal profile above and reuses the existing metadata-only HTTP policy for the fixed model revision. Call `acl_tensorizer_metadata.launch_environment(original_serialize=True)` before importing the HF SDK, and wrap the original serialization entry in `metadata_requests(original_serialize=True)`. Only reviewed metadata GET/HEAD requests are admitted; model and auxiliary bodies must come from the genuine local cache, and external body downloads remain refused.

## Original demonstration API server

`jittor-vllm-acl example <original examples/applications/api_server/server.py> -- --model <qualified OPT archive> --load-format tensorizer --dtype bfloat16` selects a separate, exact-source-qualified AsyncMP service path. It retains the official server/client, `AsyncLLMEngine.from_engine_args`, `/generate` and newline JSON streaming protocol. The actual original client attests its Worker before HTTP binding. The original launcher's configured timeout/drain remains intact; handshake/HTTP failures and normal completion also clean up that client. Constructor failures retain upstream cleanup. Host admission does not certify accelerator execution, either original client mode or complete shutdown.

## Explicit HTTP output-task teardown

Explicit ACL HTTP or the CPU Jina/causal development profiles above (`spawn`) install a source-bound `AsyncLLM.shutdown` wrapper through the public after-import transaction. It preserves the complete original shutdown. After the manager finishes its original timeout/drain, but before BackgroundResources closes the transport, an original loop helper checks the real OutputProcessor pending count. The original cancellation helper runs only after the consuming loop observes zero pending requests. A queued final response retains upstream processing and errors. Cross-thread callbacks are submitted without waiting for the event loop; on-loop callbacks run directly. Ordinary CUDA/default profiles do not install it.

Installation and invocation check the exact distribution version, five source files and wheel RECORD, loaded functions and original cleanup AST. Public rollback restores both methods and removes the ownership record; queued callbacks stop cancelling tasks after ownership is released. Cancellation errors propagate when original cleanup succeeds; original cleanup errors take precedence and retain exception context. EngineDeadError outside shutdown is not filtered. Original-method asyncio/real ZMQ lifecycle regression is separate from model/HTTP and device acceptance; historical service error logs remain unchanged.

The original-method replay needs an independent PyZMQ Host environment and existing distribution files. It takes CodeTypes from complete original-file compilation without executing vLLM package initialization, constructing a model or loading a Core:

```bash
python -I tools/check_async_shutdown_lifecycle.py \
  --vllm-site /path/to/existing/site-packages \
  --compat-source /path/to/installed/jittor/compat \
  --output /path/to/private/evidence
```

## ACL source metadata parsing

Private source checks still discover distributions, read complete METADATA/RECORD contents and validate versions, WHEEL, target RECORD entries, source SHA/size, path ownership and live objects on every call. Only Name/RECORD parsing is reused for identical freshly read text. Unknown distribution types use the original public parser; RECORD parser or CSV configuration changes invalidate its parse. The Name cache retains only the latest successful inventory and RECORD retains one latest input. Source acceptance and Core currentness are never cached.

Each scan invalidates the standard-library finder inventory so same-timestamp additions or removals cannot hide conflicting distributions; pure content parsing remains cached.

## Original run-batch entry

The public ACL entry accepts the original `run-batch -i INPUT -o OUTPUT --model <qualified OPT checkpoint> --load-format tensorizer` command and forwards every argument to the unchanged vLLM CLI and batch runner. It reuses the guarded AsyncMP Worker handshake, formal model loading/warmup and original context cleanup. JSONL handling, request options, custom_id, outputs and errors remain upstream behavior. Model admission still requires the authenticated OPT Tensorizer profile; the original Llama example, other architectures and remote/S3 variants require independent assets and complete acceptance. Command admission is not feature acceptance. Host checks load no Core and perform no inference.

## Original single-rank pause/resume entry

The explicit ACL basic AsyncMP profile accepts `jittor-vllm-acl example <original examples/features/pause_resume/pause_resume_offline.py> --`. The launcher checks the original example, AsyncLLM, EngineCore and Scheduler sources and reuses the real spawn lifecycle. It preserves the OPT model ID, `dtype=auto`, 30-token random sampling, three-second pause, original assertions and shutdown. Asset inspection uses the existing pinned local HF snapshot without changing the example's arguments.

This entry does not require a Tensorizer archive or its crypto dependencies and does not select single-process execution for the asynchronous example. Basic model, device and source guards remain. DP4, V2 and other models are excluded. Host argument/source tests do not establish real pause, token or device acceptance.

## Explicit ACL V1 grammar masking

The existing ACL basic V1 profile, excluding private Generator, installs a transaction-owned grammar provider for pinned vLLM and xgrammar sources. It retains original request ordering, speculative row offsets, CPU metadata staging and asynchronous device copies. Actual logits and masks must pass real ACL residency and frontend ownership checks. Signed int32 low-32-bit decoding uses positive int64 bit powers and BitwiseAnd, without changing device names or global xgrammar backend selection.

Comparison against the original Native CPU kernel qualifies math and Host source checks only. It does not replace ACL or complete Support acceptance. This candidate has no NPU evidence and changes no historical PASS, FAIL or Support counts.

V1 compact-mask construction retains the original Host staging tensor and pin_memory argument. Jittor `.numpy()` returns a snapshot, so the assembled data is published through public `copy_(torch.from_numpy(array))` before the original H2D copy. It does not depend on NumPy/Tensor shared storage. Actual logits masking remains on its original device.
