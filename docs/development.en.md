# Development and maintenance

[中文](development.md) · [Documentation](index.en.md)

### Discarded output heads for the fixed Qwen3 sequence reward

The nonquantized Qwen3 sequence reward uses the discarded-head CPU metadata boundary only on CUDA, FP32, pooling and `convert=classify`, with one label, hidden size 1024, 28 layers and vocabulary 151936. Only references in the LM output head discarded by `StageMissingLayer` are replaced. Real embeddings, Transformer weights and the trained score head retain their loading path. Other models, dtypes, quantization and classification heads derived online from LM tokens keep the original implementation. This does not implement global meta tensors. Complete official offline and online acceptance is recorded separately from construction.

The fixed Qwen3-Reranker-0.6B additionally uses this initial discarded-head metadata boundary only on CUDA, FP32, TP1/PP1, unquantized pooling with the original `no/yes` two-token classification conversion. Model dimensions, vocabulary, tied configuration, and original construction/loading helper sources and signatures are guarded. Subsequent reconstruction of the real LM head, shared embeddings, checkpoint loading, `yes-no` weight derivation and deletion of the temporary head remain upstream operations outside this context. CPU metadata is never used for scoring. This local construction adaptation does not establish complete Score support.

## Code ownership

### Singleton audio batch axis in Whisper Encoder

The pinned vLLM 0.29 `WhisperEncoder.forward` already supports both unbatched two-dimensional audio features and three-dimensional batched features. On the CUDA frontend, inputs consisting entirely of two-dimensional Jittor features gain a read-only singleton batch axis and use the original function's three-dimensional Conv1d and concatenation path to produce the same `(B,T,D)` structure. Existing batched inputs and other backends retain their original path. No global Conv1d, Tensor, model weights or module registration is changed. The original source and signature are guarded, and installation rolls back through the public transaction mechanism. This shape compatibility does not establish full speech-model numerical or transcription correctness, nor performance equivalence.

The pinned vLLM `WhisperCausalConv1d.forward` separately adds a singleton batch axis only to nonempty two-dimensional CUDA FP32/FP16/BF16 inputs, calls the original method and removes that axis. Original causal padding, both convolutions, the encoder's per-audio loop and variable-length time concatenation remain unchanged, without converting the computation dtype. CPU, other dtypes, batched and empty inputs retain their original path. Module, convolution, padding and encoder source/signature guards and public transactional rollback protect this model-local patch; no Framework or global Conv1d change is made. Validation covers only local small-tensor shape and numerical comparisons. It does not establish complete execution of Voxtral's default BF16 model, realtime WebSocket or microphone workflows, or performance equivalence.

### Deployment envelope for pinned Perses dashboards

`python -m jittor_vllm.perses_dashboard --official-yaml <original-path>` emits the original resource as JSON by default. Explicit `--deployment-envelope native --project <project>` changes only the two pinned vLLM 0.29 YAML resources' `kind: PersesDashboard` discriminator to the `Dashboard` required by the Perses 0.55 native API and sets the project. Every `spec` field, order, variable, datasource and query is preserved. The environment must already provide PyYAML (a vLLM dependency). This command never writes the source, contacts a server or installs a runtime patch. Both filename and full source hash are guarded. This compatibility entry point does not claim that the original `percli apply` accepts the resource directly. Actual import and every real query require separate acceptance; successful conversion is not Support PASS.

Each downstream library has an independently released adapter. General operators, storage and devices belong in Jittor; public Torch APIs and semantics belong in compat. This repository owns vLLM-specific integration.

`jittor.module_patches` supplies before-import / after-import registration through public ownership/rollback transactions. `vllm.general_plugins` supplies worker runtime checks. Do not mutate framework namespaces to simulate support.

## Explicit Qwen3.5-4B inference

The default is `JITTOR_VLLM_QWEN35_MODE=off`. Select `eager` or `graph` before importing vLLM. Set `JT_AUTO_GRAPH_REPLAY=0` to avoid nested capture. See the [single-GPU recipe](benchmarks.en.md). Companion Jittor revision `ef3f6e59ce561c605345289d2e4e298b7c3baa6a` supplies `prepare_triton_call`, `InitializedOutput`, `storage_window`, `cublas_linear`, `prepare_bf16_linear` and `prepared_bf16_linear_bytes`. The declared pin `855ffe5c36df7d6063613deb0787871221728b45` lacks required interfaces. Build the matching core and compatibility packages separately. This experiment is outside the default support claim.

On import of the pinned Qwen GDN module, the experimental engine checks the distribution version, full file hash, class, method and decorator syntax. It removes the PyTorch full-graph compilation decorator only from `prepare_gdn_attention_core_inputs`. The upstream function body still implements the layout transformation.

At decoder construction, `JITTOR_VLLM_QWEN35_PACKED=auto` checks the public kernel APIs, SM 8.9 and free memory. It reserves 2 GiB plus 1 MiB per token in the configured batch limit for prefill and workspaces. It then queries `prepared_bf16_linear_bytes` in the core for the extra storage. Subsequent allocations may change the available capacity. Set the option to `0` to disable the extra layout.

| `projection_layout` | Extra memory with the companion build | Selection |
|---|---:|---|
| `packed` | 6,323,609,600 bytes | Multiple concurrent requests are possible and all layouts fit |
| `partial` | 4,683,571,200 bytes | Cache only input projections and the vocabulary projection with an inner dimension of 2,560. Prefer this for one-request engines or when only these layouts fit |
| `dense` | 0 | Packing disabled, unsupported platform or API, insufficient capacity, or a one-request engine without a suitable vector kernel |

Each 8 × 128 tile stores 12 bits of information per BF16 weight. A 32-bit header identifies up to three exponent-bit corrections among the 1,024 values. Out-of-range values or more corrections select a direct read of the original tile. The kernel restores the original BF16 bits before multiplication. Prefill can still use the complete matrix. Weight reload invalidates the projection caches and graphs.

Exact weight storage leaves the floating-point reduction order significant. Target projections of two to eight rows use ordered FP32 Tensor Core accumulation along K. Single-row acceleration is restricted to the tested SM 8.9 configuration with 128 SMs. Input projections use 32 interleaved sums and the vocabulary projection uses 16. Both use a tree with halving strides. Other single-row matrices, unmatched shapes and larger batches use cuBLAS. Recheck the independent PyTorch reference after changes to hardware, libraries or matrix dimensions.

This path checks pinned source hashes and the exact dense BF16 text layout. It requires V2, TP/PP/DP of one, Triton attention, no prefix caching and no vLLM graph capture. Quantization, LoRA, speculation and multimodal workflows are excluded. Ordinary autoregressive throughput is independent of speculative decoding support.

The model has 24 Gated DeltaNet layers and eight full attention layers. Decode combines each GDN QKVZ and BA projection into one BF16 matrix multiplication with disjoint storage views for the original registered parameters. Prefill retains separate projections. Every replay receives live tokens, three-axis positions, sequence lengths, block tables, slot mappings and recurrent state indices. Convolution and recurrent updates target the scheduler's pages. Fresh prefill accepts up to 4096 total tokens and eight requests. Decode uses one token per request. Other schedules delegate to the upstream model with backend errors still checked.

For a fresh uniform batch aligned to eight-token tiles, the tile map depends only on the input shape. A ragged batch must supply the actual convolution tiles built by vLLM. Its shorter requests may have prior context even when the longest request has none. Check initial state before selecting a fresh prefill, then bind the live map, offsets and per-request lengths to every replay. The final tile may be partial. A row of the scheduler's slot mapping can begin at an eight-byte offset when capacity is odd. The scalar slot load has no 16-byte alignment assumption. The tensor and KV data paths retain their alignment checks. The GDN output gate reads the corresponding projection directly in prefill and decode. These bounds describe dispatch. Only the measured configurations establish evidence.

## Attention backend and graph replay

vLLM 0.29's FlashAttention backend stores the KV cache as
`[blocks, kv_heads, block_size, 2*head_dim]`, while this adapter's paged
attention reads `[blocks, 2, block_size, kv_heads, head_dim]`. The two are not
the same memory order, so the default backend is `TRITON_ATTN`. Triton kernels
are opaque to Jittor's automatic graph replay (a trace containing a Triton
launch is refused), so the default path rebuilds the model graph on each
decode step. The explicit capture above has its own model-specific owner.

Do not enable automatic graph replay for vLLM serving. The attention metadata
(block table, slot mapping, sequence lengths) lives in the forward context
rather than in the module call's arguments, so a replay freezes the first
captured metadata and then decodes from stale cache positions; the measured
output degrades to repeated phrases. The experimental Jittor decode path
(`JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1`) historically required
`JT_AUTO_GRAPH_REPLAY=0` at import time; current launches instead scope
`jt.flag_scope(auto_graph_replay=0)` inside `GPUModelRunner.execute_model`
(see the default-enabled policy below; `jittor_vllm/qwen35.py` still retains its
own initialization-time check).
Once prompt processing is over, that path keeps one contiguous mirror of the
per-layer cache: the cache vLLM hands over is a strided view, and Jittor's
advanced-index write and gather transpose the whole page table around it; the
mirror turns both into ordinary copies (offline generation batch1 19.3 to
26.1 tok/s and batch8 136.1 to 175.3 tok/s, with token ids identical to the
path without it). `JITTOR_VLLM_DECODE_MIRROR=0` disables the mirror. Decode attention is likewise one CUDA kernel per layer now (the paged
gather, layout change, masked softmax and both matmuls in a single launch;
`JITTOR_VLLM_FUSED_ATTN=0` disables it): offline generation batch1 30.0 to
33.5 and batch8 195.9 to 220.6 tok/s, with token ids identical to the
unfused path. Qwen3's q/k RMSNorm and RoPE likewise fuse into one CUDA kernel per half (`JITTOR_VLLM_QK_FUSED=0` disables it; the KV write reuses one block/offset split per step's slot mapping (`JITTOR_VLLM_SPLIT_CACHE=0` disables it), worth about 3% in a same-job A/B): batch1 33.5 to 42.9 and batch8 220.6 to 275.6 tok/s, ids unchanged. When the attention result already has the output buffer's shape the identity reshape is skipped (alternating A/B: about 7% less wall time at batch1 and 2.5% at batch8). When the shapes match the result buffer is swapped in instead (`output.swap`, `JITTOR_VLLM_OUT_SWAP=0` disables it), a further 3.4% at batch1 and 3% at batch8 in alternating A/B. Since this copies the whole per-layer mirror, it is only taken when that mirror is at most 16 MiB and float32 (tunable via `JITTOR_VLLM_COPY_SCATTER_MAX_BYTES`); larger caches keep the in-place write and its sync. The attention result is written back by rebinding the buffer instead of assigning through a slice (`JITTOR_VLLM_OUT_ASSIGN=0` disables it): about 3% less wall time at both batches in an alternating same-process A/B. Decode KV writes are a functional copy-scatter (the kernel returns the updated mirror, so the graph tracks the dependency and the per-layer setitem + assign + sync disappear; `JITTOR_VLLM_COPY_SCATTER=0` disables it): alternating same-process A/B gives batch1 1.288 to 1.064 s (+17%) and batch8 1.562 to 1.280 s (+18%), ids unchanged. That copy-scatter and the decode attention now run as one two-output kernel: a single launch returns both the updated mirror and the step's attention result (the current position's K/V come straight from the kernel inputs), saving one launch per layer; alternating A/B gives batch1 1.096 to 1.059 s and batch8 1.295 to 1.270 s (+2.0%), ids unchanged. `JITTOR_VLLM_FUSED_ATTN_COPY=0` disables it and restores the two-launch copy-scatter followed by attention. Later decode steps write that cache in place by passing it as an explicit `jt.code` output (the first step per layer still materializes a native mirror through the copy path; after that only the step's R rows are written; `JITTOR_VLLM_INPLACE_UPDATE=0` disables it): alternating A/B gives batch8 1.2895 to 1.2726 s (+1.3%), ids unchanged. The decode kernels no longer bake request or token counts into their source; the counts come from the input shapes at run time. The JIT cache is keyed by source and shapes, so an inlined count compiled a fresh kernel for every batch size the server saw (about 3.3 s each); with `in0_shape0` one kernel serves every count (3.3 s on the first call, under 1 ms afterwards), ids unchanged. The decode kernels now also take float16 and bfloat16: they read and write in the model dtype and accumulate in float32. On Qwen3-0.6B in bf16 the batch-1 and batch-8 rates are 61.7 and 444.2 tok/s, +8.9% and +1.8% against torch bf16, and batch-8 is +10.7% over the same path in fp32. The batch-8 first request's first 16 tokens match torch bit for bit; batch 1 differs only at one near tie of 0.125 nats, which happens with the fused kernels disabled too and is bf16 rounding across batch shapes. Plain greedy decode now samples with one argmax when no penalty, top-k, top-p, min-p or logprob processing is active (`JITTOR_VLLM_GREEDY_SAMPLER=0` disables it), skipping the per-step gumbel launch; alternating A/B: batch 1 0.500 to 0.492 s, batch 8 level, ids unchanged. Serving turns off Jittor's Triton bridge bounce guard by default (vLLM's Triton kernels are bounds-correct by construction; `JITTOR_VLLM_TRITON_GUARD=1` restores it), taking Qwen3-0.6B fp32 decode from 6.25/15.07 ms to **5.86/12.89 ms per step** at batch 1/8 with ids unchanged.Historical tuning note (superseded by the default-enabled `jt.capture_step` policy below): an earlier experimental device-graph replay (`JITTOR_VLLM_DECODE_REPLAY=1`, originally off by default) captured `jt.graph_replay(..., allow_state=True)` after `JITTOR_VLLM_REPLAY_SKIP` (default 6) decode steps; on Qwen3-0.6B in fp32, 48-token greedy ids matched eager exactly, 64-token single-request generation went 1.075 to 0.499 s (2.15x), and batch 8 went ~1.29 to 1.02 s (1.25x). With replay on, `JITTOR_VLLM_REPLAY_MULTI=1` keeps one capture per decode batch size, so requests finishing (batch 8 -> 7 -> ...) no longer drop the graph: Qwen3-0.6B fp32 batch-8 64-token generation goes from 0.93-0.95 s to 0.83-0.86 s in a same-job A/B, ids unchanged. The sampler's staged-write copy is skipped on a decode step that scheduled no new request (`JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES=0` restores the per-step copy): same-job A/B batch-8 throughput 610 to 632 tok/s, generated text identical. Keeping the captures across a prompt became opt-in (`JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1` with `JITTOR_VLLM_MIRROR_INPLACE=1`): it only holds while the served prompt does not change, because the capture reads the mirror buffer it recorded and a later prompt's rows never reach it (issue #59). The default drops and recaptures. Qwen3-0.6B fp32 batch-8 64-token generation: 0.795 to 0.658 s (+20%), text unchanged. With one engine the idle transition no longer runs the dummy forward that only feeds the DP collective (`JITTOR_VLLM_SKIP_IDLE_DUMMY=0` restores it): batch-8 762 to 776 tok/s, text unchanged. The block-table gather is skipped while no block id changed (`JITTOR_VLLM_SKIP_IDLE_GATHER=0` restores it): 775 to 787 tok/s, text unchanged. The block table's staged write is applied only after an append staged one (`JITTOR_VLLM_SKIP_IDLE_APPLY=0` restores it): 783 to 795 tok/s, text unchanged. The sampled ids are read back in `get_output` rather than the constructor (`JITTOR_VLLM_DEFER_OUTPUT=0` copies inline), so the engine can hand the next step to the GPU first; with `async_scheduling=True`: 795 to 819 tok/s, text unchanged. A host array whose bytes did not change is not uploaded again (`JITTOR_VLLM_SKIP_IDLE_UPLOAD=0` restores it): 805 to 814 tok/s, text unchanged. The packed-qkv split and the q/k norm+rope now run as one three-output kernel (`JITTOR_VLLM_QKV_FUSED=0` disables it): batch1 46.7 to 49.0 and batch8 301.5 to 323.8 tok/s, ids unchanged.

## FP32 LM head compatibility path

When the public Framework lacks `torch.mm(out_dtype=...)`, the adapter converts operands to FP32 before projecting an unquantized CUDA FP16/BF16 LM head with explicitly requested `head_dtype=float32`. Bias is added in FP32. Parameters are not mutated, and converted weights are not cached across requests. Each projection allocates temporary FP32 operands; budget memory for the weight conversion. Other dtypes, backends, and quantized paths retain upstream behavior.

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


## Serving comparison against torch cudagraph, and its limits

Validated comparison (2026-11), Qwen3-0.6B fp32, batch 8, 64-token generations, greedy, same job, torch in `FULL_DECODE_ONLY` cudagraph mode. Only rows marked identical are comparable: the replay's text md5 is identical to torch/eager in fp32 (`ff26cbb431`) once the per-size gate (#64) is in place. Throughput with `ignore_eos` (no shrunken-batch tail): torch cudagraph 1478.2 tok/s, Jittor eager 437.9, Jittor replay 768.9 -- 1.92x behind torch and 1.76x over eager. Without the flag (early EOS): torch 1464.5, eager 460.3, replay 732.4. Fixed/steady for the replay: 103.9 ms per generate and 8.81 ms per decode step (device side is ~4.4 ms of that: 2.4 GB of weights at ~1 TB/s plus the lm_head). In bf16 the eager path still matches torch (`ff26cbb431`, 483.9 tok/s vs torch 2315.1) but the replay does not (`2c821d8a2f`, 1144.0 tok/s), so bf16 replay is unvalidated. Earlier tables with 809/1253 tok/s came from a replay configuration whose text differed from torch and are superseded.

Things that were measured and did not help: native jt.code versions of the six prep kernels (0.266 vs 0.142 ms a launch), async scheduling alone (+2-3%, the engine cannot overlap with one batch in flight because 8 requests fill `max_num_seqs`), capturing the prefill (~22 GiB retained, OOM on 24 GiB), and a per-row KV write replacing the prompt's advanced-index assignment (bit-identical in isolation, but the transposes it removes overlap other device work and the wall time does not move; the batch-8 A/B was 806.8 to 731.6 tok/s, so it stays opt-in and off). A C `cuLaunchKernel` path is worth +1.3% (Jittor PR #18154); closing the rest needs engine-level pipelining or a C++ API binder.

**Historical note (superseded by the default-enabled `jt.capture_step` policy below):** with the earlier `jt.graph_replay` per-size replay cache, a replay is only used for the batch size the engine started with; smaller batches (requests finished) keep the eager path. In that configuration a same-job comparison with torch cudagraph is text-identical: torch 1464.5 tok/s md5 `ff26cbb431`, eager 460.3 md5 `ff26cbb431`, replay 732.4 md5 `ff26cbb431` (+59% over eager, fp32). In bf16 the eager path still matches torch but the replay does not (torch 2315.1 md5 `ff26cbb431`, eager 483.9 md5 `ff26cbb431`, replay 1144.0 md5 `2c821d8a2f`), so bf16 replay is unvalidated (issue #59). Replaying a *smaller* batch after it shrank diverged from eager from that step on (`JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1` restores the old behaviour), which is why the gate is the default. Still open: a *different* prompt set on the same engine decodes from the capture's context (issue #59).

**Default-enabled CUDA fast paths and explicit step capture:** After explicit `jt.capture_step` support, direct 5D KV-pool view scatter/read with DAG ordering tokens, and paired multi-prompt / shrinking-batch full-logit verification, the validated fast-path switches now default to enabled on native CUDA while retaining explicit `=0` opt-outs: `JITTOR_VLLM_JITTOR_DECODE_ATTENTION`, `JITTOR_VLLM_JITTOR_PREFILL_ATTENTION`, `JITTOR_VLLM_DECODE_REPLAY`, `JITTOR_VLLM_PREFILL_REPLAY`, `JITTOR_VLLM_REPLAY_MULTI`, `JITTOR_VLLM_REPLAY_SMALLER_SHAPES`, `JITTOR_VLLM_NATIVE_METADATA_ANY`, and `JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH` (non-CUDA / Ascend targets and unsupported parallel/LoRA/speculative/encoder-decoder configurations decline automatically; explicit `=0` opt-outs apply universally, including under active Qwen3.5 execution). `GPUModelRunner.execute_model` scopes `jt.flag_scope(auto_graph_replay=0)` around each step and restores the prior flag on exit, so standard runner launches no longer need `JT_AUTO_GRAPH_REPLAY=0` in the environment (Qwen3.5 initialization in `jittor_vllm/qwen35.py` still checks `auto_graph_replay == 0`). `JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH` stays `0` by default to keep mirror-mode refreshes safe across prompt changes (BF16 direct BSHD paths do not allocate mirrors and are unaffected).

## Attention-state merge operator

The unquantized CUDA `_C.merge_attn_states` operator uses public registration to call the pinned vLLM version's existing Triton implementation, retaining the output and optional LSE backing storage and forwarding the prefix cutoff. Supported inputs have matching FP32/FP16/BF16 outputs, packed token/head rows and FP32 LSE; FP8 scaling, other devices and unsupported layouts are explicitly rejected. This adds no attention math implementation or general Framework operator.
For both-empty LSE, the derived pinned upstream Triton kernel directly writes the Native CUDA prefix result; ordinary merge math is unchanged. The kernel module retains the original license, source and file hash. No full-output or KV temporary copy is added.


Before external Triton stores, the compiled-op entry completes pending readers through the public synchronization API. This preserves old output/LSE clones and expressions while existing output aliases observe the new values. The barrier runs after argument and source-signature checks, without changing kernel math, Framework clone, or general Tensor semantics. Its model-level performance overhead is unmeasured.

## Packed SwiGLU clamp

The private CUDA `_C.silu_and_mul_with_clamp` reads contiguous packed gate/up halves in FP32/FP16/BF16 and writes into the caller's original output storage. Following Native order, it rounds the clamped gate to the input dtype, rounds the SiLU result to the input dtype, then multiplies by FP32 `up+beta`. No full activation temporary is allocated. Parameters first narrow to FP32. The accepted scope has finite positive `limit`/`alpha` and finite `beta`; for low precision inputs, `limit` must be exactly representable in the input dtype, otherwise execution explicitly rejects it. This makes Native scalar and vector branches agree within the accepted scope without guessing the extension's compile-time CUDA version. Input and output must not overlap. Shared MoE and `SiluAndMulWithClamp.forward_cuda` use the same binding.

## Interleaved SwiGLU-OAI

The private CUDA `_C.swigluoai_and_mul` reads contiguous interleaved gate/up FP32/FP16/BF16 inputs, clamps and computes in FP32 in Native order, then writes into the caller's original output storage. `alpha` and `limit` retain upstream defaults of 1.702 and 7; the accepted parameters are finite positive FP32 values. The gate has only an upper bound, the up value has both bounds, and the linear offset is fixed at 1. Input and output must not overlap. No full activation temporary is allocated. Shared MoE and `SwigluOAIAndMul.forward_cuda` use the same binding.

## Weightless RMSNorm

When the private `_C.rms_norm` receives `weight=None`, the adapter creates a fresh one-dimensional unit weight of hidden size, with the input dtype and explicit input device, and reuses the existing normalization and output write. FP16/BF16 still accumulate in FP32 and cast back to the input dtype; `out.copy_` retains caller storage and aliases. Existing weights, two-dimensional weights and the fused residual path are unchanged. This compensation caches no weight, allocates no activation-sized unit tensor and adds no general RMSNorm math implementation.

## Fused RMSNorm output storage

The private `_C.fused_add_rms_norm` writes the existing primitive's two outputs into the original input and residual storage through public `copy_`, preserving materialized parent/sibling aliases and old readers. The adapter adds no synchronization, cloning or Framework state changes; the public write interface waits for existing readers. Development validation targets weighted, eager, no-gradient CUDA FP32/FP16/BF16 execution and the IR default/in-place call relationship. Copying both outputs back and waiting for readers may add overhead; model performance has not been measured.

## Batched-weight RMSNorm

The private vLLM `_C.rms_norm` selects a two-dimensional weight row by the outermost input index, rather than ordinary broadcasting. For this configuration, the adapter invokes the existing one-dimensional-weight implementation per row and copies the combined result into the original output storage. It retains FP32 accumulation and affine computation, the output dtype and existing aliases. The one-dimensional-weight path is unchanged. This conservative implementation adds one operator call per weight row and output-sized intermediate row and concatenation results; model-level performance has not been measured. It changes neither general Framework RMSNorm semantics nor formal numerical tolerances.

## Separate K/V cache write binding

The CUDA private `_C_cache_ops.reshape_and_cache_flash` uses the public transactional operator registry and the pinned vLLM Triton cache writer. Its current scope is `kv_cache_dtype="auto"`, matching FP32/FP16/BF16 tensors, four-dimensional NHD/HND or separate K/V caches, and contiguous int64 slots. Stores use the supplied strides and offsets in place, preserving caller storage and untouched slots; negative slots are skipped. Nonnegative slots must be in range and concurrent destinations must not race, as required by Native. Quantization, mismatched strides and other devices are rejected explicitly. This path neither copies the full cache nor changes its layout. It does not fix the separate scalar-index alias blocker; model-level performance and complete MiniMax inference remain unverified.

## MLA query concatenation binding

The private CUDA `_C_cache_ops.concat_mla_q` copies FP16/BF16 512-dimensional NoPE and 64-dimensional RoPE components directly into the caller's output. Actual strides support transposed/split inputs, padded output heads and gaps between rows. Only active heads are written; backing storage, offsets and remaining bytes are retained. Integer 16-bit loads/stores preserve all bit patterns, including NaN payloads, without floating-point computation or a full concatenation temporary. Inputs and output must not overlap, as required by Native's restrict kernel. Other dimensions, dtypes, devices and overlapping row layouts are explicitly rejected. Each call launches one Triton kernel; model performance and complete MLA model acceptance remain untested. Framework tensor semantics are unchanged.

## Bert token-type decode in persistent inputs

When Framework lacks `Tensor.bitwise_and_`, the Adapter replaces only the pinned vLLM Bert `_decode_token_type_ids` helper. For one-dimensional CUDA int32/int64 inputs it extracts bit 30 and copies masked IDs back through public `copy_`, preserving the runner allocation, aliases and readers of the previous input. Original helper source hash, signature and shift constant are checked; public transactions own rollback. No global Tensor method is added. An available in-place API keeps the original helper, and other devices, dtypes and ranks retain upstream behavior. Adjacent token-type encoding and other model paths are unchanged. Development validation declares only the E5 FP32, TP1, eager, V1 representative configuration, not default V2 or whole-group Embedding acceptance.

## Pooling bytes metadata

The pinned vLLM `encode_pooling_bytes` puts tensor shapes in HTTP metadata; Jittor NanoVector cannot be encoded directly as JSON. The adapter converts only shapes in the helper's fresh dictionaries to integer tuples, preserving the original binary payload, dtype, endianness and offsets. Installation checks the source hash and signature and uses public transaction rollback. It changes neither global Tensor/JSON semantics nor embedding computation, and adds no FP8 wire dtype support.

## MoE row shuffle binding

The private CUDA `_moe_C.shuffle_rows` permutes or duplicates contiguous FP16/BF16/FP32 rows using an int32 destination-to-source map. Negative and out-of-range indices produce zero rows. An independent Triton kernel stores directly into the caller's output, using integer copies to preserve NaN payloads and signed zero. It neither copies the full input nor rebinds the output or computes on CPU. Only same-device contiguous layouts with non-overlapping output and inputs are supported, through public transactional registration/rollback. This private binding does not establish full MoE model or quantized-path acceptance; model performance has not been measured.

The Native 128-bit copy width restriction is retained: multiples of 8 for FP16/BF16 and 4 for FP32. The pinned official `test_shuffle_rows_edge_cases` width-1 case also fails on Native; this shared failure is preserved without editing the official test.

## GPT-2 NewGELU binding

The private CUDA `_C.gelu_new` delegates to public `jt.nn.gelu(..., approximate="tanh")`. It retains the legacy Native `gelu_new` intermediate rounding in the input dtype, then writes the original output with `copy_`; the whole formula is not promoted to FP32. It supports contiguous same-device FP32/FP16/BF16 tensors of matching shape/dtype and preserves existing aliases. No global Tensor or Framework activation math changes. This conservative route creates activation-sized compute temporaries; model performance has not been measured. Registration, conflict rejection and rollback use the existing private-operator transaction.

NewGELU retains its original CUDA entry point and calls the supplied private binding, rather than the old low-precision plain-Torch compatibility expression. Other activation classes keep their existing routes.

## Kimi decode no-RoPE concatenation/cache insertion

The private CUDA `_C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert` supports only the unquantized, no-RoPE FP16/BF16 branch. One Triton kernel concatenates the 512+64 query and inserts the 512+64 latent at paged-cache slots using actual strides. Negative slots skip cache writes while query output remains produced; nonnegative slots must be valid and distinct, as for Native. Direct 16-bit copies preserve NaN payloads and signed zero, without a cache copy or tensor pointer substitution. Native-aligned transposed queries and padded key/cache rows are allowed; overlapping inputs/outputs are rejected. Position or cos/sin arguments explicitly reject the unvalidated rotary branch. No FP8, prefill, K-concat, full Kimi model or performance acceptance is claimed.

## Batched MoE block alignment binding

The private CUDA `_moe_C.batched_moe_align_block_size` prepares the GEMM layout from each expert's valid token prefix length. Two integer Triton kernels initialize the complete output/prefix sums and then write valid tokens and expert block IDs. They preserve Native padding sentinels, empty experts and caller storage, using at most 4 KiB prefix scratch without copying entire outputs. Only same-device contiguous int32 vectors, 1–1024 experts and int32 capacities are supported. Counts must be in `[0,max_tokens_per_batch]`, as required by the Native caller contract; inputs and outputs must not overlap. This independent batched entry does not add regular `moe_align_block_size`, router, GEMM or complete MoE model support; no performance result is claimed.

## Ordinary MoE routing block alignment

The private `_moe_C.moe_align_block_size` uses three CUDA Triton stages for route counts, prefix/output initialization and stable expert grouping. It writes caller buffers in place, preserving padding, invalid-route filtering, optional local-expert mapping and original token indices. Contiguous CUDA int32/int64 routes, int32 outputs/maps and the Native 1–992 expert limit are supported; map entries must be -1 or valid local experts. Scratch is one int32 per expert, but this conservative implementation scans routes twice per expert (O(routes × experts)); model throughput is unvalidated. This ordinary entry does not change merged batched/shuffle computation or implement weight layout, router scores, GEMM or output arithmetic. Original indices supply only the metadata required for subsequent result restoration.

## Metadata delegates for skipped stages

The pinned vLLM `StageMissingLayer` retains a skipped model for metadata, but Jittor still discovers its direct `__dict__` entry as a child module. The adapter replaces only this vLLM class binding and retains the delegate through a strong, non-Module owner. It preserves `.module` identity, attribute forwarding and execution refusal. Normal parameters, buffers and Framework traversal stay unchanged. Installation checks method hashes and signatures; transaction rollback restores the original class binding while existing placeholder instances remain usable. This does not supply sparse invariant checking for media loading or establish full Encoder workflow support.

## FlashAttention public paged entry point

The pinned vLLM `flash_attn_varlen_func` accepts `q/k/v` keywords and `seqused_k` used lengths. For contiguous CUDA FP16/BF16 tensors, int32 paged metadata and global FA2 attention, the adapter reuses the pinned upstream `unified_attention` Triton implementation. It reads separate four-dimensional K/V caches through the original page table and preserves bottom-right causal alignment, GQA and caller-owned output storage, without copying the full cache or modifying Framework. The existing three-dimensional packed positional path remains. The sections below describe causal windows, paged LSE and softcap 50 with global masking. Quantization, ALiBi and FA3/4 remain unsupported. Local interface validation does not establish full FlashAttention backend, model performance or whole-task Support acceptance.

Causal calls launch one additional small Triton kernel that zeros only prefix rows with no visible key, matching Native FA2 when Q is longer than KV. Nonempty rows are not recomputed, and no full output copy is allocated. This extra launch has not been assessed for model performance.

## Msgpack byte export for scalar pooling results

The public Framework still has a default `flatten()` semantic gap for zero-dimensional tensors. Only at the pinned vLLM `serial_utils.tensor_data` binding, the adapter passes a shared-storage one-element view of CPU FP32 result scalars and INT64 audio-length metadata scalars from the native CUDA backend to the original byte-export helper. The encoder still receives the original scalar object: shape, dtype, thresholds, OOB consumer and wire format remain unchanged. Other shapes, dtypes, output devices and backends retain the original path. Installation checks the helper source/signature and uses transactional rollback; it does not modify Framework or global Tensor methods and does not claim a general flatten fix.

## MoE expert-output reduction binding

The private CUDA `_moe_C.moe_sum` entry reads actual input strides by token and hidden coordinate, accumulates TopK entries in order in FP32, then casts once to the matching FP32/FP16/BF16 output. Optional int32/int64 routes skip negative IDs; an int32 expert map skips nonlocal experts. Without routes the map is unused, matching the pinned Native entry. It writes directly into the caller's contiguous output, retaining storage, offsets and existing aliases, without an input/output-sized temporary. Read/write regions must not overlap; nonnegative IDs must validly index a supplied map, as required by Native. One Triton kernel implements conservative elementwise reduction without changing general Tensor or Framework semantics. Model throughput, distributed EP and complete quantized MoE model acceptance remain unverified.

## MoE sigmoid routing binding

The private CUDA `_moe_C.topk_sigmoid` computes FP32 sigmoid and TopK from contiguous FP32/FP16/BF16 logits. It preserves NaN clamping, unbiased weights, lower expert ID tie breaking, source rows and padding. Finite FP32 routed scaling is applied after optional renormalization; the specialized and workspace selection branches retain the pinned Native sentinel behavior separately. The scope is 1–1024 experts, TopK up to 32, int32/int64 IDs and finite FP32 bias. It writes the original disjoint output storage without full input/output copies. An independent Triton kernel and transactional binding leave the accepted softmax implementation, Framework and general Tensor semantics unchanged. Bias validation adds a device reduction and host synchronization. No complete MoE model, distributed EP or performance acceptance is claimed.

## Default MoE softmax routing binding

The private CUDA `_moe_C.topk_softmax` computes FP32 softmax and TopK from FP32/FP16/BF16 logits, with optional renormalization. It preserves lower-expert-ID tie breaking, post-softmax NaN/Inf clamping, unbiased output weights, source-row mapping and original output storage. Padding and selection sentinels follow the pinned Native specialized/workspace branches separately. Supported inputs are contiguous same-device matrices, int32/int64 expert IDs, 1–1024 experts and at most 32 TopK entries. Optional FP32 bias must be finite; checking it adds a device reduction and host synchronization. One Triton kernel writes the three disjoint caller outputs directly, without full-logit or output-sized temporaries. Other scoring functions, uint32 outputs, distributed EP, model throughput and complete MoE model acceptance are outside this validation.

Before the external kernel writes caller storage,the Adapter completes pending output clones/read expressions through public `jt.sync_all(True)`; synchronization only after writing cannot recover overwritten old values. This preserves in-place storage and numerical results but adds an executor/device synchronization. Empty rows and invalid metadata do not enter this barrier; performance and graph execution remain unvalidated.

## Group INT8 quantization binding

Private `_C.per_token_group_quant_int8` directly launches the pinned vLLM Triton group-quantization kernel after checking its source hash. The accepted scope is same-device, contiguous 2D FP32/FP16/BF16 input, groups of64/128, INT8 output and row-major FP32 scales. Group absmax scaling and truncation toward zero write directly into caller storage. No full-activation copy, CPU fallback or Framework change is introduced. Inputs must be finite and input/output storage must not overlap; other layouts, quantization bounds or epsilon values that cannot produce normal FP32 scales are explicitly rejected. This binding is not full W8A8-model, FP8 or model-performance acceptance.

## Unquantized MLA cache gather

Private `_C_cache_ops.gather_and_maybe_dequant_cache` in `auto` mode gathers320/576-wide CUDA FP32/FP16/BF16 rows using cumulative request lengths, optional source starts and a block table. It writes directly into caller storage, including padded row views, without copying the full cache. An independent Triton kernel uses integer loads/stores to retain all bits; out-of-range logical block columns leave the destination untouched and zero tokens launch nothing. As in pinned Native, `token_to_seq` and `scale` are unread in this mode; FP8 dequantization is not added. Cumulative lengths must be ordered/nonnegative, source starts and referenced physical blocks valid, and destination/read storage disjoint. Public `jt.sync_all(True)` completes prior readers before external stores, preventing pending clones from observing new values; this conservative barrier can add overhead. The kernel uses one program per token and binary search over request boundaries. Model throughput, full MLA-model and graph-capture acceptance remain unverified; Framework storage semantics are unchanged.

### Kimi context Key concatenation

The private CUDA `_C.fused_kimi_k3_mla_kv_concat` supports unquantized FP16/BF16 chunked-context Keys. It reads `[T,H,128]` NoPE and `[T,64]` PE using actual strides, broadcasts PE across heads and writes directly into the caller's contiguous `[T,H,192]` output. Registration uses the Adapter's owned transaction without changing Framework tensors. Inputs retain Native's 16-byte row alignment; output must not overlap inputs. Other dtypes, devices and noncontiguous outputs are rejected explicitly. Integer 16-bit copies preserve NaN payloads and signed zero without a full concatenation temporary or output storage replacement. Public `jt.sync_all(True)` completes older lazy readers before the external write, preserving old clones and visibility to new consumers. This synchronization can add latency; no performance claim is made. FP8 quantization, RoPE, KV insertion and complete Kimi model acceptance are outside this entry's scope, separate from query concatenation and decode KV insertion.

## Kimi prefill Key and paged-cache writes without RoPE

The private CUDA `_C.fused_kimi_k3_mla_key_concat_kv_cache_insert` supports the unquantized FP16/BF16 no-RoPE branch. It reads 128-dimensional NoPE and shared 64-dimensional PE using actual strides, writes the caller's contiguous 192-dimensional Key output, and inserts a 512-dimensional latent plus 64-dimensional PE into paged cache slots. Every token produces its Key, including negative slots; negative slots suppress only cache writes. Nonnegative slots must be valid and distinct, as required by Native callers. Query is unchanged in this branch. One Triton kernel uses integer 16-bit copies, preserving NaN payloads, signed zero, cache padding, output offsets and storage aliases without a full-cache or concatenation temporary. Inputs retain Native's 16-byte row alignment; outputs must not overlap inputs or each other. Public `jt.sync_all(True)` completes older lazy readers before external writes, preserving old clones and visibility to subsequent consumers. The additional synchronization latency has not been benchmarked. RoPE position/cos-sin arguments, FP8 and DS-MLA quantized entries are explicitly outside this scope. Complete Kimi model and performance acceptance remain untested; general Framework tensor semantics are unchanged.

## Private DSA decode TopK entry

CUDA `_C.top_k_per_row_decode` has an independent Triton implementation for FP32 logits and int32 lengths/output, bounded to 300000 columns and TopK 4096. As in Native, one-dimensional `seq_lens[B]` expands using `next_n` and clamps effective lengths to zero; two-dimensional `[B,next_n]` supplies each row's length directly. Short rows emit all valid indices in their original order and pad with `-1`. Longer rows select genuine TopK scores, published in descending score order with lower-index tie breaking. Native does not guarantee overall selected-index order or membership among equal-score ties; comparisons use selected sets/scores without claiming bitwise long-row index ordering.

Actual nonnegative strides are read and the caller's contiguous int32 output is written directly, preserving backing, offsets, aliases and guard bytes. Inputs/output must not overlap; no complete logits/output copy is allocated. The selection branch requires finite valid-prefix scores; short rows do not read scores, and unused tails may contain NaN/Inf. A separate device validation kernel checks length bounds and selection-branch finiteness before output writes, refusing unsupported data without silent clipping or fallback. Selection uses exact tiled TopK merges, sorting at most8192 uint64 keys per merge rather than sizing shared sorting storage to the full row. Scratch is4 bytes per row. Status readback and public `jt.sync_all(True)` order older lazy readers but add synchronization/sorting costs; performance has not been accepted. This entry does not add persistent/cooperative TopK, FP8 indexer, longer contexts outside those bounds or complete DSA-model support. General Framework tensors and sampling semantics are unchanged.

Decode TopK validates long-row finite scores in fixed 1024-lane chunks before any output write; invalid lengths cannot load beyond the columns. Signed zeros follow the same lower-index numeric tie rule, and K=1 retains two selection lanes to avoid the upstream scalar TopK compilation defect. The 300000-column limit is explicit; larger widths are rejected.

## RoPE with explicit Head axes

The base vLLM `RotaryEmbedding` accepts `[B,S,H,D]`, `[T,H,D]` and last-axis-packed inputs. The Adapter preserves the original position grid and packs only additional Head axes into the last dimension for public `jt.nn.rotary_embedding`, then restores each output shape. Q/K are handled independently for different head counts. Already-packed inputs retain their original layout; `key=None` retains the upstream path. This corrects the vLLM call boundary without changing Framework, rotation formulas or cache generation. Reshaping padded inputs can allocate a compact temporary. Outputs are new results; original Q/K and padding are read-only, with no new CUDA in-place alias guarantee. Validation covers base RoPE, FP32/BF16 and declared full/partial rotations, not all variants, complete models or performance.

## DSA persistent TopK entry point

The private `_C.persistent_topk` ABI accepts native CUDA FP32 logits, int32 per-row lengths and output, K=512/1024/2048, up to 32768 columns, and a `max_seq_len` hint within the same bound. Contiguous 1D/2D lengths are flattened by row, without decode's speculative length offset. It reuses exact CUDA tiled selection: short rows enumerate the valid prefix and pad with -1; long rows select by score. Native does not guarantee overall long-row index order or tie membership. Valid lengths must be nonnegative and within the row width; selected prefixes must be finite. Logits require unit inner stride and may have row gaps. Output is contiguous and written in place; inputs, output and workspace must not overlap.

Workspace is Native algorithm scratch, not cross-call state. This implementation neither uses nor modifies caller uint8 scratch; repeated calls read current lengths and scores. Existing public synchronization and device validation preserve earlier readers, output offsets and aliases, without full logits/output copies. Selection uses ordinary exact Triton kernels, not Native persistent/cooperative scheduling. Synchronization and sorting cost remain; performance, graph capture and full DSA models are unverified. No general TopK or Framework API is added, and the existing decode TopK implementation is unchanged.

## DSpark FP32 gathered Markov bias

When the public Frontend lacks `Tensor.baddbmm_`, the Adapter installs a source-guarded CUDA FP32 implementation only for pinned vLLM `DSparkMarkovHead.apply_bias_gathered`. It reuses non-inplace `baddbmm`, copies corrected candidates into their original storage, and copies the scatter result into the original logits, retaining aliases of both. Supported inputs are same-device 2D FP32 parameters/embeddings/logits/values, int64 candidate indices and finite real scales. Zero-scale inference avoids an irrelevant product containing NaN/Inf. Zero-scale gradient-enabled execution, CPU, low precision and uncovered configurations retain upstream behavior; no general Tensor API or training support is added. Candidate computation and dense scatter allocate temporary results, with extra copy-back traffic; throughput is unmeasured. This validates the Markov-update boundary, not a full DSpark draft model, compilation or end-to-end speculative decoding.

Before any values/logits write, current int64 candidate indices are checked for `0 <= index < vocab_size`, for both zero and nonzero scale. Invalid indices raise RuntimeError before gather, baddbmm or scatter, retaining contents, pointers and aliases. Empty indices skip the empty reduction. This model-local check adds one device Boolean reduction and host synchronization; it caches no bounds, narrows no indices and changes no general Framework indexing semantics.

### Paged FA2 causal sliding windows

In addition to global windows, the paged entry accepts `causal=True` with `window_size=(left,0)`, where `-1 <= left <= 2**31-2`. A left bound of -1 is unlimited; other values count visible tokens to the left of the current key position. The unchanged pair is forwarded to pinned upstream `unified_attention`, whose window width is `left+1`, preserving bottom-right alignment, GQA, original pages and output storage. No attention formula or KV copy is added; the existing zero-row correction handles the empty prefix when Q exceeds KV. Noncausal local windows, arbitrary nonzero/unlimited right windows, noninteger and out-of-range bounds are rejected explicitly. General asymmetric windows are not claimed. Local CUDA pairing covers FP16/BF16 and declared layouts, not the complete FlashAttention backend, training, compilation or performance acceptance.

For caller-provided output, public `jt.sync_all(True)` completes old readers before external Triton stores, preventing a lazy clone from observing new values. Output storage is not rebound and no full KV/output copy is made. Newly allocated output needs no old-reader barrier. This synchronization also applies to existing global-window calls; its latency is unbenchmarked and CUDA Graph capture is not claimed.


## TensorCore Hadacore binding

The private CUDA `_C.hadacore_transform` compiles pinned vLLM's original TensorCore kernel through public `jt.code`, preserving FP16/BF16 rounding at each stage, launch configurations, and the Meta BSD license. It accepts SM80 or newer devices, contiguous FP16/BF16 input aligned to 16 bytes, a power-of-two last dimension from 1 to 32768, and `inplace=True`. A multiple of 256 elements updates the original storage; otherwise Native pads to that multiple and returns fresh storage, leaving the original input unchanged. Width 1 launches no transform kernel.

The binding completes pending readers before mutation, launches on the public Framework's `cudaStreamPerThread`, and evaluates the output before returning, preserving existing aliases and repeated-call visibility. Synchronization and padding allocations may add latency. Noncontiguous, unaligned, empty inputs and `inplace=False` are rejected before writing. The pinned Native False branch allocates an output but still launches into the input; its uninitialized output is not treated as a valid reference. Framework, official tests and tolerances are unchanged. Training, graph capture, full quantized models and performance are not validated here.
### MoE ReLU2 output compatibility

Only the pinned `fused_moe.activation.apply_moe_activation` CUDA `RELU2_NO_MUL` branch supplies the missing `square(out=...)` computation. One Triton kernel updates input in place with ReLU and writes its square into caller output. It supports matching contiguous 2-D FP32/FP16/BF16 tensors on one device, retaining offsets and complete input/output aliasing while rejecting partial overlap. For complete aliasing, input ends as the square, matching Native. Paired checks cover negative-zero normalization, NaN/Inf propagation and low-precision final rounding. Pending lazy readers complete before external stores; no activation-sized temporary is allocated. Other activations and global `torch.square` remain unchanged. This inference path does not establish training, compilation, full MoE model or throughput acceptance.
### LoRA named submodule replacement

On the native CUDA Jittor frontend, the pinned `lora.utils.replace_submodule` uses the public `add_module` API to replace an existing child of `Sequential`, keeping execution order, named parameters and state traversal consistent. Only this LoRA helper is patched, with fixed-source/signature guards and transactional rollback; Framework `Module.__setattr__` is unchanged. Ordinary modules, non-Module replacements and new-child additions retain the original path; this does not fix their general container semantics. Module replacement and tiny CUDA forward checks do not establish full LoRA model or training acceptance.
## Discarded Qwen3-VL pooling output heads

For the pinned unquantized Qwen3-VL `convert=embed` pooling constructor only, the adapter preserves discarded output-head metadata using independent CPU parameters of the same shape/dtype. It does not implement meta tensors. The skipped head remains non-callable and excluded from model parameter traversal and loading. Its undefined CPU values are never model weights. Independent parameter references avoid moving or changing a tied input embedding. Known parameter metadata and the original head/quant-method objects remain intact; unknown parameter metadata, child/buffer state and quantized paths are rejected or retain the upstream path. Normal models and unrelated `no_init_weights` contexts are unchanged. This can retain approximately one vocabulary-head allocation in host memory; GPU residency and model outputs require separate CUDA acceptance. It is not a training, quantized-model, or general meta-device claim.

## DSA Prefill TopK private entry point

CUDA `_C.top_k_per_row_prefill` now selects from each FP32 row's explicit
`[rowStart,rowEnd)` interval, returning int32 indices relative to `rowStart`.
Short and empty intervals preserve Native's sequential indices and `-1` padding;
long intervals select exact TopK scores. Native does not specify long-row order
or tie membership, so comparisons use sets and scores. Both zero signs compare
as equal; this implementation breaks ties by lower relative index.

The bounded implementation accepts at most 32768 columns and TopK 4096,
contiguous int32 bounds/output, and actual nonnegative input strides. Output
storage, offsets, aliases and surrounding bytes are preserved; output must not
overlap any input. A device validation pass rejects invalid intervals and
nonfinite scores in long intervals before any output write. Short intervals do
not read scores, and unused columns may contain NaN/Inf. Exact tiled TopK merges
sort at most 8192 uint64 keys at once, with only a four-byte status per row in
global scratch. Status readback and public `jt.sync_all(True)` complete pending
old readers before external writes. These synchronizations and sorting costs
have no performance acceptance. This private binding does not change Framework,
Decode/persistent/cooperative TopK, or establish complete DSA model support.
V2 EncoderDecoder length metadata on the CUDA adapter uses an explicit NumPy array and the public `copy_` operation to publish into the original GPU int32 vector, including its zeroed tail. This avoids treating a `Tensor.numpy()` snapshot as a writable view. The source/signature-guarded change is limited to that model-state method and preserves returned GPU slices, cross-attention groups and the original allocation. It does not alter Framework, global Tensor/NumPy or legacy V1 behavior, and is not by itself Speech Support acceptance.

Persistent TopK independently limits both `max_seq_len` and actual logits width to 32768. They need not be equal; the Decode limit of 300000 does not expand this ABI.
### CUDA LoRA MoE route alignment

The pinned private `_moe_C.moe_lora_align_block_size` ABI uses three integer Triton stages for per-LoRA expert grouping, block alignment and padding. It reads the first `max_loras+1` active IDs and leaves all outputs untouched for base `-1`, out-of-range, absent and disabled slots. Supported inputs are contiguous CUDA int32/int64 routes with int32 metadata on one device, 1–992 experts and 1–64 LoRA slots. Optional expert-map entries must be `-1` or valid local experts, matching Native caller preconditions. Int64 route IDs narrow to int32 before expert-range checks, matching the pinned CUDA C++ `int` conversion. Original route positions allow downstream restoration; within-expert order is not a Native contract.

Kernels write directly into the three non-overlapping caller outputs, preserving offsets and aliases. Temporary storage is one int32 per slot/expert, without copying a whole cache or output. A public synchronization before writing completes prior lazy readers, preserving old views/clones and repeated-call visibility. This conservative metadata algorithm costs O(slots × experts × routes); the synchronization overhead has not been benchmarked. It does not establish full MoE LoRA model, compilation, training or distributed throughput support. Registration/rollback uses existing owned operator transactions; general Tensor semantics, Framework and PR #102 are unchanged.
## Vocabulary shard embedding binding

Private CUDA `_C.vocab_parallel_embedding` copies original and added (LoRA) shard rows into the caller's contiguous `[T,H]` output, with original rows taking priority and other IDs contributing zero. A single independent Triton kernel uses integer loads/stores to preserve NaN payloads and signed zero exactly, including odd widths and storage offsets. The binding accepts contiguous FP32/FP16/BF16 matrices and 1D int32/int64 IDs on one native CUDA device; it preserves output storage and input bytes without copying the full weight. Public synchronization completes pending readers before external writes, which may add latency. Registration and rollback use the existing owned operator transaction.

Adapter safety validation rejects overlapping output/input storage, negative or overflowing metadata, inverted ranges insufficient weight capacity and launches exceeding CUDA grid capacity before writing; Native does not validate all of these invalid calls. Nonempty IDs require a positive hidden dimension; empty IDs remain a no-op. Negative and extreme out-of-shard IDs remain valid zero contributions. This is a local private ABI implementation, without distributed communication, model, training, graph capture or performance acceptance.

## Chunked Prefix CUDA platform dispatch

For the pinned vLLM 0.29 `chunked_prefill_paged_decode`, CUDA skips the ROCm-only capability import and executes the original Prefill and Paged Decode Triton kernels. The adapter verifies the complete module, function source and signature, replacing only the two ROCm import/probe AST statements with `use_custom=False`. The derived function retains the original module globals, defaults and annotations; non-CUDA calls retain the original function, and installation uses public transactions. Kernel objects, arguments, output storage and KV caches are neither replaced nor copied.

After validating argument binding and before the original kernels write, CUDA calls public `jt.sync_all(True)` to complete pending readers, preserving old clones and output aliases. This global synchronization adds overhead; performance is unmeasured. There is no claim for graph capture, training, complete Prefix/ROCm support, or other window/quantization configurations. CUDA comparisons are limited to the three recorded original SW0/auto/FP16 nodes and small FP16/BF16 mixed Prefill/Decode storage cases.

## Pending readers before INT8 KV cache writes

For the pinned vLLM `triton_reshape_and_cache_flash_per_token_head_quant`, native CUDA calls with all seven tensors on CUDA, both caches in INT8 and mode `INT8_PER_TOKEN_HEAD` validate argument binding, complete pending reads through public `jt.sync_all(True)`, then call the original function with unchanged arguments. Old clones retain pre-write cache values. The original Triton quantization, negative-slot handling, KV/scale storage and aliases are preserved without whole-cache copies. Other modes and backends retain the original call path.

Installation verifies the complete module/function source and signature and uses public rollback transactions; the idempotence marker belongs only to the wrapper function. The performance cost of global synchronization is unmeasured. This does not establish training, graph capture, FP8/INT4 or full-model acceptance, or change general Framework Tensor/clone semantics.

For valid zero-token INT8 layouts with 1–8 heads and Key/Value head dimensions of 1–64, preserve Native Triton’s zero-grid no-op; malformed shapes, dtypes and device combinations still reach the original dispatcher rather than being ignored.
Empty batches outside this domain still call the original function to preserve its compilation checks; this dimensional bound does not apply to nonempty calls.
## CUDA FA2 paged LSE

Paged calls with `return_softmax_lse=True` use a derivative of the pinned vLLM 0.29 Triton 2D kernel. It exports natural-log LSE from the same FP32 online softmax state as the output, in `[heads, tokens]` layout. Rows without visible keys in a nonempty KV sequence produce zero output and positive-infinity LSE. Cascade keeps its original prefix, suffix and merge steps, with no KV copy. The source retains its Apache-2.0 notice, authors and original file SHA256; complete upstream kernel/helper file hashes are guarded.

Native leaves LSE uninitialized for entirely empty KV sequences; this form is rejected before writes.

This entry accepts CUDA FP16/BF16, unquantized FA2 inference and power-of-two GQA ratios, with global masking or the existing causal left windows. Suffix block tables may have contiguous columns and a larger row stride; other inputs must remain contiguous. Compact index metadata is read back and validated before writes, and pending readers of caller output finish before external kernel stores. With global masking, softcap 50 uses the same kernel to compute `50 * tanh(score / 50)` in FP32 before masking. This avoids exponential overflow for large scores. When no LSE is requested the kernel omits the store and needs no LSE workspace. Uncapped calls without LSE retain the pinned upstream entry. Other nonzero caps, FA3, training, dropout, ALiBi and sinks remain unsupported. This implementation and local validation do not establish full service or Support acceptance.


## EP1 MoE permutation and reduction

The five private MoE permutation ABIs have a scoped native-CUDA nonquantized BF16 EP1 implementation: canonical expanded indices, no expert_map,1..5000 tokens, topk2/4/6/8, experts<=256 and aligned hidden<=8192. Public stable sorting, lower-bound search and existing shuffle_rows implement permutation. Scratch sorted expert/row metadata, offsets and inverse maps are actually written while retaining backing and capacity tails; unused EP1 topk_ids_for_sort remains unchanged. Public sort owns temporary allocations; workspace queries accept0..40000 expanded rows and return zero caller bytes, not zero internal allocation. The5000-row admission reuses existing sorting,shuffle and FMA with unchanged computation/synchronization; larger token counts,excess capacity and other unclaimed domains remain rejected before writing. Unpermute performs sequential FP32 FMA and one final BF16 cast; a cancellation discriminator verifies the fixed Native build's FMA behavior. Shape/device/range/overlap checks precede writes, and old readers synchronize. A true query exposes only this guarded callable path, not EP, quantized, graph, performance or whole-model support.
## Indexer KV byte writes

Private `_C_cache_ops.indexer_k_quant_and_cache` has a local kernel for native CUDA SM89+, finite contiguous BF16 `[tokens,128]` keys, quantization block128 and `ue8m0`. The actual uint8 cache uses page sizes1/4/64: each block stores E4M3 value bytes followed by one four-byte FP32 scale per slot, not interleaved per token. Nonzero offsets and enlarged block strides retain the original backing, with no Framework FP8 Tensor or whole-cache copy. Negative slots skip writes; out-of-range/duplicate positive slots, overlapping inputs and unvalidated dtypes/layouts are rejected before stores. Compact-slot readback, finite checks and synchronization of old readers add unmeasured overhead; no performance, graph or whole-model support claim is made.
## Private RMSNorm repeatability at large hidden sizes

On native CUDA, private `_C.rms_norm` can reuse the existing Adapter CUDA reduction for contiguous, nonempty rank 2–4 FP16/BF16/FP32 inputs with 4096 < H <= 8192 and H divisible by eight. Input, output and one-dimensional weight must share dtype/device, output shape must match, and epsilon must be finite and positive. Only configurations using 256 or 1024 threads in that kernel are admitted; weight may also be None. This local path avoids repeated-call drift in the large-size general reduction and retains `out.copy_` without rebinding output storage or changing Framework RMSNorm. Batched weights, fused residuals, strided inputs, Batch Invariance and other unverified domains retain their existing paths. Independent numerical and lifecycle review is required; no training, graph or performance claim is made.

## Raw-byte gather from the quantized indexer cache

The private `_C_cache_ops.cp_gather_indexer_k_quant_cache` copies the pinned vLLM block layout: key bytes at the front of each block and FP32 scale bytes at its end. The checked scope is 128 key bytes and four scale bytes per token, same-device CUDA uint8 buffers, contiguous int32 metadata, Native vector alignment and contiguous outputs; gaps between cache blocks are allowed. It reads only active requests and referenced blocks, preserves upper-bound padding, inputs, caller pointers, offsets and aliases, and allocates no full cache/output copy. Prefix sums, capacity, referenced blocks and overlap are checked before stores; a public synchronization completes pending readers. Metadata Host transfers and synchronization may add overhead; model performance is not claimed.

This interface moves actual opaque bytes without constructing or decoding FP8 Tensors or changing Framework dtype/view semantics. Local Native/Jittor bytewise CUDA validation does not constitute a PASS for the complete official FP8 roundtrip node, whose subsequent genuine FP8 view/conversion still requires Framework support. Other head widths, scale formats and noncontiguous outputs remain outside the validated scope.

Request bounds and block-table addresses use int64 arithmetic, with midpoint `lo+(hi-lo)//2`, avoiding overflow of `lo+hi` near the accepted int32 request-count limit. A small CUDA regression calls the production midpoint helper and preserves the original overflow counterexample; no giant table is allocated or full-size execution claimed.
### Small-row RMSNorm with 5120/7168 hidden elements

The private `_C.rms_norm` additionally accepts dense FP16/BF16 inputs with 5120/7168 hidden elements and fewer than 256 rows, using the existing CUDA reduction and original output `copy_` path. These shapes have 640/896 contributing vector lanes; the local launch uses the complete 1024-thread CUB block, with idle lanes contributing zero and performing no out-of-range loads. Existing 256/1024-thread cases, fused residuals, Batch Invariance and other unvalidated widths keep their original paths. This is a local vLLM private-op implementation, not a change to Framework reductions, official tolerances or Tensor semantics. Performance has not been evaluated.

## Grouped MoE routing on CUDA

The private `_moe_C.grouped_topk` operator runs inference only. The score matrix `[tokens, E]` and bias vector `[E]` must be contiguous, contain finite values and reside on the same CUDA device. E is the total number of experts and K is the number selected per token.

- **Single group** requires `n_group = topk_group = 1`, `1 <= E <= 1024` and `1 <= K <= min(16, E)`. Scores and bias can independently use FP16, BF16 or FP32. The kernel converts both to FP32 and ranks experts by descending biased score. Lower expert indices win ties.
- **Multiple groups** still require FP32 scores and FP32 bias. The allowed `(n_group, E)` pairs are `(8, 16)`, `(4, 32)` and `(8, 64)`. The sum of the two highest biased scores in each group determines its rank. Select one to four groups and one to eight experts, subject to the total number of experts in the selected groups.

With `scoring_func=0`, the caller supplies probabilities in [0, 1] computed at the input precision. With `scoring_func=1`, the kernel applies sigmoid to raw scores. Bias guides selection. For a single group with E below 256, or E from 256 through 768 and more than 1024 tokens, the pinned Native warp path reconstructs weights by subtracting bias from the rounded FP32 selection score. A large bias can round away the original score and leave zero after subtraction. The remaining single-group configurations use the block path and keep the original score. The operator returns fresh FP32 weights and int32 indices, preserving input storage, offsets and aliases. Input validation synchronizes with the host. Throughput has not been measured.

Both historical BF16 multigroup reference failures (compiled and eager) remain FAIL. Single-group validation does not cover those paths or a full MoE model.


Before external CUDA SwiGLU-OAI stores, public `jt.sync_all(True)` completes pending readers of caller output after all argument checks. Legal empty output still launches no kernel. Kernel arithmetic, rounding, output pointers and aliases stay unchanged. This process-wide barrier may add latency; model performance, graph and training equivalence are not claimed.

## DS-MLA raw-byte cache insertion

The CUDA private `fp8_ds_mla` branch of `_C_cache_ops.concat_and_cache_mla` and the no-RoPE branch of `_C.fused_kimi_k3_mla_key_concat_ds_mla_insert` accept BF16 latent inputs and a paged uint8 cache. Each 656-byte row stores four 128-element E4M3 tiles, four dynamic FP32 scales and the raw bits of 64 BF16 positional values. No Framework FP8 Tensor or view is created. Each entry point is compared byte-for-byte against its own pinned Native implementation before running the official cross-entry-point equality test; agreement between two Adapter implementations alone is insufficient.

One Triton kernel writes caller-owned backing using its actual aligned row strides. The fused entry point also concatenates full keys and leaves queries unchanged; negative slots suppress only cache writes. The reference entry point reads the input prefix selected by the slot count and ignores the global scale in DS mode, matching Native. Admission is limited to SM89 or newer CUDA, finite BF16 latent values, contiguous latent/slot inputs and aligned, nonoverlapping rows. Active slots must be valid and unique. Small metadata is copied to Host for validation, and public synchronization completes older readers before external stores. The implementation does not copy the whole cache or enable CPU compute fallback. Empty Adapter batches perform no writes; the Native reference zero-grid failure is retained separately and is not a paired PASS. Nonfinite latent values, rotary RoPE, FP16, other KV formats, full Kimi models and performance are outside this validation. The cost of the added synchronization and Host checks has not been measured.


## Non-PDL launch parameters for fused Q/KV RMSNorm

The pinned vLLM 0.29 `fused_q_kv_rmsnorm` CUDA kernel uses `launch_pdl` as both a kernel constexpr name and a launch option name. Only when its original value is `False`, the platform does not support PDL, and all six Tensor arguments are native CUDA tensors, the Adapter forwards the fully bound kernel arguments positionally in their original signature order. Kernel source, grid, arithmetic, the False value, output allocation and launch options are preserved. Installation verifies the pinned module/kernel hashes and signature, with ownership and rollback handled by public transactions. No Framework launcher change, synchronization, cache or CPU compute fallback is added.

The original FP16/BF16 test file contains 13 nodes covering packed outputs and the 131072-token launch boundary. Independent frozen inputs also check empty batches, padded input rows, non-power-of-two widths, repeated calls, older outputs, read-only aliases and malformed shapes. Native/Jittor outputs have a few low-precision rounding differences; all full arrays are retained and checked against the original `rtol=atol=1e-2`, with no bitwise-equivalence claim. Enabled PDL, PDL-capable devices, other backends, full models and performance are outside this validation.

## Non-PDL launch binding for fixed KDA metadata

On native CUDA, only when the platform does not support PDL and the caller supplies the actual `launch_pdl=False`, the Adapter binds the two fixed vLLM KDA metadata kernels against their original signatures and forwards kernel arguments positionally. This preserves the constexpr that the public bridge otherwise removes as a launch option. Kernel code, grids, strides, output storage and `do_not_specialize` are unchanged. Both entries are source/signature checked before owned registration and support rollback. Before staging writes existing buffers, the public `sync_all()` completes pending readers so lazy reads cannot observe overwritten data. This adds one Host synchronization per staging call; performance is unmeasured. The aligned-index entry allocates fresh output and adds no such synchronization. Other backends, CPU and PDL paths are delegated unchanged. This covers metadata staging and aligned state indices only; it does not validate a full KDA model, PDL, graph capture or performance.

## Optional weight for Fused Add RMSNorm

The fixed vLLM private `_C.fused_add_rms_norm` accepts `weight=None`. Only for native CUDA, contiguous nonempty two-dimensional FP32/FP16/BF16 input and residual with matching device/dtype/shape and a finite positive epsilon, the Adapter creates a unit vector on the same dtype/device and reuses the public fused primitive. Public `copy_` preserves caller storage, aliases and pending old readers; empty batches are outside this compatibility domain and retain the original path. The vector has Hidden elements; no model weights or entire cache are copied. Other configurations and the existing weighted path retain their original implementation. This does not validate general Framework optional weights, training, graph capture or a full model. Allocation/copy performance is unmeasured.

## Pooling warmup without KV cache

The V2 block metadata adapter reads fusion operands only after a paired gather has actually entered its single-group fused path. An ordinary call with no deferred gather retains the upstream slot-mapping path, so zero KV groups return the original empty slot tensor without fabricated block tables or caches. Existing single-group kernels, runner scope and other-device paths remain unchanged. This adds no computation or synchronization and makes no model performance claim.

## Non-PDL launch binding for KDA initial state gather

For pinned vLLM 0.29 `gather_initial_states`, the existing launch adapter forwards the actual constexpr positionally only for original `launch_pdl=False`, a non-PDL platform and four native CUDA Tensor arguments. Module/kernel source, signatures and constexpr annotations are guarded; public transactions own registration and rollback. Original kernel, page padding, masks, strides, fresh output allocation and launch options are preserved, without new synchronization or substitute computation. CPU, other backends and PDL paths retain the original behavior. Local validation does not establish full KDA model, PDL, graph capture or performance support; active row indices retain the upstream caller precondition.

## Dual-use launch parameters for recurrent KDA

For pinned vLLM 0.29 NVIDIA dense recurrent calls, original heuristics run before argument conversion. Only native CUDA calls on a non-PDL platform with explicit `launch_pdl=False` and keyword `num_stages` pass kernel arguments positionally while preserving the same stage value as a compiler option. Stages are not hardcoded and heuristics are not repeated. Positional-only stages, warmup, other devices and PDL retain the original path. The same module's packed entry reuses the existing false-constexpr adapter and keeps its independent stage compiler option. Source, signatures, constexpr annotations and heuristics are guarded with public transactional rollback. Kernel, grid, layout and arithmetic are unchanged. Public synchronization completes old readers before in-place state/out writes, adding unbenchmarked per-call overhead. Local validation does not establish full KDA model, PDL, training or graph support; active state indices retain upstream caller preconditions.

## GPT-J RoPE in Kimi Prefill

The unquantized CUDA FP16/BF16 private `_C.fused_kimi_k3_mla_key_concat_kv_cache_insert` entry rotates the last 64 query elements, concatenates keys, and writes the original 512 latent bits plus 64 rotated positional elements into caller-owned paged cache in one kernel. The first 128 query elements and read-only inputs remain unchanged. Negative slots suppress cache writes only; queries still rotate and context keys are produced. The existing no-RoPE implementation and dispatch are unchanged. Decode and DS-MLA quantization entries are separate.

Positions must be contiguous CUDA int64 `[tokens]`; cosine/sine must be packed CUDA FP32 `[positions,64]`, matching Native's actual `position*64` addressing. Query rows may be aligned packed, padded or head-major, without overlap. Writable buffers must not overlap any other operands. Compact position/slot metadata is checked before stores, rejecting out-of-range positions, invalid active slots and duplicate active slots; public synchronization completes older readers. NoPE/latent data is copied as 16-bit values; rotations compute in FP32 with one final destination conversion and are checked using the original official tolerances, without a bitwise-equivalence claim for rotated values. Metadata Host transfer and synchronization overhead is unmeasured. This does not establish a full Kimi model, PDL, training, graph capture or quantization support.

## GPT-J RoPE in Kimi Decode

The unquantized CUDA FP16/BF16 private `_C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert` entry reads `ql_nope/q_pe/kv_c_normed/k_pe` without mutation, rotates the 64 positional elements and writes caller-owned 576-element query output and paged cache. The 512 NoPE/latent elements retain their original 16-bit values. Negative slots suppress cache stores only, never query output. The existing no-RoPE kernel/dispatch is unchanged; Prefill, FP8 and DS-MLA entries are separate.

Positions must be packed CUDA int64 `[tokens]`, with packed CUDA FP32 cosine/sine `[positions,64]`, retaining Native's actual `position*64` addressing and FP32 rotation with one destination conversion. Existing aligned-row stride admission remains in force; writable buffers cannot overlap inputs or other outputs. Compact position/slot ranges and active-slot uniqueness are validated before stores, and public synchronization completes older output readers. Metadata Host copies and process synchronization have unmeasured performance cost. Local numerical/storage validation does not establish a full Kimi model, PDL, training or graph support.

The RoPE launch linearizes every token/head plus one cache task into a one-dimensional grid capped at 65535 programs; int64 round-based indexing restores token/head. Python integer arithmetic computes the task count, rejecting unrepresentable metadata beyond the int64 addressing domain before stores. Round induction avoids overflowing a final task increment. Empty tokens launch nothing; zero heads retain cache tasks. This geometry repair changes neither rotation arithmetic, backing layout nor the original no-RoPE path; high-task-count performance is unmeasured.

## Time-frequency initialization for Voxtral realtime

For the pinned `TimeEmbedding`, native CUDA with dim3072, theta10000 and its original FP32 vector of1536 elements follows the independent Native CUDA reciprocal-multiply rounding order for scalar division. The original constructor runs first; only its own nonpersistent frequency buffer is recomputed and registered. No reference arrays or Native values are copied, and general Framework division and the original forward dtype/device conversions remain unchanged. Module, constructor and forward sources/signatures are guarded; public transactions preserve ownership and rollback. Other configurations keep the original path. This local alignment does not establish complete realtime speech, shutdown lifecycle or whole-task Support acceptance.


## FP8 representation for pooling responses

For CUDA services, the pinned `vllm.utils.serial_utils.tensor2binary` encodes E4M3FN/E5M2 response bytes only from genuine FP32/FP16/BF16 inference results already staged on CPU by vLLM. It reuses the CPU representation math from PR #230, allocates no Framework FP8 Tensor, replaces no model calculation and calls no Native Torch computation. Each element occupies one byte, so the three endianness requests have identical FP8 payloads. Other dtypes retain the original encoder; existing shape and scalar patches retain their owners.

Installation checks the pinned vLLM module/function source, signature and active Jittor namespace, using public registration transactions and rollback. Before FP8 encoding, one physical Native Torch reference distribution is located read-only at that vLLM distribution root. METADATA version `2.13.0`, actual `version.py` build `2.13.0+cu130`, RECORD and both original FP8 header hashes are checked separately without importing Native Torch. Missing, multiple, foreign or changed references are rejected; sysconfig and shared packages are unchanged. This CUDA selection does not enable PR #230's separate CPU/ACL service profiles.

Host byte comparisons on the same input establish CPU wire representation only. Original complete clients, model vectors, lifecycle and real CUDA service acceptance are recorded separately; this does not declare Support11 or Framework FP8 computation support.

## Generic MoE sqrt-softplus routing binding

The non-hash CUDA `_moe_C.topk_softplus_sqrt` binding uses a private CUDA score kernel and public CUDA tensor selection and output operations. It preserves Native FP32 `sqrt(log(1+exp(x)))`, the threshold at 20, NaN-logit zeroing, selection with correction bias followed by bias subtraction, lower-expert-ID tie breaking, sequential normalization and routed scaling. It writes the original FP32 weights, int32/int64 expert IDs and int32 source-row outputs; explicit padding produces zero weights and -1 IDs. Only same-device contiguous tensors, Native expert counts and nonempty rows are supported. The non-Hash path explicitly rejects uint32 IDs and nonfinite bias; the Hash candidate is scoped below. A GPU finite-bias check reads one Boolean synchronously; repeated argmax, score temporaries and that synchronization are conservative compatibility costs, without a model performance claim. Global tensor/Framework semantics and the dsv4 fast path are unchanged. This does not establish full MoE model, hash or other routing-entry support.

The private non-hash sqrt-softplus Router produces its FP32 scores with a local Triton kernel using CUDA libdevice `fast_expf/fast_logf/sqrt_rn`, matching Native explicit `__expf/__logf/sqrtf` and its tie levels. Public Tensor selection, bias handling and output copies remain. The kernel writes only a newly allocated score buffer; no tie epsilon is added. The fixed2x128 adjacent-FP32 fixture checks k8 expert membership and k12 unnormalized score bits. Original membership failures and candidate identities remain recorded. Additional launch cost is unmeasured; general Framework math is unchanged.


### Local Hash sqrt-softplus candidate

The same private ABI admits Hash routing when both contiguous, same-device `input_ids[rows]` and `tid2eid[vocab,k]` are supplied with matching int32/int64 dtypes. Output IDs independently use int32/int64. Table order and duplicate experts are preserved; bias values are ignored and the source-row buffer is untouched. The generic path reuses threshold-20 scores, accumulates in each Native owner lane in table order, then uses the XOR tree. FP32, k6, renormalized 256/384-expert calls use the separate stable softplus formula and multiply scale before division. Only caller weight/ID storage is written; padding emits zero/-1. Existing non-Hash computation is unchanged.

Before writing, device reductions validate nonnegative token ranges and every table entry; only boolean results reach the Host. Native does not fully validate these domains, so these are Adapter admission restrictions. Input-only calls without a table, noncontiguous layouts, overlapping outputs, empty rows, uint32 output and nonfinite scale remain rejected. Hash accepts nonfinite FP32 bias because its values are unused. The kernel writes only fresh weight/ID intermediates; public `copy_` updates caller storage and manages aliases and pending readers, without an added forced global synchronization. Score/output temporaries and range checks have unmeasured overhead; no performance, Graph or training claim is made. Fixed configurations have same-device Native/Jittor local numerical and storage comparisons; full models, graph capture and performance remain unverified.

## DS-MLA Decode byte-cache ABI

The no-RoPE private `_C.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert` concatenates BF16 512-wide latent query and 64-wide positional components as raw 16-bit values into the caller's 576-wide output. It reuses the existing DS-MLA encoder for uint8 656-byte cache rows. Negative slots still produce the query and skip only cache writes; no Framework FP8 tensor is created. Layout, Native alignment, disjoint outputs, finite latent values, slot capacity and uniqueness are validated before any write, followed by public synchronization for pending readers. Query copy and the original byte encoder use two CUDA launches without whole-query/cache temporary copies; Native single-launch or performance equivalence is not claimed. RoPE, other precisions, training, graphs and full models are outside this scope.

## LoRA PDL refusal boundary

The two pinned private vLLM LoRA expand/shrink kernels explicitly reject `launch_pdl=True` on the native Jittor CUDA backend. Original module/kernel sources and signatures are checked, with public transactional installation and rollback. False/default calls and other backends forward unchanged to the current Core; no argument rebinding, CPU metadata copy or synchronization is added. This does not claim PDL acceleration or complete LoRA model acceptance.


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
