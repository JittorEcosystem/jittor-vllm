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

## Device allocation for V2 prompt histograms

The explicit V2 provider allocates integer counts on its validated input Tensor device and computes frequencies through real public scatter-add. An empty generated-token suffix also retains explicit placement. It does not rely on the generic bincount native global allocation or migrate a wrong-device result after calculation. Strict frontend, same-device, ACL SDK and actual Tensor identity checks remain; device rejection records dtype, shape, backend, ordinal and residency. Host numerical validation is separate from ACL warmup or full trace workflow acceptance.

V2 prompt bitmasks allocate the 32 exact constant integer weights on the input device, without an unregistered ACL LeftShift. Request-dependent histograms, bitpacking and strict device identity checks remain; this does not add general shift operator support.

V2 slot mapping derives block offsets from the validated integer quotient as pos - block_index * kernel_size, avoiding the missing ACL Mod. Nonnegative positions, positive block sizes and all bounds checks remain; no floating division is used.

Formal V2 warmup tests bit membership through exact masks; Philox fixed shifts use equivalent integer division/multiplication, preserving counter/key bits and the original random sequence without global RNG or floating approximations.

For single-rank unquantized ACL vocabularies, loading assembles the original loader’s valid shard rows and zero padding, then writes the complete owning weight once through public `Parameter.copy_`. The tied embedding/LM head keeps the same Parameter identity, avoiding writes to detached `.data` copies of materialized ACL slices. Quantized, packed, multi-rank and other layer types retain the original loader. General Framework view semantics are unchanged. Host numerical regression is separate from ACL and full workflow acceptance.

The complete vocabulary loader selects the formal Trace branch through the original `trace_acl_engine.require_environment()` gate; Trace requires `JITTOR_VLLM_ACL_GREEDY_ENGINE=0`. V1 greedy selection remains separate, and the original gate still rejects mixed profiles. Genuine CPU installation tests cover the actual Trace environment, the callback bound to the Parameter and the full checkpoint without replacing the selection predicate.
