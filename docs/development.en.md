# Development and maintenance

[中文](development.md) · [Documentation](index.en.md)

## Code and version boundaries

This repository owns vLLM-specific integration. General computation, storage, device and capture capabilities belong in Jittor; public Torch semantics belong in compat. The integration calls public interfaces without modifying framework namespaces or requiring manual core patches.

`jittor.module_patches` registers before-import / after-import integration, with transactions owning rollback; `vllm.general_plugins` registers worker checks. Unknown private signatures must not receive an old patch. Runtime and compilation errors cannot count as success.

`pyproject.toml` and `compatibility.json` own installation versions and fixed sources, checked together in CI. This development version requires pending core fixes for async fetch progress, storage reader ordering, array placement and captured state: [core work](https://github.com/Jittor/jittor/issues/18167), [state aliases](https://github.com/Jittor/jittor/pull/18177), [captured indexed writes](https://github.com/Jittor/jittor/pull/18178), [BF16 captured writes](https://github.com/Jittor/jittor/pull/18183), and [RMSNorm weight precision](https://github.com/Jittor/jittor/pull/18182). Installation constraints fetch the matching source. Version admission does not certify the whole library or every device.

## Explicit graph replay

Automatic graph replay cannot see all vLLM attention state in ordinary model-call arguments. This path therefore requires `JT_AUTO_GRAPH_REPLAY=0`. The integration uses public `jt.capture_step` with token IDs, positions, sequence lengths, block tables, slot mappings and query start locations as updated inputs.

| Flag | Behavior |
|---|---|
| `JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1` | Jittor CUDA decode attention and KV mirrors |
| `JITTOR_VLLM_DECODE_REPLAY=1` | Explicit decode capture |
| `JITTOR_VLLM_REPLAY_MULTI=1` | Separate captures per decode batch size |
| `JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1` | Permit subsequent decode capture sizes when requests finish |
| `JITTOR_VLLM_MIRROR_INPLACE=1` | Update KV in model-owned mirror storage |
| `JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1` | Keep applicable explicit decode captures across mirror refresh |
| `JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=1` | Jittor CUDA prefill attention |
| `JITTOR_VLLM_PREFILL_REPLAY=1` | Capture eligible new-request prefills |
| `JITTOR_VLLM_NATIVE_METADATA_ANY=1` | Native metadata path for applicable batches |
| `JITTOR_VLLM_ATTN_KEY_WARPS=4/8/16` | Key warps for FP32 and tiled decode for BF16 with 128-wide heads. Default 0 retains the existing layout |
| `JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=1` | Async copies for eligible modern `AsyncOutput` |

These experimental flags do not broaden support claims. Recorded configurations and limits belong in [support](support.en.md) and [validation](validation.en.md); reproduction is in [testing](testing.en.md).

### Prefill scope and state ownership

Capture is limited to unquantized FP32 or BF16 on CUDA with TP1/PP1/DP1, prefix caching, chunked prefill, LoRA, speculative decoding and DBO disabled. Every request must be new and the longest query must be between 2 and 128 tokens. The pinned vLLM Triton attention handles longer queries. Mixed existing/new requests, encoder-decoder models and additional model inputs use the existing execution path.

For BF16 heads of width 128, eligible CUDA prefill processes 32 keys per tile. The denominator and running maximum stay in FP32. The value dot uses probabilities cast to BF16, matching the pinned vLLM Triton kernel's input precision. Long cached contexts also use the existing vLLM attention path.

With key sharding enabled, packed BF16 decode uses up to 16 segments of 16-key tiles. Tile assignment uses the live sequence length and is valid across graph replays. Each segment accumulates its numerator, maximum and denominator in FP32, and multiplies BF16 probabilities with the cached values before the final merge. CUDA BF16 RMSNorm matches the vLLM CUDA kernel’s FP32 weight multiply followed by a single cast.

The cache key includes input geometry, attention bounds and actual KV object identity. At most eight captures are retained. Each capture also holds its KV objects to prevent identity reuse; eviction invalidates the capture. Metadata is explicit on each invocation. The decode template is restored afterward, and this model's owned KV mirrors are marked for refresh. Other models' mirrors are untouched.

The core owns recovery through one valid state root for physical views sharing an allocation, and eligible indexed writes inside capture. The integration does not duplicate that general logic. Host tests check routing, ownership, eviction and template restoration; real CUDA tests check writes and numerics and require actual graph replay.

### Async output and array allocation

Modern `AsyncOutput` submits token IDs and actual sampling counts to `jt.fetch` during construction. The callback copies independent NumPy arrays, and `get_output` waits for the matching copy. With `VLLM_ASYNC_SCHED=1`, it can overlap subsequent model work. Temporary H2D sources retain synchronization protection. Additional logprobs, diagnostics, sampling masks, routed experts and EP checks use the existing path.

Native array construction and CPU staging memory policy affect this workload. The validation collector sets public `jt.flags.use_cuda_host_allocator=0` before creating the engine. This is an explicit runtime configuration, not a replacement operator. To reproduce that configuration, set it before engine construction:

```python
import jittor as jt
jt.flags.use_cuda_host_allocator = 0
```

A workload-specific measurement does not change allocator defaults for other applications.

## Template and maintenance workflow

Reuse directory ownership, test layers and evidence formats. A new repository replaces package names, entry points, upstream versions and commits, and runs its own tests.

| Content | Maintained location |
|---|---|
| Installation versions and sources | `pyproject.toml`, `compatibility.json` |
| Original upstream files and provenance | `upstream/vllm/`, `upstream/lock.json`, `upstream/catalog.json` |
| Feature/device claims and original execution identities | `support/scope.json`, `support/results.json` |
| Generated readable pages | `docs/support*.md`, `docs/validation*.md` |
| Raw logs, models, caches and benchmark data | External run directories; conclusions in issues/PRs |

1. Sync upstream, preserve local work and record full source SHAs.
2. Pin original upstream files, preserving assertions, fixtures and licenses, and verify their bytes by hash.
3. Reproduce minimally and fix the owning repository. Serialize first JIT compilation and separate test/benchmark caches.
4. Execute on the target device, compare with an independent native framework, and pass correctness before speed measurements.
5. Record actual runs, devices, models and scope. A core or installation-pin change retains old PASS records as history, without granting new-version acceptance.
6. Generate docs and complete checks. Wheels contain implementation only; sdists include tests, documentation and support records.

```bash
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/check_compatibility.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

[Record format](../support/README.en.md) · [Numerical regression and acceptance](testing.en.md)
