# Ascend ACL and bounded RMSNorm candidate

[中文](ascend.md) · [Development](development.en.md)

This independent development composition pins Jittor and compat to
`f2b5739f149f80c13d696f45f6c282bcee115296` (2.0.2). It depends on unmerged native
Meta/dispatch and Python FakeTensor/functionalization/inference-AOT changes.
Its bounded RMSNorm CPU checks do not establish ACL execution: a matching ACL Core
and independent device validation remain necessary. Existing production candidates
and Support records are unchanged. The notes below retain earlier candidates and
their original limits; their old pins or device results do not qualify this composition.

## Candidates for independent device validation

- Original tests/v1/sample/test_batched_count_greater_than.py::test_batched_count_greater_than_correctness:
  preserve conftest, all four tensors and the original [2,2] assertion. B owns its NPU executor
  and verifies API cuda / physical acl, exact platform source, namespace ownership, SDK mapping,
  actual residency, zero fallback and real process termination.
- Deterministic BF16 attention(1,2,16,128): python tools/benchmark_acl.py --case attention only
  prepares; --execute requires admission. Computation is on NPU; independent NumPy float64
  uses the actual quantized inputs, rtol/atol0.02, one warmup and three samples. Neither
  numerical nor performance acceptance has been established.

Neither path needs private device Generators, model host NumPy views or HCCL WORLD.
JT_HCCL_WORLD_SIZE/RANK and JT_NCCL_WORLD_SIZE/RANK must be absent. This stage includes
no model initialization, collectives, HCCL or Worker-exit diagnostic.

## Installation and placement

Normally resolve this candidate in a new private environment using real CPU wheels:

```bash
uv pip install --python <new-venv>/bin/python . \
  'vllm==0.29.0+cpu' 'torch==2.13.0+cpu' 'numpy==2.3.5' 'transformers==5.22.1'
```

The two official archive URLs are immutable in pyproject/compatibility. A SHA-audited offline
wheelhouse may be used. No --override, --no-deps, fake metadata or Native vllm-ascend/torch-npu
mixing. B audits the normal resolver, pip check, direct_url/RECORD and actual Core provenance;
a version number alone is insufficient. If the exact stock ACL Core is unavailable, B needs
separate build/device admission. A builds no Core here. Do not reuse historical a160 or
companion09c2 Core/cache/build stamps.

After SDK setup and before first framework import:

```bash
export JT_BACKEND=acl JITTOR_VLLM_PLATFORM=acl JITTOR_TORCH_SHIM=1
export JT_BUILD_USE_MPI=0 JT_AUTO_GRAPH_REPLAY=0
```

The caller supplies JITTOR_VLLM_ACL_PHYSICAL_DEVICES and JT_HCCL_LOCAL_RANK. A single-device
runtime mask must exactly match the allocation; masked user ordinal is0, otherwise use the
admitted physical index. ASCEND_TOOLKIT_HOME names verified CANN9.0.1. The caller holds allocation
and cooperative locks and never interferes with other users. device_identity() checks SDK
user→logical→physical and inverse maps; tensor_identity() additionally checks native Var,
placement_backend2, locationdevice and ordinal. Masking still needs B's real-device evidence.

CANN's legacy names are misleading: `aclrtGetPhyDevIdByLogicDevId` actually takes
a user ID, and `aclrtGetLogicDevIdByPhyDevId` returns a user ID. Query and invert
the user/logical and user/physical pairs separately; do not feed the first pair's
logical ID into the second pair. SDK failures remain fatal, with no inferred ID fallback.
See the [Runtime API clarification](https://github.com/hicann/runtime/blob/master/docs/zh/api_ref/04_device_management.md#aclrtgetphydevidbylogicdevid).
This correction preserves the existing physical allocation/visibility admission contract;
it does not expand container support claims.

Platform memory queries use already loaded CANN public GetCurrentContext/GetDevice/GetMemInfo.
They neither create/switch contexts nor replace torch.cuda.mem_get_info, and never estimate
CUDA/pool memory after an error. This is platform-query support, not full original-model
MemorySnapshot adaptation.

Exact distribution/module0.29.0/0.29.0 remains accepted; only explicit ACL selection admits
0.29.0+cpu/0.29.0. All three original source SHA/AST guards remain; CUDA model/attention paths
are unchanged.

## Platform initialization order

The public `jittor_vllm.acl_platform` module may be imported before `vllm`.
vLLM 0.29 selects and caches its platform during the package-level `PIN_MEMORY`
query, so ACL identity helpers must already exist. The class is defined in the
separate `jittor_vllm._acl_platform` module; the public `acl_platform.AclPlatform`
alias refers to that same class object. Logical `cuda`, physical `acl`, `hccl`,
and all Core/device ownership guards are preserved.

Bind both the public helper source and the actual class-definition source by
their full SHAs. A matching class-name string is insufficient. Do not clear or
replace a cached vLLM platform. CPU import-order regressions do not establish
official Count acceptance on a device.

## Optional distributed import during official test collection

After vLLM adapter activation with explicit ACL selection, the adapter guards
the complete source SHA and AST of Transformers 5.22.1's
`transformers.distributed.parallel_utils`. It moves only the `wait_tensor`
import to its sole consumer, `_WaitTensor.forward`. Non-distributed tests can
import that file without adding a Torch API, changing distributed availability,
or implementing asynchronous communication. Calling the consumer still calls
the original API or raises its original ImportError when unavailable.
This provides no functional-collectives support and proves neither complete
conftest collection nor an official Count pass. Other Transformers versions or
sources fail closed in this ACL integration path. Ordinary Transformers imports
and CUDA paths are unchanged. Independent installation, device admission and
original setup/call/teardown evidence remain necessary.

The same scoped path guards the complete `tensor_parallel` source SHA and all
three AST consumers. It defers `_StridedShard` imports to branches that actually
use that type. Early returns, ordinary `Shard`, and `Replicate` branches retain
their behavior. No replacement type is created; a real strided branch still
fails if its API is missing. This supplies no DTensor sharding, expert-parallel
functional collective, or DCP capability. Further conftest imports can remain
blocked; CPU imports of individual original files do not prove complete
collection or official Count acceptance.

The pinned `expert_parallel` and `checkpoint` sources have separate complete SHA
and AST consumer guards. All-to-all is imported at the two expert dispatch
entries. HF DCP storage types are imported after the original availability
checks at their feature entries. Checkpoint `Shard` / `_StridedShard` imports
occur only in the actual DTensor placement branch; plain values and reference
branches keep their logic. Missing APIs still fail, with no communication,
storage or placement substitute. Importing these files does not prove complete
Jittor-owned conftest collection. A Native Torch CPU collection control cannot
replace independent frontend, ACL placement, zero-fallback and official tests.

## Continuous-batching annotations

The pinned Transformers 5.22.1 continuous-batching `utils` evaluates the
`torch.cuda.StreamContext` and `torch.cuda.graph` return annotations while
defining functions. The same owned ACL loader checks its complete source SHA
and signature/consumer AST, then quotes only these two return annotations.
Argument annotations, defaults, function bodies and device-provider calls stay
unchanged. No Torch stream or graph API is published: non-null streams still
call `torch.get_device_module().stream(stream)`, and capture still calls the
original device's `graph` interface. Missing interfaces fail explicitly at use;
type-hint resolution does not pretend missing types exist. This import-only
change does not establish continuous-batching, asynchronous-stream or graph
capture support.

## Model-free operator configuration

The original vLLM `default_vllm_config` fixture uses `VllmConfig()` to create
an operator context. The platform returns only when `model_config` is explicitly
present and `None`, without mutating the config or entering a model profile.
Missing fields and every non-`None` value retain the existing model guards.
Device, Core, SDK mapping, Tensor ownership and zero-fallback checks are unchanged.
This Python admission fix changes neither the Framework dependency nor Core
sources and does not establish operator or device acceptance.

## Model remains BLOCKED

--case qwen3 reports BLOCKED. Even --execute rejects before framework import, as does the
ACL platform model configuration entry.

1. Original GPUModelRunner sampler warmup constructs a device torch.Generator, even if real
   requests will be greedy. The stock Core/compat lacks its ACL private seed/offset stream.
   Python routing or kernel registration alone cannot add this existing ABI. Do not substitute
   CPU RNG, reset global seeds or skip warmup/checks.
2. Native `jt.Var.data` is a public allocation-owning DataView. The independent Torch
   Tensor subclass shadows its own `.data` without modifying the native base. This candidate
   uses the public base descriptor for writable InputBatch, CpuGpuBuffer and prompt-helper
   ndarrays: no saved private descriptor, raw-pointer wrapper or NumPy copy. It verifies the
   pinned native lease source/Core, namespace/types, explicit CPU residency, matching pointer,
   dtype/shape/stride and a writable non-owning view. Source/Host contracts are available;
   actual native Tensor alias/lifetime behavior and the Engine path remain unverified.
3. `MemorySnapshot.measure` now has source/code-guarded ACL integration and CPU interface
   evidence. Real SDK/pool behavior still needs device validation. Model admission remains
   blocked; no global monkey patch relaxes it.

Public jt.compile_custom_op(s) could host a separately designed vLLM-private RNG extension;
it is not an already validated replacement for the general Generator contract and requires
its own source/device validation. No extension is compiled here. Framework documentation and
offline fixtures are not runtime capabilities.

The historical5s Worker-exit FAIL/root cause UNKNOWN is independent and not reinvestigated.
Training, serving, stochastic sampling, other models/topologies and complete Support are unverified.

## Shared prerequisites for a single-card Engine

The independent model-preparation branch restores the source/code-guarded ACL
`MemorySnapshot.measure` integration. SDK free/total and native pool used/reserved/peak
for the current user ordinal remain separate; no host, aggregate or zero estimates
substitute for them. This has CPU interface evidence only and keeps model admission
blocked. Single-card execution still needs writable shared InputBatch host storage
and a private Generator during warmup, even for greedy requests. Engine initialization,
the first token, natural shutdown and downstream workflows require separate acceptance.

## Official default ACL RNG update candidate

This independent candidate pins both Jittor and compat to merged commit
`fb556055ecaf740752f9a3c841d438ac54ff73cc`. It uses the official implementation:
CUDA-spelled seed, state save/restore and `fork_rng` reach native default ACL
device streams. The Adapter implements no RNG algorithm, private Generator or
synthetic offset.

The restricted V1 Engine retains its original warmup, `processed_logits`,
greedy requests without request seeds, and both scoped V2 import deferrals. CPU
checks cover source/interface integration only. Model loading, unseeded
`exponential_()`, token generation and natural shutdown require B's unified
real-device validation.

The framework source revision changes. Old `0a23` Core binaries and DataView
device results retain their original identity; do not edit stamps, reuse them
as the new source, or rewrite historical PASS records. Normally install both
pinned dependencies in an isolated environment and use an exact-source Core.
The three DataView source hashes were updated after reviewing the native
allocation lease code. Pointer, writable alias, type, residency and current-Core
refusals remain intact. Native storage acceptance for this revision is pending.
The CUDA shared main and frozen candidates remain unchanged.

## Process-group registration for the restricted single-card Engine

The real `4de219f` run reached Worker.init_device and stopped when compat
reported both HCCL and Gloo unavailable, before model loading or RNG warmup.
The old receipt did not capture distributed callable origins; static files
cannot fill that gap. The new path checks the actual functions and source.

Only explicit ACL greedy Engine mode with world=1/rank=0/local_rank=0 and the
original FileStore path uses the pinned public
`jittor.distributed.init_process_group` singleton registration, followed by the
original compat registration. Original vLLM WORLD/model-parallel setup and
full warmup still run. Cleanup invokes the original vLLM teardown and both
public destroy APIs. Availability functions remain unchanged; neither Gloo
nor multi-rank HCCL support is claimed, and no CPU calculation substitutes for
model computation.

Multiple ranks, elastic or split groups, foreign existing groups, changed
sources and replaced callables are refused. CUDA and non-target modes do not
register this adaptation. An exact `fb556055` Core is required; this patch adds
no further Core changes over `66b3646a`. CPU ProcessGroup/FileStore acceptance
is not real-device communication, model loading or token-generation evidence.
# Device labels in the Engine startup probe

NPU runtime checks construct tensors through the logical `cuda:<user ordinal>` API; official compat reports `npu:<user ordinal>` for ACL backend 2. Probe, cumsum and dtype-view checks retain both the request API and observed label. Acceptance still requires the pinned `fb55605` getter source/object identity, real ACL residency, backend 2, user ordinal and SDK physical mapping. An `npu` string alone is insufficient. Numerical, shared-storage and zero-fallback checks remain in place. This correction does not establish native Engine or model acceptance.
# Original OPT basic workflow candidate

`JITTOR_VLLM_ACL_BASIC_ENGINE=1` adds an explicit opt-in for the original
`facebook/opt-125m`, BF16, `raw_logprobs` profile on the existing ACL/V1
single-process environment with `JITTOR_VLLM_ACL_GREEDY_ENGINE=1`.
The latter reuses backend setup; it does not change requests to greedy.

The public vLLM `apply_config_platform_defaults` hook selects eager execution,
FLASH_ATTN, single-device uni, and synchronous one-sequence scheduling.
The batch token budget retains the full model context length. Four original
prompts run sequentially through the original scheduler. Model ID, tokenizer,
temperature/top_p, request seed, max_tokens, and logprobs mode are unchanged.
Do not edit the official `basic.py`.

The first formal sampler warmup is unchanged. The second still runs the real
native sampler, using public `torch.random.fork_rng` to save default state,
seed 0, execute real unseeded exponential sampling, then restore state.
Lazy operations are drained before snapshot and before restoration, including
on failure. This scope is equivalent only for one initialization row whose
output and temporary private owner are discarded. Multiple rows, existing
seeded metadata, and non-initialization threads are rejected. Full Runner SHA,
loaded-code and AST guards remain. No Torch function or Generator is fabricated.

This does not implement private request Generators or offset rollback. CUDA,
non-opt-in and existing Qwen3 profiles retain their previous paths. CPU control
tests do not establish native OPT loading, warmup, four-prompt generation or
natural shutdown. Resolve the original model ID using a valid offline Hub
cache; do not substitute Qwen3 or a different model argument.

Offline configuration admits vLLM's public HF cache resolution of the original
OPT ID only when it matches the local-only resolution of `facebook/opt-125m`
at revision `27dcfa74d334bc871f3234de431e71c6eeba5dd6`. Other paths,
revisions, separate weights/config sources and HF config overrides are refused.
Resolved fields stay intact. This checks cache identity; the receiver's existing
asset-content hash verification remains separate. It does not establish native
Engine configuration or device acceptance.

Single-rank initialization selects the strict OPT configuration guard for the
explicit basic opt-in; otherwise it retains the Qwen3 guard. Shared source,
namespace, device, rank/backend and transaction protections remain unchanged.

ACL packed KV reads use basic slices of this batch's blocks inside a local
`no_grad` scope, then public `concat` creates the compact copy without gather's
whole strided-cache materialization. Full cache allocation, writes, block order
and local table mapping are preserved. CPU checks do not establish device acceptance.

# Restricted Qwen3 embedding output-stage retirement

For an explicit ACL Engine, unquantized single-rank Qwen3 `pooling/embed`
without LoRA installs a registration hook before the original vLLM
`no_init_weights` hook. Only the reviewed output head without children or
buffers releases its weight reference with public
`register_parameter("weight", None)`, then returns the original
`StageMissingLayer`. A second assignment after weight tying again releases
only the head reference; the backbone's shared embedding Tensor and storage
remain unchanged.

Original placeholder forwarding, execution refusal and weight-loader skipping
remain. Checkpoint retying, quantization, LoRA, multiple ranks and unknown
parameter layouts are refused; other models and CUDA retain their original
paths. This handles a specific retired output stage, not general
`Module.to("meta")` support. It enables no stub and fabricates no meta Tensor.
CPU reference/lifetime comparisons do not establish embedding outputs, device
memory reclamation or full workflow acceptance; independent NPU validation
remains required.

## Private Generator discarded-sample candidate

With explicit `JITTOR_VLLM_ACL_PRIVATE_GENERATOR=1`, `JT_BACKEND=acl`, and
`JITTOR_VLLM_PLATFORM=acl`, the old Runner snapshots real `get_state()` values
before sampling, bound to request IDs and Generator objects. At the original
bookkeeping `offset - 4` location, discarded requests restore through
`set_state()`; accepted requests retain their advancement. The original private
Generator warmup remains, bypassing the basic candidate's default-state warmup
replacement.

This candidate requires independently installed, exact-source Framework/compat
wheels providing private ACL Generators; the repository's default dependency
pin is unchanged. Only synchronous, non-speculative float32 noise is admitted.
Async, FP64 Gumbel, shared or changed Generator owners, and stale or concurrent
transactions are rejected. File identity, loaded method code and the unique AST
replacement are guarded. Exceptions clear transaction references; random-stream
replay after a failed request is not promised. Full state APIs drain pending
work, and their performance has not been accepted.

This private profile pins its device getter to Framework
`f09fbd1cd76c714be8e3a6234ac3d05d6c95b6f3`. The doctor authenticates the unique
compat wheel in the current interpreter's standard installation directories
against its RECORD, file size and pinned whole-file SHA256. It admits the normal
wheel layout or the canonical compat source layout within the loaded Jittor
package. Source layout also requires the source distribution manifest and the
same installed wheel witness. With the official Torch shim, global metadata may
select the installed wheel; the doctor still locates unique, version-matched
source metadata within the loaded Jittor package, without adding the internal
compat directory to PYTHONPATH. Module path, function source path, loaded code and
exact Tensor ownership guards remain, followed by actual ACL residency and SDK
device mapping checks. This is Framework pairing and source-layout compatibility;
it changes no RNG algorithm and establishes no Engine acceptance. The default
fb556 getter contract is unchanged.

The private singleton compat provider and native DataView sources also pin f09.
Canonical compat links and the separate src directory must match source manifests,
the unique installed wheel RECORD and exact SHA. Public callable code, ownership,
defaults, current ACL Core and native descriptor checks remain unchanged.


Default, CUDA and non-opt-in candidates retain their behavior. Only with both
the basic profile and private Generator flag enabled may callers explicitly
select public `enable_chunked_prefill=True` and `max_num_batched_tokens=16`,
with `max_model_len=128`, `max_num_seqs=1`, and synchronous scheduling. This
combination preserves the requested switch and budget. Numeric values must be
strict integers; booleans cannot stand in for integers. Other chunked settings
are rejected. Disabling chunking retains the original full-prefill policy.

This bounded experimental entry permits valid prompts longer than 16 tokens
to exercise real discarded samples; it does not establish Engine acceptance.
Original private Generator warmup and source/device guards remain. CPU tests
cover original Runner control flow, public configuration preservation and
negative guards; ACL numerics, original sampler and Engine acceptance require
separate device evidence.

## Independent pooling HTTP candidate

`JITTOR_VLLM_ACL_POOLING_ENGINE=1` admits the original single-device V1
AsyncMP service for BF16 Qwen3 with `runner=pooling, convert=embed`. It is
mutually exclusive with the OPT basic, Tensorizer and private Generator
profiles. Framework/compat remain pinned to
`242b11e8b4f5e4ad56ccf9387ca50534044b72d4`. The original Worker, model loader,
pooler warmup, scheduler and response implementations run unchanged; no
generation model or fabricated vector substitutes for pooling.

With a matching ACL Core, use an independent receiving environment:

```bash
env JT_BACKEND=acl JITTOR_VLLM_PLATFORM=acl \
  JITTOR_VLLM_ACL_HTTP=1 JITTOR_VLLM_ACL_POOLING_ENGINE=1 \
  JITTOR_VLLM_ACL_BASIC_ENGINE=0 JITTOR_VLLM_ACL_GREEDY_ENGINE=1 \
  JITTOR_VLLM_EXPERIMENTAL_ENGINE=1 VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  jittor-vllm-acl --host-check-only serve /path/to/Qwen3-0.6B \
  --runner pooling --convert embed --dtype bfloat16 --enforce-eager \
  --max-model-len 128 --gpu-memory-utilization 0.25
```

Remove `--host-check-only` for the actual service. Live device admission,
explicit physical allocation, a matching Core, zero fallback and the original
worker identity handshake remain required. An old fb556 Core is insufficient;
these new Adapter Python changes require no further rebuild of a matched
3b97 Core. Preserve the already received Support68 candidate and pending run.

The original `no_init_weights` uses real meta storage; this profile does not
install the legacy retired-output hook. Original model/tokenizer, Matryoshka
and dimensions checks remain intact. Ordinary Qwen3 does not acquire
`dimensions=32` support.

For the active CPU or explicit ACL pooling profile, bytes-response metadata
converts the actual Tensor shape container to JSON-serializable integer
tuples. Every byte still comes from the original encoder; shape, byte count,
index, dtype, endianness and spans are checked. Module/source SHA, loaded code
and Jittor Tensor ownership are verified. CUDA and foreign Torch are untouched.

Real CPU component validation covers a known small Embedding, original
LastPool/EmbeddingPoolerHead, a spawned worker, OpenAI SDK, FP32/FP16/BF16
base64/bytes/bytes_only responses with three byte orders, error propagation,
subsequent request recovery and natural exit. This is not full vLLM AsyncMP
Engine or NPU acceptance.

The original pooling HTTP clients require an FP8 wire format, not a server-side
FP8 Tensor. In the same active CPU or explicit ACL pooling profile, a dedicated
encoder converts actual inference outputs already staged on CPU by the original
serving path to E4M3fn/E5M2 bytes. It performs no model computation, implicit
device transfer or FP8 Tensor construction, and leaves other encodings intact.
Inputs must be genuine inference CPU FP16/BF16/FP32 Tensors without gradients.
Rounding, saturation, NaNs and signs match pinned Native Torch 2.13.0+cpu;
reference header SHAs and their wheel RECORD are checked. Actual Native Torch
clients decode the bytes through the original decoder. General Framework
Tensor.to(FP8) remains explicitly unsupported: wire encoding is not FP8 compute
support. Real model serving, Matryoshka and every complete Support contract
still require independent evidence.


## Original Tensorizer serialize: metadata-only policy

The original exporter calls HfApi.snapshot_download with a fresh local_dir.
The reviewed SDK cannot fill that directory in globally offline mode, even when
all payloads already exist in the authenticated cache. For this source-qualified
serialize entry only, set JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY=1 and start
with HF_HUB_OFFLINE=0 before importing Hugging Face. TRANSFORMERS_OFFLINE stays1;
every source/model lookup retains the exact revision and local_files_only=True.

The public SDK client request/response hooks admit only the fixed OPT model's
metadata GETs and HEADs, verify the resolved commit, and refuse every artifact
body GET. Existing caller factory/proxy/auth/transport and hooks are preserved.
This is not an unrestricted online mode, SDK monkey patch or new download path.
Missing payloads still fail. HF cached constants are never mutated.

Use the unchanged original example/options through jittor-vllm-acl example.
Unset the metadata flag for original deserialize and HTTP serve; those remain
offline. No Framework/C++ source changes or new Core requirement are introduced;
reuse only B's independently certified, source-current3b97 Core. Host acceptance
of the public entry and original SDK cache copy is not whole Support68 or NPU
acceptance.


### Source-qualified Jina V3 Matryoshka candidate

The additional `JITTOR_VLLM_ACL_JINA_V3=1` profile retains the original
`jinaai/jina-embeddings-v3` architecture and upstream
`RobertaEmbeddingModel/JinaRobertaModel`, checkpoint-private LoRA merge,
MEAN pooling, allowed Matryoshka dimensions and normalization. It binds model
revision `ab036b023d30b4d1138c4c3bfa9f0c445ab455d6` and configuration-code
revision `bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3`. Actual original config,
pooling files, configuration-class source and safetensors content are checked;
an XLM-R label or a list of dimensions alone cannot pass admission.

Unlike Qwen decoding, this encoder requires packed bidirectional attention and
no KV cache. The new source-bound EncoderOnlyAttention forward uses real
frontend backend operations with original forward-context sequence boundaries.
It refuses quantized, causal, GQA and speculative variants. No generic backend
capability, model registry entry, Torch namespace or upstream example is faked.
The original profiling-without-metadata behavior is retained; formal Engine and
pooler warmup are not removed. Default/CUDA and existing Qwen paths are unchanged.

Real Host validation uses a two-layer, hidden-size128 structure and known small
weights, actual original LoRA merging, original Pooler, dimensions32 and original
response encoding. It is not pretrained Jina quality or NPU acceptance. The
CPU-only development profile selects real unpacked frontend GEMM instead of
probing unavailable AMX/oneDNN; it does not claim those kernels exist.

After independently acquiring and authenticating the original model/tokenizer
assets, B can receive this Adapter with the existing source-matched 3b97 ACL
Core. A Python-only Adapter update does not require a new Core. Preserve the
actual Framework installation path, Core/stamp identity and all resource/SDK/
fallback/worker guards. No complete weights are included in this candidate.

For the original server, select ACL_HTTP=1 and ACL_POOLING_ENGINE=1 in addition
to the existing explicit V1/spawn/uni policy, then use the original public
`serve <snapshot> --trust-remote-code --revision <model-revision>
--code-revision <code-revision> --runner pooling` arguments. Keep automatic
conversion; do not force convert=embed on this native embedding architecture.

The public `example <original embed_matryoshka_fy_offline.py> -- <original args>`
route also accepts this exact source under the Jina profile with HTTP=0 and
V1 multiprocessing=0. Model/revision/code-revision are public original arguments;
the six prompts and dimensions32 remain untouched. Production preflight
requires the real original weights and therefore cannot succeed using the
configuration-only Host fixture. Complete Support11 still requires B's real
pretrained offline and HTTP workflow acceptance. Pooling success does not
qualify the different token/reranker/Prithvi tasks in groups55/69.

The public offline route authenticates the exact basename and full source SHA of
`embed_jina_embeddings_v3_offline.py` and `embed_matryoshka_fy_offline.py`
separately. The former retains the original `llm.embed(prompts)` default
1024-dimensional output; the latter retains `PoolingParams(dimensions=32)`.
Arguments and examples are not rewritten. Both retain the complete weights,
tokenizer and model/code revision guards. The legacy pooling retirement route's
two public registration API source pins match the declared bcaf Framework;
original ownership and source refusals remain. Host source admission is separate
from full device workflow and numerical acceptance for either entry.

### Original EngineCore Tensor wire compatibility

The owned CPU/ACL profile normalizes only Msgpack Tensor shape metadata to a
standard tuple, after checking it against the native Var shape descriptor.
The original source-qualified encoder still produces the inline Ext, external
buffer or OOB consumer metadata; dtype and bytes remain unchanged. Insecure
pickle is not enabled. The Tensor offered to an OOB consumer remains the
original object. Scalars use a genuine one-element view only inside vLLM's
raw-data helper, expressing native flatten semantics without altering global
Framework APIs. Encoder/decoder and source drift/forged shape negatives are
validated against the actual original Native Torch/vLLM protocol.

This wire repair benefits real EngineCore pooling responses and other Tensor
messages; it is not complete HTTP/AsyncMP, model or NPU acceptance by itself.

The Jina public serve entry accepts the original repository ID as well as a local snapshot. Repository resolution uses snapshot_download with the fixed revision and local_files_only=True; it cannot download missing weights. Both public routes retain original arguments and require exact model/code revision pins before runtime loading. A configuration-only cache must still fail at the real safetensors/tokenizer asset guard; this is not complete production Host admission.

The Tensorizer metadata policy explicitly binds the original SDK OPT `tree/main` directory GET to the immutable model revision, preserving query, authentication and transport. It does not admit a moving directory alias or artifact-body GET. Refusals expose only sanitized method/host/path so the first rejected request remains observable.

The HTTP general plugin distinguishes authenticated upstream process roles. The registry inspector must match the original source, actual exec command, active `_run` frame and kernel parent identity; it receives no model scope or EngineCore receipt. Real EngineCore children still require spawn, frontend ownership and SDK/Tensor/Core contracts. Ordinary exec children cannot claim the registry role.

### Matched Meta retirement and tokenizer metadata discovery

The explicit ACL pooling service qualifies the exact upstream no_init_weights source and its two discarded-weight transfers. On Framework 3b97, generic Module.to("meta") is still unsupported. These two calls use the real public Module.to_empty(device="meta") instead: original registration hooks, placeholder forwarding, exceptions and recursion remain. Actual parameters, buffers and gradients become storage-free Meta tensors; tied input embeddings retain their original storage. This is not general Module.to support or reference-only retirement. The matched public provider source and owner are checked.

Original Tensorizer serialization also queries the optional additional_chat_templates directory. Only that exact metadata directory and the repository root are admitted; moving main requests bind to the frozen model revision. A real optional-directory 404 is left to the SDK's normal error mapping. Model-body GET, other directories, foreign revisions/hosts and unsafe schemes remain refused. No empty listing or chat template is synthesized.


### Registered children and hidden references

This candidate adds genuine child-registration semantics above the original
Meta/dispatch Framework: normal attribute and `_modules` writes register children,
while hidden references written directly to `__dict__` are excluded from traversal.
The original vLLM `StageMissingLayer` may retain a retired meta layer without
post-load traversal trying to read nonexistent data. Registered parameters remain
visible and loaded; copying data from meta to CPU still fails.
The historical production composition pins `242b11e8b4f5e4ad56ccf9387ca50534044b72d4`; its installation checks
verify both original Meta sources and `_core/module.py`. This increment is Python
only: C++/generator inputs are unchanged from parent 3b97c9c6. Reusing a Core still
requires actual installation-path, ABI and source-current validation; stamps are
never edited. Host validation is not NPU service acceptance.

Meta Tensor copy and pickle rebuild genuine storage-free metadata, preserving dtype, shape, dense strides, leaf status and Python state. Unsupported non-dense layouts fail explicitly; meta values remain unreadable.

The new Framework dependency implements genuine `Module.to("meta")`: `_apply` converts registered parameters, gradients and buffers into storage-free metadata. Copying values out of meta still fails; materialization requires `to_empty` followed by real weight loading. This serves the original construction/loading protocol and never presents unloaded weights as real values. Historical `642a230a`/`316e322c` evidence is preserved; new Host validation and actual NPU acceptance are recorded separately.

### Eager dimension annotations for Tensorizer requests

The historical production dependency includes the unchanged `242b11e8` backport of upstream `9d17df5a`. Original Sampler.gather_logprobs calls remain; the Framework-owned `torch._dynamo.decorators` records Tensor dimension metadata. Installation verifies the implementation full-source SHA; the Adapter injects no Dynamo module. Advanced constraints fail explicitly. This does not claim Dynamo compilation, recompilation counts or dynamic AOT. The increment changes Python only, without changing Core sources; an existing Core must independently pass actual source-current, ABI and stamp checks. Host Sampler validation is separate from NPU workflow acceptance.

### Independent bounded RMS inference cohort

This separate development composition pins Framework `af2f8d1643ae94184d3a16dd69eec885d41cf5bd` from the `chk0410/jittor` fork and continues frozen Adapter `37b3a93` with official `32c79bbf`. The frozen `bc6d/37` evidence for23CPU nodes,92opchecks and24collection remains separate and is not installed qualification for the new composition. Four realCPU integration controls pass; affected gates and unified normal-install checks are recorded separately. Native C++/backend inputs are byte-identical to `bc6d`. A legitimate Core may be reused only when actual source, ABI, configuration and original stamp prove the exact match; otherwise B builds independently. Cores and stamps are never copied or edited. Exact distribution origins, complete wheel/source payloads and48native/Meta/Fake/HOP/AOT/FX files continue to bind the composition, without dependency overrides, runtime aliases or version substitution.

The scope is the original RMSNorm standalone consumer with bounded no-grad inference checks. Genuine Meta logical `npu:N` metadata and CPU execution do not establish actual ACL execution. B requires an independently matched source-current ACL Core and real device evidence. The AA9D specialized owned SDK return-capture guarantee is not part of this candidate. Existing Engine/provider source gates and model failures remain; model or service acceptance cannot be inherited from another Framework pin.


The successor pins Framework f2b5739f149f80c13d696f45f6c282bcee115296 (existing Draft PR #18483) and restores genuine Module initialization before Linear parameter allocation and reset hooks. Existing writable parameter, buffer and child views are retained without fabricated dictionaries or changes to Meta/dtype allocation. Prior AF/d708 evidence for23CPU cases,92opchecks and24collection belongs to that older composition. The successor requires separate qualification and implies no NPU acceptance. Core reuse still requires actual source, ABI, configuration and original-stamp proof, without copying or editing stamps.

## Host cost of ACL source validation

The candidate pins Framework commit `955e57ffac13514a4523bb3ee8df35029fc0f1ac`,
which overlaps fresh source-root walks using at most four Host threads. Each
validation remains fresh; no successful identity or file inventory is cached.
Host timing does not replace original HTTP-timeout or real inference acceptance.
Installation admission also checks the compiler source SHA. The compiler is part
of Core generator identity and requires normal matching bootstrap qualification,
never a manually edited old stamp.

## In-place ACL Fused Add RMSNorm writeback

The private vLLM operator on the explicit ACL path writes normalization and
residual results through public `copy_`, retaining both destination allocations.
Native `assign` rebinds a Var and does not satisfy the `maybe_inplace` pointer
contract. Arithmetic still uses the same public `jt.nn.fused_add_rms_norm`;
precision, weights and tolerances are unchanged. Non-target behavior is retained.
CPU alias controls do not replace original ACL numerical, mutation and pointer
assertions.

## ACL attention-state merge

Explicit ACL integration registers the pinned vLLM `_C.merge_attn_states` through real public Jittor operations. Attention states retain `[tokens,heads,head_size]`; LSE retains FP32 `[heads,tokens]` and natural-log units. Weights and accumulation use FP32 before the final output cast. Destination storage and aliases are preserved, and inputs are unchanged. Positions beyond the prefix boundary copy suffix states and their raw LSE. When both sides are empty, the original C++ contract retains prefix values and negative-infinite LSE. FP32, FP16, BF16 and logical strided views retain native head-pack alignment requirements.

The integration reuses strict ACL source and current-user-device checks. CPU/default mode does not register this additional operator. FP8 output with `output_scale` is explicitly rejected before writes. This does not establish Triton-provider, chunked-Attention or complete-workflow support. Host arithmetic and registration regression results do not replace original official ACL-node revalidation.
