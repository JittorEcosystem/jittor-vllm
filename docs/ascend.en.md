# Ascend ACL single-repository candidate

[中文](ascend.md) · [Development](development.en.md)

Only jittor-vllm is modified. Both Jittor and compat use the unmodified official commit
`fb556055ecaf740752f9a3c841d438ac54ff73cc`(2.0.2), without framework patches, source
overrides or an unmerged companion. CPU/source checks are not device acceptance;
Support records are unchanged.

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
`3b97c9c653a21d3382e9a88d6749883bd74cb792`. The original Worker, model loader,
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


### Experimental V2 trace components

An explicit `JITTOR_VLLM_TRACE_REPLAY_COMPONENT=1` profile enables pinned
vLLM 0.29 request-state, sampling-metadata, greedy sampling, trace-token override,
selected-token logprob/rank and sampled/rejected-count adapters on an activated
CPU or explicit ACL frontend. Module/distribution pairing, original source SHA,
loaded callable identity, actual frontend ownership and current Core are checked.
ACL operands must also pass the existing SDK-backed Tensor residency guard.
Default and CUDA paths are unchanged.

Host metadata owns a real writable DataView allocation. Publication produces a
distinct synchronized backend snapshot; it does not advertise UVA or zero-copy
CPU/device aliasing. Pending row writes preserve other device-updated rows.
The original RequestState and Sampler methods retain request mapping,
chunked-prefill counts and trace application before selected-token logprobs.

Real CPU regression records a small model's decode tokens through the original
Msgpack encoder, reads the saved trace and forces those tokens in the original
V2 Sampler. A separate prescribed trace changes subsequent real model inputs;
logits, logprobs and ranks are checked against Native Torch. This is a component
regression, not the original OPT model or full V2 Engine acceptance.

The component now implements nonzero-temperature FP32 Gumbel sampling using
real backend Philox-4x32-10 integer math. Seed/position selects the request's
stateless stream; vocabulary IDs select the draws. Ten rounds, unsigned-word
multiplication, signed-fold uniform conversion and the draft position salt
follow [Triton3.5.0 random.py](https://github.com/triton-lang/triton/blob/v3.5.0/python/triton/language/random.py)
and the pinned original vLLM Gumbel source. It does not implement a private
Generator, use global RNG reservations or invent offset/discard semantics.

Unsigned products use bounded16-bit partial products in actual int64 tensors,
avoiding signed overflow. The published Random123 known-answer vectors and an
independent Native Torch FP32 oracle cover the counter, conversion, temperature,
request mapping and draft salt. FP64 noise and draft/logits-cache semantics
remain explicit unsupported errors. Formal warmup is not skipped. The sampling component alone
does not admit a V2 Engine; full model-runner and
warmup integration is not qualified by this sampling component. The original
Support58 example is not yet ready for complete NPU acceptance. No asynchronous
UVA, graph or NPU capability is implied.

### Explicit V2 BlockTable publication component

The opt-in trace component now constructs and publishes upstream BlockTables for one KV group without context parallelism. Original append, kernel-block expansion and dummy/warmup helpers remain. Real backend Tensor operations implement gather and slot mapping, preserving real-row tails, padding, explicit outputs and source/metadata refusals. Host DataView storage and published device snapshots are distinct; this does not advertise UVA, asynchronous lifetime or graph capture. Multiple groups and CP remain explicitly unsupported. The component alone does not admit a V2 Engine; ACL and complete Support58 acceptance remain independent.

### V2 input and request update components

The same opt-in trace profile retains original InputBatch/RequestState ownership and call order. Source-bound replacements implement prefill/lookahead, positions/sequence padding, sampled/draft input composition, expanded-logit mapping and post-update commits. Actual backend tensors store tokens, counters and repeated-token bin counts; request identity, capacity and boundaries are validated before writes. Negative request rows retain the original post-update skip semantics. CPU regressions cover chunked prefill to decode, slot reuse and the original dummy-context helper. Synchronous scalar routing and explicit publication do not provide UVA, asynchronous lifetimes or graphs. Component acceptance does not qualify formal OPT warmup or the complete V2 Engine; existing admission gates remain.


The profile also implements the operations actually consumed by original formal warmup: prompt/output histograms, repetition/frequency/presence penalties, grammar bitmasks, allowed-token/bias/min-token restoration, committed/draft bad-word suffix matching, temperature/min-p and shifted prompt-logprob targets. Original Sampler, top-k/top-p, logprobs, request updates and warmup parameters remain. Adapted original classes snapshot globals only after real math providers are bound.

CPU Host integration uses the public vLLM attention registry for genuine tensor causal attention with a consistently read/written `[blocks, heads, tokens, K||V]` layout and strided allocation. Synchronous outputs retain independent real Tensor snapshots and upstream get_output conversion. CPU does not impersonate ATen AMX/oneDNN or CUDA streams; ACL/CUDA stream paths remain intact. Unquantized decoder execution without CP/spec/EP is the supported component scope. No asynchronous or graph-capture guarantee is offered.

The original OPT V2 Runner class, weight loading, KV initialization and unchanged warmup function can be checked independently against a matching CPU Core. This component carrier uses a base VllmConfig and is not the public LLM/V2 Engine or the original Support58 workflow. The component alone does not change original Triton admission, and complete real ACL execution remains unqualified. The CPU profile below separately integrates a genuine Worker/provider.

### Explicit CPU V2 Engine Host validation

`JITTOR_VLLM_TRACE_CPU_ENGINE=1` adds a genuine `WorkerBase` implementation within the trace profile. Explicitly select `worker_cls="jittor_vllm.trace_cpu_worker.TraceCPUWorker"`, CPU, FP32 OPT, singleton uni execution, synchronous eager mode, disabled prefix caching, and `JT_AUTO_GRAPH_REPLAY=0`. This does not import the original CPU Worker's placeholder shim, mutate Torch namespaces or change `HAS_TRITON`. The source-qualified real CPU provider supplies a separate admission condition; original unsupported-feature validation remains. Model execution stays in the original V2 Runner, preserving its profile, complete warmup, scheduler, request-state updates and shutdown.

Dynamic KV metadata in forward context cannot be captured by Jittor automatic graph replay. The provider refuses cache writes unless replay is explicitly disabled. Referenced KV blocks form an independent snapshot: pinned compat returns its input from singleton cat, so this branch explicitly clones rather than retaining a writable cache alias. The entire multi-layer cache is never copied.

An actual public `LLM` Host run with local original OPT-125m weights, FP32, context 32, maximum concurrency 2 and a 64 MiB KV budget completed the full original warmup, eight generated tokens, real Msgpack trace write/read and eight-token replay through the original example functions. Tokens, logprobs and ranks matched, original EngineCore shutdown returned, and the process exited naturally with zero status and zero fallback using the matching existing CPU Core. This bounded CPU configuration is separate from full original NPU Support58 acceptance.

Two old tight comparisons against Native FP32 log_softmax remain recorded as failures. On identical actual logits, Native FP32 reduction differs from its FP64 result by about 6.7e-5; Adapter output matches the stable FP64 reference, with sixteen per-token checks passing. No algorithm or original assertion was weakened to match that rounding difference. The ACL V2 implementation is described separately below and remains unvalidated on hardware; this is not NPU trace-replay or complete Support58 PASS.


### ACL V2 Engine candidate

Select `JITTOR_VLLM_TRACE_ACL_ENGINE=1` in addition to the trace component.
`jittor_vllm.trace_acl_worker.TraceACLWorker` uses the original V2 Runner,
Scheduler, RequestState, Sampler and complete original warmup. Initial scope
is single-card/rank uni eager FP32 original OPT-125m. CP, speculation, LoRA,
quantization, async scheduling, graphs and prefix caching remain unsupported.
The fixed Framework 3b97c9c6 lacks the separate BF16 scalar-promotion fix;
auto dtype therefore selects FP32 in this profile, without casting hidden
states to hide a defect. CUDA and default ACL V1 paths retain their behavior.

Device initialization authenticates SDK user/logical/physical inverse maps
against the explicit allocation. Actual driver free/total, SFRL counters and
original profiling determine the KV budget. CUSTOM attention calls public
Jittor paged attention and the existing ACL slot-write/compact referenced-block
bridge, retaining original head-major cache storage. Host attention is never
substituted. Automatic graph replay must remain disabled. Outputs use real
synchronization and explicit D2H snapshots while retaining original V2
get_output/count/logprob/rank/error behavior; no independent physical streams
or asynchronous Event capability is advertised.

`python -m jittor_vllm.trace_acl_entry` takes the original trace_replay_offline.py
and its CLI arguments. Unchanged build_llm, normal eight-token generation and
replay functions run; actual generated tokens are encoded with original
Msgpack, written, read back and replayed, followed by original shutdown.
`--host-check-only` validates installed source identities, original SHA/CLI
and existing fixed model assets without loading a Core or querying devices.
The handoff provides the complete command and environment.

Host integration/refusal tests do not qualify ACL profiling/warmup, real
Tensor/KV computation, token/logprob/trace behavior or natural exit. Those
remain for B2's hardware acceptance. Python-only changes do not require a
new same-source ACL Core; B must authenticate its existing source-current
Core. Preserve the two old tight Native FP32 comparison failures and record
same-logit FP32/FP64 references separately. Do not alter algorithms or original
tolerances to match reference rounding. Support58 is not PASS.
