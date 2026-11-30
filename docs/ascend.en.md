# Ascend ACL single-repository candidate

[中文](ascend.md) · [Development](development.en.md)

Only jittor-vllm is modified. Both Jittor and compat use the unmodified official commit
`0a23c2410cf3571e15200466b4caf4019f90d8cf`(2.0.2), without framework patches, source
overrides or an unmerged companion. CPU/source checks are not device acceptance;
Support records are unchanged.

The official operator-test `default_vllm_config` fixture creates a context with
`model_config=None`. The ACL platform accepts this model-free configuration;
missing or non-None model fields still enter the model refusal. This distinction
does not establish operator acceptance or change model initialization, warmup
or Generator contracts.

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
2. Existing shim Tensors have no verified public allocation-retaining writable NumPy view.
   numpy() copies; retaining a Tensor plus a raw pointer does not retain a rebound allocation.
   NumPy-owned storage imported through public jt.from_dlpack can support redesigned adapter-owned
   buffers, but does not automatically satisfy existing CpuGpuBuffer/InputBatch reverse-aliasing.
   This stage does not force that migration.
3. Original model MemorySnapshot still calls generic accelerator memory APIs. A future vLLM-private
   adaptation is possible without a Core change. The first two gaps already block this model;
   no global monkey patch is installed.

Public jt.compile_custom_op(s) could host a separately designed vLLM-private RNG extension;
it is not an already validated replacement for the general Generator contract and requires
its own source/device validation. No extension is compiled here. Framework documentation and
offline fixtures are not runtime capabilities.

The historical5s Worker-exit FAIL/root cause UNKNOWN is independent and not reinvestigated.
Training, serving, stochastic sampling, other models/topologies and complete Support are unverified.


Source-bound Host import checks require explicit `JT_BACKEND=cpu` and `JITTOR_VLLM_PLATFORM=cpu`, plus a CPU Core matching the declared native baseline. This is not NPU execution acceptance. A fresh private runtime may set `JITTOR_TORCH_DEPLOY_OPTIONAL_STUBS=0` to retain installed optional providers. If the native TorchVision extension cannot load, only its private autograd/meta registration imports are deferred; explicit native operator calls retain the original rejection. This restricted import adaptation requires the exact TorchVision version, source SHA and AST.
