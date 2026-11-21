# Single-card greedy Engine candidate

[中文](acl_greedy.md)

The current vLLM layer cache has logical shape `[B,H,N,2*D]`; physical strides
may interleave layers or use a different H/N order. ACL writes the K/V halves
using these four axes in the original allocation. Reads gather only blocks
used by the current batch, convert to `[used_blocks,2,N,H,D]`, and remap a local
block table for the original public paged attention. No K/V flattening masks
shape errors, writes preserve storage/aliases, and Host work is integer metadata.

V1 slot mapping uses Host block-table metadata and explicit ACL transfer.
Original registry registration, key expansion and formal warmup order remain.
Its ACL compile hook warms the same provider with cross-block and padding
samples, real transfer, synchronized ACL residency checks and readback validation.
Unsupported context-parallel layouts still fail. Exact original-source SHA and
callable-code checks bind this hook; no fake warmup is added to disabled Triton
placeholders, and no ACL Triton compilation is claimed.

ModelRunner's AI Core count query passes the certified current user ordinal to
`aclGetDeviceCapability`: for example, user0 when visibility selects physical
card3. SDK physical mapping and current-context checks remain mandatory. SDK
errors and nonpositive counts still fail; no fixed hardware count is substituted.

The pinned0.29.0+cpu artifact already has a legitimate `processed_logits` branch.
Original profiling/warmup still runs its global `rand_like` and `exponential_`.
Only the redundant second private-Generator warmup is omitted by its original
condition. Greedy requests return argmax; seeded random requests create a private
Generator. The global Engine seed remains normal and is not a request seed.
This is not an Engine without random operations.

The first warmup's unseeded `q.exponential_()` uses the existing official
compat `_exponential_values`: `torch.rand(..., device=q.device, generator=None)`
then bounded inverse-CDF `-log(U)`. The no-generator factory takes its original
path; ACL registers native `random` and calls CANN InplaceUniform with the
existing global device RNG state. This path needs no private Generator or
offset API. Its availability in source is not a real-device warmup PASS.

`JITTOR_VLLM_ACL_GREEDY_ENGINE=1` admits only BF16 Qwen3, processed_logits, the old
Runner, one uni GPU Worker, explicit existing FLASH_ATTN adapter, eager
synchronous execution without speculation,
with five original runtime file SHA checks. Other model modes retain the
existing refusal. No Generator, RNG, warmup or CUDA path is replaced. This
opt-in permits actual device diagnosis, not model acceptance. Global RNG,
memory snapshot, attention and cleanup still require actual execution; preserve
their first error rather than promoting configuration checks to runtime PASS.
The new ACL opt-in also selects the existing SHA/AST-guarded optional-import
loaders. This is needed because the original GPU Worker imports kernel_warmup,
which eagerly imports the FlashInfer cache helper even in this configuration.
Loader source/version/ownership checks and actual consumer errors stay intact.
The legacy `JITTOR_VLLM_EXPERIMENTAL_ENGINE` mode is not needed by this entry.
For this ACL entry only, the sparse-MLA helper imports its real V2 mixed warmup
inside its three original V2 branches. Old-Runner module import no longer
eagerly loads the unselected V2 NaN metrics kernel. Actual V2 branches still
import and call their original provider. The logits module keeps its original
Inductor/libdevice import on this path; no Triton namespace or NaN implementation
is supplied. CUDA's existing import adaptation is unchanged.
The Worker's separate relative `gpu.warmup` import is likewise deferred to its
one existing `use_v2_model_runner` branch, under the exact Worker source guard.
Its V1 sampler warmup `elif` branch and all warmup calls are unchanged.

After reusing an authorized host launcher, device lease, existing legal Core and
isolated environment, run once:

```bash
export JITTOR_VLLM_ACL_GREEDY_ENGINE=1
export JT_BACKEND=acl JITTOR_VLLM_PLATFORM=acl
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
python tools/run_acl_greedy_engine.py --model /local/Qwen3-0.6B --execute
```

Without `--execute`, this only reads local model configuration and parameters,
without importing the Framework. Reuse the existing legitimate physical device,
mask/user ordinal, CANN and Core/cache admission. This tool grants no permission,
acquires no lock, rebuilds no Core, adds no supervisor, retry or signal. Declare
necessary normal model operator JIT in advance; it is distinct from rebuilding
the Core. Original shutdown is called after generation. The outer caller must
verify natural process exit0 and device/cache cleanup, not just shutdown return.

After Engine success, prefer the unchanged official
`examples/basic/offline_inference/generate.py`, whose own CLI accepts Engine
options, `--temperature 0` and `--max-tokens 1`; retain all four original prompts.
The original `basic.py` fixes OPT-125m and temperature0.8, so a Qwen3 greedy test
cannot stand in for it. Original workflow, assertions, actual device execution
and task-group conditions still need independent acceptance. Support is unchanged.
