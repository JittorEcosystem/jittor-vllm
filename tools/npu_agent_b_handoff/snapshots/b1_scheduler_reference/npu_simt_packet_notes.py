"""
# Bounded stateless ACL SIMT probe

This is an experiment tool, not an Adapter Generator implementation or product PR.
Base: Adapter `2e08a3b4bb442fd6230a3c23e73964a86e5dc3a5`, Framework/compat
`0a23c2410cf3571e15200466b4caf4019f90d8cf`, CANN 9.0.1.

Exactly one native worker, at most eight positive-lambda float32 draws of 17
values, one existing source-current ACL Core load, zero Core rebuilds/retries.
One CodeOp source/header/compile-options specialization; values are runtime data.
No Framework/product/Engine-warmup changes, model, HCCL WORLD, torch-npu import,
global RNG swap, or CPU random-result generation. Native `Var.device` reports
`cuda:N` and FollowRuntime `placement_backend=-1`; these values are accepted only
with the exact source-current ACL Core, `backend="acl"` CodeOp, real CANN
receipts and SDK physical mapping. This is not the compat `Tensor` npu label.

The C++ header depends only on public CANN and standard headers. It creates its
own CANN stream and writes a fresh CodeOp allocation with no input dependencies.
It synchronizes before releasing workspace/descriptors/stream. Executor lifetime
uses public `aclSetAclOpExecutorRepeatable` / `aclDestroyAclOpExecutor`, avoiding
manual destruction of a non-repeatable executor auto-released by stage two.
Any API or cleanup failure stops the worker; no second operator/path is tried.

Each call emits bounded JSON receipts with PID, monotonic time, seed bits,
offset, count/lambda/dtype, output allocation, actual inner CANN stream,
symbol addresses, API return codes and cleanup completion. Loaded ELF mappings
bind the SIMT symbols to the actual SDK library. The Jittor native event records
the outer CodeOp; its stream is never presented as the inner stream.

DataMap's double values carry two exact uint32 lanes per uint64. Call IDs make
executions separately accountable. Mutation of source metadata after `jt.code`
must not alter copied parameters. All eight original allocations stay alive;
raw `.npy`, float lists and uint32 bit lists are preserved. Same-parameter pairs
must replay bit-for-bit. Changed-seed/offset equality is recorded either way;
it alone is not a proof of statistical independence or complete consumption.

CPU checks:

```sh
python3 -B tests/host/test_npu_simt_packet.py -v
```

These exercise pure policy with explicitly synthetic receipts and real stdlib
exit0/exit1 child processes, not mocked native tensors or a Generator. The
separate SDK `g++ -fsyntax-only` check compiles declarations only; no binary,
library initialization, framework import or device operation occurs.

A runtime profile is mandatory before a device request can become READY. It
must bind an authorized A-owned or explicitly transferred existing Core,
unchanged stamp, exact source/dependency/SDK identities, interpreter/ABI,
environment, cache inventory, and current A/B resource coordination. Do not
copy B's active cache, edit a stamp, loosen a source check, or bootstrap a Core
to fill a missing profile. A source/code packet with a pending profile is
BLOCKED, even when its CPU checks pass.

`tools/npu_simt_packet.py --packet ABSOLUTE_PACKET --check-only` never imports
Jittor or queries an NPU. An unbound runtime returns exit2, not READY. The
separate `--execute-once` path requires a new exact ROOT_GO file, pristine future
namespace, full manifest/Commit checks, exact cache recheck, original NPU3 lock,
tagged-task FD snapshot and a healthy idle physical-NPU3 management snapshot.
The worker independently checks the grant, controller PID/start/UID, one-shot
intent, manifest and actual parent kernel lock before importing Jittor.

The 180-second worker deadline is a PASS boundary. On timeout or supervision
error the controller records HOLD and retains its lease over a live worker;
it adds no signals, retries, or automatic force cleanup. A subsequent late
exit cannot become PASS. A separately approved safety decision is required if
the process remains live. Normal completion records terminal/session/cache/
critical-file evidence and lease release. Post-state is not auto-resealed.

Only a clean result with complete API, placement, replay, zero-fallback and
natural-exit evidence can be `PASS_STATELESS_SIMT_BRIDGE_ONLY`. N0–N5/A0–A1,
private Generator state/owner/consumption, in-place slice integration, Engine,
and Support workflows remain unaccepted.

"""
