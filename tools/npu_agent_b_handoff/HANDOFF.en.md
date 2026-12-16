# NPU B1/B2 handoff (2026-12-16)

[中文](HANDOFF.md) · [Manual](MANUAL_RUN.en.md)

## Current status

This turn preserves and pushes code and prepares the handoff; it starts no new NPU experiment. The long-running NPU Goal is unfinished. A read-only host process check found no B1/B2 device worker, controller or resource waiter. PIDs stored in historical state are not live-process evidence.

| Independent ledger | Result |
|---|---|
| Support | 11 PASS, 10 PARTIAL, 2 FAIL, 46 BLOCKED / 69 |
| Official NPU selectors | 456 distinct; 433 PASS, 23 FAIL |
| Fixed200 | 159 PASS, 19 FAIL, 22 BLOCKED |
| Latest SCREENING phase | 121 assertion passes: 119 new selectors and 2 historical-failure revalidations; no formal promotions |
| New strict Native/Jittor pairs | 0 |

`SERVER_ARTIFACTS.json` records the three formal ledger identities. Support's historical summary has stale 1 FAIL/47 BLOCKED values; the 69 individual group statuses give 2 FAIL/46 BLOCKED. Frozen evidence was not rewritten. Passed groups are 2,18,28,30,31,34,35,58,59,62,68; do not rerun them.

## Code, branch and candidate separation

Repository: `https://github.com/JittorEcosystem/jittor-vllm`; handoff branch: `tools/npu-agent-b-handoff-20261216`. The final pushed commit and remote verification are in server `PUSH_RECEIPT.json`. No formal PR was merged and main was not modified. This branch starts at fetched main `711d73060e2bfe02f853f871fea2cb3dc3aba63f` and adds only `tools/npu_agent_b_handoff/`. Its product code must not replace historical frozen installations.

Server checkout:

```text
/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/worktrees/agent-b-handoff-20261216
```

| Executed scope | Framework and compat | Adapter |
|---|---|---|
| B1 fixed121 | f2b5739f149f80c13d696f45f6c282bcee115296 | 9456fed63b973ebd082163bb52016c11a1cf1c0e |
| Group55 build | 21dbcb6687ef125004f5419cb7901360cbcc1e18 | 5df0cd310cef37bb7ca4d811607a878f7a2f72f6 |
| Group4 build and proposed continuation | 955e57ffac13514a4523bb3ee8df35029fc0f1ac | 29a074a2f9c8ef882080d850f2a7f702231c6b20 |

Framework repo: `https://github.com/Jittor/jittor`, local `/beegfs/home/tuser028/qwen35-jittor/third_party/jittor`. Compat is part of the same exact Framework commit. Fresh setup needs the matching table row, proper distribution installation, matching Core and applicable authorization. Do not combine unrelated rows or copy stamps to pretend source compatibility.

Remote checks on December16: Adapter PR237 `task/acl-jina-matryoshka-r85` OPEN/Draft, HEAD `64e34b0b9b50f512067825772bba342c7d2675d6`; PR234 `task/acl-v2-trace-r83` OPEN/Draft, HEAD `6156a9c5bb18d70953b45c41440c2f750b5a5bf9`. These current PR heads differ from frozen runtime candidates. Framework PR merge status for each frozen commit was not checked this turn.

Old B1 worktrees under `LAB/worktrees/`:

- `agent-b-npu-screening-scheduler-20261208`: branch `agent-b/automated-npu-screening-20261208`, SHA `f8fa40d811a1c6563c7f55b02033bc65701f8785`, clean when checked.
- `agent-b-npu4-short-batch-20261209`: branch `agent-b/npu4-short-batch-20261209`, SHA `4a67d04c374a783e99f1328558287f9477e7d66d`, clean when checked.
- `agent-b-native-witness-boundary-fix-20261209`: branch `agent-b/native-witness-boundary-fix-20261209`, SHA `5adaf4106b8a3db5b6c7421abe00b809b8461821`, uncommitted `tools/basic_batch.py`. Its exact bytes are preserved as `snapshots/manual_unaccepted/basic_batch.py`, not accepted as a tested change. A diff is saved as server `UNCOMMITTED_BASIC_BATCH.patch`; original tar and backup stay in place.

Their origin URLs point to local server repositories, not proof of GitHub publication. `CODE_SOURCE_MANIFEST.json` preserves actual runtime sources and tool dependencies with per-file provenance; no existing worktree was reset or overwritten.

## Latest B1 execution

`LAB=/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab`; `ST=LAB/_state`.

Authoritative package: `$ST/b1-9456-alias-merge-reception-20261215`. One historical controller PID2641199 automatically executed five batches (1,1,50,50,19) on physical NPU0. Workers 2643495,2650279,2657271,2663661,2669771 have exited. Core builds0, imports5, fallback0; natural exits, V2 release and cache review passed. Original assertions were unchanged.

There are 120 `TestFusedAddRMSNorm::test_inplace_semantics` selectors and one `test_merge_attn_states_both_empty`, only two files/functions. Three-family coverage, 500 new selectors and strict paired acceptance have not been completed. No ordinary FAIL occurred in this run, so real fail-then-continue behavior was not demonstrated here; relevant negative controls remain Host evidence.

Measured throughput:

- Full controller: 481.779s, 904.15 selectors/hour; 119 new selectors give 889.20/hour.
- Last three bulk batches:119/270.417s,1584.22/hour, a short sample rather than a sustained guarantee.
- Inter-worker gaps127.234s; admission/observation43.160s includes deliberate safety sampling, not just unavailable-device waiting.
- Pytest intervals203.082s; supervised subprocess intervals313.250s; neither is pure NPU kernel time. Historical state's `supervised_worker_seconds_total` uses a different interval than PROCESS_TERMINAL; use the independent result report.
- Approval-to-B1-finish window9132.886s,119 new selectors give46.91/hour including B2 builds and idle gaps. Roughly90 minutes between Group4 finish and B1 start were not proven to be resource or authorization waiting. Cross-B1/B2 phase auto-launching is not implemented.

State is QUEUE_EXHAUSTED, all121 slots and5 imports consumed. Automatic batches in the same controller are proven. Dynamic refill parent `$ST/b1-parent-producer-refill-v4-20261215` remains an unapproved Host draft with only four reviewed selectors, not a ready1000-selector queue. Its Request is `524eb4dcf43d05766c0a3b5812370926686dd41e11a420a6226c82aa2f44e93d`.

Native venv: `$ST/manual-native-npu-20261209/venv`, historical torch2.10.0+cpu,torch-npu2.10.0,CANN9.0.1 smoke evidence. Native v6 failed collection on llguidance dependencies with official CALL0 and consumed its permission. V7 grammar changes are Host-only/unapproved;11 source files from `$ST/b1-native-paired-20261213/native-runner-v7-grammar-20261215` are preserved in `snapshots/b1_native_v7_pending/`. Compat internal or CPU references are not independent Native-NPU paired PASS.

## B2 execution and immediate recovery

**Group55** `$ST/b2-g55-21db-core-offline-request-20261214`: one build transaction attempted, zero Core loads, zero original offline executions. Qualification was terminated by its own Host lease after1495.04s; this is not a numerical failure. Outer `timed_out=false` does not establish success. Preserve315 completed objects,1012 files/56,238,277bytes, no linked Core.so. Original supervision cleaned its own session; prior caches survived. The original scope covered only one of six Group55 entries, so even a CASE success would not establish a group PASS. A new bounded incremental-build request is needed.

**Group4** `$ST/b2-http955e-bootstrap-corrected-request-20261214`: one genuine new Core built, two bootstrap/validator import attempts. Source checks and reciprocal user0/logical0/physical0 mapping passed, fallback0. Public bootstrap1459.7s; full stage1535.90s. Remaining approved time could not cover the full1080s HTTP envelope, so the controller refused before HTTP. HTTP executions0,Token0; no HTTP/shutdown acceptance. Preserve the new Core; no rebuild is needed.

Priority continuation: `$ST/b2-http955e-zero-build-continuation-request-20261215`:

- Manifest `edadc49fd395ebe11df711429628f115532e55da1f0a2867ee3c6383aea99776`
- Request `0376c6b067c587a8ca1fec90d27450696e58b4de4e78873d2578bae6776d7550`
- **Pending direct user approval and tool review. No ROOT_GO/USER_AUTHORIZATION exists. A push request is not execution approval.**
- Build0,qualification Runtime0,API+EngineCore imports≤2; physical0 only.
- Original5requests/9conversations,60s/request,60s shutdown, no retry. HTTP device1080s,Host precheck120s,closeout120s,total1320s,outer kill envelope1330s.
- Free HBM≥49152MiB; own monitoring threshold24576MiB; classified sharing,V2,Core/source/cache guards retained.
- Receiver-only correction: actual qualified logical0 replaces an erroneous hardcoded1, while both mismatch directions still reject. No product calculation change.
- Fourteen Host regressions and independent4923 input hashes/69 Python syntax checks are complete. Do not rerun timestamp-writing tests in the frozen package without rebinding.

The previous B1 `049066cf…`,G55 `5bc37907…`,G4 `8ec673cc…` permissions are consumed even if their original24-hour expiry has not elapsed. Never edit old grants, duplicate budgets or bypass an earlier auto-review refusal.

## Environment and Core preservation

B1 Python: `$ST/b1-f2b-ce3-host-reception-20261205/env311/bin/python`,3.11.17. CANN script: `/beegfs/home/tuser028/qwen35-jittor/.cann/9.0.1/cann-9.0.1/set_env.sh`. Original CONFIG/ENVIRONMENT dictionaries define full execution environments; do not guess shell variables or inject Host description fields into them.

B1 Core/stamp paths are in original CONFIG fields `Core`/`stamp`. SHA256:

- Core `4b71c408c7a5a49eb795f6ced095b520d9cf2d0114a39b34b9d8629c4106b11d`
- stamp `d1a96f10de688edfd4cdfd022a084c586e0e5a7444fb411ebf0bc149404389a4`

G4 exact path is recorded in continuation `QUALIFIED_CORE_PROVENANCE.json`, under old package `private/jittor-home/.cache/jittor/.../http955e-bootstrap-corrected-independent-20261214/cfg0a6005be/`:

- Core `1730853857164364beb1a04cbd3aa998fd64eece6e619e92771b736c5606dc02`
- stamp `afa86f3e634b1bee6159d7840fea10afd0de9bd4d1efafbcf9b0cbafe27e8997`

Do not move installed Frameworks,compiler wrappers,cache names or stamps. Source-current provenance includes the original paths and inputs.

V2 contract SHA `d3e5020cb16c7b2e105e29ba62ff5bb2a60f61bda18b5f193c441f397349b1fe`; B binding is `$ST/npu-test-coordination-20261118/lock-v2-activation-20261129/bindings/B/lock_binding.py`. Do not delete or replace the lock. NPU3's507033/AICPU/TSD/HDC fault remains excluded without recovery evidence. NPU2/4/5/6/7 small driver contexts still need administrator identity evidence. Neither instant0%/HealthOK nor the mere presence of a process settles admission. All future runs require fresh resource checks and must preserve external users.

## Remaining queues

1. Group11 saved-QKV:1/24576 strict failure at[4,923],NPU0.00189208984375 versusNative CPU BF160.00189971923828125,difference7.629e-6 above original~3.057e-6 bound. FP64/exact rational references favorNPU, but actual ACL accumulation remains insufficiently established. Do not relax tolerance or reread completed arrays.
2. Group12:3/16CASE,2NPU+1CPU; asset download and remaining entries need their actual missing permission/conditions. Do not redownload the501MB historical weights or count conversion CPU as NPU.
3. Group29 `$ST/b2-g29-64e34-host-reception-20261215`:63 installed/Git files and55 Host checks passed;955e/64e34… candidate still lacks exact device authority. Group4 grants do not cover it;DP4 is outside single-card scope.
4. Group55: bounded continuation based on preserved partial artifacts, then all six formal entries.
5. B1: new finite phase, eligible cross-family queue, reviewed cache transition, real refill integration, actual ordinary-FAIL continuation and strict Native pairing proof.

Use existing `failure_inbox.py`/A_INBOX aggregation. The121 run produced no product failures; receipts are `NO_FAILURE_CANDIDATES`, `A_ACK:false`. Do not claim A acknowledged new failures or classify Group55 timeout/Group4 budget refusal as numerical bugs.

## Handoff boundary

No background or cross-IDE service is installed; closing the session will not automatically resume testing.

STOP_REASON: user-requested code push and handoff. STOP_SCOPE: LOCAL handoff completion, not original Goal completion. REMAINING_ACTIONABLE_TASKS:0 under the three consumed device phases; the long-term queue remains incomplete. ALL_TASKS_COMPLETED:FALSE for the original NPU Goal; this delivery is confirmed by PUSH_RECEIPT. RESUME_CONDITION:new exact authority/tool review and fresh resource/V2/Core/cache checks. NEXT_TASK:qualified955e zero-build Group4 HTTP continuation.
