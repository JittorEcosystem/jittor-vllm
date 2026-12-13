# B1 official-test batch harness: reference for the NPU workstream

This directory is an isolated reference snapshot of the scheduler actually used by CUDA B1. It changes no product implementation, main branch, Framework pin or formal Support count.

## Files

| File | Purpose |
|---|---|
| `test_harness.py` | SQLite task/batch ledger, unique identities, validation, status, stop and recovery |
| `inventory_refill.py` | Inventory refill, historical deduplication and eligibility |
| `test_harness_host.py` | Isolated scheduler contract tests with no device dependency |
| `execution_backend_cached.py` | Native/Jittor subprocess, receipts, resource admission, cache lease and timing reference |
| `config.cuda-reference.json` | Sanitized configuration structure; not a launch-ready configuration |

The four Python files are byte-identical to their CUDA runtime copies. The originals were outside Git checkouts. Use this publication commit and `SOURCE_MANIFEST.json`, not the tested Adapter/Framework commit, as the reference snapshot identity.

## Check a reading copy

From this directory, using Python 3.11:

```bash
sha256sum -c SHA256SUMS
PYTHONDONTWRITEBYTECODE=1 python3 -B test_harness_host.py
```

The tests use private temporary state and a simulated backend; they do not launch CUDA/NPU or establish official-node PASS. See `python3 -B test_harness.py --help` for the controller CLI.

## NPU integration boundaries

Reuse inventory, SQLite states, batching, receipt validation, deduplication, failure archival and recovery. Keep RAW PASS, strict exit0/fallback0 PASS and BLOCKED distinct.

Replace device health, memory admission, process ownership, coordination locks, runners and cleanup evidence with real NPU implementations. CUDA resource numbers are not NPU admission thresholds. The backend still references CUDA runner/owner-guard/cache/timing dependencies and retains its original absolute `LEDGER` path. Those dependencies are outside this five-file handoff. Do not directly execute that backend or configuration on NPU: first provide independent NPU paths, locks, state and runners.

Do not share the active CUDA database, source, cache or lock. The template has deliberately unfilled identities. Cache reuse must remain isolated by source, Framework/Core, environment, role and architecture; test PASS cannot be inherited automatically across versions. Preserve ordinary-failure continuation and resource/systemic-failure gates.

## Scope

This is a reading reference, not a completed NPU port or complete dependency bundle. It contains no model, database, raw experiment array/log, cache or binary. Historical CUDA results retain their original identities.
