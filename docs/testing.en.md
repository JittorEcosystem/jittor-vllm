# Testing and validation

[中文](testing.md) · [Documentation](index.en.md) · [Support](support.en.md)

## Validation baseline

Jittor and independent PyTorch environments each passed 85 selected vLLM 0.29.0 nodes with no failures or skips. Acceptance is tied to the source baselines below; installation versions are listed in the README.

| Component | Validated commit |
|---|---|
| Jittor core and compatibility layer | [`10eee84`](https://github.com/Jittor/jittor/commit/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e) |
| vLLM integration | [`ee603d7`](https://github.com/JittorEcosystem/jittor-vllm/commit/ee603d7a49a892d9abac2beb2e057236f387d694) |

| Scenario | Cases | Scope |
|---|---:|---|
| Sampling parameters | 11 | Validation, not full generation |
| Request output | 1 | Additional-field compatibility |
| Logprob structures | 7 | Construction, append and access |
| Trace replay parameters | 12 | Parameters, cloning and invalid inputs |
| Request input bounds | 24 | Count and deduplication boundaries |
| Scalar types | 12 | Min/max metadata |
| Attention backend registration | 4 | Registration, not attention computation |
| Output conversion and masks | 13 | Mixed CPU structures and CUDA operations |
| Comparison count | 1 | CUDA input and literal expected values |

These are eight complete files plus one node from a ninth, not all 1,468 test files. Platforms are Linux x86_64 / RTX 4090. Independent execution of the same assertions does not establish full intermediate-tensor parity. Current nodes and versions are in [execution summary](validation.en.md#execution-results); see the [support directory guide](../support/README.en.md). Git retains history instead of accumulating dated reports.

## Test layers

- Adapter contracts: registration, versions, lifecycle and installation boundaries.
- Official tests: unchanged pinned originals, including conftest and assertions.
- Runtime acceptance: independently validate models, serving, devices and performance; importing is insufficient.

## Running tests

Complete [environment setup](quickstart.en.md). Put results, models and caches outside the checkout under `$STATE`. Use independent candidate/reference environments without shared mutable site-packages or inherited shim paths in the reference.

```bash
python -m pip install -r requirements/upstream-smoke.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite host-contracts --evidence "$STATE/host.json" -- -q
python tools/run_upstream_tests.py --backend jittor --device cuda \
  --suite output-contracts --evidence "$STATE/outputs.json" -- -q
```

Use backend `torch` in the reference environment. To select other files, omit `--suite` and provide actual `tests/...` paths after `--`. The current runner implements CPU/CUDA only. ROCm and Ascend require environment integration, device probes and real acceptance, not merely new table labels.

The runner checks parent Tensor ownership, a device probe and Jittor fallback counters, retaining collection errors and phase outcomes. The probe does not attest every test, worker or model. Evidence files cannot be overwritten. Inductor cache isolation is explicitly unsupported; importability is not runtime support.

Maintainer checks:

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python tools/upstream_inventory.py
python tools/support_matrix.py
```

CI runs host and packaging checks. No remote GPU nightly is configured; hardware claims require recorded execution.

The support table groups official unit tests into one item. Browse the [original tests](../upstream/vllm/tests) and [validation details](validation.en.md#unit-tests) for details; [execution results](validation.en.md#execution-results) retain the recorded coverage.

## Representative example configurations

Select the scripts and configurations before running a task: exact model/checkpoint, input size, dtype, chip, target acceptance level and tolerances. Compare against the native reference under the same configuration. A smaller runnable model is a valid representative; a larger model that does not fit is not a failed run of the chosen configuration.

Record passed, failed, blocked and unverified configurations separately, with the actual commands and evidence. Completing the selected configuration at its required acceptance level is sufficient for that scoped acceptance; running every script is not required. Keep other model, precision and hardware combinations unverified. The support table's partial coverage label does not invalidate a passing representative configuration. Runtime identity or node-only evidence still cannot replace the numerical or training checks required by the selected level.

The [validation ledger](validation.en.md) records task/device selections and links actual evidence. This page describes how to reproduce and assess them; it does not maintain a second status table.
