# Testing and validation

[中文](testing.md) · [Documentation](index.en.md) · [Support](support.en.md)

## Current acceptance

The 85 official results below were executed with the previous `jittor-torch` distribution and pinned commit. Their original package/source identities are preserved; they are not a new hardware acceptance run for the renamed package.

With vLLM 0.29.0, adapter dev4 and Jittor/frontend 2.0.2, Jittor and independent PyTorch environments each passed 85 selected upstream nodes with no failures or skips.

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

These are eight complete files plus one node from a ninth, not all 1,468 test files. Platforms are Linux x86_64 / RTX 4090. Independent execution of the same assertions does not establish full intermediate-tensor parity. Current nodes and versions are in [support/results.json](../support/results.json); see the [support directory guide](../support/README.en.md). Git retains history instead of accumulating dated reports.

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
