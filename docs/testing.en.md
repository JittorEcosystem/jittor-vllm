# Testing and validation

[中文](testing.md) · [Documentation](index.en.md) · [Support](support.en.md)

## Deployment acceptance and CPU regression

The public support matrix targets CUDA, ROCm and Ascend. Keep CPU contracts and numerical regressions for internal checks; existing CPU results remain in [validation records](validation.en.md). CPU rows appear only when a configuration or result is recorded. Each example can be accepted directly on its target accelerator without first completing CPU acceptance. Compare against an independent native backend on the same device, check relevant numerical outputs and gradients, and confirm zero fallback.

## Validation baseline

Jittor and independent PyTorch environments each passed 85 selected vLLM 0.29.0 nodes with no failures or skips. Acceptance is tied to the source baselines below; installation versions are listed in the README.

| Component | Validated commit |
|---|---|
| Jittor core and compatibility layer | [`10eee84`](https://github.com/Jittor/jittor/commit/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e) |
| vLLM integration | [`ee603d7`](https://github.com/JittorEcosystem/jittor-vllm/commit/ee603d7a49a892d9abac2beb2e057236f387d694) |

| Scenario | Cases | Scope |
|---|---:|---|
| Sampling parameters | 11 | Parameter validation |
| Request output | 1 | Additional-field compatibility |
| Logprob structures | 7 | Construction, append and access |
| Trace replay parameters | 12 | Parameters, cloning and invalid inputs |
| Request input bounds | 24 | Count and deduplication boundaries |
| Scalar types | 12 | Min/max metadata |
| Attention backend registration | 4 | Backend registration |
| Output conversion and masks | 13 | Mixed CPU structures and CUDA operations |
| Comparison count | 1 | CUDA input and literal expected values |

Coverage: eight complete files and one node from a ninth, on Linux x86_64 / RTX 4090. See the [execution summary](validation.en.md#execution-results) for nodes and versions and the [support guide](../support/README.en.md) for record fields.

## Test layers

- Adapter contracts: registration, versions, lifecycle and installation boundaries.
- Official tests: unchanged pinned originals, including conftest and assertions.
- Runtime acceptance: independently validate models, serving, devices and performance.

## Running tests

Complete [environment setup](quickstart.en.md). Put results, models and caches outside the checkout under `$STATE`. Use independent candidate/reference environments without shared mutable site-packages or inherited shim paths in the reference.

```bash
python -m pip install -r requirements/upstream-smoke.txt
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite host-contracts --evidence "$STATE/host.json" -- -q
python tools/run_upstream_tests.py --backend jittor --device cuda \
  --suite output-contracts --evidence "$STATE/outputs.json" -- -q
```

Use backend `torch` in the reference environment. To select other files, omit `--suite` and provide actual `tests/...` paths after `--`. The current runner implements CPU/CUDA only. ROCm and Ascend require environment integration, device probes and real acceptance.

The runner checks parent Tensor ownership, a device probe and Jittor fallback counters, retaining collection errors and phase outcomes. Per-worker device verification and Inductor cache isolation remain unimplemented. Each run writes a new evidence file.

Maintainer checks:

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py
python tools/upstream_inventory.py
python tools/support_matrix.py
```

CI runs host and packaging checks. Remote GPU nightly is not configured.

The support table groups official unit tests into one item. Browse the [original tests](../upstream/vllm/tests) and [validation details](validation.en.md#unit-tests) for details; [execution results](validation.en.md#execution-results) retain the recorded coverage.

## Representative example configurations

Choose representative configurations that fit the available hardware. Specify scripts, model/checkpoint, input size, dtype, chip, target acceptance level and tolerances; compare with a native reference using the same configuration.

Record each selected configuration’s status, command and evidence in the [validation ledger](validation.en.md). Other configurations remain unverified.

<a id="acceptance-criteria"></a>

## What counts as verified?

Unverified means that evidence for the requested feature, version, model/input, dtype, chip or acceptance depth is absent or incomplete.

| Depth | Required evidence |
|---|---|
| Host contracts | Tooling, registration and controlled fixtures pass. |
| L1: runnable | The real official API executes the declared workload on the actual device with output/shape/dtype checks. |
| L2: numerical parity | Independent native PyTorch oracle, same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss and, when differentiable/training is claimed, all relevant input and parameter gradients. |
| L3: training | L2 plus multiple optimizer steps: compare loss, parameter and optimizer-state trajectories. Verify checkpoint save/resume if claimed. |
| L4: performance | Correctness first; realistic shapes and batches, identical configuration, synchronized warmed-up latency/throughput and peak memory against a named baseline. Declare the target threshold. |

Numerical equality means a declared dtype/workload-specific atol and rtol, error statistics, and checks for missing gradients (None versus zero), NaN/Inf patterns and finite values. Bitwise equality is not the default. Discrete outputs, masks and shapes need their own exact assertions. Inference-only or non-differentiable features may mark backward not applicable with a reason. For vLLM, test logits/logprobs and cache/state transitions as relevant.

Actual device placement and zero silent fallback are required at every level. Compare CPU with native CPU, and each accelerator with its own native backend on the same hardware; record worker/test-node placement. CUDA, ROCm and Ascend require separate evidence, including explicit multi-GPU topology when claimed.

Before a new claim, specify the target level, exact nodes, input/model dimensions, dtype, tolerances, hardware, version/source identity and limitations. Numerical inference claims normally need L2; training claims need L3; performance claims also need L4.

| Displayed state | Meaning |
|---|---|
| Passed / supported / bounded_pass | Only the recorded assertions and hardware passed. See the associated acceptance record. |
| Partial | Only the explicitly stated subset passed; list the remaining gaps. |
| Unverified | Evidence for the required combination/depth is absent or incomplete. |
| Unsupported | A confirmed missing capability, with a reason/reproducer. |
| Blocked / failed run | Record the prerequisite or failing assertion separately. |
| Not applicable | This check does not apply to the declared feature; explain why.  |
