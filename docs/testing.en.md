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

<a id="acceptance-criteria"></a>

## What counts as verified?

Unverified means no matching evidence for the requested feature, version, model/input, dtype, chip and acceptance depth. It can mean never run, only host-tested, insufficient numerical coverage, or evidence that needs revalidation. It does not mean unsupported. A run without errors establishes only L1.

| Depth | Required evidence |
|---|---|
| Host contracts | Tooling, registration and controlled fixtures pass. No model/device acceptance. |
| L1: runnable | The real official API executes the declared workload on the actual device with output/shape/dtype checks. Import or collection alone is insufficient. |
| L2: numerical parity | Independent native PyTorch oracle, same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss and, when differentiable/training is claimed, all relevant input and parameter gradients. |
| L3: training | L2 plus multiple optimizer steps: compare loss, parameter and optimizer-state trajectories. Verify checkpoint save/resume if claimed. A decreasing loss alone is insufficient. |
| L4: performance | Correctness first; realistic shapes and batches, identical configuration, synchronized warmed-up latency/throughput and peak memory against a named baseline. Declare the target threshold; recording a duration alone is not a performance pass. |

Numerical equality means a declared dtype/workload-specific atol and rtol, error statistics, and checks for missing gradients (None versus zero), NaN/Inf patterns and finite values. Bitwise equality is not the default. Discrete outputs, masks and shapes need their own exact assertions. Inference-only or non-differentiable features may mark backward not applicable with a reason; they must not claim backward support. For vLLM, test logits/logprobs and cache/state transitions as relevant; matching generated text alone is insufficient.

Actual device placement and zero silent fallback are required at every level, not an optional final badge. Compare CPU with native CPU, and each accelerator with its own native backend on the same hardware; a parent probe does not prove worker/test-node placement. CUDA, ROCm and Ascend require separate evidence, including explicit multi-GPU topology when claimed.

Before a new claim, specify the target level, exact nodes, input/model dimensions, dtype, tolerances, hardware, version/source identity and limitations. Numerical inference claims normally need L2; training claims need L3; performance claims also need L4. These are acceptance requirements, not newly implemented or executed harnesses.

| Displayed state | Meaning |
|---|---|
| Passed / supported / bounded_pass | Only the recorded assertions and hardware passed. Existing rows are not automatically L2, L3 or whole-model support; consult their evidence and limitations. |
| Partial | Only the explicitly stated subset passed; list the remaining gaps. |
| Unverified | Evidence for the required combination/depth is absent or incomplete. |
| Unsupported | A confirmed missing capability, with a reason/reproducer. |
| Blocked / failed run | Record the prerequisite or failing assertion separately; neither counts as a pass. |
| Not applicable | This check does not apply to the declared feature; explain why. It is not a passed check. |
