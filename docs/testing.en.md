# Testing and validation

[中文](testing.md) · [Documentation](index.en.md) · [Support](support.en.md)

## Deployment acceptance and CPU regression

The public support matrix targets CUDA, ROCm and Ascend. Keep CPU contracts and numerical regressions for internal checks; existing CPU results remain in [validation records](validation.en.md). CPU rows appear only when a configuration or result is recorded. Each example can be accepted directly on its target accelerator without first completing CPU acceptance. Compare against an independent native backend on the same device, check relevant numerical outputs and gradients, and confirm zero fallback.

## Graph numerical regression

`tools/validate_graph_generation.py` runs a local Qwen3 FP32 checkpoint on real CUDA, covering changed prompts with the same shape, mixed lengths, batches 8/4/1, and returning to an earlier shape. It saves 8 cases and 56 full-vocabulary logit snapshots. Comparison aligns request ordinals and sequence state, checks every element with `atol=1e-4, rtol=1e-5`, rejects nonfinite values, and compares complete generated tokens. Jittor must actually replay prefill and decode CUDA graphs with zero fallback.

Collect the reference in an independent native PyTorch environment, then run the test in the configured Jittor environment. `MODEL_DIR` must identify the same local weights and `STATE` a fresh directory outside the checkout. Use separate compilation caches. Clear the shim in the native environment; the collector also checks native extension identity. Both numerical processes use `TRITON_F32_DEFAULT=ieee`. Performance measurements use native default precision and FULL CUDA Graph, with separate warmup and alternating runs, without logit observation.

```bash
env -u JITTOR_TORCH_SHIM -u PYTHONPATH VLLM_PLUGINS='' \
  TRITON_F32_DEFAULT=ieee "$NATIVE_PYTHON" tools/validate_graph_generation.py \
  --backend torch --model "$MODEL_DIR" --output "$STATE/reference.json"

export JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=1
export JITTOR_VLLM_NATIVE_METADATA_ANY=1 JITTOR_VLLM_ATTN_KEY_WARPS=0
export JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1 JITTOR_VLLM_PREFILL_REPLAY=1
export JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=1
export VLLM_MOE_SKIP_PADDING=0 TRITON_F32_DEFAULT=ieee
export JITTOR_SOURCE_ROOT JITTOR_VLLM_ADAPTER_ROOT
JITTOR_VLLM_TEST_MODEL="$MODEL_DIR" \
JITTOR_VLLM_GRAPH_REFERENCE="$STATE/reference.json" \
JITTOR_VLLM_GRAPH_OUTPUT="$STATE/candidate.json" \
python -m pytest --adapter-suite runtime -q \
  tests/test_graph_generation.py::test_prefill_and_decode_match_native_full_logits
```

`JITTOR_SOURCE_ROOT` and `JITTOR_VLLM_ADAPTER_ROOT` point to the source checkouts actually executed, for commit identity. Configure the remaining engine/decode flags as described in [development](development.en.md). This is an integration-repository regression, not execution of an original upstream example. It does not certify other models, precisions, devices, or serving concurrency.


## BF16 workload graph regression

Collect unobserved native Torch traces named `chat.json`, `agent.json`, `long-answer.json` and `mixed.json` with the [workload tool](benchmarks.en.md). Use the same local model, vLLM version and KV budget on both sides. For each workload the CUDA gate forces the recorded history, compares sampled full-vocabulary logits from Jittor eager and replay bitwise, requires real decode graphs, and also requires prefill replay for short-prompt chat and long-answer. The separate native comparison describes error and greedy-token differences under aligned histories.

```bash
export JITTOR_VLLM_ATTN_KEY_WARPS=16 JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1
export JITTOR_VLLM_WORKLOAD_TRACES="$STATE/native-traces"
export JITTOR_VLLM_WORKLOAD_OUTPUT_DIR="$STATE/bf16-gate"
export JITTOR_VLLM_TEST_MODEL="$MODEL_DIR" JITTOR_VLLM_WORKLOAD_KV_MIB=512
python -m pytest --adapter-suite runtime -q tests/test_bf16_graph_workloads.py
```

Use 512 MiB of KV memory for Qwen3-0.6B, or 896 MiB for the recorded Qwen3-8B single-GPU configuration. Keep the other Jittor flags from the graph setup above.

## Historical validation baseline

The following 85 selected upstream nodes previously passed in Jittor and independent PyTorch environments with no failures or skips. Records retain their original source baselines and do not automatically certify the current installation. After a core or runtime upgrade, preserve the original evidence and reset affected current claims to unverified until rerun.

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
| L2: descriptive numerical audit | Compare against independent native PyTorch with the same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype, and device. Save real task-relevant forward outputs/logits/logprobs/loss and all relevant input and parameter gradients when differentiability or training is claimed. Record errors, discrete outputs, and failures without treating nonzero error as an automatic failure. |
| L3: training | L2 plus multiple optimizer steps: compare loss, parameter and optimizer-state trajectories. Verify checkpoint save/resume if claimed. |
| L4: performance | Correctness first; realistic shapes and batches, identical configuration, synchronized warmed-up latency/throughput and peak memory against a named baseline. Declare the target threshold. |

Descriptive L2 completion requires raw Native/Jittor outputs with matched model and weights, inputs, dtype, and comparable settings; Max Abs, Mean Abs, P99, RMSE, and relevant relative errors; discrete-output agreement, first token divergence, NaN/Inf, exceptions, fallback, exit codes, source/device identities, and raw-artifact hashes. Report dtypes and computation stages separately; label missing outputs NOT_COLLECTED. Completing the audit does not establish L1 success or numerical tolerance PASS. Without maintainer-approved atol/rtol, do not claim a threshold PASS or use Raw Logits Max Abs≤1e-3 as a universal gate. Freeze a separate holdout workload before any later quantitative acceptance. Check missing gradients (None versus zero), discrete outputs, masks, shapes, and cache/state transitions with feature-specific exact assertions. Inference-only or non-differentiable features may mark backward not applicable with a reason.

Actual device placement and zero silent fallback are required at every level. Compare CPU with native CPU, and each accelerator with its own native backend on the same hardware; record worker/test-node placement. CUDA, ROCm and Ascend require separate evidence, including explicit multi-GPU topology when claimed.

Before a new claim, specify the target level, official examples or exact nodes, input/model dimensions, dtype, hardware, version/source identity, applicable error statistics, and limitations. Record atol/rtol only after maintainers approve quantitative tolerances. Numerical inference claims normally need descriptive L2; training claims need L3; performance claims also need L4.

| Displayed state | Meaning |
|---|---|
| Passed / supported / bounded_pass | Only the recorded assertions and hardware passed. See the associated acceptance record. |
| Partial | Only the explicitly stated subset passed; list the remaining gaps. |
| Unverified | Evidence for the required combination/depth is absent or incomplete. |
| Unsupported | A confirmed missing capability, with a reason/reproducer. |
| Blocked / failed run | Record the prerequisite or failing assertion separately. |
| Not applicable | This check does not apply to the declared feature; explain why.  |
