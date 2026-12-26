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

<a id="ngram-audit"></a>

## Independent N-gram reproduction and timing

This audit uses Qwen3-0.6B, BF16, one RTX 4090, TP1, eager execution and two draft tokens. The original official example completed four inputs and 256 output tokens in each independent environment. A separate frozen workload contains 15 requests repeated twice, covering natural text, mixed output limits, EOS, shrinking batches and changed contexts. [Configurations and execution records](validation.en.md#examples-features-speculative-decoding)

With the original dependencies, Jittor reproduced the historical draft counts, acceptance counts and outputs. The follow-up fixed NumPy metadata writes in ordinary V1 decoding. A separate compat patch added the eager `torch._dynamo.decorators.mark_unbacked` annotation required by logprob collection. That round uses Jittor core at `0a23c24`, adapter runtime code is `e247e4e`, and final compat is `0616074`. The evidence kit retains patch sources and original and patched wheels.

Step-level checks passed for greedy acceptance/rejection against target logits, next-step token histories, termination, repeatability and zero fallback. Complete sequence equality with N-gram enabled/disabled was 28/30 for Native and 22/30 for Jittor under BF16. First divergences and their logits are recorded. Strict token-by-token losslessness remains unmet. The controlled numerical pair verifies all 226 parameter and 113 registered buffer values and explicitly starts with identical buffer values. Original-buffer runs are also retained.

Performance uses four A/B/A/B process windows. Each window runs one complete warmup and five measured repetitions, giving ten measured repetitions per version. The prospectively declared goal was at least 5% lower median total latency with exactly equal pre/post-optimization outputs.

| Workload | Before median / seconds | After median / seconds | Latency reduction |
|---|---:|---:|---:|
| Official random inputs | 3.2532 | 2.9230 | 10.15% |
| Natural text | 2.8710 | 2.5729 | 10.38% |
| Mixed output limits | 0.5217 | 0.4702 | 9.87% |
| Changed context | 1.9752 | 1.7696 | 10.41% |
| Complete workload per repetition | 8.6159 | 7.7352 | 10.22% |

The optimization reuses the function signature already stored by Triton `JITFunction`. All 1,324 verification positions, 201,163,264 raw logits and returned logprobs match exactly before and after optimization, as do all output tokens. The process-memory peak sampled every 50 ms was 2,613,051,392 bytes in both versions. Elementwise KV contents, stochastic sampling and other models remain untested.

### Eager comparison after updating the core

A separate environment updates core and compat to upstream `648e6484e`, retains the adapter's V1 metadata repair, and first measures unmodified upstream. Qwen3-0.6B, BF16, TP1, N-gram k=2, the physical RTX 4090, inputs and eager configuration stay fixed. Retiming the previous environment gives a 7.7942 s median; latest upstream gives 7.8851 s. Updating dependencies alone did not improve speed. Upstream still lacks the eager annotation used by logprobs, so subsequent comparisons retain the two earlier compat fixes.

Further investigation reproduced a compile-cache correctness defect: entries used `id(jitfn)` without owning the corresponding object. After Python recycled an address, a different kernel could receive the old cubin. In a real CUDA loop, call 38 should have added two but ran the previous add-one kernel. `90557b3fd` retains callable ownership for the cache entry, with a regression confirming that clearing the cache releases ownership. New CPU/CUDA regressions fail before the repair and pass afterwards; 64 consecutive real CUDA calls then produce correct results. Performance changes are in `21389f631`, final compat is `90557b3fd`, and core has no custom changes.

Final timing applies this correctness repair to both baseline and optimized versions, separating it from performance changes. The earlier 6.62% result is retained as historical evidence; the final result uses the measurements below.

| Configuration | Whole-workload median / s | Actual output tokens / repetition | Throughput / tokens/s | Measured repetitions |
|---|---:|---:|---:|---:|
| Latest upstream, no new patches (initial retest) | 7.8851 | 536 | 68.0 | 10 |
| Latest upstream plus earlier compat fixes and cache repair | 7.8638 | 536 | 68.2 | 10 |
| Same correctness baseline plus binding and launch-check optimizations | 7.4473 | 536 | 72.0 | 10 |
| Independent native PyTorch, final retest | 3.4384 | 533 | 155.0 | 5 |

The optimization uses Python's argument parser for fixed signatures and reuses tensor classification and sync policy within one launch. Current tensors, pointers, devices and types are read on every call; kernels, dtype and eager mode are preserved. A/B/A/B windows provide ten repetitions per version, reducing median whole-workload latency by **5.30%**. Optimized times range from 7.4216 to 7.4805 s. All slow samples and failed attempts are retained. Jittor still takes approximately **2.17 times** the native latency. Output lengths differ across backends, so this is not a universal framework ratio.

Across two controlled audit repetitions, all 30 requests, complete returned logprob dictionaries (including token sets and ranks), 201,163,264 raw logits at 1,324 positions, input histories and sampled tokens are identical before and after optimization. The cache repair also preserves these model outputs. Both updated environments rerun the unmodified official example, each generating 256 tokens with outputs identical to its earlier record. Model parameters are on CUDA and recorded fallback_count is zero.

FP32 is tested separately and is not included in the BF16 speed comparison. Both backends match 30/30 complete sequences with N-gram enabled/disabled, and cross-backend sequences also match 30/30. Its numerical audit verifies equal initial values for all 226 parameters and 113 buffers, comparing only rows with identical token histories:

| dtype | Equal cross-backend sequences | Matched history rows | Logit MaxAbs | MeanAbs | P99Abs | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 20/30 | 1,098 | 0.9375 | 0.0560068 | 0.234375 | 0.0759995 |
| FP32 | 30/30 | 1,336 | 0.0252056 | 0.00139407 | 0.00604153 | 0.00190193 |

No NaN/Inf is observed. FP32 logits are still not bitwise equal across backends; no new numerical acceptance tolerance is declared, so these are descriptive audits. BF16 ordinary versus N-gram Jittor decoding still matches 22/30 sequences. Strict token-level losslessness is unmet and support remains partial.

Device profiling identifies host overhead as the main limit: the instrumented official-random workload takes about 3.466 s while the GPU is busy for about 0.140 s; Python graph construction and executor submission dominate. Ten additional repetitions record process CPU time, GC and GPU clocks. GC takes milliseconds, and the earlier approximately 0.65 s tail event was not reproduced or causally explained. Instrumented profile times do not replace the timing table. Three numerically matching experiments are rejected: native Triton scheduling with output copy-back is 10.25% slower, fresh-output rebinding is 4.98% slower, and removing unused scale operands has no benefit (0.21% slower).

Validation includes 23 binding/sync/cache-ownership contracts, 46 dual-GPU CUDA checks with no skips, 329 CPU core tests (plus 45 classified skips and one xfail), and 404 adapter host checks. Full structure checking reports 1,664 passed, four skipped and one failed. The remaining failure is the server's Git 2.34.1 directory-trust assertion; the same unchanged assertion passes locally with Git 2.54.0. The server's full structure gate is not entirely green. Final wheel/sdist payloads are checked, including equality between installed runtime files and wheel contents.

Raw logs, negative results, step-level numerics, versioned wheels, source bundles/patches, frozen inputs and scripts are retained in `ngram-latest-eager-kit`. Summaries and file SHA256 values are under `ngram_latest_eager` in `support/results.json`. Default dependency pins are unchanged and this experimental combination does not replace validation of the original combination. Coverage is not extended to other models, stochastic sampling, other accelerators or the whole library.

### Evidence and rerunning

The external `ngram-audit-kit` contains raw logs, exit codes, per-step logits arrays, token histories, complete outputs, environment versions, source and weight hashes, patches, wheels, frozen inputs and observation scripts. The `ngram_*` records in `support/results.json` identify individual artifacts and SHA256 values. Model files and installed environments remain in the experiment machine's state directory. The kit identifies weights by their file hashes.

Choose an available GPU and a new output name in the retained state directory. `launch.py` records the command, log and exit status and refuses to overwrite existing results.

```bash
export NGRAM_GPU=<allocated-gpu>
cd "$NGRAM_STATE"
native/bin/python launch.py jittor recheck-ngram -- python run_case.py \
  --backend jittor --model models/Qwen3-0.6B \
  --output evidence/recheck-ngram --workload frozen-correctness.json \
  --mode ngram --audit --logprobs 5 --repetitions 2 \
  --buffer-snapshot evidence/native-buffer-export-001/buffers
```

For timing, remove `--audit --logprobs 5 --buffer-snapshot ...` and use `--warmup 1 --repetitions 5`. Select `launch.py native` and `--backend native` for the independent reference, or `--mode baseline` for ordinary decoding. Each `*-receipt.json` retains the actual command, including the original official entry point.

### BF16 decoder precision

The adapter commit is `0c36e270`, paired with core `648e6484`, compat `90557b3f` and vLLM `98dff2a8`. The independent engines used Qwen3-0.6B, TP1, eager greedy decoding, one RTX 4090 and TRITON_ATTN. Both initialized their own models and caches. All 226 parameter hashes and 113 initial buffer hashes matched. The legacy dependency pin lacks the public Triton kernel frontend and retains its prior execution path.

| BF16 comparison | Complete sequences | Matched verification rows | Bitwise identical raw logits |
|---|---:|---:|---:|
| N-gram, 15 requests repeated twice | 30/30 | 1,326 | 201,467,136 |
| Ordinary decoding, same workload | 30/30 | 1,066 | 161,963,776 |
| N-gram, four additional requests with prompts up to 471 tokens | 4/4 | 116 | 17,624,576 |

On equal inputs, 135,693 of 524,288 first-layer RMSNorm values initially differed. The vLLM CUDA kernel multiplies by the weight in FP32 before rounding. Correcting the cast alone left four different values. Matching the reduction order aligned the first layer. During decode, the adapter runs the original Triton segment reducer through public `triton_call` to preserve runtime specialization, then writes through the caller's output view. Longer prompts exposed a separate RoPE initialization difference. Computing its power in CUDA FP32 matched all 40,960 × 128 BF16 cache entries without loading native buffers.

The main N-gram run emitted 1,066 tokens. Every top-five candidate set and stop condition matched. Maximum returned log-probability error was 2.38419e-6. All 416 rank differences fell within exactly tied score intervals. Enabling versus disabling N-gram matched 28/30 sequences on each engine. The original official script selected native FLASH_ATTN versus Jittor TRITON_ATTN by default and matched 2/4 sequences. Selecting TRITON_ATTN for native with the same official script matched 4/4. FP32 matched 30/30 sequences with maximum raw logit error 0.0252056. Support remains partial.

Two alternating timing windows per version, with warmup and ten measured workload repetitions per version on the same GPU, changed median latency from 7.375 to 7.718 seconds (+4.6%). The median of five native PyTorch rounds was 3.445 seconds. Timings exclude observers and logit capture. See `maintenance_regressions.ngram_bf16_precision` in `support/results.json`. The evidence kit includes `reproduce.sh` for the primary pair and `seal.py verify` for member verification.

### FP32 logits, returned log probabilities and batch-invariant decoding

Adapter `ba98568dd`, core `48bffd5ea` and vLLM 0.29.0 were tested on one RTX 4090 with Qwen3-0.6B. The two engines initialized independently from the same checkpoint, with greedy decoding and TRITON_ATTN. The main workload repeated 15 requests twice. Four additional requests included a 471-token prompt.

| Comparison | Complete sequences | Raw logits | Max logit error | Max returned logprob error | Rank differences |
|---|---:|---:|---:|---:|---:|
| BF16 N-gram | 30/30 | 201,467,136 | 0 | 0 | 0 |
| FP32 N-gram | 30/30 | 202,986,496 | 0 | 0 | 0 |
| Invariant BF16 N-gram | 30/30 | 202,378,752 | 0 | 0 | 0 |
| Invariant BF16 ordinary | 30/30 | 162,875,392 | 0 | 0 | 0 |
| Invariant FP32 N-gram | 30/30 | 202,986,496 | 0 | 0 | 0 |
| Invariant FP32 ordinary | 30/30 | 162,875,392 | 0 | 0 | 0 |
| Additional mixed lengths, BF16 | 4/4 | 17,624,576 | 0 | 0 | 0 |
| Additional mixed lengths, FP32 | 4/4 | 17,624,576 | 0 | 0 | 0 |

The first FP32 discrepancy affected 94,195 of 524,288 first-layer RMSNorm outputs on equal inputs. The fix matches the CUDA vector width, square accumulation and fused multiply-add order in normalization and rotation. Wide CUDA log-softmax now groups float4 inputs, accounts for alignment and scalar tails, and reduces the warp partial sums. On a standalone probe, 134,497 of 1,367,424 values differed before the change and none after. CUDA inference top-k selects tile winners and applies the native small-sort tie order. Targeted probes included k=1/5/17/32, dense ties, NaNs, infinities, signed zero and strided input.

To align N-gram on/off results, set `VLLM_BATCH_INVARIANT=1` before starting either engine and select `attention_config={"backend": "TRITON_ATTN"}`. The adapter honors the upstream invariant reductions and sampler. Within-engine on/off comparisons matched 30/30 complete public records for native BF16 and 30/30 for Jittor BF16. FP32 matched 30/30 and 30/30, respectively. The unmodified official script selected native FLASH_ATTN versus Jittor TRITON_ATTN by default and matched 2/4 sequences. Explicit TRITON_ATTN matched 4/4.

Two alternating timing windows per version measured ten BF16 workload rounds each after warmup. Median before/after latency was 7.776/7.747 seconds; native PyTorch took 3.435 seconds. Jittor batch-invariant BF16 took 14.318 seconds (five rounds). Timing excludes logit and logprob collection. Other models, chips and numerical parity with default FlashAttention remain outside this evidence. Support remains partial. Machine records are in `maintenance_regressions.ngram_fp32_logprobs`; the kit includes `reproduce.sh`.

On actual vocabulary logits, synchronized log-softmax plus top-k=5 dropped from 1.132 ms to 0.173 ms per call; native took 0.108 ms. All ten selected core CUDA checks and six adapter precision checks passed. The CPU core tier passed 329 tests, and the structure suite passed 1,665 with four skips. The CPU gate reads a private Git configuration that trusts only its checkout. Its isolation assertion ran on q1 Git 2.34.1 and local Git 2.54.

To reproduce this comparison, build both `jittor` and `jittor-compat` from the [validated core commit](https://github.com/Mo-ZheHan/jittor/commit/83d94e547fd5136629b191327a6b722106e4e33f) and use the adapter recorded above. This report describes the previous installation. The current default pins both core and compat to merged revision `2e46cfc37`. The evidence archive `fp32-logprob-evidence.tar.gz` contains 21,244 files. Check the archive against `archive_verification.sha256` in `support/results.json`, then run the bundled `seal.py verify` to verify its members. In the recorded commands, `${NGRAM_STATE}` denotes the experiment root.

### Verification of the default installation

In an empty candidate environment, pip installed adapter source `2ce116ab0` and resolved core and compat from upstream archive `2e46cfc37`. The candidate and independent native vLLM 0.29.0 environments both passed `pip check`. Each initialized its own 226 Qwen3-0.6B parameters and 113 buffers.

On one RTX 4090 with TRITON_ATTN, TP1 and eager greedy decoding, standard BF16 and FP32 each matched 30/30 complete N-gram records. Batch-invariant on/off comparisons matched 30/30 for both engines and dtypes. Four additional mixed-length inputs matched 4/4 per dtype. The eight cross-engine pairs had 1,170,818,816 bitwise identical raw logits, equal public logprobs, tie ranks and stop conditions, and zero candidate backend fallbacks. The official script matched 2/4 sequences with the respective default attention backends and 4/4 with explicit TRITON_ATTN.

See `maintenance_regressions.ngram_merged_default` for the recorded versions and machine-readable results. Historical runs apply to their original baselines. The SHA256 of the external `ngram-default-install.tar.gz` evidence kit is `5d7cef5b003e1e043eb368456c26673e559cdef24bcfb4a8c128bfa69c11a85e`.

The complete CPU smoke ran on q34 at the same core revision with a warm cache, one worker, serial compilation and `PYTHONHASHSEED=0`. The run used separate import paths for independent PyTorch 2.11.0+cpu and the Jittor shim, with Accelerate 1.10.1 and Triton 3.9.0. Native finished with 4,797 passed, 3,315 skipped and five expected failures. Torch compatibility finished with 6,304 passed and 2,526 skipped. Both phases exited 0. The initial parallel run hit a concat timeout and an inverse-Hessian finite-difference tolerance miss. Later attempts retained failures from missing dependencies and import-path conflicts. The `cpu_smoke` entry records the command and external CPU evidence archive digest.
