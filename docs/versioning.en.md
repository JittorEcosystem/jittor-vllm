# Versions and validation scope

[中文](versioning.md) · [Migration boundary](migration.en.md) · [Machine-readable matrix](../compatibility.json)

The local extraction candidate is **`jittor-torch-adapters==2.0.0.dev1`**, requiring **`jittor-torch==2.0.0`**. It is not a published release and does not represent a new numerical or hardware validation. The import package remains `jittor_adapters`; six library entry points register through `jittor.module_patches`. Installing this package does not automatically install the downstream libraries or binary PyTorch.

The code comes from a [fixed Jittor snapshot](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/adapters). The original package declared 2.0.0; the development version distinguishes the extracted distribution. An unpublished candidate may change version; published versions must never be overwritten. Changing core/frontend dependencies or adding an upstream version requires updating dependencies, guards, the matrix and executed evidence, not just widening a version range.

## Three meanings of support

1. **Guard admission**: a private signature, source file or source hash has the expected shape. This proves no numerical result.
2. **Historical numerical evidence**: a report passes specified cases/devices at its original framework and upstream revisions. Copying files does not make those results standalone results.
3. **Standalone validation**: binds this repository commit, installed wheel, core/frontend origins, independent oracle, device and complete protocol. No such numerical validation has been performed for this extraction.

[compatibility.json](../compatibility.json) separates current `adapters` guards from `historical_evidence`. Its `source_contracts` captures explicit version/SHA256 constants from 17 modules with permanent original-source links. Executable guards remain authoritative; the matrix is a reviewable snapshot. `null`, an empty device list or a missing upstream commit means information/evidence is unavailable, never “all versions/devices”.

The shared guard reads the imported module's actual `__version__`. A verified source version may be supplied before import completes; a loaded module version takes precedence. It only removes a `+local` suffix and then matches a literal set. This is **not** a broad major-version range, PEP440 specifier or arbitrary `.dev` normalization. Source checks still apply, so a modified fork with the same version may be refused. [Implementation](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/adapters/jittor_adapters/_common.py)

## Adapter version matrix

| Entry/scope | Guard-admitted base versions | Additional source contract | Historical evidence and limits |
|---|---|---|---|
| Transformers probes | 4.56.2,5.5.3,5.9.0,5.13.0 | Private probe signatures/ownership | Bounded CPU/CUDA ten-case L3 at 4.56.2; tiny GPT-2 three-step and pytree checks at 5.13.0. Neither evidence applies to other versions. |
| Transformers materialized loading | 5.9.0 | Exact `get_init_context` and `no_init_weights` SHA256 | Explicit `JITTOR_TRANSFORMERS_MATERIALIZED_INIT=1`; full CPU allocation, not meta support. Excludes quantization, DeepSpeed, remote/custom code and hub kernels. No standalone model/device acceptance. |
| Transformers Qwen3.5 recurrent | 5.9.0 | Both gated-delta fallback source hashes | Only recurrent is replaced; the historical chunk helper is not armed. Cached recurrence, NPU, stored instance callables and full PPO require separate validation. |
| TorchMetrics | 1.7.4 | Required helper presence | CPU/CUDA L2 for MAE/MSE and input gradients only; zero parameters, no optimizer-training or complete classification claim. |
| TensorDict | 0.10.0 | Selected jagged rebuild/transport function hashes | CPU/CUDA component L3 for TensorDict/lazy_stack+Linear; not every private jagged patch, memmap or multi-axis packed serialization. |
| VERL private adapter | 0.9.1 | Upstream `1876b06d0a3e4e71e06230be10af14492ca8a75b`, module/function hashes | Some NPU integration additionally requires Transformers 5.9.0. Host fixtures do not establish Ray, rollout, full PPO or NPU training. The 0.10dev report cannot approve this adapter. |
| vLLM | **No uniform version guard** | No whole-library admitted-version whitelist | Pinned 0.29.0 evidence covers three CPU/CUDA L2 primitives, not engine/serving. See below. |
| DeepSpeed | 0.19.7, optionally `+local` | Upstream `f5af15c2b4da10411e340850c00ba0cb5b14fd87`, six module hashes and source version metadata | Historical CPU/CUDA two-rank BF16 ZeRO1/2 Engine L3. No whole-library, ZeRO3, offload, DeepCompile, elastic or NPU claim. Activate before importing DeepSpeed. |

Unlisted ROCm/Corex/NPU cases are unverified by this matrix. CPU values or a CUDA request falling back to CPU cannot fill a real-device evidence cell.

## Identities that must stay separate

**VERL has two distinct targets.** The adapter targets 0.9.1 private code at`1876b06…`. The [component-training report](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-verl-registered-component-oracles.en.md) uses`e5a627cf55c94d85406556854c2c1a22db4ff5e7`, module version 0.10.0.dev and wheel version 0.10.0.dev0, and explicitly states that **no adapter was used**. Its CPU/CUDA L3 is three-step SGD over GAE+vanilla PPO loss and packed k3 distillation components. The later [CPU nightly](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-16-verl-maintained-cpu-nightly.en.md) likewise does not cover the full trainer or the 0.9.1 adapter.

**vLLM does not have “all 0.x” support.** The [fresh installed-source replay](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-vllm-component-scorecards.en.md) binds 0.29.0, upstream`98dff2a81d747d1dba01a47f939f48c3526d4206` and framework`c9978992512024a4951a139e4c3d221aaa2584b1`. It exercises native SiluAndMul/RMSNorm/RotaryEmbedding paths and four input gradients: **3/40** CustomOps and **0/376** model families. It validates neither `_C` kernels nor engine/serving, and the complete engine dependency pip-check closure was not satisfied. Older checkout`51a99565…` had non-authoritative local 0.11.0 metadata; Ascend 0.20.2 notes depend on external platform/worker sources absent here. These are not a version range. This extraction has no `vllm.platform_plugins` entry point.

**A DeepSpeed version string is insufficient.** Six module hashes, actual source location and source version metadata are checked. The historical [paired Engine report](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-deepspeed-paired-protocol.en.md) covers 332 BF16 parameter elements, two ranks, GAS2, three updates and checkpoint continuation. CPU uses MPI and CUDA uses NCCL; this establishes neither native Gloo nor CPU `jtrun`. DeepCompile/elastic are explicitly refused and the binary-Torch shared-memory extension is unavailable.

## Evidence and upgrades

| Original evidence | Version/device/depth | Boundary |
|---|---|---|
| [Transformers source-bound matrix](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-16-transformers-main-source-training.en.md) | 4.56.2; CPU/CUDA; L3 | Ten cases, nine model families; no Trainer, generation, checkpoint, BF16, multirank or L4 claim. |
| [Transformers 5.13](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-pytree-transformers-513.en.md) | 5.13.0; CPU/CUDA; tiny GPT-2 three-step replay | No upstream Git pin is provided in that report; the matrix keeps null instead of borrowing the 4.56.2 pin. |
| [Metrics/TensorDict source-bound matrix](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-16-metrics-tensordict-installed-source.en.md) | 1.7.4/L2 and 0.10.0/L3; CPU/CUDA | 2/105 and 2/60 public APIs respectively; distinct protocols do not add up to whole-library support. |

These permanent links pin the snapshot containing the report; the **measurement SHA inside the report** identifies executed code. The two must not be interchanged. Raw arrays/logs are not distributed with this package. If unavailable, mark evidence unrecheckable and rerun it.

An upgrade requires private-source review, an independent CPU oracle followed by the target device, all requested gradients/multistep updates, actual residency and zero fallback, installation/rollback/missing-library/unknown-version contracts, and updated standalone commit/wheel identity. Changes to public `module_patcher`, `transaction`, `owned_runtime_hook`, nested helpers or gradient-task APIs also trigger review. L3 means a bounded multistep trajectory, **not complete library training**; L4/L5 separately require performance and real-device evidence.
