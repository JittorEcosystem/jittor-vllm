# Validation records

[中文](validation.md) · [English](validation.en.md)

Ordered by recommended implementation priority, matching the support matrix.

[Testing](testing.en.md) · [Maintenance](../support/README.en.md#validation-template)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 746 nodes; Linux x86_64, Linux x86_64 CPU, x86_64 CPU | Unverified | [Jittor — b1 r122 jittor cpu 01](#execution-b1-r122-jittor-cpu-01)<br>[Jittor — b1 r123 jittor cpu 01](#execution-b1-r123-jittor-cpu-01)<br>[Jittor — b1 r123 jittor cpu noflashinfer 03](#execution-b1-r123-jittor-cpu-noflashinfer-03)<br>[Jittor — b1 r123 jittor cpu retry 02](#execution-b1-r123-jittor-cpu-retry-02)<br>[Jittor — b1 r124 jittor cpu 01](#execution-b1-r124-jittor-cpu-01)<br>[Jittor — b1 r125 jittor cpu 01](#execution-b1-r125-jittor-cpu-01)<br>[Jittor — b1 r126 jittor cpu 01](#execution-b1-r126-jittor-cpu-01)<br>[Jittor — b1 r127 jittor cpu 01](#execution-b1-r127-jittor-cpu-01)<br>[Jittor — b1 r129 jittor cpu 01](#execution-b1-r129-jittor-cpu-01)<br>[Jittor — b1 r130 jittor cpu 01](#execution-b1-r130-jittor-cpu-01)<br>[Jittor — b1 r131 jittor cpu 01](#execution-b1-r131-jittor-cpu-01)<br>[Jittor — b1 r138 jittor cpu attention 01](#execution-b1-r138-jittor-cpu-attention-01)<br>[Jittor — b1 r138 jittor cpu head 01](#execution-b1-r138-jittor-cpu-head-01)<br>[Jittor — b1 r139 jittor cpu 01](#execution-b1-r139-jittor-cpu-01)<br>[Jittor — b1 r140 jittor cpu 01](#execution-b1-r140-jittor-cpu-01)<br>[Jittor — b1 r143 jittor cpu 01](#execution-b1-r143-jittor-cpu-01)<br>[Jittor — b1 r144 jittor cpu 01](#execution-b1-r144-jittor-cpu-01)<br>[Jittor — b1 r145 jittor cpu 01](#execution-b1-r145-jittor-cpu-01)<br>[Jittor — b1 r146 jittor cpu 01](#execution-b1-r146-jittor-cpu-01)<br>[Jittor — b1 r147 jittor cpu 01](#execution-b1-r147-jittor-cpu-01)<br>[Jittor — b1 r148 jittor cpu 01](#execution-b1-r148-jittor-cpu-01)<br>[Jittor — b1 r150 jittor cpu 01](#execution-b1-r150-jittor-cpu-01)<br>[Jittor — b1 r156 jittor cpu 01](#execution-b1-r156-jittor-cpu-01)<br>[Jittor — b1 r157 jittor cpu 01](#execution-b1-r157-jittor-cpu-01)<br>[Jittor — b1 r158 jittor cpu 01](#execution-b1-r158-jittor-cpu-01)<br>[Jittor — Parameters and data structures](#execution-jittor-host)<br>[Jittor — r104 jittor mm cache cpu 01](#execution-r104-jittor-mm-cache-cpu-01)<br>[Jittor — r121 jittor cpu 02](#execution-r121-jittor-cpu-02)<br>[Jittor — r95 jittor official host admissible 01](#execution-r95-jittor-official-host-admissible-01)<br>[Jittor — r95 jittor official host extra 01](#execution-r95-jittor-official-host-extra-01)<br>[Jittor — r97 jittor test cache 02](#execution-r97-jittor-test-cache-02)<br>[Jittor — r97 jittor test gc utils 01](#execution-r97-jittor-test-gc-utils-01)<br>[Jittor — r97 jittor test hashing 02](#execution-r97-jittor-test-hashing-02)<br>[Jittor — r97 jittor test import utils 02](#execution-r97-jittor-test-import-utils-02)<br>[Jittor — r97 jittor test system utils 01](#execution-r97-jittor-test-system-utils-01) | Other nodes, models and devices |
| NVIDIA / CUDA | 170 nodes; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — b r139 jittor head cuda](#execution-b-r139-jittor-head-cuda)<br>[Jittor — b r140 jittor merge cuda](#execution-b-r140-jittor-merge-cuda)<br>[Jittor — b r142 jittor batched rmsnorm](#execution-b-r142-jittor-batched-rmsnorm)<br>[Jittor — b r154 jittor kv acceptance bundle](#execution-b-r154-jittor-kv-acceptance-bundle)<br>[Jittor — b r166 jittor concat mla original storage](#execution-b-r166-jittor-concat-mla-original-storage)<br>[Jittor — Output contracts and comparison count](#execution-jittor-outputs)<br>[Jittor — r101 jittor block table 01](#execution-r101-jittor-block-table-01)<br>[Jittor — r101 jittor input batch v2 01](#execution-r101-jittor-input-batch-v2-01)<br>[Jittor — r105 jittor test gpu rejection sampler chunking 02](#execution-r105-jittor-test-gpu-rejection-sampler-chunking-02)<br>[Jittor — r105 jittor test gpu warmup blocks 02](#execution-r105-jittor-test-gpu-warmup-blocks-02)<br>[Jittor — r121 jittor cuda 01](#execution-r121-jittor-cuda-01)<br>[Jittor — r95 jittor gpu admissible 01](#execution-r95-jittor-gpu-admissible-01)<br>[Jittor — r95 jittor gpu states 01](#execution-r95-jittor-gpu-states-01)<br>[Jittor — r98 jittor test gpu bad words 01](#execution-r98-jittor-test-gpu-bad-words-01)<br>[Jittor — r98 jittor test gpu sampler flags 01](#execution-r98-jittor-test-gpu-sampler-flags-01) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

| Test scope | Selected nodes | Device record |
|---|---|---|
| Sampling parameter validation | 11 | CPU |
| RequestOutput forward compatibility | 1 | CPU |
| Logprob data structures | 7 | CPU |
| Trace replay parameter validation | 12 | CPU |
| Request input bounds | 24 | CPU |
| Scalar type bounds | 12 | CPU |
| Attention backend registry | 4 | CPU |
| CUDA comparison count | 1 | NVIDIA / CUDA |
| Output conversion and sampling masks | 13 | NVIDIA / CUDA |
| tests/kernels/attention/test_merge_attn_states.py | 6 | NVIDIA / CUDA |
| tests/kernels/attention/test_minimax_m3.py | 3 | NVIDIA / CUDA |
| tests/kernels/core/test_batched_weight_rms_norm.py | 13 | NVIDIA / CUDA |
| tests/kernels/test_concat_mla_q.py | 32 | NVIDIA / CUDA |
| tests/model_executor/model_loader/test_checkpoint_weight_patch.py | 1 | CPU |
| tests/model_executor/model_loader/test_filter_duplicate_safetensors.py | 2 | CPU |
| tests/model_executor/model_loader/test_mtp_validation.py | 1 | CPU |
| tests/model_executor/model_loader/test_registry.py | 6 | CPU |
| tests/test_access_log_filter.py | 19 | CPU |
| tests/test_sequence.py | 1 | CPU |
| tests/test_version.py | 13 | CPU |
| tests/utils_/test_cache.py | 2 | CPU |
| tests/utils_/test_collection_utils.py | 10 | CPU |
| tests/utils_/test_func_utils.py | 10 | CPU |
| tests/utils_/test_gc_utils.py | 3 | CPU |
| tests/utils_/test_hashing.py | 4 | CPU |
| tests/utils_/test_import_utils.py | 6 | CPU |
| tests/utils_/test_jsontree.py | 1 | CPU |
| tests/utils_/test_system_utils.py | 2 | CPU |
| tests/v1/attention/test_batch_reordering.py | 16 | CPU |
| tests/v1/attention/test_kv_head_stride_canonicalization.py | 10 | NVIDIA / CUDA |
| tests/v1/core/test_deferred_block_free.py | 12 | CPU |
| tests/v1/core/test_encoder_cache_manager.py | 19 | CPU |
| tests/v1/core/test_kv_cache_metrics.py | 16 | CPU |
| tests/v1/core/test_kv_sharing.py | 3 | CPU |
| tests/v1/core/test_output.py | 7 | CPU |
| tests/v1/core/test_repetition_detection.py | 19 | CPU |
| tests/v1/core/test_single_type_kv_cache_manager.py | 14 | CPU |
| tests/v1/core/test_swa_inflight_window_free.py | 7 | CPU |
| tests/v1/core/test_worker_slot_overflow.py | 3 | CPU |
| tests/v1/sample/test_head_dtype.py | 7 | CPU, NVIDIA / CUDA |
| tests/v1/sample/test_thinking_budget_state.py | 2 | CPU |
| tests/v1/sample/test_topk_topp_sampler.py | 1 | CPU |
| tests/v1/test_kv_cache_spec_registry.py | 43 | CPU |
| tests/v1/test_request.py | 2 | CPU |
| tests/v1/worker/test_encoder_runner.py | 13 | CPU |
| tests/v1/worker/test_gpu_bad_words.py | 4 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_block_table.py | 9 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_input_batch_v2.py | 4 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_logit_bias.py | 4 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_model_runner_mm_gather.py | 4 | CPU |
| tests/v1/worker/test_gpu_rejection_sampler_chunking.py | 5 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_sampler_flags.py | 13 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_thinking_budget.py | 13 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_trace_replay.py | 7 | NVIDIA / CUDA |
| tests/v1/worker/test_gpu_warmup_blocks.py | 26 | NVIDIA / CUDA |
| tests/v1/worker/test_kv_cache_allocation_scope.py | 3 | CPU |
| tests/v1/sample/test_topk_topp_sampler.py [FlashInfer disabled constructor] | 1 | CPU |
| tests/v1/attention/test_mm_prefix.py [explicit CPU subset] | 4 | CPU |
| tests/model_executor/layers/test_pooler_heads.py [explicit CPU subset] | 14 | CPU |
| tests/model_executor/model_loader/test_ep_weight_filter.py [explicit CPU subset] | 5 | CPU |
| tests/v1/attention/test_attention_splitting.py [explicit CPU subset] | 3 | CPU |
| tests/v1/attention/test_mla_noncausal.py [CPU official nodes; realprocess preserved] | 6 | CPU |
| tests/v1/attention/test_group_head_counts.py [CPU official nodes; realprocess preserved] | 5 | CPU |
| tests/v1/attention/test_group_sliding_window.py [CPU official nodes; realprocess preserved] | 3 | CPU |
| tests/v1/attention/test_mla_context_chunks.py [CPU official nodes; realprocess preserved] | 11 | CPU |
| tests/v1/attention/test_mla_prefill_registry.py [CPU official nodes; realprocess preserved] | 9 | CPU |
| tests/v1/attention/test_mla_prefill_selector.py [CPU official nodes; realprocess preserved] | 22 | CPU |
| tests/v1/core/test_kv_cache_utils.py [CPU official nodes; realprocess preserved] | 93 | CPU |
| tests/v1/attention/test_mla_context_chunks.py [CPU official nodes; realprocess preserved] | 10 | CPU |
| tests/v1/core/test_kv_cache_utils.py [CPU official nodes; realprocess preserved] | 19 | CPU |
| tests/v1/core/test_kv_cache_utils.py [CPU official nodes; realprocess preserved] | 3 | CPU |
| tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py [complete unchanged official CPU file] | 40 | CPU |
| tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py [complete unchanged official CPU file] | 14 | CPU |
| tests/v1/core/test_prefix_caching.py [complete unchanged official CPU file] | 92 | CPU |
| tests/v1/attention/test_linear_attention_metadata_builder.py [originalCPU/Host nodes; trueprocessretained] | 4 | CPU |
| tests/v1/attention/test_mamba_update_block_table.py [originalCPU/Host nodes; trueprocessretained] | 7 | CPU |
| tests/v1/core/test_contiguous_kv_packing.py [originalCPU/Host nodes; trueprocessretained] | 21 | CPU |
| tests/v1/core/test_mamba_align_chunk_split.py [originalCPU/Host nodes; trueprocessretained] | 33 | CPU |
| tests/v1/engine/test_input_processor_trace_replay.py [originalCPU/Host nodes; trueprocessretained] | 5 | CPU |
| tests/v1/engine/test_logprobs_processor.py [originalCPU/Host nodes; trueprocessretained] | 2 | CPU |
| tests/v1/worker/test_gpu_batch_ordering.py [originalCPU/Host nodes; trueprocessretained] | 10 | CPU |
| tests/v1/attention/test_mamba_update_block_table.py [originalCPU/Host nodes; trueprocessretained] | 1 | CPU |
| tests/v1/attention/test_mamba_update_block_table.py [originalCPU/Host nodes; trueprocessretained] | 2 | CPU |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official:tests/test_sampling_params.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/test_outputs.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/test_logprobs.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/v1/sample/test_trace_replay_params.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/test_request_input_bounds.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/test_scalartype.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/test_attention_backend_registry.py` / cpu | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/v1/sample/test_batched_count_greater_than.py` / cuda | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `official:tests/v1/test_outputs.py` / cuda | — | Unverified (previous baseline: Verified); Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/kernels/attention/test_merge_attn_states.py` / cuda | reason: Independent bounded acceptance of the vLLM-private compiled merge ABI and Native empty-state behavior; target_level: L2; command: python &lt;private-controller> jittor merge_runtime; reference_command: python &lt;private-controller> native merge_runtime | Partially verified; ["Six selected official nodes only; thousands of remaining merge/attention variants, FP8 and other backends are not covered.", "Eighteen Adapter-owned fixed cases validate finite/single-empty/both-empty/cutoff, optionalLSE and original storage after two calls; they are not additional official upstream nodes.", "L2 covers27 captured deterministic output/LSE arrays only; expected infinities and masks are explicit. No model Raw Logits, KV-content, quality or performance claim."] |
| `test_file:tests/kernels/attention/test_minimax_m3.py` / cuda | reason: Independently verify missing private binding publication, original storage and actual paged Attention visibility; not full MiniMax/unit-tests; target_level: L2; command: Original3 official nodes+Adapter9 storage cases; separate six-fixture pipeline actual process identified; reference_command: Same original nodes/deterministic fixtures in independent Native environment | Partially verified; ["Only three official nodes in this file are selected; other MiniMax tests/model inference remain unverified. Whole unit-tests PARTIAL.", "The old zero-dimensional integer Tensor storage-alias Framework failure is separate and not fixed by binding publication.", "Earlier missing-binding official failures and Native timeout retained under their real identities. No rewrite or extra unique-node claim for this independent retest.", "No FP8/5D/otherdevice/racing or out-of-range slot support, no latency/memory-scale equivalence claim."] |
| `test_file:tests/kernels/core/test_batched_weight_rms_norm.py` / cuda | reason: Independent private vLLM batched weight normalization ABI, outer index and output storage acceptance; target_level: L2; command: python &lt;private-controller> jittor rmsnorm_runtime; reference_command: python &lt;private-controller> native rmsnorm_reference_valid | Partially verified; ["Only selected private RMSNorm contract; this local file PASS is not complete upstream unit-tests PASS.", "Descriptive L2 covers1530 output elements in three deterministic rank4 fixtures; official RNG sequences are not asserted equal across backends.", "Extra rank2 input/storage assertions pass in Jittor; Native row-loop reference on1D slices is unsupported and original three failures retained.", "Conservative O(outer_rows) primitive calls and output-size temporaries; full model latency, memory peak scaling, CUDA graph and general layout performance NOT_EVALUATED."] |
| `test_file:tests/kernels/test_concat_mla_q.py` / cuda | reason: Independent concatMLA publication/storage acceptance plus existing binding regression; no whole unit-tests promotion; target_level: L2; command: Unmodified official32 nodes+Adapter4 storage cases; separate six-fixture existing KVwrite→Attention process; reference_command: Same officialnodes and deterministicfixtures in independent Native environment | Partially verified; ["All32 currently collected concatMLA nodes selected; whole unit-tests remains PARTIAL, this file not used to claim whole task completeness.", "Intentional nonfinite bitpatterns are preserved test inputs; finite error metrics apply only to finite paired values.", "Earlier missing-binding official FAIL is retained unchanged in its historical record; this retest is not automatically32 new global unique nodes.", "No full MLA model, performance, arbitrary overlapping views or input/output alias guarantee; old MiniMax zero-dimensional Framework alias issue remains separate."] |
| `test_file:tests/model_executor/model_loader/test_checkpoint_weight_patch.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file has a real failing assertion."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/model_executor/model_loader/test_filter_duplicate_safetensors.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file assertions allPASS, but a different file failed in the same process; cannot bind a supported/partial claim to exit1. No isolated exit0 run is invented."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/model_executor/model_loader/test_mtp_validation.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/model_executor/model_loader/test_registry.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file assertions allPASS, but a different file failed in the same process; cannot bind a supported/partial claim to exit1. No isolated exit0 run is invented."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/test_access_log_filter.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/test_sequence.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/test_version.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/test_version.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/test_version.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Six original nodes fail on BOTH Native and Jittor: pinned snapshot expects major1 version helper behavior,admitted0.29.0 wheel helper asserts major0. Seven other nodes pass but the actual run exits1;not a Jittor-only product failure.", "Exact failed parameterized node IDs and both original traces preserved privately. No wheel/upstream/Framework/assertion changes."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_cache.py` / cpu | reason: Five previouslyNOT_RUN complete official files;208oldnodes not rerun. Import-only firsterrors preservezero officialexecution and not counted as assertions.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_cache.py -q; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_cache.py -q | Unverified (previous baseline: Verified); ["Complete named official file onCPU only;otherdevices unverified. Full1468-file unit-tests aggregate remainsPARTIAL.", "PureHostAPI/data-structure/import/hash/process-policy assertions;no model floating outputs or CUDA claim.", "All208 historical official nodes retained without rerun;this batch adds17 distinct nodes total."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_collection_utils.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_func_utils.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_gc_utils.py` / cpu | reason: Five previouslyNOT_RUN complete official files;208oldnodes not rerun. Import-only firsterrors preservezero officialexecution and not counted as assertions.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_gc_utils.py -q; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_gc_utils.py -q | Unverified (previous baseline: Verified); ["Complete named official file onCPU only;otherdevices unverified. Full1468-file unit-tests aggregate remainsPARTIAL.", "PureHostAPI/data-structure/import/hash/process-policy assertions;no model floating outputs or CUDA claim.", "All208 historical official nodes retained without rerun;this batch adds17 distinct nodes total."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_hashing.py` / cpu | reason: Five previouslyNOT_RUN complete official files;208oldnodes not rerun. Import-only firsterrors preservezero officialexecution and not counted as assertions.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_hashing.py -q; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_hashing.py -q | Unverified (previous baseline: Verified); ["Complete named official file onCPU only;otherdevices unverified. Full1468-file unit-tests aggregate remainsPARTIAL.", "PureHostAPI/data-structure/import/hash/process-policy assertions;no model floating outputs or CUDA claim.", "All208 historical official nodes retained without rerun;this batch adds17 distinct nodes total."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_import_utils.py` / cpu | reason: Five previouslyNOT_RUN complete official files;208oldnodes not rerun. Import-only firsterrors preservezero officialexecution and not counted as assertions.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_import_utils.py -q; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_import_utils.py -q | Unverified (previous baseline: Verified); ["Complete named official file onCPU only;otherdevices unverified. Full1468-file unit-tests aggregate remainsPARTIAL.", "PureHostAPI/data-structure/import/hash/process-policy assertions;no model floating outputs or CUDA claim.", "All208 historical official nodes retained without rerun;this batch adds17 distinct nodes total."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_jsontree.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/utils_/test_system_utils.py` / cpu | reason: Five previouslyNOT_RUN complete official files;208oldnodes not rerun. Import-only firsterrors preservezero officialexecution and not counted as assertions.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_system_utils.py -q; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;new-private-json> -- tests/utils_/test_system_utils.py -q | Unverified (previous baseline: Blocked); ["Complete named official file onCPU only;otherdevices unverified. Full1468-file unit-tests aggregate remainsPARTIAL.", "PureHostAPI/data-structure/import/hash/process-policy assertions;no model floating outputs or CUDA claim.", "All208 historical official nodes retained without rerun;this batch adds17 distinct nodes total.", "RealJittor-only original test_numa_bind_forces_spawn FAIL:torch.xpu._is_compiled missing in public compat namespace;Native samefile2/2PASS. OneotherJittornodePASS butactualrunexit1;not promoted to completefilePASS.", "Adapter-local safe remediation not yet proven;minimal original-node trace handed toAgentA asP2,without interrupting Multimodal work. Framework andofficial assertions unchanged."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/attention/test_batch_reordering.py` / cpu | reason: Previously unexecuted complete core Attention/metadata test file, no model or missing external dependency; target_level: Host; command: Independent jittor Python -B &lt;private-original-node-observer>; cpu default device; unchanged official tests/v1/attention/test_batch_reordering.py; reference_command: Independent torch Python -B &lt;private-original-node-observer>; cpu default device; unchanged official tests/v1/attention/test_batch_reordering.py | Unverified (previous baseline: Verified); ["Host MockInputBatch algorithm only; does not exercise the Adapter BlockTables gather-cache bug or CUDA model generation."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/attention/test_kv_head_stride_canonicalization.py` / cuda | reason: Previously unexecuted complete core Attention/metadata test file, no model or missing external dependency; target_level: L1; command: Independent jittor Python -B &lt;private-original-node-observer>; cuda default device; unchanged official tests/v1/attention/test_kv_head_stride_canonicalization.py; reference_command: Independent torch Python -B &lt;private-original-node-observer>; cuda default device; unchanged official tests/v1/attention/test_kv_head_stride_canonicalization.py | Unverified (previous baseline: Blocked); ["Native10 PASS; Jittor7 PASS/3 FAIL, exit1,fallback0. Two singleton as_strided stride expectations return2048/128 instead of1; non-contiguous outer view storage-span check rejects Native-legal case. Failures precede canonicalizer behavior in public Framework view construction; no Adapter product fix proposed.", "Explicit CUDA default device outside unchanged originals; per-object device snapshots not collected.", "Failed nodes are executed coverage, not PASS. Full unit-tests remains PARTIAL."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_deferred_block_free.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_encoder_cache_manager.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_kv_cache_metrics.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_kv_sharing.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_output.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file has a real failing assertion."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_repetition_detection.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file assertions allPASS, but a different file failed in the same process; cannot bind a supported/partial claim to exit1. No isolated exit0 run is invented."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_single_type_kv_cache_manager.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_swa_inflight_window_free.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/core/test_worker_slot_overflow.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/sample/test_head_dtype.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Partially verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "Six ordinary head functions passed across two actual Jittor processes; only three retry nodes bind this partial claim because initial7-node process exited1.", "Initial3 NO_BUILD CPU-BLAS environment failures retained; explicit public CPU BLAS preparation4.422430695s left Core SHA unchanged.", "CUDA mm fastpath and OPT e2e NOT_RUN; no whole-file or CUDA PASS.", "Current CUDA claim covers seven selected official nodes and declared operator fixtures only; full-file OPT E2E remains blocked before generation by torch.torch_version import.", "FP32 copies of low-precision operands are made on every selected projection; peak model memory and throughput equivalence not measured.", "Earlier CPU records retain their original Framework/Adapter identity; they are not recertified by this CUDA run."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/sample/test_head_dtype.py` / cuda | reason: Independent acceptance of Adapter-local FP32 LM Head compatibility, without changing global torch.mm or claiming full OPT generation; target_level: L2; command: python &lt;private-controller> jittor official_numeric; reference_command: python &lt;private-controller> native official_numeric | Partially verified; ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "Six ordinary head functions passed across two actual Jittor processes; only three retry nodes bind this partial claim because initial7-node process exited1.", "Initial3 NO_BUILD CPU-BLAS environment failures retained; explicit public CPU BLAS preparation4.422430695s left Core SHA unchanged.", "CUDA mm fastpath and OPT e2e NOT_RUN; no whole-file or CUDA PASS.", "Current CUDA claim covers seven selected official nodes and declared operator fixtures only; full-file OPT E2E remains blocked before generation by torch.torch_version import.", "FP32 copies of low-precision operands are made on every selected projection; peak model memory and throughput equivalence not measured.", "Earlier CPU records retain their original Framework/Adapter identity; they are not recertified by this CUDA run."] |
| `test_file:tests/v1/sample/test_thinking_budget_state.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/sample/test_topk_topp_sampler.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "Default constructor fails in FlashInfer import because public compat lacks torch.torch_version. Default failure retained.", "Remaining whole-file top-k/top-p/Triton/FlashInfer sampling and distribution tests NOT_RUN."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/test_kv_cache_spec_registry.py` / cpu | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: Host; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-new-json> -- tests/test_sequence.py tests/test_access_log_filter.py tests/utils_/test_collection_utils.py tests/utils_/test_func_utils.py tests/utils_/test_jsontree.py tests/v1/sample/test_thinking_budget_state.py tests/v1/test_kv_cache_spec_registry.py -q --tb=short | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Pure Host API/data-structure contracts;no model,numeric tensor or CUDA claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/test_request.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file assertions allPASS, but a different file failed in the same process; cannot bind a supported/partial claim to exit1. No isolated exit0 run is invented."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_encoder_runner.py` / cpu | reason: Unexecuted multimodal cache behavior files with existing prerequisites;not duplicate255nodes or privatePR84dependent.; target_level: L2; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-json> -- tests/v1/worker/test_encoder_runner.py tests/v1/worker/test_gpu_model_runner_mm_gather.py -q -ra -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-json> -- tests/v1/worker/test_encoder_runner.py tests/v1/worker/test_gpu_model_runner_mm_gather.py -q -ra -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete original named CPU-test file only;not a CUDA runtime or entireunit-tests PASS.", "Original CPU pinned allocations and Event helper require CUDA visibility;all captured tensors are actual CPU. Initial hidden-GPU Native3PASS14FAIL environmentattempt preserved separately;corrected bounded Native retry17PASS.", "Twelve CPU float32 output arrays and7bool masks only;no full-model or GPU numerical claim.", "All255 old unique nodes reused unchanged;17 new unique CPU nodes bring actual coverage272. Existing Native/Jittor failures in other files remain."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_bad_words.py` / cuda | reason: Complete previouslyNOT_RUN smallGPUstate/helper files;no modeldownload,knownfullgraph/Gloo requirement or225oldnodereruns. Allfailure/skip/collectionoutcomes retained.; target_level: L2; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_bad_words.py -q --tb=short -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_bad_words.py -q --tb=short -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete named original file in declaredCUDA environment;not full1468-file unit-testsPASS.", "Same physicalRTX4090 in independent Native/Jittor environments;no model/checkpoint or training/performance claim.", "Original assertions can mixCPUmetadata/flags withCUDAstate;per-node placements recorded. OneV1move_row original check is CPUmetadata,not a CUDAkernel assertion.", "All225 previouslyexecuted official nodes retained without rerun.", "Only four original synthetic FP32 mask outputs;not modelRawLogits/Logprobs/KV. Intentional3negative-infinity entries retained and compared exactly;all1533finite referencevalueszero,relativeerrorNOT_APPLICABLE rather than fabricatedzero."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_block_table.py` / cuda | reason: Independent verification of PR80 original failing BlockTable file and necessary related InputBatch KV metadata.; target_level: L1; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_block_table.py -q --tb=short -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_block_table.py -q --tb=short -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete selected unchanged original file on declared CUDA setup; unit-tests aggregate remains PARTIAL.", "Necessary PR80 regression only: these nodes are already in the255 unique-node inventory; no new coverage count.", "Original boolean/integer metadata assertions can include CPU-side state; per-node placement retained. No model floating output or numerical threshold declared.", "Frozen R98 Native oracle reused with actual original SHA; all historical Jittor/Native raw run objects preserved.", "Original R98 Jittor8PASS1FAIL remains immutable historical evidence. Candidate independently completes9/9; direct gather persistent visibility repaired and original get_dummy assertions execute. No Framework edit or official assertion change."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_input_batch_v2.py` / cuda | reason: Independent verification of PR80 original failing BlockTable file and necessary related InputBatch KV metadata.; target_level: L1; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_input_batch_v2.py -q --tb=short -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_input_batch_v2.py -q --tb=short -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete selected unchanged original file on declared CUDA setup; unit-tests aggregate remains PARTIAL.", "Necessary PR80 regression only: these nodes are already in the255 unique-node inventory; no new coverage count.", "Original boolean/integer metadata assertions can include CPU-side state; per-node placement retained. No model floating output or numerical threshold declared.", "Frozen R98 Native oracle reused with actual original SHA; all historical Jittor/Native raw run objects preserved."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_logit_bias.py` / cuda | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: L2; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;private-new-json> -- tests/v1/worker/test_gpu_logit_bias.py tests/v1/worker/test_gpu_trace_replay.py -q --tb=short -p official_array_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;private-new-json> -- tests/v1/worker/test_gpu_logit_bias.py tests/v1/worker/test_gpu_thinking_budget.py tests/v1/worker/test_gpu_trace_replay.py -q --tb=short -p official_array_observer | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Processed isolated test-helper FP32 outputs only;model Raw Logits,full Logprobs and KV bytes NOT_COLLECTED.", "Intentional negative-infinity masks required by original tests are counted separately from finite error metrics;no unexpected NaN."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_model_runner_mm_gather.py` / cpu | reason: Unexecuted multimodal cache behavior files with existing prerequisites;not duplicate255nodes or privatePR84dependent.; target_level: L2; command: tools/run_upstream_tests.py --backend jittor --device cpu --evidence &lt;private-json> -- tests/v1/worker/test_encoder_runner.py tests/v1/worker/test_gpu_model_runner_mm_gather.py -q -ra -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cpu --evidence &lt;private-json> -- tests/v1/worker/test_encoder_runner.py tests/v1/worker/test_gpu_model_runner_mm_gather.py -q -ra -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete original named CPU-test file only;not a CUDA runtime or entireunit-tests PASS.", "Original CPU pinned allocations and Event helper require CUDA visibility;all captured tensors are actual CPU. Initial hidden-GPU Native3PASS14FAIL environmentattempt preserved separately;corrected bounded Native retry17PASS.", "Twelve CPU float32 output arrays and7bool masks only;no full-model or GPU numerical claim.", "All255 old unique nodes reused unchanged;17 new unique CPU nodes bring actual coverage272. Existing Native/Jittor failures in other files remain."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_rejection_sampler_chunking.py` / cuda | reason: Previously unexecuted official files with existing public framework and CUDA prerequisites;no model download.; target_level: L2; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;private-json> -- tests/v1/worker/test_gpu_rejection_sampler_chunking.py -q -ra -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;private-json> -- tests/v1/worker/test_gpu_rejection_sampler_chunking.py -q -ra -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete named file only;unit-tests aggregate remains PARTIAL.", "All255 publicly registered nodes and17 pending PR85 nodes reused without rerun.31 new unique original nodes.", "Initial three pre-collection dependency errors preserved;no official node ran in those attempts and no product FAIL inferred.", "Four original FP32 raw_logits/processed_logits/raw_logprobs/processed_logprobs modes,30 selected output values each;24 integer arrays and cumulative counts. Original test _verify is a fake,not a model or full speculative arithmetic."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_sampler_flags.py` / cuda | reason: Complete previouslyNOT_RUN smallGPUstate/helper files;no modeldownload,knownfullgraph/Gloo requirement or225oldnodereruns. Allfailure/skip/collectionoutcomes retained.; target_level: L1; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_sampler_flags.py -q --tb=short -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;new-private-json> -- tests/v1/worker/test_gpu_sampler_flags.py -q --tb=short -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete named original file in declaredCUDA environment;not full1468-file unit-testsPASS.", "Same physicalRTX4090 in independent Native/Jittor environments;no model/checkpoint or training/performance claim.", "Original assertions can mixCPUmetadata/flags withCUDAstate;per-node placements recorded. OneV1move_row original check is CPUmetadata,not a CUDAkernel assertion.", "All225 previouslyexecuted official nodes retained without rerun.", "Boolean/integer metadata andcacheflags exactassertions;no model floating outputs declared,so numericalL2not_applicable."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_thinking_budget.py` / cuda | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: L1; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;private-new-json> -- tests/v1/worker/test_gpu_logit_bias.py tests/v1/worker/test_gpu_thinking_budget.py tests/v1/worker/test_gpu_trace_replay.py -q --tb=short -p official_array_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;private-new-json> -- tests/v1/worker/test_gpu_logit_bias.py tests/v1/worker/test_gpu_thinking_budget.py tests/v1/worker/test_gpu_trace_replay.py -q --tb=short -p official_array_observer | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Native13/13 passes;Jittor8 pass,5 fail at Tensor==pytest.approx comparison TypeError. Original numeric outputs preserved separately;numeric equality does not override failed original assertions.", "Generic compat scalar-comparison path;Framework changes prohibited this round. No failing node hidden or reclassified as pass.", "BLOCKED_FRAMEWORK_TENSOR_COMPARISON: Agent A reproduced allfive complete Native/Jittor helper output arrays byte-identical;original Tensor==pytest.approx(1e9) returnsTrueNative butraisesJittor __richcmp__ TypeError. Allfive officialnodes remainFAIL. No safe Adapter-only candidate;Framework/assertions unchanged."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_trace_replay.py` / cuda | reason: Complete additional official test files;no repeat of85 valid historical nodes. Mixed failed batches retained;passing files rerun only to obtain real exit0 required by registry.; target_level: L1; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;private-new-json> -- tests/v1/worker/test_gpu_logit_bias.py tests/v1/worker/test_gpu_trace_replay.py -q --tb=short -p official_array_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;private-new-json> -- tests/v1/worker/test_gpu_logit_bias.py tests/v1/worker/test_gpu_thinking_budget.py tests/v1/worker/test_gpu_trace_replay.py -q --tb=short -p official_array_observer | Unverified (previous baseline: Verified); ["Full1468-file unit-tests task is NOT complete. This record covers only the named original file on the declared device;other devices and configurations remain unverified.", "Adapter Host404 and Runtime157 are separate inventories,not official upstream task coverage.", "Processed isolated test-helper FP32 outputs only;model Raw Logits,full Logprobs and KV bytes NOT_COLLECTED.", "Intentional negative-infinity masks required by original tests are counted separately from finite error metrics;no unexpected NaN."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_gpu_warmup_blocks.py` / cuda | reason: Previously unexecuted official files with existing public framework and CUDA prerequisites;no model download.; target_level: L1; command: tools/run_upstream_tests.py --backend jittor --device cuda --evidence &lt;private-json> -- tests/v1/worker/test_gpu_warmup_blocks.py -q -ra -p official_numeric_observer; reference_command: tools/run_upstream_tests.py --backend torch --device cuda --evidence &lt;private-json> -- tests/v1/worker/test_gpu_warmup_blocks.py -q -ra -p official_numeric_observer | Unverified (previous baseline: Verified); ["Complete named file only;unit-tests aggregate remains PARTIAL.", "All255 publicly registered nodes and17 pending PR85 nodes reused without rerun.31 new unique original nodes.", "Initial three pre-collection dependency errors preserved;no official node ran in those attempts and no product FAIL inferred.", "Original scheduler/warmup and real KVCacheManager allocation metadata assertions;CUDA probe and final sync actual;fixture runner stub,no model or floating output claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `test_file:tests/v1/worker/test_kv_cache_allocation_scope.py` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Blocked); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "The original mixed-file Jittor process exited1. This file has a real failing assertion."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `cpu-sampler-fp64-constructor-flashinfer-disabled` / cpu | reason: Previously unexecuted core model loading/KV/request/sampling nodes; original assertions retained; target_level: Host; command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt; reference_command: python -B &lt;private-official-pytest-collector.py>; exact argv and original pytest node selection in hash-bound private receipt | Unverified (previous baseline: Verified); ["Full1468-file unit-tests aggregate remainsPARTIAL; no formal CUDA task PASS added.", "Every run retains actualAdapter cae4464 and real exit/result; not relabeled as targetPR99 execution.", "No cross-backend raw floating vectors were collected for these CPU units; no descriptive model L2 completion claim.", "Only official env VLLM_USE_FLASHINFER_SAMPLER=0 constructor configuration passed; no random draw/model/GPU test.", "Does not fix or promote the original default FlashInfer constructor configuration; exact default failure kept in separate case."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `b1-cpu-mm-prefix-metadata-r138` / cpu | reason: All4 pureCPU metadata functions; SM100/FA4 kernel/model variants NOT_RUN.; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt | Unverified (previous baseline: Partially verified); ["All4 pureCPU metadata functions; SM100/FA4 kernel/model variants NOT_RUN.", "Actualcae runSHA retained, not relabeled as runtime6412 or public20ba execution.", "Not entirefile/unit-tests/69-taskPASS; noFramework/product edits; no repeated nodes.", "Separate from frozenPR10148nodes; noGPU evidence deleted or concealed."]; Historical execution at the preceding pin. |
| `b1-cpu-embedding-pooler-head-r138` / cpu | reason: Entire14node TestEmbeddingPoolerHead class; other classifier/tokenhead classes NOT_RUN.; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt | Unverified (previous baseline: Partially verified); ["Entire14node TestEmbeddingPoolerHead class; other classifier/tokenhead classes NOT_RUN.", "Actualcae runSHA retained, not relabeled as runtime6412 or public20ba execution.", "Not entirefile/unit-tests/69-taskPASS; noFramework/product edits; no repeated nodes.", "Separate from frozenPR10148nodes; noGPU evidence deleted or concealed."]; Historical execution at the preceding pin. |
| `b1-cpu-synthetic-ep-weight-loading-r139` / cpu | reason: Entire5node syntheticMoE file-writing/iterator class. No-network; downloadedGPT2 and otherclasses NOT_RUN.; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt | Unverified (previous baseline: Partially verified); ["Entire5node syntheticMoE file-writing/iterator class. No-network; downloadedGPT2 and otherclasses NOT_RUN.", "Actualcae runSHA retained, not relabeled as runtime6412 or public20ba execution.", "Not entirefile/unit-tests/69-taskPASS; noFramework/product edits; no repeated nodes.", "Separate from frozenPR10148nodes; noGPU evidence deleted or concealed."]; Historical execution at the preceding pin. |
| `b1-cpu-attention-ubatch-boundary-r140` / cpu | reason: Two original functions/3nodes. Officialmocked runner metadata only, no realGPUAttention/KV/ordercache proof.; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv/node selection in hash-bound private receipt | Unverified (previous baseline: Partially verified); ["Two original functions/3nodes. Officialmocked runner metadata only, no realGPUAttention/KV/ordercache proof.", "Actualcae runSHA retained, not relabeled as runtime6412 or public20ba execution.", "Not entirefile/unit-tests/69-taskPASS; noFramework/product edits; no repeated nodes.", "Separate from frozenPR10148nodes; noGPU evidence deleted or concealed."]; Historical execution at the preceding pin. |
| `b1-cpu-test-mla-noncausal-r143` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."]; Historical execution at the preceding pin. |
| `b1-cpu-test-group-head-counts-r144` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Whole realprocess exit1; any passing sibling node is recorded only as observed outcome and is not a positive supported/partial device claim.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."] |
| `b1-cpu-test-group-sliding-window-r144` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Whole realprocess exit1; any passing sibling node is recorded only as observed outcome and is not a positive supported/partial device claim.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."] |
| `b1-cpu-test-mla-context-chunks-r144` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Whole realprocess exit1; any passing sibling node is recorded only as observed outcome and is not a positive supported/partial device claim.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."] |
| `b1-cpu-test-mla-prefill-registry-r144` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Whole realprocess exit1; any passing sibling node is recorded only as observed outcome and is not a positive supported/partial device claim.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."] |
| `b1-cpu-test-mla-prefill-selector-r144` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Whole realprocess exit1; any passing sibling node is recorded only as observed outcome and is not a positive supported/partial device claim.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."] |
| `b1-cpu-test-kv-cache-utils-r145` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Whole realprocess exit1; any passing sibling node is recorded only as observed outcome and is not a positive supported/partial device claim.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."] |
| `b1-cpu-test-mla-context-chunks-r146` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."]; Historical execution at the preceding pin. |
| `b1-cpu-test-kv-cache-utils-r147` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."]; Historical execution at the preceding pin. |
| `b1-cpu-test-kv-cache-utils-r148` / cpu | reason: Original completefile batch or explicitly missing-prerequisite retry; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["Only unchanged official CPU/Host assertions in listed nodes; noCUDA kernel/model inference acceptance.", "Actualcae sourceSHA retained; not relabeled as currentHEAD.", "Initial mixed-process failures and successful environment retries retained; nofabricated exit0 subrun.", "Whole unit-tests remainsPARTIAL; noformal69-taskPASS increase.", "Counts distinguish collected nodes, executed call reports and setup skips. Mixed exit-1 records preserve passing siblings without claiming a successful subprocess. Later environment retries do not erase earlier failures."]; Historical execution at the preceding pin. |
| `b1-cpu-test-partial-prefix-cache-hits-r150` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["All selected original fileCPU assertions passed in both trueexit0 processes.", "Host/KV metadata and cache bookkeeping only; does not certifyCUDA attention kernels or fullmodel inference.", "Actualcae runSHA retained; PR99 step_trim runtime change reviewed separately for bounded CPU impact.", "No RawLogits or floating modelvectors were produced; no newL2 tolerance or 69-task wholePASS claim."]; Historical execution at the preceding pin. |
| `b1-cpu-test-partial-prefix-cache-primitives-r150` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["All selected original fileCPU assertions passed in both trueexit0 processes.", "Host/KV metadata and cache bookkeeping only; does not certifyCUDA attention kernels or fullmodel inference.", "Actualcae runSHA retained; PR99 step_trim runtime change reviewed separately for bounded CPU impact.", "No RawLogits or floating modelvectors were produced; no newL2 tolerance or 69-task wholePASS claim."]; Historical execution at the preceding pin. |
| `b1-cpu-test-prefix-caching-r150` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["All selected original fileCPU assertions passed in both trueexit0 processes.", "Host/KV metadata and cache bookkeeping only; does not certifyCUDA attention kernels or fullmodel inference.", "Actualcae runSHA retained; PR99 step_trim runtime change reviewed separately for bounded CPU impact.", "No RawLogits or floating modelvectors were produced; no newL2 tolerance or 69-task wholePASS claim."]; Historical execution at the preceding pin. |
| `b1-cpu-test-linear-attention-metadata-builder-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-mamba-update-block-table-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-contiguous-kv-packing-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-mamba-align-chunk-split-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-input-processor-trace-replay-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-logprobs-processor-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-gpu-batch-ordering-r156` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |
| `b1-cpu-test-mamba-update-block-table-r157` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Unverified (previous baseline: Partially verified); ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."]; Historical execution at the preceding pin. |
| `b1-cpu-test-mamba-update-block-table-r158` / cpu | reason: Complete unchanged officialCPU file; no repeated historical nodes; target_level: Host; command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt; reference_command: python -B &lt;private-original-pytest-collector>; exact argv in hash-bound receipt | Blocked; ["AllCPU/Host only; noCUDA or modelinferenceclaim.", "Mixedprocess exits1 retained; no passing-sibling fakeexit0 run.", "Four gatedMeta-Llama3 configfailures blockedbyrealHTTP401, no replacementmodel.", "TwoMamba storageAPIidentity failures notconflated withtensorpointer mismatch orLoRA.", "Actualcae sourceSHA preserved; no wholeunit-tests/Formal69-taskPASS.", "Latest per-node outcomes retain all original attempts and environment retries. Passing siblings in real mixed exit1 processes do not become successful subprocesses. Mamba storage API identity and actual overlay Tensor-address mismatch are distinct observations; no LoRA/forward causal claim."] |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-basic-offline-inference"></a>

## Offline inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 3 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r141 jittor official generate fp32 public 2e46](#execution-r141-jittor-official-generate-fp32-public-2e46)<br>[Jittor — r142 jittor official basic fp32 public 2e46](#execution-r142-jittor-official-basic-fp32-public-2e46)<br>[Jittor — r142 jittor official chat fp32 public 2e46](#execution-r142-jittor-official-chat-fp32-public-2e46) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `offline-generation` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "scope": "Original CLI permits model override; default Llama not claimed", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "decode_replay": false, "dtype": "float32", "enforce_eager": true, "framework_pair_pin": "2e46cfc373953940817450afa7354f696419bef2", "input": "four unchanged official prompts", "kv_cache_memory_bytes": 268435456, "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 4, "max_tokens": 16, "model": "Qwen/Qwen3-0.6B", "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca", "physical_gpu_identity": "same physical CUDA GPU verified privately", "prompt_token_ids_sha256": "00c676e4ee4d1533a83d698e85a5c5e16b7adc904a19d29ef02439eeff21a921", "public_sampler_configuration": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}, "runner": "default V2", "seed": 7, "temperature": 0, "top_k": 20, "top_p": 0.95, "tp": 1, "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "run_id": "r141_native_official_generate_fp32_public_2e46"}; {"policy": "Approved descriptive L2; no new error threshold and no bitwise acceptance requirement"} | 98dff2a / 2e46cfc / b40ba99 | ["FP32 TP1 eager TRITON_ATTN declared configuration only; default compilation and other dtypes/backends remain unverified.", "Original16Token caps intentionally finish with length; no answer-quality or performance acceptance claim.", "Numerical scope: Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim", "Model runs actually executed at b40; PR108 private RMSNorm2D delta separately reviewed and minimally regressed, not called new HEAD full runs.", "Official CLI allows checkpoint override: selected Qwen3-0.6B substitutes gated default Llama; original default model NOT_VERIFIED."] |
| `offline-chat` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "scope": "Original CLI permits model override; default Llama not claimed", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "decode_replay": false, "dtype": "float32", "enforce_eager": true, "explicit_template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8", "framework_pair_pin": "2e46cfc373953940817450afa7354f696419bef2", "input": "original single,batch10,explicit-checkpoint-template batch10", "kv_cache_memory_bytes": 268435456, "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 4, "max_tokens": 16, "model": "Qwen/Qwen3-0.6B", "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca", "physical_gpu_identity": "same physical CUDA GPU verified privately", "prompt_token_ids_sha256": "ae70f93107220104d6fe5734a111dbbc817bced9589e2c816322620fc39b12ba", "public_sampler_configuration": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}, "runner": "default V2", "seed": 7, "temperature": 0, "top_k": 20, "top_p": 0.95, "tp": 1, "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "run_id": "r142_native_official_chat_fp32_public_2e46"}; {"policy": "Approved descriptive L2; no new error threshold and no bitwise acceptance requirement"} | 98dff2a / 2e46cfc / b40ba99 | ["FP32 TP1 eager TRITON_ATTN declared configuration only; default compilation and other dtypes/backends remain unverified.", "Original16Token caps intentionally finish with length; no answer-quality or performance acceptance claim.", "Numerical scope: Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim", "Model runs actually executed at b40; PR108 private RMSNorm2D delta separately reviewed and minimally regressed, not called new HEAD full runs.", "Official CLI allows checkpoint override: selected Qwen3-0.6B substitutes gated default Llama; original default model NOT_VERIFIED.", "Explicit template is supplied through original CLI option; its immutable hash and all21outputs are retained."] |
| `example:examples/basic/offline_inference/basic.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "tokenizer_identity_artifact": "/home/chk/jittor-lab/_state/support-offline-profiling-b-r47/OPT_MODEL_IDENTITY.json", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"attention_backend": "TRITON_ATTN", "decode_replay": false, "dtype": "float32", "enforce_eager": true, "framework_pair_pin": "2e46cfc373953940817450afa7354f696419bef2", "input": "four unchanged official prompts", "kv_cache_memory_bytes": 67108864, "max_model_len": 256, "max_num_batched_tokens": 256, "max_num_seqs": 4, "max_tokens": 16, "model": "facebook/opt-125m", "model_revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "physical_gpu_identity": "same physical CUDA GPU verified privately", "prompt_token_ids_sha256": "3506be08eb6097ef7f27c6a282b80725562b66e2264dd1a705ea3760427daeef", "public_sampler_configuration": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}, "runner": "default V2", "seed": 7, "temperature": 0.8, "top_k": 0, "top_p": 0.95, "tp": 1, "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "run_id": "r142_native_official_basic_fp32_public_2e46"}; {"policy": "Approved descriptive L2; no new error threshold and no bitwise acceptance requirement"} | 98dff2a / 2e46cfc / b40ba99 | ["FP32 TP1 eager TRITON_ATTN declared configuration only; default compilation and other dtypes/backends remain unverified.", "Original16Token caps intentionally finish with length; no answer-quality or performance acceptance claim.", "Numerical scope: Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim", "Model runs actually executed at b40; PR108 private RMSNorm2D delta separately reviewed and minimally regressed, not called new HEAD full runs."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `offline-generation` / cuda | reason: All required official sources and original workflow branches complete on public2e; declared checkpoint/FP32TP1eager scope and documented sampler config, independent Native pairing; target_level: L2; command: python &lt;private-controller> jittor generate float32; reference_command: python &lt;private-controller> native generate float32 | Verified (previous baseline: Verified); ["FP32 TP1 eager TRITON_ATTN declared configuration only; default compilation and other dtypes/backends remain unverified.", "Original16Token caps intentionally finish with length; no answer-quality or performance acceptance claim.", "Numerical scope: Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim", "Model runs actually executed at b40; PR108 private RMSNorm2D delta separately reviewed and minimally regressed, not called new HEAD full runs.", "Official CLI allows checkpoint override: selected Qwen3-0.6B substitutes gated default Llama; original default model NOT_VERIFIED."] |
| `offline-chat` / cuda | reason: All required official sources and original workflow branches complete on public2e; declared checkpoint/FP32TP1eager scope and documented sampler config, independent Native pairing; target_level: L2; command: python &lt;private-controller> jittor chat float32; reference_command: python &lt;private-controller> native chat float32 | Verified (previous baseline: Verified); ["FP32 TP1 eager TRITON_ATTN declared configuration only; default compilation and other dtypes/backends remain unverified.", "Original16Token caps intentionally finish with length; no answer-quality or performance acceptance claim.", "Numerical scope: Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim", "Model runs actually executed at b40; PR108 private RMSNorm2D delta separately reviewed and minimally regressed, not called new HEAD full runs.", "Official CLI allows checkpoint override: selected Qwen3-0.6B substitutes gated default Llama; original default model NOT_VERIFIED.", "Explicit template is supplied through original CLI option; its immutable hash and all21outputs are retained."] |
| `example:examples/basic/offline_inference/basic.py` / cuda | reason: All required official sources and original workflow branches complete on public2e; declared checkpoint/FP32TP1eager scope and documented sampler config, independent Native pairing; target_level: L2; command: python &lt;private-controller> jittor basic float32; reference_command: python &lt;private-controller> native basic float32 | Verified (previous baseline: Verified); ["FP32 TP1 eager TRITON_ATTN declared configuration only; default compilation and other dtypes/backends remain unverified.", "Original16Token caps intentionally finish with length; no answer-quality or performance acceptance claim.", "Numerical scope: Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim", "Model runs actually executed at b40; PR108 private RMSNorm2D delta separately reviewed and minimally regressed, not called new HEAD full runs."] |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-basic-online-serving"></a>

## Online serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r146 new framework jittor online chat completion](#execution-r146-new-framework-jittor-online-chat-completion)<br>[Jittor — r146 new framework jittor online completion](#execution-r146-new-framework-jittor-online-completion) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `http-chat` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-online-serving-register-b-r145/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "09af6b5d59c789a702b0a6eddeafc4bd8717be22e3431f625aa055e1c2cfdb7a", "identity_timing": "Independent postrun read-only hash verification, not relabeled as runtime instrumentation", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original four-message conversation; both stream modes, original model discovery", "kv_cache_memory_bytes": 536870912, "max_model_len": 1024, "max_num_seqs": 2, "seed": 7, "server_generation_override": {"max_new_tokens": 16, "temperature": 0.8}, "tp": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same model/config/GPU; complete actual RequestOutput Token IDs/text, every returned Completion Logprob, and actual per-request firstRaw row/input/position mapping", "run_id": "r146_new_framework_native_online_chat_completion"}; {"policy": "Existing descriptiveL2; no new numerical threshold, bitwise or fullToken-equality gate"} | 98dff2a / 2e46cfc / 4d92262 | ["Declared Qwen3-0.6B FP32/TP1/eager/TRITON configuration only; othermodels/dtypes/defaultcompile/FlashInfer sampler notclaimed.", "Raw covers the first prefill position for each actual HTTP choice only; laterRaw/Processed/KV NOT_COLLECTED.", "Read-only observation copies tensors toCPU and may affect timing; no latency or throughput equivalence claim.", "Native01 original four-client run completed successfully but its first observer missed actualTokenIDs/Raw. Jittor01 stopped before official requests during observer preparation; neither is relabeled as the final v3 pair.", "Shared host8000 service remains untouched; identical localhost URLs execute in private networknamespace.", "Native02 output_handler logged EngineDeadError only after explicit drain/resource teardown; all original requests were already terminal and independently observed client/server/Core exits are0. Raw log retained; no shutdown-race fix or broader lifecycle guarantee claimed."] |
| `http-completions` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-online-serving-register-b-r145/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "09af6b5d59c789a702b0a6eddeafc4bd8717be22e3431f625aa055e1c2cfdb7a", "identity_timing": "Independent postrun read-only hash verification, not relabeled as runtime instrumentation", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original prompt,n=2,logprobs=3; both stream modes, original model discovery", "kv_cache_memory_bytes": 536870912, "max_model_len": 1024, "max_num_seqs": 2, "seed": 7, "server_generation_override": {"max_new_tokens": 16, "temperature": 0.8}, "tp": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same model/config/GPU; complete actual RequestOutput Token IDs/text, every returned Completion Logprob, and actual per-request firstRaw row/input/position mapping", "run_id": "r146_new_framework_native_online_completion"}; {"policy": "Existing descriptiveL2; no new numerical threshold, bitwise or fullToken-equality gate"} | 98dff2a / 2e46cfc / 4d92262 | ["Declared Qwen3-0.6B FP32/TP1/eager/TRITON configuration only; othermodels/dtypes/defaultcompile/FlashInfer sampler notclaimed.", "Raw covers the first prefill position for each actual HTTP choice only; laterRaw/Processed/KV NOT_COLLECTED.", "Read-only observation copies tensors toCPU and may affect timing; no latency or throughput equivalence claim.", "Native01 original four-client run completed successfully but its first observer missed actualTokenIDs/Raw. Jittor01 stopped before official requests during observer preparation; neither is relabeled as the final v3 pair.", "Shared host8000 service remains untouched; identical localhost URLs execute in private networknamespace.", "Native02 output_handler logged EngineDeadError only after explicit drain/resource teardown; all original requests were already terminal and independently observed client/server/Core exits are0. Raw log retained; no shutdown-race fix or broader lifecycle guarantee claimed."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `http-chat` / cuda | reason: Complete all original client modes for this case on public2e within the existingdeclared representativeconfiguration; target_level: L2; command: python &lt;private-controller> jittor online_original_client stream/nonstream; reference_command: python &lt;private-controller> native online_original_client stream/nonstream | Verified (previous baseline: Verified); ["Declared Qwen3-0.6B FP32/TP1/eager/TRITON configuration only; othermodels/dtypes/defaultcompile/FlashInfer sampler notclaimed.", "Raw covers the first prefill position for each actual HTTP choice only; laterRaw/Processed/KV NOT_COLLECTED.", "Read-only observation copies tensors toCPU and may affect timing; no latency or throughput equivalence claim.", "Native01 original four-client run completed successfully but its first observer missed actualTokenIDs/Raw. Jittor01 stopped before official requests during observer preparation; neither is relabeled as the final v3 pair.", "Shared host8000 service remains untouched; identical localhost URLs execute in private networknamespace.", "Native02 output_handler logged EngineDeadError only after explicit drain/resource teardown; all original requests were already terminal and independently observed client/server/Core exits are0. Raw log retained; no shutdown-race fix or broader lifecycle guarantee claimed."]; Complete both required officialmodes, source/modeldiscovery, validchoices/terminals, CUDA/fallback and normalclient/server/Coreexit |
| `http-completions` / cuda | reason: Complete all original client modes for this case on public2e within the existingdeclared representativeconfiguration; target_level: L2; command: python &lt;private-controller> jittor online_original_client stream/nonstream; reference_command: python &lt;private-controller> native online_original_client stream/nonstream | Verified (previous baseline: Verified); ["Declared Qwen3-0.6B FP32/TP1/eager/TRITON configuration only; othermodels/dtypes/defaultcompile/FlashInfer sampler notclaimed.", "Raw covers the first prefill position for each actual HTTP choice only; laterRaw/Processed/KV NOT_COLLECTED.", "Read-only observation copies tensors toCPU and may affect timing; no latency or throughput equivalence claim.", "Native01 original four-client run completed successfully but its first observer missed actualTokenIDs/Raw. Jittor01 stopped before official requests during observer preparation; neither is relabeled as the final v3 pair.", "Shared host8000 service remains untouched; identical localhost URLs execute in private networknamespace.", "Native02 output_handler logged EngineDeadError only after explicit drain/resource teardown; all original requests were already terminal and independently observed client/server/Core exits are0. Raw log retained; no shutdown-race fix or broader lifecycle guarantee claimed."]; Complete both required officialmodes, source/modeldiscovery, validchoices/terminals, CUDA/fallback and normalclient/server/Coreexit |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-generate-batched-chat-completions-online-py"></a>

## Batched chat API

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r148 new framework jittor batched chat low profile](#execution-r148-new-framework-jittor-batched-chat-low-profile) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/generate/batched_chat_completions_online.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-batched-chat-register-b-r148/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "db0951ff8afab5fa64fd8874710dfb039d4bdbf6006033e0402e1bd408271c24", "identity_timing": "Read-only postrun hashes, not relabeled as runtime instrumentation", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "All five original requests: single1, plainbatch2, regex2, personJSON2, bookJSON2; original prompts/schemas/order", "original_client_read_timeout_seconds": 60, "seed": 7, "server_max_new_tokens": 512, "temperature": 0.0, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Actual request IDs/conversation indices preserve batch order, all813 complete Tokens/text, original constraints and structurednumeric outputs; independently audited nine earlier same-input first-prefill Raw rows", "run_id": "r147_new_framework_native_batched_chat"}; {"policy": "Existing descriptiveL2; no additional numerical threshold or bitwise equality requirement"} | 98dff2a / 2e46cfc / 4d92262 | ["Declared Qwen3-0.6B FP32/TP1/eager/TRITON/512-cap configuration only; other models/dtypes/default compilation unverified.", "Streaming, tools and beam search are excluded by the original batch endpoint limitations.", "R147 Jittor original client genuinely failed Book request60s timeout under Core-global profiling. This failed run and its original SHA remain unchanged; no timeout or cap was extended.", "Fresh R148 functional run has complete actual TokenIDs and JSON scalar comparison but Raw NOT_COLLECTED. Earlier R147 first-prefill arrays are a separately identified numerical dimension; producer client exit1 is explicit, not relabeled as R148.", "Later Raw/Processed/Logprobs/KV NOT_COLLECTED. Original requests do not request Logprobs.", "Removing Core-global profiling coincided with successful original60s workflow. No sole performance root cause, numerical bitwise requirement or performance equivalence is claimed.", "An early R147 combined-Host-probe repeated frontend activation and an early R148 probe retained an old private worktree path; both stopped before official requests/model workflow and are preserved as harness preparation errors."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/generate/batched_chat_completions_online.py` / cuda | reason: Complete all original requests and constraints on public2e using the existing declaredQwenFP32 configuration; no Core-global diagnostic profile in the final functionalrun; target_level: L2; command: python &lt;private-controller> jittor original_batched_chat; reference_command: Reuse frozen original Native public2e five-request run; no Native model rerun | Verified (previous baseline: Verified); ["Declared Qwen3-0.6B FP32/TP1/eager/TRITON/512-cap configuration only; other models/dtypes/default compilation unverified.", "Streaming, tools and beam search are excluded by the original batch endpoint limitations.", "R147 Jittor original client genuinely failed Book request60s timeout under Core-global profiling. This failed run and its original SHA remain unchanged; no timeout or cap was extended.", "Fresh R148 functional run has complete actual TokenIDs and JSON scalar comparison but Raw NOT_COLLECTED. Earlier R147 first-prefill arrays are a separately identified numerical dimension; producer client exit1 is explicit, not relabeled as R148.", "Later Raw/Processed/Logprobs/KV NOT_COLLECTED. Original requests do not request Logprobs.", "Removing Core-global profiling coincided with successful original60s workflow. No sole performance root cause, numerical bitwise requirement or performance equivalence is claimed.", "An early R147 combined-Host-probe repeated frontend activation and an early R148 probe retained an old private worktree path; both stopped before official requests/model workflow and are preserved as harness preparation errors."]; All required original requests/constraints, NumPy mask/XGrammar/DLPack checks, actualCUDA/fallback0 and normal client/server/Coreexit |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-openai-batch"></a>

## OpenAI Batch file inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r149 new framework jittor openai batch](#execution-r149-new-framework-jittor-openai-batch) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/openai_batch/README.md` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-batched-chat-register-b-r148/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "db0951ff8afab5fa64fd8874710dfb039d4bdbf6006033e0402e1bd408271c24", "identity_timing": "Same read-only path manifest reused; not relabeled as new runtime instrumentation", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original two Chat message arrays in fixed own-input JSONL plus intentional unsupported endpoint; greedy nonthinking16 selected/Top2Logprobs, allfour transport modes", "kv_cache_memory_bytes": 536870912, "max_model_len": 1024, "max_num_seqs": 2, "seed": 7, "shutdown_timeout": 30, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Original pinned upstream run_batch bytes, actual same model/dtype/input/config/GPU within every pair, entire Token history and all returned numerical fields", "run_id": "r149_new_framework_native_openai_batch"}; {"policy": "Existing descriptiveL2; no additional numerical threshold"} | 98dff2a / 2e46cfc / 189a29f | ["Complete existing declared Qwen3-0.6B FP32 TP1 eager/TRITON Batch FILE workflow in local/GET/PUT-memory/PUT-file modes; no full Batch REST, other models/dtypes, embedding/score/audio or cloud credentials/signing claim.", "All32 selected and64 Top2 public Logprobs compared at matching actual prompt/generated histories. Internal Logprob tensor dtype, Raw/Processed Logits, Attention intermediates and full KV bytes NOT_COLLECTED. No new numerical tolerance or bitwise requirement.", "Initial Native PUT-file01 model generation and Core teardown completed, but private runner omitted upload_tmp directory and original CLI returned FileNotFoundError. That failed attempt is retained, not relabeled PASS; only this mode was repeated after private directory preparation.", "Original upstream write_file branches verified by actual CLI options and successful GET/PUT payload hashes; informational branch messages were not emitted, and are not claimed as observed logs.", "Public shutdown_timeout30 used in both backends; no default0 lifecycle or performance equivalence claim.", "Model/tokenizer identity reuses the read-only same-path postrun manifest already independently hashed for the preceding task, not a newly instrumented runtime weight dump."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/openai_batch/README.md` / cuda | reason: Allfour existing required transport configurations on documented own-input CLI; no contract or assertion changes; target_level: L2; command: python &lt;private-controller> jittor local/remote/put_memory/put_file; reference_command: python &lt;independent-private-controller> native samefourmodes | Verified (previous baseline: Verified); ["Complete existing declared Qwen3-0.6B FP32 TP1 eager/TRITON Batch FILE workflow in local/GET/PUT-memory/PUT-file modes; no full Batch REST, other models/dtypes, embedding/score/audio or cloud credentials/signing claim.", "All32 selected and64 Top2 public Logprobs compared at matching actual prompt/generated histories. Internal Logprob tensor dtype, Raw/Processed Logits, Attention intermediates and full KV bytes NOT_COLLECTED. No new numerical tolerance or bitwise requirement.", "Initial Native PUT-file01 model generation and Core teardown completed, but private runner omitted upload_tmp directory and original CLI returned FileNotFoundError. That failed attempt is retained, not relabeled PASS; only this mode was repeated after private directory preparation.", "Original upstream write_file branches verified by actual CLI options and successful GET/PUT payload hashes; informational branch messages were not emitted, and are not claimed as observed logs.", "Public shutdown_timeout30 used in both backends; no default0 lifecycle or performance equivalence claim.", "Model/tokenizer identity reuses the read-only same-path postrun manifest already independently hashed for the preceding task, not a newly instrumented runtime weight dump."]; Complete declared QwenFP32TP1eager Chat Batch FILE workflow, generic HTTP GET/PUT; other endpoint models and cloud credentials not claimed |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-structured-outputs"></a>

## Structured outputs

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r151 jittor structured client](#execution-r151-jittor-structured-client)<br>[Jittor — r151 jittor structured offline](#execution-r151-jittor-structured-offline) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/structured_outputs/structured_outputs_client.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-batched-chat-register-b-r148/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "db0951ff8afab5fa64fd8874710dfb039d4bdbf6006033e0402e1bd408271c24", "identity_timing": "Existing same read-only path manifest reused; actual new model runs separately verified", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Both original five-constraint Client transports; separately labeled five max128 numerical probes", "max_tokens": 1024, "sampling_seed": 7, "sampling_temperature": 0.0, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual source/model/dtype/input/config/GPU. Original Client outputs separately preserved from outer-failed controller; numeric Native is an independent successful supplement.", "run_id": "r151_native_structured_client_numeric_supplement"}; {"policy": "Existing descriptiveL2; no new threshold"} | 98dff2a / 2e46cfc / 44228aa | ["Complete both original transports and five structural constraints under declared Qwen3-0.6B FP32 TP1 eager/TRITON config. Prior Qwen2.5-0.5B BF16 evidence remains old baseline; other models/dtypes/default compilation/reasoning parsers are not claimed.", "Original Client requests do not request Token IDs/Logprobs. Complete actual SDK response/chunks and text retained; original Token IDs and raw HTTP request bodies NOT_COLLECTED. Original source/runpy and server HTTP200 logs verified; no missing body claim is manufactured.", "Five separately labeled greedy seed7 max128 API numerical probes supply actual Token IDs and selected/Top2 Logprobs. Their195 Token positions/585 floating values are not relabeled as original Client data. Structural-tag numerical probe ends at length128; full original structural-tag outputs finish stop and validate.", "Full Raw/Processed Logits, internal Logprob dtype, later model intermediates and KV NOT_COLLECTED. No numerical threshold, bitwise or performance equivalence claim.", "Native original two official clients exit0 and server/actual Core exit0, but subsequent private system-Python3.9 controller import lacked openai and outer controller truly exited1. That FIRST_ERROR run is preserved as failure. Separate Native numeric02 only executed five missing LP calls and exits0; no original Client rerun. Outer failure OS1 source is saved tool session exit, not a separate raw shell.wait file.", "SDK observation is client-side only. Actual model Core has no global profile/trace or diagnostic observer modules."] |
| `example:examples/features/structured_outputs/structured_outputs_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-batched-chat-register-b-r148/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "db0951ff8afab5fa64fd8874710dfb039d4bdbf6006033e0402e1bd408271c24", "identity_timing": "Existing same read-only path manifest reused; actual new model runs separately verified", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float32", "effective_llm_kwargs": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "max_model_len": 100, "model": "Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}, "enforce_eager": true, "input": "Four original Offline prompts/SamplingParams/order/max_model_len100", "max_tokens": "Original SamplingParams unchanged", "original_llm_kwargs": {"max_model_len": 100, "model": "Qwen/Qwen2.5-3B-Instruct"}, "sampling_seed": null, "sampling_temperature": 1.0, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same original prompts/SamplingParams and actual first-position input/position/full151936-vocab rows", "run_id": "r151_native_structured_offline"}; {"policy": "Existing descriptiveL2; no new threshold"} | 98dff2a / 2e46cfc / 44228aa | ["Complete four original prompts, SamplingParams, call order and max_model_len100, under explicit contract-permitted Qwen3-0.6B FP32 TP1 eager seed7 TRITON constructor kwargs. Hardcoded Qwen2.5-3B/default compilation remain NOT_RUN/UNVERIFIED; no original default model claim.", "Four actual first-position compute_logits rows before grammar/sampling captured with complete prompt/input Token/position matching.607744 FP32 values audited; later Raw/Processed Logits,Logprobs,KV and gradients NOT_COLLECTED; pure inference has no backward claim.", "Original temperature1.0 and sampling seedNone preserved; structural validity does not assert sentiment/factual model quality or unmasked Raw argmax equality. Full outputs and stop reasons retained.", "Regex newline restored for validation only when original actual stop_reason is newline. Method-local observers may affect timing; no performance equivalence claim.", "Same read-only checkpoint/tokenizer identity manifest reused from preceding task, not relabeled as a new runtime parameter dump."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/structured_outputs/structured_outputs_client.py` / cuda | reason: All existing required source workloads and constraints; explicit permitted representative model/dtype configuration, historical runs not promoted; target_level: L2; command: python &lt;private-controller> jittor original_client; reference_command: Original Native Client stages plus separate numeric supplement; no rerun of successful clients | Verified (previous baseline: Verified); ["Complete both original transports and five structural constraints under declared Qwen3-0.6B FP32 TP1 eager/TRITON config. Prior Qwen2.5-0.5B BF16 evidence remains old baseline; other models/dtypes/default compilation/reasoning parsers are not claimed.", "Original Client requests do not request Token IDs/Logprobs. Complete actual SDK response/chunks and text retained; original Token IDs and raw HTTP request bodies NOT_COLLECTED. Original source/runpy and server HTTP200 logs verified; no missing body claim is manufactured.", "Five separately labeled greedy seed7 max128 API numerical probes supply actual Token IDs and selected/Top2 Logprobs. Their195 Token positions/585 floating values are not relabeled as original Client data. Structural-tag numerical probe ends at length128; full original structural-tag outputs finish stop and validate.", "Full Raw/Processed Logits, internal Logprob dtype, later model intermediates and KV NOT_COLLECTED. No numerical threshold, bitwise or performance equivalence claim.", "Native original two official clients exit0 and server/actual Core exit0, but subsequent private system-Python3.9 controller import lacked openai and outer controller truly exited1. That FIRST_ERROR run is preserved as failure. Separate Native numeric02 only executed five missing LP calls and exits0; no original Client rerun. Outer failure OS1 source is saved tool session exit, not a separate raw shell.wait file.", "SDK observation is client-side only. Actual model Core has no global profile/trace or diagnostic observer modules."]; Complete declared Qwen3 FP32TP1eager client workflow, other models/default compile unverified |
| `example:examples/features/structured_outputs/structured_outputs_offline.py` / cuda | reason: All existing required source workloads and constraints; explicit permitted representative model/dtype configuration, historical runs not promoted; target_level: L2; command: python &lt;private-controller> jittor original_offline; reference_command: python &lt;independent-private-controller> native original_offline | Verified (previous baseline: Verified); ["Complete four original prompts, SamplingParams, call order and max_model_len100, under explicit contract-permitted Qwen3-0.6B FP32 TP1 eager seed7 TRITON constructor kwargs. Hardcoded Qwen2.5-3B/default compilation remain NOT_RUN/UNVERIFIED; no original default model claim.", "Four actual first-position compute_logits rows before grammar/sampling captured with complete prompt/input Token/position matching.607744 FP32 values audited; later Raw/Processed Logits,Logprobs,KV and gradients NOT_COLLECTED; pure inference has no backward claim.", "Original temperature1.0 and sampling seedNone preserved; structural validity does not assert sentiment/factual model quality or unmasked Raw argmax equality. Full outputs and stop reasons retained.", "Regex newline restored for validation only when original actual stop_reason is newline. Method-local observers may affect timing; no performance equivalence claim.", "Same read-only checkpoint/tokenizer identity manifest reused from preceding task, not relabeled as a new runtime parameter dump."]; Complete declared Qwen3 FP32TP1eager offline workflow, other models/default compile unverified |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-tool-calling"></a>

## Tool calling

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 6 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r124 jittor tools auto](#execution-r124-jittor-tools-auto)<br>[Jittor — r124 jittor tools required](#execution-r124-jittor-tools-required)<br>[Jittor — r124 jittor tools responses](#execution-r124-jittor-tools-responses) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/tool_calling/chat_with_tools_offline.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["BLOCKED_MISSING_MISTRAL_MODEL_AND_ITS_TOKENIZER_CONFIG_LOAD_FORMAT; no mismatchedQwen substitution", "No successful model run or Jittor product failure inferred."] |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "client_sampling_overrides": "NONE;originalpayloadunchanged", "dtype": "float16", "effective_default_sampling": {"temperature": 0.6, "top_k": 20, "top_p": 0.95}, "enforce_eager": true, "input": "Unmodified official auto client messages, tool definitions and tool-result callbacks", "kv_cache_memory_bytes": 536870912, "max_model_len": 4096, "max_num_batched_tokens": 4096, "max_num_seqs": 4, "model": "Qwen3-0.6B", "prompt_token_ids_sha256": "398dc9e40647ed9b8cd53b715296b3f8811fbbfe326e79e520b826730d8816d6", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "seed": 7, "tool_call_parser": "hermes", "tp": 1, "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "IndependentNativePyTorch-vLLM0.29.0", "run_id": "r124_native_tools_auto"}; {"L2": "Descriptive first-step Raw errors only; no new threshold or bitwise requirement."} | 98dff2a / 0a23c24 / 4d3daf9 | ["Actualfullworker sampling IDs include one postEOS extraToken; APIaccepted/output_processor IDsNOT_COLLECTED,originalstreamusageNOT_COLLECTED.", "First actual fullRaw only,beforegrammar/sampling;laterRaw/Processed/LogprobsNOT_COLLECTED.", "Qwen3-0.6B selected configuration only; original model docs defaults not certified.", "Followup sampledToken74 diverges;Nativeacceptedusage158/Jit139,bothstop and answerDallas85°F;causeNOT_ESTABLISHED,not automaticallydeclaredrounding."] |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools_required.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "client_sampling_overrides": "NONE;originalpayloadunchanged", "dtype": "float16", "effective_default_sampling": {"temperature": 0.6, "top_k": 20, "top_p": 0.95}, "enforce_eager": true, "input": "Unmodified official required client messages, tool definitions and tool-result callbacks", "kv_cache_memory_bytes": 536870912, "max_model_len": 4096, "max_num_batched_tokens": 4096, "max_num_seqs": 4, "model": "Qwen3-0.6B", "prompt_token_ids_sha256": "6669433c2fb65064a9d3bf36e774b6237c7e342de0b3f001f5cd4ec288d25ebf", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "seed": 7, "tool_call_parser": "hermes", "tp": 1, "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "IndependentNativePyTorch-vLLM0.29.0", "run_id": "r124_native_tools_required"}; {"L2": "Descriptive first-step Raw errors only; no new threshold or bitwise requirement."} | 98dff2a / 0a23c24 / 4d3daf9 | ["Actualfullworker sampling IDs include one postEOS extraToken; APIaccepted/output_processor IDsNOT_COLLECTED,originalstreamusageNOT_COLLECTED.", "First actual fullRaw only,beforegrammar/sampling;laterRaw/Processed/LogprobsNOT_COLLECTED.", "Qwen3-0.6B selected configuration only; original model docs defaults not certified.", "Both streams and nonstreams call currentweather only; no completeforecast/multitool-answer coverage claim."] |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["BLOCKED_MISSING_XLAM_MODEL; no false xlam-parserQwen substitution", "No successful model run or Jittor product failure inferred."] |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["BLOCKED_MISSING_XLAM_MODEL", "No successful model run or Jittor product failure inferred."] |
| `example:examples/tool_calling/openai_responses_client_with_tools.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "client_sampling_overrides": "NONE;originalpayloadunchanged", "dtype": "float16", "effective_default_sampling": {"temperature": 0.6, "top_k": 20, "top_p": 0.95}, "enforce_eager": true, "input": "Unmodified official responses client messages, tool definitions and tool-result callbacks", "kv_cache_memory_bytes": 536870912, "max_model_len": 4096, "max_num_batched_tokens": 4096, "max_num_seqs": 4, "model": "Qwen3-0.6B", "prompt_token_ids_sha256": "4f3355c05812b773e98f31a27249aaaa4aecebebd5952f48b0a4aef7b4539e03", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "seed": 7, "tool_call_parser": "hermes", "tp": 1, "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "IndependentNativePyTorch-vLLM0.29.0", "run_id": "r124_native_tools_responses"}; {"L2": "Descriptive first-step Raw errors only; no new threshold or bitwise requirement."} | 98dff2a / 0a23c24 / 4d3daf9 | ["Actualfullworker sampling IDs include one postEOS extraToken; APIaccepted/output_processor IDsNOT_COLLECTED,originalstreamusageNOT_COLLECTED.", "First actual fullRaw only,beforegrammar/sampling;laterRaw/Processed/LogprobsNOT_COLLECTED.", "Qwen3-0.6B selected configuration only; original model docs defaults not certified."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/tool_calling/chat_with_tools_offline.py` / cuda | — | Blocked; ["BLOCKED_MISSING_MISTRAL_MODEL_AND_ITS_TOKENIZER_CONFIG_LOAD_FORMAT; no mismatchedQwen substitution", "No successful model run or Jittor product failure inferred."] |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools.py` / cuda | reason: Current publicmodel/dependencyavailable originalclient; retainmissingacceptedIDs ratherthanoverclaim fulltokencontract; target_level: L2; command: python &lt;private-controller> jittor02,officialclient auto; reference_command: python &lt;private-controller> native02,officialclient auto | Unverified (previous baseline: Partially verified); ["Actualfullworker sampling IDs include one postEOS extraToken; APIaccepted/output_processor IDsNOT_COLLECTED,originalstreamusageNOT_COLLECTED.", "First actual fullRaw only,beforegrammar/sampling;laterRaw/Processed/LogprobsNOT_COLLECTED.", "Qwen3-0.6B selected configuration only; original model docs defaults not certified.", "Followup sampledToken74 diverges;Nativeacceptedusage158/Jit139,bothstop and answerDallas85°F;causeNOT_ESTABLISHED,not automaticallydeclaredrounding."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools_required.py` / cuda | reason: Current publicmodel/dependencyavailable originalclient; retainmissingacceptedIDs ratherthanoverclaim fulltokencontract; target_level: L2; command: python &lt;private-controller> jittor02,officialclient required; reference_command: python &lt;private-controller> native02,officialclient required | Unverified (previous baseline: Partially verified); ["Actualfullworker sampling IDs include one postEOS extraToken; APIaccepted/output_processor IDsNOT_COLLECTED,originalstreamusageNOT_COLLECTED.", "First actual fullRaw only,beforegrammar/sampling;laterRaw/Processed/LogprobsNOT_COLLECTED.", "Qwen3-0.6B selected configuration only; original model docs defaults not certified.", "Both streams and nonstreams call currentweather only; no completeforecast/multitool-answer coverage claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py` / cuda | — | Blocked; ["BLOCKED_MISSING_XLAM_MODEL; no false xlam-parserQwen substitution", "No successful model run or Jittor product failure inferred."] |
| `example:examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py` / cuda | — | Blocked; ["BLOCKED_MISSING_XLAM_MODEL", "No successful model run or Jittor product failure inferred."] |
| `example:examples/tool_calling/openai_responses_client_with_tools.py` / cuda | reason: Current publicmodel/dependencyavailable originalclient; retainmissingacceptedIDs ratherthanoverclaim fulltokencontract; target_level: L2; command: python &lt;private-controller> jittor02,officialclient responses; reference_command: python &lt;private-controller> native02,officialclient responses | Unverified (previous baseline: Partially verified); ["Actualfullworker sampling IDs include one postEOS extraToken; APIaccepted/output_processor IDsNOT_COLLECTED,originalstreamusageNOT_COLLECTED.", "First actual fullRaw only,beforegrammar/sampling;laterRaw/Processed/LogprobsNOT_COLLECTED.", "Qwen3-0.6B selected configuration only; original model docs defaults not certified."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-reasoning"></a>

## Reasoning outputs

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 4 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r152 jittor reasoning originals](#execution-r152-jittor-reasoning-originals) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py` | {"models": [{"checkpoint": "Qwen3-8B", "file_manifest_artifact": "private-evidence:support-reasoning-new-pin-b2-r152/MODEL_IDENTITY.json", "file_manifest_sha256": "86179783532aecc2390bf75fc81d4155fe0c0a32cbf99a0080447d70d92ddfbf", "revision": "NOT_COLLECTED; exact local checkpoint/Tokenizer file hashes"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float16", "enforce_eager": true, "input": "Unmodified openai_chat_completion_tool_calls_with_reasoning.py; all original requests and parser/history semantics", "max_model_len": 4096, "max_new_tokens": 2048, "reasoning_parser": "qwen3", "seed": 7, "temperature": 0.0, "tensor_parallel_size": 1, "tool_call_parser": "hermes"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual checkpoint/dtype/public service config/GPU and original sources. Second-turn generated histories differ and are not same-input arithmetic comparisons.", "run_id": "r152_native_reasoning_originals_and_numeric"}; {"policy": "Existing descriptiveL2; no bitwise or uniform numerical threshold"} | 98dff2a / 2e46cfc / 5f016ef | ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."] |
| `example:examples/reasoning/openai_chat_completion_with_reasoning.py` | {"models": [{"checkpoint": "Qwen3-8B", "file_manifest_artifact": "private-evidence:support-reasoning-new-pin-b2-r152/MODEL_IDENTITY.json", "file_manifest_sha256": "86179783532aecc2390bf75fc81d4155fe0c0a32cbf99a0080447d70d92ddfbf", "revision": "NOT_COLLECTED; exact local checkpoint/Tokenizer file hashes"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float16", "enforce_eager": true, "input": "Unmodified openai_chat_completion_with_reasoning.py; all original requests and parser/history semantics", "max_model_len": 4096, "max_new_tokens": 2048, "reasoning_parser": "qwen3", "seed": 7, "temperature": 0.0, "tensor_parallel_size": 1, "tool_call_parser": "hermes"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual checkpoint/dtype/public service config/GPU and original sources. Second-turn generated histories differ and are not same-input arithmetic comparisons.", "run_id": "r152_native_reasoning_originals_and_numeric"}; {"policy": "Existing descriptiveL2; no bitwise or uniform numerical threshold"} | 98dff2a / 2e46cfc / 5f016ef | ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."] |
| `example:examples/reasoning/openai_chat_completion_with_reasoning_streaming.py` | {"models": [{"checkpoint": "Qwen3-8B", "file_manifest_artifact": "private-evidence:support-reasoning-new-pin-b2-r152/MODEL_IDENTITY.json", "file_manifest_sha256": "86179783532aecc2390bf75fc81d4155fe0c0a32cbf99a0080447d70d92ddfbf", "revision": "NOT_COLLECTED; exact local checkpoint/Tokenizer file hashes"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float16", "enforce_eager": true, "input": "Unmodified openai_chat_completion_with_reasoning_streaming.py; all original requests and parser/history semantics", "max_model_len": 4096, "max_new_tokens": 2048, "reasoning_parser": "qwen3", "seed": 7, "temperature": 0.0, "tensor_parallel_size": 1, "tool_call_parser": "hermes"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual checkpoint/dtype/public service config/GPU and original sources. Second-turn generated histories differ and are not same-input arithmetic comparisons.", "run_id": "r152_native_reasoning_originals_and_numeric"}; {"policy": "Existing descriptiveL2; no bitwise or uniform numerical threshold"} | 98dff2a / 2e46cfc / 5f016ef | ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."] |
| `example:examples/reasoning/openai_responses_client.py` | {"models": [{"checkpoint": "Qwen3-8B", "file_manifest_artifact": "private-evidence:support-reasoning-new-pin-b2-r152/MODEL_IDENTITY.json", "file_manifest_sha256": "86179783532aecc2390bf75fc81d4155fe0c0a32cbf99a0080447d70d92ddfbf", "revision": "NOT_COLLECTED; exact local checkpoint/Tokenizer file hashes"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float16", "enforce_eager": true, "input": "Unmodified openai_responses_client.py; all original requests and parser/history semantics", "max_model_len": 4096, "max_new_tokens": 2048, "reasoning_parser": "qwen3", "seed": 7, "temperature": 0.0, "tensor_parallel_size": 1, "tool_call_parser": "hermes"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual checkpoint/dtype/public service config/GPU and original sources. Second-turn generated histories differ and are not same-input arithmetic comparisons.", "run_id": "r152_native_reasoning_originals_and_numeric"}; {"policy": "Existing descriptiveL2; no bitwise or uniform numerical threshold"} | 98dff2a / 2e46cfc / 5f016ef | ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py` / cuda | reason: Complete all four unchanged official sources/nine original requests and existing ten conditions; preserve old-baseline evidence and private harness errors; target_level: L1; command: python &lt;private-controller> jittor jittor_02; all original Reasoning clients; independent128sample identified separately; reference_command: python &lt;independent-private-controller> native native_03; all original Reasoning clients and independent128sample | Verified (previous baseline: Verified); ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."]; Complete declared Qwen3-8B FP16 TP1 eager Reasoning workflow; full Raw/Processed Logits NOT_COLLECTED |
| `example:examples/reasoning/openai_chat_completion_with_reasoning.py` / cuda | reason: Complete all four unchanged official sources/nine original requests and existing ten conditions; preserve old-baseline evidence and private harness errors; target_level: L2; command: python &lt;private-controller> jittor jittor_02; all original Reasoning clients; independent128sample identified separately; reference_command: python &lt;independent-private-controller> native native_03; all original Reasoning clients and independent128sample | Verified (previous baseline: Verified); ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."]; Complete declared Qwen3-8B FP16 TP1 eager Reasoning workflow; full Raw/Processed Logits NOT_COLLECTED |
| `example:examples/reasoning/openai_chat_completion_with_reasoning_streaming.py` / cuda | reason: Complete all four unchanged official sources/nine original requests and existing ten conditions; preserve old-baseline evidence and private harness errors; target_level: L2; command: python &lt;private-controller> jittor jittor_02; all original Reasoning clients; independent128sample identified separately; reference_command: python &lt;independent-private-controller> native native_03; all original Reasoning clients and independent128sample | Verified (previous baseline: Verified); ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."]; Complete declared Qwen3-8B FP16 TP1 eager Reasoning workflow; full Raw/Processed Logits NOT_COLLECTED |
| `example:examples/reasoning/openai_responses_client.py` / cuda | reason: Complete all four unchanged official sources/nine original requests and existing ten conditions; preserve old-baseline evidence and private harness errors; target_level: L1; command: python &lt;private-controller> jittor jittor_02; all original Reasoning clients; independent128sample identified separately; reference_command: python &lt;independent-private-controller> native native_03; all original Reasoning clients and independent128sample | Verified (previous baseline: Verified); ["Only the declared actual Qwen3-8B FP16 TP1 eager/TRITON configuration with qwen3 reasoning and Hermes tool parsers. Other models/dtypes/default compilation/parallel layouts/performance and reasoning quality are unverified. All nine original requests use a transparent public2048 service cap; older Tool/Responses1024 records remain historical.", "Original accepted RequestOutput Token IDs, prompt IDs, complete text, finish events and exact SDK ID mappings retained privately. Chat and Responses initial outputs differ; generated second-turn histories differ, so those second turns are output-only comparisons, not same-input arithmetic evidence.", "Descriptive numerical scope is a separately labeled matched128-token greedy first-question API sample with selected and common Top2 Logprobs. Internal Logprob tensor dtype, full Raw/Processed Logits, later intermediates and KV bytes NOT_COLLECTED. No numerical threshold or bitwise claim.", "Native actual HTTP bodies NOT_COLLECTED; request semantics are explicitly source-derived from unchanged original clients and actual SDK results, supported by accepted IDs/prompt IDs and server HTTP200 logs. Jittor prepared HTTP JSON is captured. No reconstructed Native body is represented as a transport capture.", "Private optional Native Raw observer assumed a V1 interface and failed before an effective original request; Core cleanup exit-15 is preserved. A separate Jittor client-probe typo failed before originalChat POST; its later independent128-token sample and real server/Core exit0 remain valid. Both are HARNESS errors, not product FAIL, and are not hidden or promoted to official-client PASS.", "Intentional SIGINT shutdown emits async EngineDeadError diagnostics after completed requests. Actual API and held EngineCore Process waits exit0; no inference HTTP500. Full original diagnostic text stays private.", "Tools validate function name and JSON arguments in auto/named and stream/nonstream modes; original client does not invoke an external weather service. Responses reasoning items may contain only a newline: protocol transport, not reasoning-quality acceptance.", "Official clients remain byte-identical. Successful tests retain actual5f016ef/Framework2e identities; old0a23 evidence and failed private attempts are not relabeled."]; Complete declared Qwen3-8B FP16 TP1 eager Reasoning workflow; full Raw/Processed Logits NOT_COLLECTED |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-lora"></a>

## LoRA inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-generate-multimodal"></a>

## Multimodal generation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 8 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — r136 jittor encoder decoder multimodal whisper tiny](#execution-r136-jittor-encoder-decoder-multimodal-whisper-tiny)<br>[Jittor — r156 jittor multimodal multi](#execution-r156-jittor-multimodal-multi)<br>[Jittor — r156 jittor multimodal single](#execution-r156-jittor-multimodal-single)<br>[Jittor — r163 jittor multimodal online skip profile](#execution-r163-jittor-multimodal-online-skip-profile) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/generate/multimodal/audio_language_offline.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["Default Ultravox checkpoint and other dedicated audio architecture checkpoints absent. Whisper branch hardcodes turbo; --model only applies to funaudiochat. Local tiny alternative would require declared replacement and has actual2e R136 initialization failure, not a source-specific executed failure.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."] |
| `example:examples/generate/multimodal/encoder_decoder_multimodal_offline.py` | {"models": [{"checkpoint": "openai/whisper-tiny", "weight_sha256": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"}], "parameters": {"dtype": "float16", "enforce_eager": true, "input": "Original implicit/explicit two audio requests; Jittor stopped in initialization", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Native PyTorch-vLLM", "run_id": "r136_native_encoder_decoder_multimodal_whisper_tiny"}; Not recorded | 98dff2a / 2e46cfc / 2d00407 | ["Official whisper branch with explicitly declared local Whisper-tiny family checkpoint replacing hardcoded turbo; FP16 TP1 eager TRITON_ATTN seed7 KV256MiB, original2audio/prompt structures and greedy64-token cap preserved. Not original turbo/default compilation/FireRedASR acceptance.", "Actual public2e/2d004 Native2requests50/64Tokens owner/Core0; Jittor0requests owner/Core1 after weight load: public Conv1d requires (N,C,L).", "No paired Jittor output/L2/final fallback/input shape/in-worker Core hash; no new3c338 run. Original turbo/FireRed models absent."] |
| `example:examples/generate/multimodal/mistral-small_offline.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["Mistral-Small-3.1-24B-Instruct-2503 absent; simple/advanced and HF/Mistral tokenizer/load formats not covered by Qwen3VL.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."] |
| `example:examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py` | {"models": [{"checkpoint": "Qwen/Qwen3-VL-2B-Instruct", "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}], "parameters": {"VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "bfloat16", "enforce_eager": true, "input": "Unmodified official single-image URL/base64 requests,4176 inputTokens each,max32/source-model sampling", "kv_cache_memory_bytes": 536870912, "max_model_len": 4600, "max_num_batched_tokens": 4600, "max_num_seqs": 1, "seed": 7, "skip_mm_profiling": true, "tensor_parallel_size": 1, "vision_attention_backend": "TORCH_SDPA"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same original bytes/inputTokens,model/tokenizer,BF16,seed,sampling,officialskipprofileandphysicalCUDAdevice; completeoutputandfirstRawdifferencesretained", "run_id": "r163_native_multimodal_online_skip_profile"}; {"policy": "Existing descriptive L2; no new bitwise/numerical threshold"} | 98dff2a / 2e46cfc / cd26b8a | ["Declared Qwen3-VL-2B-Instruct replacement, BF16 TP1 eager/TRITON_ATTN and TORCH_SDPA vision; exact original URL/base64 bytes,4176 inputTokens,max32/source-model sampling retained. DefaultLlava,otherchattypes,optional absentlocalfile,otherdtypes/defaultcompilation unverified.", "Official skip-mm-profiling disables startup dummy visual memory profiling only. Actual two requests execute CUDA vision encoding and in-place embedding merge. OldR156 profiling/guard failures remain immutable; this is a distinct config/source/GPU pair, not a corrected label or proof of a unique memory root cause.", "Exactly two complete first-generated-position Raw returns, BF16 compute_logits storedFP32,151936 values each. Full inputTokens/positions/actual acceptedrequest mapping/row/stage/dtype verified. LaterRaw/ProcessedLogits/Logprobs/KV/fullvisualvalues NOT_COLLECTED.", "Complete generatedToken/text differences,firstdivergence,nearzero relativeerrors,nonfinite andfinishreasons retained without new thresholds or universal bitwise/quality/performance claim.", "The shared Native Python original SDK client is a protocol consumer, not a Jittor-client compatibility claim. HTTP wire payload is not separately captured; source inputs,imagebytes,SDKresponses,acceptedengineTokens and matchedmodelinputs are retained.", "All original32Token requests complete; length is a legitimate cap termination,not a natural-stop claim. Raw sampling defaults are preserved,not forced greedy.", "Whole Multimodal remainsPARTIAL: five other official source members still have dedicatedmodel/audio prerequisites; completed single/multi/online visual configurations do not prove missingarchitectures."] |
| `example:examples/generate/multimodal/qwen2_5_omni/only_thinker.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["Qwen2.5-Omni-7B absent; mixed_modalities/use_audio_in_video/multi_audios/multi_images not run. Qwen3VL cannot substitute Omni architecture.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."] |
| `example:examples/generate/multimodal/qwen3_omni/only_thinker.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["Qwen3-Omni-30B-A3B-Instruct absent; all4 original query types not run. Local text Qwen3-30B-A3B FP8 is not Omni.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."] |
| `example:examples/generate/multimodal/vision_language_multi_image_offline.py` | {"models": [{"checkpoint": "Qwen/Qwen3-VL-2B-Instruct", "manifest": {"artifact": "private-evidence:support-multimodal-new-pin-b2-r156/MODEL_ASSET_IDENTITY.json", "sha256": "139209d0ed72e2db0624a290be3ab0462657c5c27c93666faee4e2bc535dcd24"}, "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}], "parameters": {"VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float16", "enforce_eager": true, "input": "Unmodified vision_language_multi_image_offline.py selected original multi inputs; exact source/image/token identities retained", "max_model_len": 4096, "sampling": {"max_tokens": 256, "source": "unchanged original", "temperature": 0.0}, "seed": 7, "tensor_parallel_size": 1, "vision_attention_backend": "TORCH_SDPA"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual checkpoint/image bytes/prompts/model dtype/execution settings; original sampling retained. Complete Token and numerical differences recorded.", "run_id": "r156_native_multimodal_multi"}; {"policy": "Existing descriptive L2, no bitwise or uniform threshold"} | 98dff2a / 2e46cfc / 3c338dd | ["Declared Qwen3-VL-2B-Instruct substitutes for original single4B/multiQwen2.5-VL3B/onlineLlava defaults. FP16 offline, BF16 online, TP1 eager/TRITON_ATTN and TORCH_SDPA vision only; original images/questions/caps preserved. Other architectures, default compilation and performance unverified.", "Six other source members remain blocked or not run with explicit model/Framework prerequisites. Two visual source successes do not make whole Multimodal PASS.", "Three complete paired first-prefill compute_logits returns of151936 values each; actual FP16 storedfloat32; two Native-only BF16 online vectors are not paired L2, matched original image bytes/promptIDs/logicalpositions/row/stage/dtype. Later Raw/Processed/Logprobs/KV/internalMRoPE/full visual tensors NOT_COLLECTED.", "Large actual numerical errors, near-zero relative-error outliers, complete generated Token differences and first divergence retained. No bitwise, universal numerical threshold or image-quality equivalence claim.", "Current full parameter dtype sets are FP16 offline or BF16 online on both sides. Historical mixed LayerNorm dtype is not inferred. Single/multi-generate all_jittor_vars per-parameter field NOT_COLLECTED; public frontend guard and real Jittor CUDA kernels separately verified.", "Native online original controller mishandled empty health body. Same existing service completed original URL/base64 once through Host recovery; actual client exit0, API kernel exit_status0 and held Core wait0. Original controller error preserved, no model reload or original-request repeat.", "Jittor online01 private10GiB resource guard interrupted initialization: actualCore1, zero official requests, final fallback NOT_COLLECTED. Online02 identical model/config became ready then guard terminated at20848MiB/free115MiB, before official inference; Core-15 and client1 retained. Guard interruption is not a model product FAIL.", "Original single64/online32 caps intentionally permit finish_reason=length. Online source uses model/source sampling defaults, not forced greedy. Optional absent local image branch skipped by original client; not claimed.", "Online shared Native Python original client against distinct CUDA services; direct Jittor Python client and wire HTTP transport payload not claimed. Actual SDK IDs, accepted engine Token IDs, actual vision computation and merge storage verified.", "Whisper-tiny encoder-decoder actual prior2e failure retains actual2d004 source, not relabeled as3c338. Weight load succeeded then public Conv1d profile failed before requests; no paired L2/final fallback claimed."] |
| `example:examples/generate/multimodal/vision_language_offline.py` | {"models": [{"checkpoint": "Qwen/Qwen3-VL-2B-Instruct", "manifest": {"artifact": "private-evidence:support-multimodal-new-pin-b2-r156/MODEL_ASSET_IDENTITY.json", "sha256": "139209d0ed72e2db0624a290be3ab0462657c5c27c93666faee4e2bc535dcd24"}, "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}], "parameters": {"VLLM_USE_FLASHINFER_SAMPLER": 0, "attention_backend": "TRITON_ATTN", "dtype": "float16", "enforce_eager": true, "input": "Unmodified vision_language_offline.py selected original single inputs; exact source/image/token identities retained", "max_model_len": 4096, "sampling": {"max_tokens": 64, "source": "unchanged original", "temperature": 0.2}, "seed": 7, "tensor_parallel_size": 1, "vision_attention_backend": "TORCH_SDPA"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same actual checkpoint/image bytes/prompts/model dtype/execution settings; original sampling retained. Complete Token and numerical differences recorded.", "run_id": "r156_native_multimodal_single"}; {"policy": "Existing descriptive L2, no bitwise or uniform threshold"} | 98dff2a / 2e46cfc / 3c338dd | ["Declared Qwen3-VL-2B-Instruct substitutes for original single4B/multiQwen2.5-VL3B/onlineLlava defaults. FP16 offline, BF16 online, TP1 eager/TRITON_ATTN and TORCH_SDPA vision only; original images/questions/caps preserved. Other architectures, default compilation and performance unverified.", "Six other source members remain blocked or not run with explicit model/Framework prerequisites. Two visual source successes do not make whole Multimodal PASS.", "Three complete paired first-prefill compute_logits returns of151936 values each; actual FP16 storedfloat32; two Native-only BF16 online vectors are not paired L2, matched original image bytes/promptIDs/logicalpositions/row/stage/dtype. Later Raw/Processed/Logprobs/KV/internalMRoPE/full visual tensors NOT_COLLECTED.", "Large actual numerical errors, near-zero relative-error outliers, complete generated Token differences and first divergence retained. No bitwise, universal numerical threshold or image-quality equivalence claim.", "Current full parameter dtype sets are FP16 offline or BF16 online on both sides. Historical mixed LayerNorm dtype is not inferred. Single/multi-generate all_jittor_vars per-parameter field NOT_COLLECTED; public frontend guard and real Jittor CUDA kernels separately verified.", "Native online original controller mishandled empty health body. Same existing service completed original URL/base64 once through Host recovery; actual client exit0, API kernel exit_status0 and held Core wait0. Original controller error preserved, no model reload or original-request repeat.", "Jittor online01 private10GiB resource guard interrupted initialization: actualCore1, zero official requests, final fallback NOT_COLLECTED. Online02 identical model/config became ready then guard terminated at20848MiB/free115MiB, before official inference; Core-15 and client1 retained. Guard interruption is not a model product FAIL.", "Original single64/online32 caps intentionally permit finish_reason=length. Online source uses model/source sampling defaults, not forced greedy. Optional absent local image branch skipped by original client; not claimed.", "Online shared Native Python original client against distinct CUDA services; direct Jittor Python client and wire HTTP transport payload not claimed. Actual SDK IDs, accepted engine Token IDs, actual vision computation and merge storage verified.", "Whisper-tiny encoder-decoder actual prior2e failure retains actual2d004 source, not relabeled as3c338. Weight load succeeded then public Conv1d profile failed before requests; no paired L2/final fallback claimed."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/generate/multimodal/audio_language_offline.py` / cuda | — | Blocked; ["Default Ultravox checkpoint and other dedicated audio architecture checkpoints absent. Whisper branch hardcodes turbo; --model only applies to funaudiochat. Local tiny alternative would require declared replacement and has actual2e R136 initialization failure, not a source-specific executed failure.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."]; BLOCKED_MODEL_OR_KNOWN_WHISPER_PREREQUISITE / A real audio-capable checkpoint for selected official branch (e.g. Ultravox, Qwen2-Audio/Qwen-Omni/Whisper). / Whisper-tiny checkpoint exists; public Framework unbatched Conv1d encoder initialization failure already independently recorded in R77. Audio original not run here; source-specific failure not fabricated. / support-speech-openai-b-r77/SPEECH_FAILURE_AUDIT.json |
| `example:examples/generate/multimodal/encoder_decoder_multimodal_offline.py` / cuda | — | Blocked; ["Official whisper branch with explicitly declared local Whisper-tiny family checkpoint replacing hardcoded turbo; FP16 TP1 eager TRITON_ATTN seed7 KV256MiB, original2audio/prompt structures and greedy64-token cap preserved. Not original turbo/default compilation/FireRedASR acceptance.", "Actual public2e/2d004 Native2requests50/64Tokens owner/Core0; Jittor0requests owner/Core1 after weight load: public Conv1d requires (N,C,L).", "No paired Jittor output/L2/final fallback/input shape/in-worker Core hash; no new3c338 run. Original turbo/FireRed models absent."]; BLOCKED_FRAMEWORK_CONV1D; actual older Adapter2d004 with same public2e pin; not fabricated latestHEAD execution |
| `example:examples/generate/multimodal/mistral-small_offline.py` / cuda | — | Blocked; ["Mistral-Small-3.1-24B-Instruct-2503 absent; simple/advanced and HF/Mistral tokenizer/load formats not covered by Qwen3VL.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."]; BLOCKED_MISSING_SPECIALIZED_MODEL / mistralai/Mistral-Small-3.1-24B-Instruct-2503; simple+advanced and HF/Mistral formats need this architecture and weights. / No such checkpoint in inventoried roots; existing Qwen-VL cannot validate Mistral tokenizer/config/load formats. Original TP2 24B FP16 resource demand also exceeds available per-GPU headroom. |
| `example:examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py` / cuda | reason: Complete original singleimageclient in declaredBF16configurationusingofficialstartupskipprofile; fiveotherofficialsources remainblocked,wholegroupPARTIAL; target_level: L2; command: Unchanged official single-image client against Qwen3VL2B BF16 TP1 eager/TRITON/TORCH_SDPA service with official --skip-mm-profiling; private exact command retained; reference_command: Same original client/model/inputs/configuration on independentNativeCUDAservice | Verified (previous baseline: Verified); ["Declared Qwen3-VL-2B-Instruct replacement, BF16 TP1 eager/TRITON_ATTN and TORCH_SDPA vision; exact original URL/base64 bytes,4176 inputTokens,max32/source-model sampling retained. DefaultLlava,otherchattypes,optional absentlocalfile,otherdtypes/defaultcompilation unverified.", "Official skip-mm-profiling disables startup dummy visual memory profiling only. Actual two requests execute CUDA vision encoding and in-place embedding merge. OldR156 profiling/guard failures remain immutable; this is a distinct config/source/GPU pair, not a corrected label or proof of a unique memory root cause.", "Exactly two complete first-generated-position Raw returns, BF16 compute_logits storedFP32,151936 values each. Full inputTokens/positions/actual acceptedrequest mapping/row/stage/dtype verified. LaterRaw/ProcessedLogits/Logprobs/KV/fullvisualvalues NOT_COLLECTED.", "Complete generatedToken/text differences,firstdivergence,nearzero relativeerrors,nonfinite andfinishreasons retained without new thresholds or universal bitwise/quality/performance claim.", "The shared Native Python original SDK client is a protocol consumer, not a Jittor-client compatibility claim. HTTP wire payload is not separately captured; source inputs,imagebytes,SDKresponses,acceptedengineTokens and matchedmodelinputs are retained.", "All original32Token requests complete; length is a legitimate cap termination,not a natural-stop claim. Raw sampling defaults are preserved,not forced greedy.", "Whole Multimodal remainsPARTIAL: five other official source members still have dedicatedmodel/audio prerequisites; completed single/multi/online visual configurations do not prove missingarchitectures."]; Only declared original single-image URL/base64 workflow; not entireMultimodal |
| `example:examples/generate/multimodal/qwen2_5_omni/only_thinker.py` / cuda | — | Blocked; ["Qwen2.5-Omni-7B absent; mixed_modalities/use_audio_in_video/multi_audios/multi_images not run. Qwen3VL cannot substitute Omni architecture.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."]; BLOCKED_MISSING_SPECIALIZED_MODEL / Qwen/Qwen2.5-Omni-7B, four original query types (mixed,video-audio,multi-audio,multi-image). / No Omni/audio-capable checkpoint in inventoried roots. Qwen3-VL image/text model cannot substitute for auditory/mixed capabilities. |
| `example:examples/generate/multimodal/qwen3_omni/only_thinker.py` / cuda | — | Blocked; ["Qwen3-Omni-30B-A3B-Instruct absent; all4 original query types not run. Local text Qwen3-30B-A3B FP8 is not Omni.", "Source-specific actual model execution NOT_RUN. Qwen3VL image/text cannot validate the missing architecture. Whole Multimodal remains PARTIAL."]; BLOCKED_MISSING_SPECIALIZED_MODEL / Qwen/Qwen3-Omni-30B-A3B-Instruct or genuinely compatible Omni checkpoint; four original query types. / No Omni checkpoint in inventoried roots. Local Qwen3-30B-A3B-FP8 is text-only Qwen3Moe, not an Omni model. |
| `example:examples/generate/multimodal/vision_language_multi_image_offline.py` / cuda | reason: Complete selected original source workflow on actual public2e; six other source members remain blocked, whole groupPARTIAL; target_level: L2; command: Unchanged official source with declared external Qwen3VL2B float16 TP1 eager configuration; private commands retained; reference_command: Same actual source/configuration/inputs on independent Native environment | Verified (previous baseline: Verified); ["Declared Qwen3-VL-2B-Instruct substitutes for original single4B/multiQwen2.5-VL3B/onlineLlava defaults. FP16 offline, BF16 online, TP1 eager/TRITON_ATTN and TORCH_SDPA vision only; original images/questions/caps preserved. Other architectures, default compilation and performance unverified.", "Six other source members remain blocked or not run with explicit model/Framework prerequisites. Two visual source successes do not make whole Multimodal PASS.", "Three complete paired first-prefill compute_logits returns of151936 values each; actual FP16 storedfloat32; two Native-only BF16 online vectors are not paired L2, matched original image bytes/promptIDs/logicalpositions/row/stage/dtype. Later Raw/Processed/Logprobs/KV/internalMRoPE/full visual tensors NOT_COLLECTED.", "Large actual numerical errors, near-zero relative-error outliers, complete generated Token differences and first divergence retained. No bitwise, universal numerical threshold or image-quality equivalence claim.", "Current full parameter dtype sets are FP16 offline or BF16 online on both sides. Historical mixed LayerNorm dtype is not inferred. Single/multi-generate all_jittor_vars per-parameter field NOT_COLLECTED; public frontend guard and real Jittor CUDA kernels separately verified.", "Native online original controller mishandled empty health body. Same existing service completed original URL/base64 once through Host recovery; actual client exit0, API kernel exit_status0 and held Core wait0. Original controller error preserved, no model reload or original-request repeat.", "Jittor online01 private10GiB resource guard interrupted initialization: actualCore1, zero official requests, final fallback NOT_COLLECTED. Online02 identical model/config became ready then guard terminated at20848MiB/free115MiB, before official inference; Core-15 and client1 retained. Guard interruption is not a model product FAIL.", "Original single64/online32 caps intentionally permit finish_reason=length. Online source uses model/source sampling defaults, not forced greedy. Optional absent local image branch skipped by original client; not claimed.", "Online shared Native Python original client against distinct CUDA services; direct Jittor Python client and wire HTTP transport payload not claimed. Actual SDK IDs, accepted engine Token IDs, actual vision computation and merge storage verified.", "Whisper-tiny encoder-decoder actual prior2e failure retains actual2d004 source, not relabeled as3c338. Weight load succeeded then public Conv1d profile failed before requests; no paired L2/final fallback claimed."]; Only declared multi representative, not entire Multimodal group |
| `example:examples/generate/multimodal/vision_language_offline.py` / cuda | reason: Complete selected original source workflow on actual public2e; six other source members remain blocked, whole groupPARTIAL; target_level: L2; command: Unchanged official source with declared external Qwen3VL2B float16 TP1 eager configuration; private commands retained; reference_command: Same actual source/configuration/inputs on independent Native environment | Verified (previous baseline: Verified); ["Declared Qwen3-VL-2B-Instruct substitutes for original single4B/multiQwen2.5-VL3B/onlineLlava defaults. FP16 offline, BF16 online, TP1 eager/TRITON_ATTN and TORCH_SDPA vision only; original images/questions/caps preserved. Other architectures, default compilation and performance unverified.", "Six other source members remain blocked or not run with explicit model/Framework prerequisites. Two visual source successes do not make whole Multimodal PASS.", "Three complete paired first-prefill compute_logits returns of151936 values each; actual FP16 storedfloat32; two Native-only BF16 online vectors are not paired L2, matched original image bytes/promptIDs/logicalpositions/row/stage/dtype. Later Raw/Processed/Logprobs/KV/internalMRoPE/full visual tensors NOT_COLLECTED.", "Large actual numerical errors, near-zero relative-error outliers, complete generated Token differences and first divergence retained. No bitwise, universal numerical threshold or image-quality equivalence claim.", "Current full parameter dtype sets are FP16 offline or BF16 online on both sides. Historical mixed LayerNorm dtype is not inferred. Single/multi-generate all_jittor_vars per-parameter field NOT_COLLECTED; public frontend guard and real Jittor CUDA kernels separately verified.", "Native online original controller mishandled empty health body. Same existing service completed original URL/base64 once through Host recovery; actual client exit0, API kernel exit_status0 and held Core wait0. Original controller error preserved, no model reload or original-request repeat.", "Jittor online01 private10GiB resource guard interrupted initialization: actualCore1, zero official requests, final fallback NOT_COLLECTED. Online02 identical model/config became ready then guard terminated at20848MiB/free115MiB, before official inference; Core-15 and client1 retained. Guard interruption is not a model product FAIL.", "Original single64/online32 caps intentionally permit finish_reason=length. Online source uses model/source sampling defaults, not forced greedy. Optional absent local image branch skipped by original client; not claimed.", "Online shared Native Python original client against distinct CUDA services; direct Jittor Python client and wire HTTP transport payload not claimed. Actual SDK IDs, accepted engine Token IDs, actual vision computation and merge storage verified.", "Whisper-tiny encoder-decoder actual prior2e failure retains actual2d004 source, not relabeled as3c338. Weight load succeeded then public Conv1d profile failed before requests; no paired L2/final fallback claimed."]; Only declared single representative, not entire Multimodal group |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-embed"></a>

## Text embeddings

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 4 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — b r176 jittor e5 online base64](#execution-b-r176-jittor-e5-online-base64)<br>[Jittor — b r176 jittor e5 online bytes](#execution-b-r176-jittor-e5-online-bytes)<br>[Jittor — b r176 jittor e5 online sdk](#execution-b-r176-jittor-e5-online-sdk)<br>[Jittor — r173 jittor e5 v1 official](#execution-r173-jittor-e5-v1-official) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/basic/offline_inference/embed.py` | {"models": [{"checkpoint": "intfloat/e5-small-v2", "file_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}], "parameters": {"async_scheduling": false, "attention_backend": "TRITON_ATTN", "convert_type": "none", "dtype": "float32", "enable_prefix_caching": false, "enforce_eager": true, "gpu_memory_utilization": 0.25, "input": "Four unchanged official text prompts; complete MEAN-pooled normalized4x384 final embedding vectors; no generation or token sampling", "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 4, "model": "intfloat/e5-small-v2", "model_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "pooling": "sentence-transformers MEAN then activation/normalization; full dimension384", "prompts": ["Hello, my name is", "The president of the United States is", "The capital of France is", "The future of AI is"], "runner": "pooling", "seed": 7, "tp": 1, "use_v2_model_runner": false, "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}} | {"backend": "Independent Native PyTorch-vLLM0.29", "comparison": "Frozen actual c12 Native same original source, checkpoint/tokenizer/FP32/V1/config/prompts/GPU; full4x384 vectors", "run_id": "r166_native_e5_v1_official"}; {"l2": "Descriptive full-output L2; no threshold or bitwise promise"} | 98dff2a / 2e46cfc / d44a631 | ["Only the declared local E5-small-v2 FP32 TP1 eager V1 TRITON configuration, not default E5/V2 or the entire seven-source Embedding group.", "Descriptive full normalized 4x384 output-vector comparison; no numerical threshold or bitwise/quality/performance claim.", "Current online followup: SDK original passed, base64 original failed at FP8 after9 combinations, bytes original failed on metadata serialization; three Jina/Matryoshka workflows still lack dedicated checkpoint. Offline actual run remains unchanged.", "Actual Native c12, historical Jittor c12 initialization failure, and current Jittor d44a identities remain distinct. Native does not load adapter; source/checkpoint/tokenizer/config/GPU/input equality and parent impact review permit frozen Native reuse."] |
| `example:examples/pooling/embed/embedding_requests_base64_online.py` | {"models": [{"checkpoint": "intfloat/e5-small-v2", "file_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}], "parameters": {"async_scheduling": false, "attention_backend": "TRITON_ATTN", "comparison_framework_pin": "2e46cfc373953940817450afa7354f696419bef2", "consumer": "Common Native PyTorch CPU official client for both CUDA model services", "convert_type": "none", "dtype": "float32", "enable_prefix_caching": false, "encoding_scope": "base64;5serialization dtypes x3endianness", "enforce_eager": true, "gpu_memory_utilization": 0.25, "input": "15 original embedding requests with two unchanged texts each; complete384D final output vectors or exact first-error response", "input_count": 2, "input_texts": ["The best thing about vLLM is that it supports many different models", "The best thing about vLLM is that it supports many different models"], "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 4, "model": "intfloat/e5-small-v2", "model_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "model_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "official_source": "examples/pooling/embed/embedding_requests_base64_online.py", "pooling": "sentence-transformers MEAN then activation/normalization; full dimension384", "runner": "pooling", "seed": 7, "tp": 1, "transport": "OpenAI-compatible HTTP embedding API", "use_v2_model_runner": false, "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}} | Independent Native PyTorch-vLLM same E5 checkpoint/config/official client; all successful complete vectors compared; {"policy": "Descriptive Max/Mean/P99/RMSE relative error and nonfinite; no new threshold or bitwise requirement"} | 98dff2a / 2e46cfc / 5768e9c | ["Selected E5-small-v2 FP32 TP1 eager V1 configuration; defaultV2 and other architectures not covered.", "Three other Jina-v3/Matryoshka originals lack dedicated model; no E5 substitution for those workflows.", "Common Native CPU official protocol clients used against each CUDA backend; Jittor-native client Python compatibility not claimed.", "SDK wire/header transport not collected; full returned SDK vectors and original kwargs captured.", "Original Jittor client exits1 after9 successful float32/float16/bfloat16-endian combinations. First fp8_e4m3/native request returns501 because public Jittor FP8 dtype is metadata-only. Remaining5 original requests NOT_RUN; no loop skipping.", "L2 covers only9 successful2x384 responses; full original source L1 FAIL, not PASS."] |
| `example:examples/pooling/embed/embedding_requests_bytes_online.py` | {"models": [{"checkpoint": "intfloat/e5-small-v2", "file_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}], "parameters": {"async_scheduling": false, "attention_backend": "TRITON_ATTN", "comparison_framework_pin": "2e46cfc373953940817450afa7354f696419bef2", "consumer": "Common Native PyTorch CPU official client for both CUDA model services", "convert_type": "none", "dtype": "float32", "enable_prefix_caching": false, "encoding_scope": "bytes and bytes_only;2formats x5serialization dtypes x3endianness", "enforce_eager": true, "gpu_memory_utilization": 0.25, "input": "30 original embedding requests with two unchanged texts each; complete384D final output vectors or exact first-error response", "input_count": 2, "input_texts": ["The best thing about vLLM is that it supports many different models", "The best thing about vLLM is that it supports many different models"], "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 4, "model": "intfloat/e5-small-v2", "model_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "model_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "official_source": "examples/pooling/embed/embedding_requests_bytes_online.py", "pooling": "sentence-transformers MEAN then activation/normalization; full dimension384", "runner": "pooling", "seed": 7, "tp": 1, "transport": "OpenAI-compatible HTTP embedding API", "use_v2_model_runner": false, "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}} | Independent Native PyTorch-vLLM same E5 checkpoint/config/official client; all successful complete vectors compared; {"policy": "Descriptive Max/Mean/P99/RMSE relative error and nonfinite; no new threshold or bitwise requirement"} | 98dff2a / 2e46cfc / 5768e9c | ["Selected E5-small-v2 FP32 TP1 eager V1 configuration; defaultV2 and other architectures not covered.", "Three other Jina-v3/Matryoshka originals lack dedicated model; no E5 substitution for those workflows.", "Common Native CPU official protocol clients used against each CUDA backend; Jittor-native client Python compatibility not claimed.", "SDK wire/header transport not collected; full returned SDK vectors and original kwargs captured.", "Original Jittor client exits1 on first float32/native bytes request HTTP400: NanoVector is not JSON serializable. No returned vectors; remaining29 original requests including bytes_only NOT_RUN. Native all30 passed.", "Likely vLLM pooling metadata shape normalization boundary; no Framework/global shape change or fix claimed."] |
| `example:examples/pooling/embed/openai_embedding_client.py` | {"models": [{"checkpoint": "intfloat/e5-small-v2", "file_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}], "parameters": {"async_scheduling": false, "attention_backend": "TRITON_ATTN", "comparison_framework_pin": "2e46cfc373953940817450afa7354f696419bef2", "consumer": "Common Native PyTorch CPU official client for both CUDA model services", "convert_type": "none", "dtype": "float32", "enable_prefix_caching": false, "encoding_scope": "Original SDK returned vectors; HTTP bytes not collected", "enforce_eager": true, "gpu_memory_utilization": 0.25, "input": "1 original embedding requests with two unchanged texts each; complete384D final output vectors or exact first-error response", "input_count": 2, "input_texts": ["Hello my name is", "The best thing about vLLM is that it supports many different models"], "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 4, "model": "intfloat/e5-small-v2", "model_manifest": {"artifact": "private-evidence:support-embedding-v1-new-pin-b2-r166/MODEL_IDENTITY.json", "sha256": "8a0a097b30a84aa7a6234dbb462877c6320f7bc705cd40059bf167f4cd1cfe36"}, "model_revision": "ffb93f3bd4047442299a41ebb6fa998a38507c52", "official_source": "examples/pooling/embed/openai_embedding_client.py", "pooling": "sentence-transformers MEAN then activation/normalization; full dimension384", "runner": "pooling", "seed": 7, "tp": 1, "transport": "OpenAI-compatible HTTP embedding API", "use_v2_model_runner": false, "weight_sha256": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1"}} | Independent Native PyTorch-vLLM same E5 checkpoint/config/official client; all successful complete vectors compared; {"policy": "Descriptive Max/Mean/P99/RMSE relative error and nonfinite; no new threshold or bitwise requirement"} | 98dff2a / 2e46cfc / 5768e9c | ["Selected E5-small-v2 FP32 TP1 eager V1 configuration; defaultV2 and other architectures not covered.", "Three other Jina-v3/Matryoshka originals lack dedicated model; no E5 substitution for those workflows.", "Common Native CPU official protocol clients used against each CUDA backend; Jittor-native client Python compatibility not claimed.", "SDK wire/header transport not collected; full returned SDK vectors and original kwargs captured.", "Original SDK models.list dependency and one dual-input embedding request complete;2x384 final vectors fully audited.", "Original case has no required_conditions field; coverage_complete remainsFalse under unchanged validator, no contract clauses invented."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/basic/offline_inference/embed.py` / cuda | reason: New exact candidate resolves selected Bert V1 warmup, original4prompt/embed logic preserved; full outputs independently compared; target_level: L2; command: Byte-preserved official embed.py with declared local E5-small-v2 FP32TP1eagerV1TRITON settings; reference_command: Same original script/model/config/prompts/GPU in frozen independent Native run | Partially verified; ["Only the declared local E5-small-v2 FP32 TP1 eager V1 TRITON configuration, not default E5/V2 or the entire seven-source Embedding group.", "Descriptive full normalized 4x384 output-vector comparison; no numerical threshold or bitwise/quality/performance claim.", "Current online followup: SDK original passed, base64 original failed at FP8 after9 combinations, bytes original failed on metadata serialization; three Jina/Matryoshka workflows still lack dedicated checkpoint. Offline actual run remains unchanged.", "Actual Native c12, historical Jittor c12 initialization failure, and current Jittor d44a identities remain distinct. Native does not load adapter; source/checkpoint/tokenizer/config/GPU/input equality and parent impact review permit frozen Native reuse."]; Only this original source selected E5V1 config; not default V2 or seven-source whole group |
| `example:examples/pooling/embed/embedding_requests_base64_online.py` / cuda | reason: Continue remaining original generic embedding clients after independently merged scoped Bert decode fix; full original loops retained; target_level: L2; command: Byte-preserved examples/pooling/embed/embedding_requests_base64_online.py in common Native CPU client against declared Jittor E5V1 CUDA server; reference_command: Same source/config/input against independent Native CUDA server | Blocked; ["Selected E5-small-v2 FP32 TP1 eager V1 configuration; defaultV2 and other architectures not covered.", "Three other Jina-v3/Matryoshka originals lack dedicated model; no E5 substitution for those workflows.", "Common Native CPU official protocol clients used against each CUDA backend; Jittor-native client Python compatibility not claimed.", "SDK wire/header transport not collected; full returned SDK vectors and original kwargs captured.", "Original Jittor client exits1 after9 successful float32/float16/bfloat16-endian combinations. First fp8_e4m3/native request returns501 because public Jittor FP8 dtype is metadata-only. Remaining5 original requests NOT_RUN; no loop skipping.", "L2 covers only9 successful2x384 responses; full original source L1 FAIL, not PASS."] |
| `example:examples/pooling/embed/embedding_requests_bytes_online.py` / cuda | reason: Continue remaining original generic embedding clients after independently merged scoped Bert decode fix; full original loops retained; target_level: L2; command: Byte-preserved examples/pooling/embed/embedding_requests_bytes_online.py in common Native CPU client against declared Jittor E5V1 CUDA server; reference_command: Same source/config/input against independent Native CUDA server | Blocked; ["Selected E5-small-v2 FP32 TP1 eager V1 configuration; defaultV2 and other architectures not covered.", "Three other Jina-v3/Matryoshka originals lack dedicated model; no E5 substitution for those workflows.", "Common Native CPU official protocol clients used against each CUDA backend; Jittor-native client Python compatibility not claimed.", "SDK wire/header transport not collected; full returned SDK vectors and original kwargs captured.", "Original Jittor client exits1 on first float32/native bytes request HTTP400: NanoVector is not JSON serializable. No returned vectors; remaining29 original requests including bytes_only NOT_RUN. Native all30 passed.", "Likely vLLM pooling metadata shape normalization boundary; no Framework/global shape change or fix claimed."] |
| `example:examples/pooling/embed/openai_embedding_client.py` / cuda | reason: Continue remaining original generic embedding clients after independently merged scoped Bert decode fix; full original loops retained; target_level: L2; command: Byte-preserved examples/pooling/embed/openai_embedding_client.py in common Native CPU client against declared Jittor E5V1 CUDA server; reference_command: Same source/config/input against independent Native CUDA server | Partially verified; ["Selected E5-small-v2 FP32 TP1 eager V1 configuration; defaultV2 and other architectures not covered.", "Three other Jina-v3/Matryoshka originals lack dedicated model; no E5 substitution for those workflows.", "Common Native CPU official protocol clients used against each CUDA backend; Jittor-native client Python compatibility not claimed.", "SDK wire/header transport not collected; full returned SDK vectors and original kwargs captured.", "Original SDK models.list dependency and one dual-input embedding request complete;2x384 final vectors fully audited.", "Original case has no required_conditions field; coverage_complete remainsFalse under unchanged validator, no contract clauses invented."] |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-score"></a>

## Scoring and reranking

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-automatic-prefix-caching"></a>

## Automatic prefix caching

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r158 jittor apc second](#execution-r158-jittor-apc-second)<br>[Jittor — r158 jittor apc table](#execution-r158-jittor-apc-table) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "file_manifest": {"artifact": "private-evidence:support-apc-new-pin-b2-r158/MODEL_IDENTITY.json", "sha256": "f2946eb5197ec80b57178862376b4ffb26817148d0383acf40f5eb4497e299a0"}, "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_enable_prefix_caching": true, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original long-table two full queries,100 outputTokens each", "kv_cache_memory_bytes": 536870912, "max_model_len": 2048, "max_num_batched_tokens": 2048, "max_num_seqs": 1, "sampling_seed": null, "sampling_temperature": 0.0, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Matching model/tokenizer bytes,FP32,GPU,all original prompts/SamplingParams/seed/configuration; actual strictfirstschedulerstep inputs and complete outputs audited", "run_id": "r158_native_apc_table"}; {"policy": "Existing descriptive L2; no uniform threshold, universal bitwise or performance acceptance"} | 98dff2a / 2e46cfc / 3c338dd | ["Declared Qwen3-0.6B FP32 TP1 eager/TRITON_ATTN seed7; same physical CUDA GPU verified privately. Original LongChat13B/OPT125M/default compilation/other dtypes and layouts unverified.", "Both official sources are byte preserved; original prompts, SamplingParams, call order and caps retained. Table2x100Tokens; second4+1+4 requests with original default16-token cap. All finishlength; no natural-stop/answer-quality or performance claim.", "Each original generate first scheduler step actually contains one request. Five complete151936-vocab FP32 rows are paired in total, not every request in each four-output API batch. Later Raw/ProcessedLogits/Logprobs/KV bytes/gradients NOT_COLLECTED.", "Actual complete11 output sequences per backend are equal in this selected execution. All five sampled Raw vectors have Max/Mean/P99/RMSE/relative error0 and nonfinite0; this is descriptive, not a universal bitwise or tolerance claim.", "Table actual1600 cachedTokens and100 reused16-token block IDs verified. Second four cached outputs each report112 cachedTokens; warmup and first cached scheduler request reuse7 actual blocks. Other three cached physical block-ID lists NOT_COLLECTED; real RequestOutput counters and shared logical prefix retained.", "The second original regular constructor omits enable_prefix_caching; current vLLM default isTrue, so both original engines actually enableAPC. Baseline counters[0,112,112,112], warmup0 and cached counters[112,112,112,112] are retained. No cache-disabled baseline or explicitFalse supplemental run claimed.", "Public Core.shutdown(timeout60) occurs after the last completed original generate per engine, before original printing/del/cleanup. Actual owner/Core exits0 retained. Printed timing includes observation/lifecycle overhead and is not speedup evidence.", "Actual model runs retain3c338/Framework2e/Coref998. Target8898 source-impact review is limited to the added cache ABI registration and uses already registered current-candidate FP32 KVwrite-to-Attention fixtures. No historical run identity is rewritten."] |
| `example:examples/features/automatic_prefix_caching/prefix_caching_offline.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "file_manifest": {"artifact": "private-evidence:support-apc-new-pin-b2-r158/MODEL_IDENTITY.json", "sha256": "f2946eb5197ec80b57178862376b4ffb26817148d0383acf40f5eb4497e299a0"}, "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_enable_prefix_caching": true, "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original four shared-prefix prompts: firstengine4,warmup1,cached4,default16 outputTokens", "kv_cache_memory_bytes": 536870912, "max_model_len": 512, "max_num_batched_tokens": 2048, "max_num_seqs": 4, "sampling_seed": null, "sampling_temperature": 0.0, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Matching model/tokenizer bytes,FP32,GPU,all original prompts/SamplingParams/seed/configuration; actual strictfirstschedulerstep inputs and complete outputs audited", "run_id": "r158_native_apc_second"}; {"policy": "Existing descriptive L2; no uniform threshold, universal bitwise or performance acceptance"} | 98dff2a / 2e46cfc / 3c338dd | ["Declared Qwen3-0.6B FP32 TP1 eager/TRITON_ATTN seed7; same physical CUDA GPU verified privately. Original LongChat13B/OPT125M/default compilation/other dtypes and layouts unverified.", "Both official sources are byte preserved; original prompts, SamplingParams, call order and caps retained. Table2x100Tokens; second4+1+4 requests with original default16-token cap. All finishlength; no natural-stop/answer-quality or performance claim.", "Each original generate first scheduler step actually contains one request. Five complete151936-vocab FP32 rows are paired in total, not every request in each four-output API batch. Later Raw/ProcessedLogits/Logprobs/KV bytes/gradients NOT_COLLECTED.", "Actual complete11 output sequences per backend are equal in this selected execution. All five sampled Raw vectors have Max/Mean/P99/RMSE/relative error0 and nonfinite0; this is descriptive, not a universal bitwise or tolerance claim.", "Table actual1600 cachedTokens and100 reused16-token block IDs verified. Second four cached outputs each report112 cachedTokens; warmup and first cached scheduler request reuse7 actual blocks. Other three cached physical block-ID lists NOT_COLLECTED; real RequestOutput counters and shared logical prefix retained.", "The second original regular constructor omits enable_prefix_caching; current vLLM default isTrue, so both original engines actually enableAPC. Baseline counters[0,112,112,112], warmup0 and cached counters[112,112,112,112] are retained. No cache-disabled baseline or explicitFalse supplemental run claimed.", "Public Core.shutdown(timeout60) occurs after the last completed original generate per engine, before original printing/del/cleanup. Actual owner/Core exits0 retained. Printed timing includes observation/lifecycle overhead and is not speedup evidence.", "Actual model runs retain3c338/Framework2e/Coref998. Target8898 source-impact review is limited to the added cache ABI registration and uses already registered current-candidate FP32 KVwrite-to-Attention fixtures. No historical run identity is rewritten."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py` / cuda | reason: Complete original source in explicitly recorded FP32 representative config; both source contracts/all original requests retained; target_level: L2; command: Unchanged official automatic_prefix_caching_offline.py via declared Qwen3-0.6B FP32 TP1 eager controller; exact private commands retained; reference_command: Same unchanged original/configuration/inputs in independent Native CUDA environment | Verified (previous baseline: Verified); ["Declared Qwen3-0.6B FP32 TP1 eager/TRITON_ATTN seed7; same physical CUDA GPU verified privately. Original LongChat13B/OPT125M/default compilation/other dtypes and layouts unverified.", "Both official sources are byte preserved; original prompts, SamplingParams, call order and caps retained. Table2x100Tokens; second4+1+4 requests with original default16-token cap. All finishlength; no natural-stop/answer-quality or performance claim.", "Each original generate first scheduler step actually contains one request. Five complete151936-vocab FP32 rows are paired in total, not every request in each four-output API batch. Later Raw/ProcessedLogits/Logprobs/KV bytes/gradients NOT_COLLECTED.", "Actual complete11 output sequences per backend are equal in this selected execution. All five sampled Raw vectors have Max/Mean/P99/RMSE/relative error0 and nonfinite0; this is descriptive, not a universal bitwise or tolerance claim.", "Table actual1600 cachedTokens and100 reused16-token block IDs verified. Second four cached outputs each report112 cachedTokens; warmup and first cached scheduler request reuse7 actual blocks. Other three cached physical block-ID lists NOT_COLLECTED; real RequestOutput counters and shared logical prefix retained.", "The second original regular constructor omits enable_prefix_caching; current vLLM default isTrue, so both original engines actually enableAPC. Baseline counters[0,112,112,112], warmup0 and cached counters[112,112,112,112] are retained. No cache-disabled baseline or explicitFalse supplemental run claimed.", "Public Core.shutdown(timeout60) occurs after the last completed original generate per engine, before original printing/del/cleanup. Actual owner/Core exits0 retained. Printed timing includes observation/lifecycle overhead and is not speedup evidence.", "Actual model runs retain3c338/Framework2e/Coref998. Target8898 source-impact review is limited to the added cache ABI registration and uses already registered current-candidate FP32 KVwrite-to-Attention fixtures. No historical run identity is rewritten."]; Complete declared table original workflow; no defaultmodel/defaultcompile/speedup claim |
| `example:examples/features/automatic_prefix_caching/prefix_caching_offline.py` / cuda | reason: Complete original source in explicitly recorded FP32 representative config; both source contracts/all original requests retained; target_level: L2; command: Unchanged official prefix_caching_offline.py via declared Qwen3-0.6B FP32 TP1 eager controller; exact private commands retained; reference_command: Same unchanged original/configuration/inputs in independent Native CUDA environment | Verified (previous baseline: Verified); ["Declared Qwen3-0.6B FP32 TP1 eager/TRITON_ATTN seed7; same physical CUDA GPU verified privately. Original LongChat13B/OPT125M/default compilation/other dtypes and layouts unverified.", "Both official sources are byte preserved; original prompts, SamplingParams, call order and caps retained. Table2x100Tokens; second4+1+4 requests with original default16-token cap. All finishlength; no natural-stop/answer-quality or performance claim.", "Each original generate first scheduler step actually contains one request. Five complete151936-vocab FP32 rows are paired in total, not every request in each four-output API batch. Later Raw/ProcessedLogits/Logprobs/KV bytes/gradients NOT_COLLECTED.", "Actual complete11 output sequences per backend are equal in this selected execution. All five sampled Raw vectors have Max/Mean/P99/RMSE/relative error0 and nonfinite0; this is descriptive, not a universal bitwise or tolerance claim.", "Table actual1600 cachedTokens and100 reused16-token block IDs verified. Second four cached outputs each report112 cachedTokens; warmup and first cached scheduler request reuse7 actual blocks. Other three cached physical block-ID lists NOT_COLLECTED; real RequestOutput counters and shared logical prefix retained.", "The second original regular constructor omits enable_prefix_caching; current vLLM default isTrue, so both original engines actually enableAPC. Baseline counters[0,112,112,112], warmup0 and cached counters[112,112,112,112] are retained. No cache-disabled baseline or explicitFalse supplemental run claimed.", "Public Core.shutdown(timeout60) occurs after the last completed original generate per engine, before original printing/del/cleanup. Actual owner/Core exits0 retained. Printed timing includes observation/lifecycle overhead and is not speedup evidence.", "Actual model runs retain3c338/Framework2e/Coref998. Target8898 source-impact review is limited to the added cache ABI registration and uses already registered current-candidate FP32 KVwrite-to-Attention fixtures. No historical run identity is rewritten."]; Complete declared second original workflow; no defaultmodel/defaultcompile/speedup claim |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-speculative-decoding"></a>

## Speculative decoding

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 4 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — b r139 jittor ngram impact blocked](#execution-b-r139-jittor-ngram-impact-blocked)<br>[Jittor — ngram jittor numerical](#execution-ngram-jittor-numerical)<br>[Jittor — r102 jittor extract hidden states](#execution-r102-jittor-extract-hidden-states) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/speculative_decoding/mlpspeculator_offline.py` | Not recorded | Not recorded; Not recorded | 98dff2a / Not rec / Not rec | ["NOT_RUN: unchanged official header explicitly says this example is out of date and unsupported in vLLM V1.", "Original Llama-2-13b-chat target and ibm-ai-platform/llama-13b-accelerator draft checkpoint are absent in reviewed local roots. No Qwen draft substitution or fake execution.", "Whole speculative_decoding remains PARTIAL; N-gram success does not satisfy this independent source."] |
| `example:examples/features/speculative_decoding/spec_decode_offline.py` | {"models": ["Qwen/Qwen3-0.6B"], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "bfloat16", "input": "Four original random 128-token prompts, 64 output tokens each, TP1, eager, N-gram k=2, lookup 1..4"}} | Independent native vLLM 0.29.0 on the same RTX 4090 with the same attention backend.; Official script: exact complete output token sequences. Independent numerical audit: exact raw logits, public logprobs and ranks. | 98dff2a / 2e46cfc / d4f1b68 | ["CUDA TP1 eager greedy N-gram only; the other speculative methods and chips were not rerun.", "Native automatic attention selection and explicit TRITON_ATTN are separate comparisons.", "Current independent candidate environment with FlashInfer0.6.18 cannot initialize its Sampler: torch.torch_version is absent. Official generation NOT_RUN. This does not rewrite or disprove the prior successful installation record.", "Parent main and candidate both fail the same minimal FlashInfer import; the compatibility blocker is separate from FP32 LM Head math. No sampler override or unchecked package change was used."] |
| `example:examples/features/speculative_decoding/extract_hidden_states_offline.py` | {"models": [{"checkpoint": "Qwen/Qwen3-8B", "checkpoint_manifest_sha256": "114bf102dd95b18501ecdeafa8d56453c84148cb6afaa01244502c49186c92e6", "file_manifest_artifact": "private-evidence:r102/MODEL_IDENTITY.json", "file_manifest_sha256": "291c23c43d57bcfad788784d7ceffca145dbc2c6a993864a0687564495be9825", "revision": "NOT_RECORDED_LOCAL_CHECKPOINT; exact SHA256 manifest frozen"}], "parameters": {"async_scheduling": false, "attention_backend": "TRITON_ATTN", "compilation_mode": 0, "dtype": "float16", "enforce_eager": true, "gpu_memory_utilization": 0.4, "input": "Both unchanged original prompts, caps1/10; save/load/cleanup and aux layers1/2/3/4 unchanged.", "kv_cache_memory_bytes": 536870912, "max_model_len": 512, "max_num_batched_tokens": 512, "max_num_seqs": 2, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Same original8B checkpoint, official inputs/sampling, FP16 execution settings and physical GPU. Native completes; Jittor import fails before load.", "run_id": "r102_native_extract_hidden_states"}; {"L2": "NOT_COLLECTED_NO_JITTOR_OUTPUTS; approved descriptive policy unchanged,no numeric threshold."} | 98dff2a / 0a23c24 / 46efe7a | ["Native completes both original requests at caps1/10, default/custom hidden-state save paths, original nonnull path assertion, actual safetensors load and cleanup. Saved shapes[6,4,4096] and[13,4,4096],311296 finite values. Both generation finish reasons are length; no uncapped completion claim.", "Actual Jittor L1 FAIL before target-model loading: V2 init_speculator imports extract_hidden_states.set_model_tag from vllm.compilation.backends, which unconditionally imports missing torch.fx._lazy_graph_module even under eager/CompilationMode.NONE. Owner/Core exit1; no request or hidden-state file.", "Numerical L2 NOT_COLLECTED: no Jittor tensors, so Max/Mean/P99/RMSE/relative errors, token agreement and first divergence unavailable rather than zero. Native-only tensors are not a paired audit. Owner pre-run fallback0; final owner/worker fallback and postload parameter probe NOT_COLLECTED.", "Original Qwen3-8B checkpoint, no model substitution. Selected FP16 TP1 eager/TRITON_ATTN, seed7, maxlen512, maxseq2, maxbatch512,512MiB KV,memutil0.4,asyncFalse. Defaults,other dtypes or broader lengths unverified. Exact five-shard/Tokenizer/config SHA256 manifest frozen; repository revision not recorded locally.", "Original R78 environment timeouts and true run commits remain unchanged; this round uses the original8B model and new actual46efe7a source. One current private spawn-entry failure before model load is retained as harness error, not a Native product failure.", "New affected eager import edge, not a rerun of default OPT fullgraph compilation. No fake FX namespace, Framework edit or assertion change. Safe Adapter-specific isolation remains to be assessed; not claimed impossible.", "Sibling accepted N-gram evidence not rerun. Whole speculative_decoding remains PARTIAL; mlpspeculator source is separately prerequisite-blocked, not silently waived."] |
| `example:examples/features/speculative_decoding/spec_decode_offline.py:ngram-independent-audit` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_engine_seed": 0, "compat_source": "0616074a5dfe7130b1674783d4506a7a6134a7e7", "dtype": "bfloat16", "input": "Original four random128+64 requests plus a frozen 15-request, two-repeat numerical workload; 2 draft tokens, lookup1..4, TP1, eager", "max_model_len": 512, "num_speculative_tokens": 2, "numerical_attention_backend": "TRITON_ATTN", "performance_repeats_per_version": 10, "performance_warmups": 1, "tensor_parallel_size": 1}} | {"backend": "independent native PyTorch-vLLM", "run_id": "ngram_native_numerical"}; {"l2": "Descriptive numerical audit; no cross-backend numerical PASS threshold", "optimization": "Exact pre/post-optimization logits, logprobs and greedy outputs; prospectively declared warm median latency reduction >=5%"} | 98dff2a / 0a23c24 / e247e4e | ["N-gram Qwen3-0.6B BF16 TP1 only. EAGLE, MTP, draft models, hidden-state extraction, MLP speculator, other hardware and stochastic sampling remain outside this audit.", "Same-backend speculative/ordinary greedy output equality is 28/30 for Native and 22/30 for Jittor. The task remains partial. Every captured greedy decision agrees with its target logits; initial divergences and full outputs are retained.", "The controlled numerical pair explicitly restores independent Native buffer values and verifies all 226 parameters plus 113 buffers. Original-buffer runs remain archived. The first used 192 RoPE rows were already equal; the first difference below position512 is at position459.", "Default dependency pins remain the original 0a23 source. The supplemental logprob audit and speed result use separately supplied compat0616074; the evidence bundle includes original and patched wheels, source patches and Git bundles.", "ABAB windows each include one unmeasured warmup and five measured repeats. Total warm median decreased from 8.615926694s to 7.735150028s (10.222657%); all four workloads and all output tokens agree before/after. These measurements are eager small-model inference, not production serving throughput.", "Optimization regression compared 201163264 raw logits and returned common logprobs with zero difference. Sampled process memory peak is 2613051392 bytes before/after at50ms sampling; this sampling can miss shorter transients.", "Elementwise KV contents were not collected. Request history after rejection, EOS, token limits, batch shrinkage and changed prompts were checked. Cross-backend errors are compared only under identical histories."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/speculative_decoding/mlpspeculator_offline.py` / cuda | — | Blocked; ["NOT_RUN: unchanged official header explicitly says this example is out of date and unsupported in vLLM V1.", "Original Llama-2-13b-chat target and ibm-ai-platform/llama-13b-accelerator draft checkpoint are absent in reviewed local roots. No Qwen draft substitution or fake execution.", "Whole speculative_decoding remains PARTIAL; N-gram success does not satisfy this independent source."] |
| `example:examples/features/speculative_decoding/spec_decode_offline.py` / cuda | reason: Original N-gram script on the promoted defaults; separate frozen workload and long-input audit.; target_level: L1; reference_command: ${NGRAM_STATE}/torch-reference/bin/python ${NGRAM_STATE}/checks_slurm/official_control.py ${NGRAM_STATE}/gpu-evidence/official-native-triton ${NGRAM_STATE}/adapter/upstream/vllm/examples/features/speculative_decoding/spec_decode_offline.py --method ngram --model-dir ${NGRAM_STATE}/verified-model --dataset-name random --random-input-len 128 --random-output-len 64 --num-prompts 4 --output-len 64 --num-spec-tokens 2 --prompt-lookup-min 1 --prompt-lookup-max 4 --max-model-len 512 --tp 1 --seed 7 --enforce-eager --print-output; command: ${NGRAM_STATE}/jt-installed/bin/python ${NGRAM_STATE}/checks_slurm/observe_official.py ${NGRAM_STATE}/gpu-evidence/official-jittor ${NGRAM_STATE}/adapter/upstream/vllm/examples/features/speculative_decoding/spec_decode_offline.py --method ngram --model-dir ${NGRAM_STATE}/verified-model --dataset-name random --random-input-len 128 --random-output-len 64 --num-prompts 4 --output-len 64 --num-spec-tokens 2 --prompt-lookup-min 1 --prompt-lookup-max 4 --max-model-len 512 --tp 1 --seed 7 --enforce-eager --print-output | Blocked (previous baseline: Partially verified); ["CUDA TP1 eager greedy N-gram only; the other speculative methods and chips were not rerun.", "Native automatic attention selection and explicit TRITON_ATTN are separate comparisons.", "Current independent candidate environment with FlashInfer0.6.18 cannot initialize its Sampler: torch.torch_version is absent. Official generation NOT_RUN. This does not rewrite or disprove the prior successful installation record.", "Parent main and candidate both fail the same minimal FlashInfer import; the compatibility blocker is separate from FP32 LM Head math. No sampler override or unchecked package change was used."]; Current independent environment only; prior successful configuration remains in validation_history with its actual source/run |
| `example:examples/features/speculative_decoding/extract_hidden_states_offline.py` / cuda | reason: Original8B model and resources available; Native complete official workflow, Jittor new eager import first-error preserved.; target_level: L2; command: python &lt;private-runner>/run_extract.py jittor jittor_official_01; reference_command: python &lt;private-runner>/run_extract.py native native_official_02 | Unverified (previous baseline: Blocked); ["Native completes both original requests at caps1/10, default/custom hidden-state save paths, original nonnull path assertion, actual safetensors load and cleanup. Saved shapes[6,4,4096] and[13,4,4096],311296 finite values. Both generation finish reasons are length; no uncapped completion claim.", "Actual Jittor L1 FAIL before target-model loading: V2 init_speculator imports extract_hidden_states.set_model_tag from vllm.compilation.backends, which unconditionally imports missing torch.fx._lazy_graph_module even under eager/CompilationMode.NONE. Owner/Core exit1; no request or hidden-state file.", "Numerical L2 NOT_COLLECTED: no Jittor tensors, so Max/Mean/P99/RMSE/relative errors, token agreement and first divergence unavailable rather than zero. Native-only tensors are not a paired audit. Owner pre-run fallback0; final owner/worker fallback and postload parameter probe NOT_COLLECTED.", "Original Qwen3-8B checkpoint, no model substitution. Selected FP16 TP1 eager/TRITON_ATTN, seed7, maxlen512, maxseq2, maxbatch512,512MiB KV,memutil0.4,asyncFalse. Defaults,other dtypes or broader lengths unverified. Exact five-shard/Tokenizer/config SHA256 manifest frozen; repository revision not recorded locally.", "Original R78 environment timeouts and true run commits remain unchanged; this round uses the original8B model and new actual46efe7a source. One current private spawn-entry failure before model load is retained as harness error, not a Native product failure.", "New affected eager import edge, not a rerun of default OPT fullgraph compilation. No fake FX namespace, Framework edit or assertion change. Safe Adapter-specific isolation remains to be assessed; not claimed impossible.", "Sibling accepted N-gram evidence not rerun. Whole speculative_decoding remains PARTIAL; mlpspeculator source is separately prerequisite-blocked, not silently waived."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/features/speculative_decoding/spec_decode_offline.py:ngram-independent-audit` / cuda | reason: Independent reproduction, complete bounded numerical and sampler checks, and exact-output speed optimization; target_level: L4; command: python launch.py jittor audit -- python run_case.py --backend jittor --model models/Qwen3-0.6B --output evidence/audit --workload frozen-correctness.json --mode ngram --audit --logprobs 5 --repetitions 2 --buffer-snapshot evidence/native-buffer-export-001/buffers; reference_command: python launch.py native reference -- python run_case.py --backend native --model models/Qwen3-0.6B --output evidence/reference --workload frozen-correctness.json --mode ngram --audit --logprobs 5 --repetitions 2 | Unverified (previous baseline: Partially verified); ["N-gram Qwen3-0.6B BF16 TP1 only. EAGLE, MTP, draft models, hidden-state extraction, MLP speculator, other hardware and stochastic sampling remain outside this audit.", "Same-backend speculative/ordinary greedy output equality is 28/30 for Native and 22/30 for Jittor. The task remains partial. Every captured greedy decision agrees with its target logits; initial divergences and full outputs are retained.", "The controlled numerical pair explicitly restores independent Native buffer values and verifies all 226 parameters plus 113 buffers. Original-buffer runs remain archived. The first used 192 RoPE rows were already equal; the first difference below position512 is at position459.", "Default dependency pins remain the original 0a23 source. The supplemental logprob audit and speed result use separately supplied compat0616074; the evidence bundle includes original and patched wheels, source patches and Git bundles.", "ABAB windows each include one unmeasured warmup and five measured repeats. Total warm median decreased from 8.615926694s to 7.735150028s (10.222657%); all four workloads and all output tokens agree before/after. These measurements are eager small-model inference, not production serving throughput.", "Optimization regression compared 201163264 raw logits and returned common logprobs with zero difference. Sampled process memory peak is 2613051392 bytes before/after at50ms sampling; this sampling can miss shorter transients.", "Elementwise KV contents were not collected. Request history after rejection, EOS, token limits, batch shrinkage and changed prompts were checked. Cross-backend errors are compared only under identical histories."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-context-extension"></a>

## Context extension

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r67 jittor qwen1m prerequisite](#execution-r67-jittor-qwen1m-prerequisite)<br>[Jittor — r68 jittor context official](#execution-r68-jittor-context-official) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/context_extension/context_extension_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_engine_config": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "block_size": 16, "dtype": "torch.float16", "enforce_eager": true, "kv_cache_memory_bytes": 17179869184, "max_model_len": 131072, "num_gpu_blocks": 9362, "rope_parameters": {"factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000, "rope_type": "yarn"}, "seed": 7, "tp": 1}, "attention_backend": "TRITON_ATTN", "dtype": "float16", "effective_llm_kwargs": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float16", "enable_chunked_prefill": true, "enforce_eager": true, "gpu_memory_utilization": 0.8, "hf_overrides": {"max_model_len": 131072, "rope_parameters": {"factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000, "rope_type": "yarn"}}, "kv_cache_memory_bytes": 17179869184, "max_num_batched_tokens": 2048, "max_num_seqs": 1, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}, "enforce_eager": true, "input": "Original 37-token three-message chat and SamplingParams. Separately identified 32,769 and 40,961 token probes are supplemental.", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Frozen Native source382f retained;adapter not imported inNative. Same10-filecheckpoint,23relevantupstreamwheelRECORDfiles,physicalGPU,inputs,dtype,YaRN,constructor andSamplingParams. NewJittor source7c50d.", "run_id": "r67_native_context_official"}; {"l2": "Descriptive Raw FP16 first generated position audit only;no bitwise or universal numerical threshold."} | 98dff2a / 0a23c24 / 7c50d0d | ["This official source is complete for the original Qwen3-0.6B FP16 TP1 eager TRITON_ATTN declaration. The whole Context group remains PARTIAL because the separate official qwen_1m_offline.py is blocked.", "The official input is 37 tokens. max_model_len=131072 and actual KV capacity=149792 do not prove a full-length input. The 32769-token probe exceeds the YaRN original value 32768; only the separate 40961-token probe exceeds the checkpoint native limit 40960. Both probes are supplemental; neither replaces the official original or 1M workflow.", "Full-vocabulary Raw FP16 at the first generated position only. Later 11 Raw positions, Processed Logits, Logprobs, Attention intermediate outputs and elementwise KV outputs are NOT_COLLECTED. Token equality does not imply bitwise tensor equality.", "Default compilation, other dtypes/models and full 131K/1M inputs remain unverified. Qwen3-0.6B is the original model for this source.", "The complete frozen pair at 382f38c is retained separately from the latest 7c50d0d regression. Old run SHAs and raw outputs are preserved."] |
| `example:examples/generate/qwen_1m_offline.py` | {"models": [{"cached": false, "checkpoint": "Qwen/Qwen2.5-7B-Instruct-1M", "revision": "e28526f7bb80e2a9c8af03b831a9af3812f18fba", "weights_bytes": 15231233024}], "parameters": {"dtype": "bfloat16", "enforce_eager": true, "input": "Official600Ktext;max_model_len1048576,TP4. Notexecutedbeyondmissingcheckpoint.", "max_model_len": 1048576, "max_num_batched_tokens": 131072, "tensor_parallel_size": 4}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both stoppedatuncachedcheckpointbeforemodelexecution;no numericpair.", "run_id": "r67_native_qwen1m_prerequisite"}; {"l2": "NOT_COLLECTED;no modeloutput"} | 98dff2a / 0a23c24 / 382f38c | ["The original 7B1M weights/tokenizer snapshot is absent. Public remote metadata returns HTTP 200; indexed weights total 15,231,233,024 bytes. The official 600K input was downloaded and hashed, but not executed. No smaller checkpoint or truncated prompt was substituted.", "The same public TP4 executor requires a real Gloo CPU coordination group. The separate latest RL diagnosis passes NCCL initialization, but public Framework new_group(backend=gloo) returns NCCL and the original assertion fails. The Qwen1M run stopped earlier at the missing model; it did not observe the Gloo stack itself. Framework edits are not authorized.", "No 1M model CUDA execution, final fallback count, Token or floating output was collected. Missing data is not an L1 product failure or performance result. The whole Context group is PARTIAL."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/context_extension/context_extension_offline.py` / cuda | reason: Completefirstofficialsource;secondgroupmemberblocked,so no whole-taskPASS.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-context-current-main-b-r68/run_case.py jittor jittor_official_03; reference_command: python /home/chk/jittor-lab/_state/support-context-extension-b-r67/run_case.py native native_official_02 | Unverified (previous baseline: Verified); ["This official source is complete for the original Qwen3-0.6B FP16 TP1 eager TRITON_ATTN declaration. The whole Context group remains PARTIAL because the separate official qwen_1m_offline.py is blocked.", "The official input is 37 tokens. max_model_len=131072 and actual KV capacity=149792 do not prove a full-length input. The 32769-token probe exceeds the YaRN original value 32768; only the separate 40961-token probe exceeds the checkpoint native limit 40960. Both probes are supplemental; neither replaces the official original or 1M workflow.", "Full-vocabulary Raw FP16 at the first generated position only. Later 11 Raw positions, Processed Logits, Logprobs, Attention intermediate outputs and elementwise KV outputs are NOT_COLLECTED. Token equality does not imply bitwise tensor equality.", "Default compilation, other dtypes/models and full 131K/1M inputs remain unverified. Qwen3-0.6B is the original model for this source.", "The complete frozen pair at 382f38c is retained separately from the latest 7c50d0d regression. Old run SHAs and raw outputs are preserved."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/generate/qwen_1m_offline.py` / cuda | reason: Secondmandatoryofficialsourcecannotbe replacedby firstsource orsupplementalprobe.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-context-extension-b-r67/run_case.py jittor jittor_qwen1m_preconditions_01; reference_command: python /home/chk/jittor-lab/_state/support-context-extension-b-r67/run_case.py native native_qwen1m_preconditions_01 | Unverified (previous baseline: Blocked); ["The original 7B1M weights/tokenizer snapshot is absent. Public remote metadata returns HTTP 200; indexed weights total 15,231,233,024 bytes. The official 600K input was downloaded and hashed, but not executed. No smaller checkpoint or truncated prompt was substituted.", "The same public TP4 executor requires a real Gloo CPU coordination group. The separate latest RL diagnosis passes NCCL initialization, but public Framework new_group(backend=gloo) returns NCCL and the original assertion fails. The Qwen1M run stopped earlier at the missing model; it did not observe the Gloo stack itself. Framework edits are not authorized.", "No 1M model CUDA execution, final fallback count, Token or floating output was collected. Missing data is not an L1 product failure or performance result. The whole Context group is PARTIAL."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-applications-chatbot"></a>

## Chatbots

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 3 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r160 jittor chatbot legacy](#execution-r160-jittor-chatbot-legacy)<br>[Jittor — r160 jittor chatbot openai](#execution-r160-jittor-chatbot-openai) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/applications/chatbot/gradio_openai_chatbot_webserver.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "file_manifest": {"artifact": "private-evidence:support-chatbot-new-pin-b2-r160/MODEL_IDENTITY.json", "sha256": "1db9d6594ee46fb012f32f138ab84fb467497e549ee37e54c23f2ec2da929dff"}, "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_UI_versions": {"gradio": "6.32.0", "gradio_client": "2.7.2", "openai": "3.31.0", "streamlit": "1.67.0"}, "attention_backend": "TRITON_ATTN", "client_environment": "Actual original publicUI functions/queues/AppTest and liveCUDAmodelHTTP; no mocked SDK orresponses", "dtype": "float32", "enforce_eager": true, "input": "Original parse_args/build_gradio_interface/predict, real Gradio queue HTTP API and one persistent client session. CLI-selected temperature 0 and default empty stop IDs. Two turns forward actual system/user/assistant/user history.", "kv_cache_memory_bytes": 536870912, "max_model_len": 2048, "max_num_batched_tokens": 2048, "max_num_seqs": 2, "seed": 7, "selected_request_summary": {"full_text_matches": 2, "full_token_matches": 2, "requests": 2, "tokens_each_backend": {"jittor": 15, "native": 15}}, "tensor_parallel_size": 1, "ui_deployment": "LoopbackshareFalse originalGradio builders; originalStreamlit health+publicAppTest; no publictunnel/browser claim"}} | {"backend": "Independent NativePyTorch-vLLM0.29", "comparison": "Same checkpoint/tokenizer,FP32,physicalCUDAdevice,config,actualsourceinputs/history and sampling; fullacceptedoutputs/firstRawdescriptiveaudit", "run_id": "r160_native_chatbot_openai"}; {"l2": "Existing descriptivepolicy; no new numericthreshold orbitwisepromise"} | 98dff2a / 2e46cfc / cd26b8a | ["Selected local loopback share=False original public Gradio builders/callbacks; public share tunnel and browser rendering not tested.", "Original Streamlit run health plus public AppTest live API execution; no browser session claim.", "Only seven actual request first-prefill returned compute_logits rows per backend; later Raw, processed logits, logprobs and KV bytes NOT_COLLECTED.", "Accepted Token IDs come directly from API RequestState outputs; DELTA append, CUMULATIVE/FINAL_ONLY assign. No re-encoding or worker post-EOS tokens.", "No numerical threshold, bitwise promise or quality/performance claim.", "Historical UI environment preparation and prelaunch private resource/socket failures are separate from executed model results.", "Post-shutdown EngineDeadError log markers are retained with actual exits0 and no in-flight request; not claimed fixed.", "This private completion does not update public Support counts; primary B owns independent review/registration.", "Actual complete model/UI execution retains cd26/Framework2e/Coref998. Current eb9a acceptance uses the separately recorded, matching-FP32 directed KVwrite/Attention regression for the three-file concat/registration delta; no current-target full-model rerun is claimed.", "Seven original requests per selected backend are legacy2,GradioOpenAI2,Streamlit3(including real reasoning-support probe). Supplemental valid Native legacy2 on a different physical GPU is separate and not added to that selected paired count."] |
| `example:examples/applications/chatbot/gradio_webserver.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "file_manifest": {"artifact": "private-evidence:support-chatbot-new-pin-b2-r160/MODEL_IDENTITY.json", "sha256": "1db9d6594ee46fb012f32f138ab84fb467497e549ee37e54c23f2ec2da929dff"}, "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_UI_versions": {"gradio": "6.32.0", "gradio_client": "2.7.2", "openai": "3.31.0", "streamlit": "1.67.0"}, "attention_backend": "TRITON_ATTN", "client_environment": "Actual original publicUI functions/queues/AppTest and liveCUDAmodelHTTP; no mocked SDK orresponses", "dtype": "float32", "enforce_eager": true, "input": "Original build_demo/http_bot, real Gradio queue HTTP API, two independent original stream=True/max_tokens=128 inputs. This source has no conversation history feature. Actual original SamplingParams temperature=1.0 is retained.", "kv_cache_memory_bytes": 536870912, "max_model_len": 2048, "max_num_batched_tokens": 2048, "max_num_seqs": 2, "seed": 7, "selected_request_summary": {"full_text_matches": 2, "full_token_matches": 2, "requests": 2, "tokens_each_backend": {"jittor": 256, "native": 256}}, "tensor_parallel_size": 1, "ui_deployment": "LoopbackshareFalse originalGradio builders; originalStreamlit health+publicAppTest; no publictunnel/browser claim"}} | {"backend": "Independent NativePyTorch-vLLM0.29", "comparison": "Same checkpoint/tokenizer,FP32,physicalCUDAdevice,config,actualsourceinputs/history and sampling; fullacceptedoutputs/firstRawdescriptiveaudit", "run_id": "r160_native_chatbot_legacy"}; {"l2": "Existing descriptivepolicy; no new numericthreshold orbitwisepromise"} | 98dff2a / 2e46cfc / cd26b8a | ["Selected local loopback share=False original public Gradio builders/callbacks; public share tunnel and browser rendering not tested.", "Original Streamlit run health plus public AppTest live API execution; no browser session claim.", "Only seven actual request first-prefill returned compute_logits rows per backend; later Raw, processed logits, logprobs and KV bytes NOT_COLLECTED.", "Accepted Token IDs come directly from API RequestState outputs; DELTA append, CUMULATIVE/FINAL_ONLY assign. No re-encoding or worker post-EOS tokens.", "No numerical threshold, bitwise promise or quality/performance claim.", "Historical UI environment preparation and prelaunch private resource/socket failures are separate from executed model results.", "Post-shutdown EngineDeadError log markers are retained with actual exits0 and no in-flight request; not claimed fixed.", "This private completion does not update public Support counts; primary B owns independent review/registration.", "Actual complete model/UI execution retains cd26/Framework2e/Coref998. Current eb9a acceptance uses the separately recorded, matching-FP32 directed KVwrite/Attention regression for the three-file concat/registration delta; no current-target full-model rerun is claimed.", "Seven original requests per selected backend are legacy2,GradioOpenAI2,Streamlit3(including real reasoning-support probe). Supplemental valid Native legacy2 on a different physical GPU is separate and not added to that selected paired count."] |
| `example:examples/applications/chatbot/streamlit_openai_chatbot_webserver.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "file_manifest": {"artifact": "private-evidence:support-chatbot-new-pin-b2-r160/MODEL_IDENTITY.json", "sha256": "1db9d6594ee46fb012f32f138ab84fb467497e549ee37e54c23f2ec2da929dff"}, "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_UI_versions": {"gradio": "6.32.0", "gradio_client": "2.7.2", "openai": "3.31.0", "streamlit": "1.67.0"}, "attention_backend": "TRITON_ATTN", "client_environment": "Actual original publicUI functions/queues/AppTest and liveCUDAmodelHTTP; no mocked SDK orresponses", "dtype": "float32", "enforce_eager": true, "input": "Original streamlit run HTTP service plus the official public AppTest executing the unchanged file with live model HTTP calls. Automatic model/reasoning probe, two streaming turns, New Session, switch back and API URL rerun. HTTP service and AppTest are distinct actual sessions, not a claimed browser connection.", "kv_cache_memory_bytes": 536870912, "max_model_len": 2048, "max_num_batched_tokens": 2048, "max_num_seqs": 2, "seed": 7, "selected_request_summary": {"full_text_matches": 3, "full_token_matches": 3, "requests": 3, "tokens_each_backend": {"jittor": 21, "native": 21}}, "tensor_parallel_size": 1, "ui_deployment": "LoopbackshareFalse originalGradio builders; originalStreamlit health+publicAppTest; no publictunnel/browser claim"}} | {"backend": "Independent NativePyTorch-vLLM0.29", "comparison": "Same checkpoint/tokenizer,FP32,physicalCUDAdevice,config,actualsourceinputs/history and sampling; fullacceptedoutputs/firstRawdescriptiveaudit", "run_id": "r160_native_chatbot_openai"}; {"l2": "Existing descriptivepolicy; no new numericthreshold orbitwisepromise"} | 98dff2a / 2e46cfc / cd26b8a | ["Selected local loopback share=False original public Gradio builders/callbacks; public share tunnel and browser rendering not tested.", "Original Streamlit run health plus public AppTest live API execution; no browser session claim.", "Only seven actual request first-prefill returned compute_logits rows per backend; later Raw, processed logits, logprobs and KV bytes NOT_COLLECTED.", "Accepted Token IDs come directly from API RequestState outputs; DELTA append, CUMULATIVE/FINAL_ONLY assign. No re-encoding or worker post-EOS tokens.", "No numerical threshold, bitwise promise or quality/performance claim.", "Historical UI environment preparation and prelaunch private resource/socket failures are separate from executed model results.", "Post-shutdown EngineDeadError log markers are retained with actual exits0 and no in-flight request; not claimed fixed.", "This private completion does not update public Support counts; primary B owns independent review/registration.", "Actual complete model/UI execution retains cd26/Framework2e/Coref998. Current eb9a acceptance uses the separately recorded, matching-FP32 directed KVwrite/Attention regression for the three-file concat/registration delta; no current-target full-model rerun is claimed.", "Seven original requests per selected backend are legacy2,GradioOpenAI2,Streamlit3(including real reasoning-support probe). Supplemental valid Native legacy2 on a different physical GPU is separate and not added to that selected paired count."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/applications/chatbot/gradio_openai_chatbot_webserver.py` / cuda | reason: Complete existing declared originalUI/history/session workflow with actualnewFramework2eCUDApair; prior0a23baselinepreserved; target_level: L2; command: Original gradio_openai_chatbot_webserver.py publicUIcallback/live service in declaredQwen3-0.6B FP32TP1eagerconfig; exactprivatecommands retained; reference_command: Same unchangedsource/config/UIinputs in independentNativeCUDAservice | Verified (previous baseline: Verified); ["Selected local loopback share=False original public Gradio builders/callbacks; public share tunnel and browser rendering not tested.", "Original Streamlit run health plus public AppTest live API execution; no browser session claim.", "Only seven actual request first-prefill returned compute_logits rows per backend; later Raw, processed logits, logprobs and KV bytes NOT_COLLECTED.", "Accepted Token IDs come directly from API RequestState outputs; DELTA append, CUMULATIVE/FINAL_ONLY assign. No re-encoding or worker post-EOS tokens.", "No numerical threshold, bitwise promise or quality/performance claim.", "Historical UI environment preparation and prelaunch private resource/socket failures are separate from executed model results.", "Post-shutdown EngineDeadError log markers are retained with actual exits0 and no in-flight request; not claimed fixed.", "This private completion does not update public Support counts; primary B owns independent review/registration.", "Actual complete model/UI execution retains cd26/Framework2e/Coref998. Current eb9a acceptance uses the separately recorded, matching-FP32 directed KVwrite/Attention regression for the three-file concat/registration delta; no current-target full-model rerun is claimed.", "Seven original requests per selected backend are legacy2,GradioOpenAI2,Streamlit3(including real reasoning-support probe). Supplemental valid Native legacy2 on a different physical GPU is separate and not added to that selected paired count."]; Only declared original chat workflow; no defaultmodel/publictunnel/browser/performance claim |
| `example:examples/applications/chatbot/gradio_webserver.py` / cuda | reason: Complete existing declared originalUI/history/session workflow with actualnewFramework2eCUDApair; prior0a23baselinepreserved; target_level: L2; command: Original gradio_webserver.py publicUIcallback/live service in declaredQwen3-0.6B FP32TP1eagerconfig; exactprivatecommands retained; reference_command: Same unchangedsource/config/UIinputs in independentNativeCUDAservice | Verified (previous baseline: Verified); ["Selected local loopback share=False original public Gradio builders/callbacks; public share tunnel and browser rendering not tested.", "Original Streamlit run health plus public AppTest live API execution; no browser session claim.", "Only seven actual request first-prefill returned compute_logits rows per backend; later Raw, processed logits, logprobs and KV bytes NOT_COLLECTED.", "Accepted Token IDs come directly from API RequestState outputs; DELTA append, CUMULATIVE/FINAL_ONLY assign. No re-encoding or worker post-EOS tokens.", "No numerical threshold, bitwise promise or quality/performance claim.", "Historical UI environment preparation and prelaunch private resource/socket failures are separate from executed model results.", "Post-shutdown EngineDeadError log markers are retained with actual exits0 and no in-flight request; not claimed fixed.", "This private completion does not update public Support counts; primary B owns independent review/registration.", "Actual complete model/UI execution retains cd26/Framework2e/Coref998. Current eb9a acceptance uses the separately recorded, matching-FP32 directed KVwrite/Attention regression for the three-file concat/registration delta; no current-target full-model rerun is claimed.", "Seven original requests per selected backend are legacy2,GradioOpenAI2,Streamlit3(including real reasoning-support probe). Supplemental valid Native legacy2 on a different physical GPU is separate and not added to that selected paired count."]; Only declared original legacy workflow; no defaultmodel/publictunnel/browser/performance claim |
| `example:examples/applications/chatbot/streamlit_openai_chatbot_webserver.py` / cuda | reason: Complete existing declared originalUI/history/session workflow with actualnewFramework2eCUDApair; prior0a23baselinepreserved; target_level: L2; command: Original streamlit_openai_chatbot_webserver.py publicUIcallback/live service in declaredQwen3-0.6B FP32TP1eagerconfig; exactprivatecommands retained; reference_command: Same unchangedsource/config/UIinputs in independentNativeCUDAservice | Verified (previous baseline: Verified); ["Selected local loopback share=False original public Gradio builders/callbacks; public share tunnel and browser rendering not tested.", "Original Streamlit run health plus public AppTest live API execution; no browser session claim.", "Only seven actual request first-prefill returned compute_logits rows per backend; later Raw, processed logits, logprobs and KV bytes NOT_COLLECTED.", "Accepted Token IDs come directly from API RequestState outputs; DELTA append, CUMULATIVE/FINAL_ONLY assign. No re-encoding or worker post-EOS tokens.", "No numerical threshold, bitwise promise or quality/performance claim.", "Historical UI environment preparation and prelaunch private resource/socket failures are separate from executed model results.", "Post-shutdown EngineDeadError log markers are retained with actual exits0 and no in-flight request; not claimed fixed.", "This private completion does not update public Support counts; primary B owns independent review/registration.", "Actual complete model/UI execution retains cd26/Framework2e/Coref998. Current eb9a acceptance uses the separately recorded, matching-FP32 directed KVwrite/Attention regression for the three-file concat/registration delta; no current-target full-model rerun is claimed.", "Seven original requests per selected backend are legacy2,GradioOpenAI2,Streamlit3(including real reasoning-support probe). Supplemental valid Native legacy2 on a different physical GPU is separate and not added to that selected paired count."]; Only declared original streamlit workflow; no defaultmodel/publictunnel/browser/performance claim |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-applications-rag"></a>

## Retrieval-augmented generation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r85 jittor rag embedding prerequisite](#execution-r85-jittor-rag-embedding-prerequisite) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/applications/rag/retrieval_augmented_generation_with_langchain.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "embedding_convert": "embed", "enforce_eager": true, "input": "Original single-query and two-question interactive CLI, frozen authentic upstream quickstart document; two real model services and local Milvus", "max_model_len": 4096, "pooler": "LAST", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Native two modes complete; corresponding Jittor original client NOT_RUN because required embedding service failed. Not a completed paired run.", "run_id": "r85_native_rag_langchain"}; {"l2": "NOT_EVALUATED: Jittor vectors/logits/QA NOT_COLLECTED; no fabricated Max/Mean/P99/RMSE or thresholds"} | 98dff2a / 0a23c24 / b688c30 | ["Public Framework compatibility blocker observed during Qwen automatic convert=embed: upstream registration hook frees unused LM head using to(meta), explicitly rejected by the pinned Framework. This is evidence for this conversion path, not proof that every embedding model fails or that Adapter cannot provide a safe alternative.", "Both Jittor original clients are NOT_RUN after shared prerequisite failure; not counted as two executed client FAILs. No model placement, final fallback0 or paired L2 claimed for the failed service.", "Native both unchanged originals completed single and interactive modes: six QA requests,112 complete finite1024-dimensional vectors across group. Actual persistence and retrieved context audited; prior preparation and observation errors retained.", "Only declared Qwen3-0.6B FP32 TP1 eager LAST conversion scope; original default embedding/chat models, default compilation, other models/dtypes and retrieval-quality/performance unverified.", "CLI-selected frozen authentic upstream document used after original docs site returned403. Public response Token IDs collected with metadata-only return_token_ids flag; sampling retained, no token-equality or arithmetic-attribution claim.", "Classification PR56 remains independent Draft with reproduced Core SIGSEGV; no dependency on its private/unmerged changes, no Framework or L2 rule modification.", "Additional independent exact PR68 candidatee2fea527 evidence:Native both originals each single+interactive complete112finite1024vectors,6QA/473tokens;Jittor first42-document embedding request producesEngineCoreSIGSEGV(-11)andHTTP500. This candidate evidence is separate from the preserved current-main meta-construction blocker.", "Candidate uses publicFramework0a23c241;1202installedsourcefiles andfullmodelweight rehashed unchanged. Explicitly rebuiltCore9eb6a7d forLinux5.14 differs from prior A successfulLinux6.1build;causeunknown,not proof of patch introduction or environmental harmlessness.", "Finalcandidatefallback NOT_COLLECTED afterCoredeath(pre0);noJittorembeddingoutput,noBpairedL2. LaterLlamaIndexsingleconnectionfailureisconsequenceofdeadservice,notsecondCorefailure;interactiveJittormodesNOT_RUN.", "PR68 staysDraft;bothsharedRewardpathriskandindependentRAGCorecrashblocksafeacceptance. OriginalsourceCI failuresremain;no dtype source-certificate regressions run after realL1failure. Historical A vectorauditpreservedseparately."] |
| `example:examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "embedding_convert": "embed", "enforce_eager": true, "input": "Original single-query and two-question interactive CLI, frozen authentic upstream quickstart document; two real model services and local Milvus", "max_model_len": 4096, "pooler": "LAST", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Native two modes complete; corresponding Jittor original client NOT_RUN because required embedding service failed. Not a completed paired run.", "run_id": "r85_native_rag_llamaindex"}; {"l2": "NOT_EVALUATED: Jittor vectors/logits/QA NOT_COLLECTED; no fabricated Max/Mean/P99/RMSE or thresholds"} | 98dff2a / 0a23c24 / b688c30 | ["Public Framework compatibility blocker observed during Qwen automatic convert=embed: upstream registration hook frees unused LM head using to(meta), explicitly rejected by the pinned Framework. This is evidence for this conversion path, not proof that every embedding model fails or that Adapter cannot provide a safe alternative.", "Both Jittor original clients are NOT_RUN after shared prerequisite failure; not counted as two executed client FAILs. No model placement, final fallback0 or paired L2 claimed for the failed service.", "Native both unchanged originals completed single and interactive modes: six QA requests,112 complete finite1024-dimensional vectors across group. Actual persistence and retrieved context audited; prior preparation and observation errors retained.", "Only declared Qwen3-0.6B FP32 TP1 eager LAST conversion scope; original default embedding/chat models, default compilation, other models/dtypes and retrieval-quality/performance unverified.", "CLI-selected frozen authentic upstream document used after original docs site returned403. Public response Token IDs collected with metadata-only return_token_ids flag; sampling retained, no token-equality or arithmetic-attribution claim.", "Classification PR56 remains independent Draft with reproduced Core SIGSEGV; no dependency on its private/unmerged changes, no Framework or L2 rule modification.", "Additional independent exact PR68 candidatee2fea527 evidence:Native both originals each single+interactive complete112finite1024vectors,6QA/473tokens;Jittor first42-document embedding request producesEngineCoreSIGSEGV(-11)andHTTP500. This candidate evidence is separate from the preserved current-main meta-construction blocker.", "Candidate uses publicFramework0a23c241;1202installedsourcefiles andfullmodelweight rehashed unchanged. Explicitly rebuiltCore9eb6a7d forLinux5.14 differs from prior A successfulLinux6.1build;causeunknown,not proof of patch introduction or environmental harmlessness.", "Finalcandidatefallback NOT_COLLECTED afterCoredeath(pre0);noJittorembeddingoutput,noBpairedL2. LaterLlamaIndexsingleconnectionfailureisconsequenceofdeadservice,notsecondCorefailure;interactiveJittormodesNOT_RUN.", "PR68 staysDraft;bothsharedRewardpathriskandindependentRAGCorecrashblocksafeacceptance. OriginalsourceCI failuresremain;no dtype source-certificate regressions run after realL1failure. Historical A vectorauditpreservedseparately."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/applications/rag/retrieval_augmented_generation_with_langchain.py` / cuda | reason: Both official CLI-configurable RAG workflows selected; real Native complete and shared Jittor service conversion compatibility failure retained. Safe Adapter alternative not ruled out.; target_level: L2; command: Official client NOT_RUN; required vllm serve Qwen3-0.6B --runner pooling --convert embed failed; exact redacted command in execution record; reference_command: Both unchanged official RAG mains using their CLI model/URL/endpoint overrides, single query and interactive; exact recorded argv retained | Unverified (previous baseline: Blocked); ["Public Framework compatibility blocker observed during Qwen automatic convert=embed: upstream registration hook frees unused LM head using to(meta), explicitly rejected by the pinned Framework. This is evidence for this conversion path, not proof that every embedding model fails or that Adapter cannot provide a safe alternative.", "Both Jittor original clients are NOT_RUN after shared prerequisite failure; not counted as two executed client FAILs. No model placement, final fallback0 or paired L2 claimed for the failed service.", "Native both unchanged originals completed single and interactive modes: six QA requests,112 complete finite1024-dimensional vectors across group. Actual persistence and retrieved context audited; prior preparation and observation errors retained.", "Only declared Qwen3-0.6B FP32 TP1 eager LAST conversion scope; original default embedding/chat models, default compilation, other models/dtypes and retrieval-quality/performance unverified.", "CLI-selected frozen authentic upstream document used after original docs site returned403. Public response Token IDs collected with metadata-only return_token_ids flag; sampling retained, no token-equality or arithmetic-attribution claim.", "Classification PR56 remains independent Draft with reproduced Core SIGSEGV; no dependency on its private/unmerged changes, no Framework or L2 rule modification.", "Additional independent exact PR68 candidatee2fea527 evidence:Native both originals each single+interactive complete112finite1024vectors,6QA/473tokens;Jittor first42-document embedding request producesEngineCoreSIGSEGV(-11)andHTTP500. This candidate evidence is separate from the preserved current-main meta-construction blocker.", "Candidate uses publicFramework0a23c241;1202installedsourcefiles andfullmodelweight rehashed unchanged. Explicitly rebuiltCore9eb6a7d forLinux5.14 differs from prior A successfulLinux6.1build;causeunknown,not proof of patch introduction or environmental harmlessness.", "Finalcandidatefallback NOT_COLLECTED afterCoredeath(pre0);noJittorembeddingoutput,noBpairedL2. LaterLlamaIndexsingleconnectionfailureisconsequenceofdeadservice,notsecondCorefailure;interactiveJittormodesNOT_RUN.", "PR68 staysDraft;bothsharedRewardpathriskandindependentRAGCorecrashblocksafeacceptance. OriginalsourceCI failuresremain;no dtype source-certificate regressions run after realL1failure. Historical A vectorauditpreservedseparately."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py` / cuda | reason: Both official CLI-configurable RAG workflows selected; real Native complete and shared Jittor service conversion compatibility failure retained. Safe Adapter alternative not ruled out.; target_level: L2; command: Official client NOT_RUN; required vllm serve Qwen3-0.6B --runner pooling --convert embed failed; exact redacted command in execution record; reference_command: Both unchanged official RAG mains using their CLI model/URL/endpoint overrides, single query and interactive; exact recorded argv retained | Unverified (previous baseline: Blocked); ["Public Framework compatibility blocker observed during Qwen automatic convert=embed: upstream registration hook frees unused LM head using to(meta), explicitly rejected by the pinned Framework. This is evidence for this conversion path, not proof that every embedding model fails or that Adapter cannot provide a safe alternative.", "Both Jittor original clients are NOT_RUN after shared prerequisite failure; not counted as two executed client FAILs. No model placement, final fallback0 or paired L2 claimed for the failed service.", "Native both unchanged originals completed single and interactive modes: six QA requests,112 complete finite1024-dimensional vectors across group. Actual persistence and retrieved context audited; prior preparation and observation errors retained.", "Only declared Qwen3-0.6B FP32 TP1 eager LAST conversion scope; original default embedding/chat models, default compilation, other models/dtypes and retrieval-quality/performance unverified.", "CLI-selected frozen authentic upstream document used after original docs site returned403. Public response Token IDs collected with metadata-only return_token_ids flag; sampling retained, no token-equality or arithmetic-attribution claim.", "Classification PR56 remains independent Draft with reproduced Core SIGSEGV; no dependency on its private/unmerged changes, no Framework or L2 rule modification.", "Additional independent exact PR68 candidatee2fea527 evidence:Native both originals each single+interactive complete112finite1024vectors,6QA/473tokens;Jittor first42-document embedding request producesEngineCoreSIGSEGV(-11)andHTTP500. This candidate evidence is separate from the preserved current-main meta-construction blocker.", "Candidate uses publicFramework0a23c241;1202installedsourcefiles andfullmodelweight rehashed unchanged. Explicitly rebuiltCore9eb6a7d forLinux5.14 differs from prior A successfulLinux6.1build;causeunknown,not proof of patch introduction or environmental harmlessness.", "Finalcandidatefallback NOT_COLLECTED afterCoredeath(pre0);noJittorembeddingoutput,noBpairedL2. LaterLlamaIndexsingleconnectionfailureisconsequenceofdeadservice,notsecondCorefailure;interactiveJittormodesNOT_RUN.", "PR68 staysDraft;bothsharedRewardpathriskandindependentRAGCorecrashblocksafeacceptance. OriginalsourceCI failuresremain;no dtype source-certificate regressions run after realL1failure. Historical A vectorauditpreservedseparately."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-applications-api-server"></a>

## API server

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r51 api four configurations](#execution-r51-api-four-configurations) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/applications/api_server/client.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original API server/client, San Francisco is a prompt,16tokens,temp0; four predeclared stream/nonstream x n1/n2 configurations", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both valid n1 modes have equal complete Token/text; both n2 modes fail on Native and Jittor"}; Not recorded | 98dff2a / 0a23c24 / c3d6d9f | ["Predeclared positive n2 range cannot complete: original client fixes temperature0 and vLLM rejects n>1 greedy. HTTP500 and original client errors retained on both backends; no n2 requirement silently deleted to obtain PASS.", "Both valid n1 modes pass with16 equal Native/Jittor Token/text outputs. Stream raw byte frames NOT_COLLECTED by async-generator profiler; original client successfully parsed16 JSON frames. Controller framing assertion is a collector failure, not another product error."] |
| `example:examples/applications/api_server/server.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original API server/client, San Francisco is a prompt,16tokens,temp0; four predeclared stream/nonstream x n1/n2 configurations", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both valid n1 modes have equal complete Token/text; both n2 modes fail on Native and Jittor"}; Not recorded | 98dff2a / 0a23c24 / c3d6d9f | ["Predeclared positive n2 range cannot complete: original client fixes temperature0 and vLLM rejects n>1 greedy. HTTP500 and original client errors retained on both backends; no n2 requirement silently deleted to obtain PASS.", "Both valid n1 modes pass with16 equal Native/Jittor Token/text outputs. Stream raw byte frames NOT_COLLECTED by async-generator profiler; original client successfully parsed16 JSON frames. Controller framing assertion is a collector failure, not another product error."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/applications/api_server/client.py` / cuda | reason: Complete the predeclared official demo API/client matrix without dropping failed configurations; target_level: L1; command: python /home/chk/jittor-lab/_state/support-api-server-b-r51/run_api.py jittor jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-api-server-b-r51/run_api.py native native_01; Native remaining streaming cases in native_remaining_02 | Unverified (previous baseline: Unsupported); ["Predeclared positive n2 range cannot complete: original client fixes temperature0 and vLLM rejects n>1 greedy. HTTP500 and original client errors retained on both backends; no n2 requirement silently deleted to obtain PASS.", "Both valid n1 modes pass with16 equal Native/Jittor Token/text outputs. Stream raw byte frames NOT_COLLECTED by async-generator profiler; original client successfully parsed16 JSON frames. Controller framing assertion is a collector failure, not another product error."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/applications/api_server/server.py` / cuda | reason: Complete the predeclared official demo API/client matrix without dropping failed configurations; target_level: L1; command: python /home/chk/jittor-lab/_state/support-api-server-b-r51/run_api.py jittor jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-api-server-b-r51/run_api.py native native_01; Native remaining streaming cases in native_remaining_02 | Unverified (previous baseline: Unsupported); ["Predeclared positive n2 range cannot complete: original client fixes temperature0 and vLLM rejects n>1 greedy. HTTP500 and original client errors retained on both backends; no n2 requirement silently deleted to obtain PASS.", "Both valid n1 modes pass with16 equal Native/Jittor Token/text outputs. Stream raw byte frames NOT_COLLECTED by async-generator profiler; original client successfully parsed16 JSON frames. Controller framing assertion is a collector failure, not another product error."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-embed-vision-embedding-offline-py"></a>

## Image and multimodal embeddings

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r99 jittor vision embedding offline](#execution-r99-jittor-vision-embedding-offline) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/pooling/embed/vision_embedding_offline.py` | {"models": [{"checkpoint": "Qwen/Qwen3-VL-2B-Instruct", "file_manifest_artifact": "private-evidence:r99/MODEL_IDENTITY.json", "file_manifest_sha256": "1dcb3fbb8db91bc64eabb1bf1266d093f09985f6a79f6face0d991b142960556", "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}], "parameters": {"attention_backend": "TRITON_ATTN", "convert": "embed", "dtype": "bfloat16", "enforce_eager": true, "gpu_memory_utilization": 0.35, "input": "Three original qwen3_vl branch text/image/image+text embedding calls; original cat_snow image and original prompts unchanged.", "max_model_len": 8192, "max_num_seqs": 1, "mm_encoder_attn_backend": "TORCH_SDPA", "runner": "pooling", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM", "comparison": "Same checkpoint, original image, inputs, BF16/TP1/eager, seed, attention backends and physical GPU; Native complete, Jittor construction fails.", "run_id": "r99_native_vision_embedding_offline"}; {"l2": "NOT_EVALUATED; all paired errors NOT_COLLECTED because no Jittor embedding outputs. No bitwise or new numerical threshold."} | 98dff2a / 0a23c24 / 5ae6632 | ["Actual Jittor L1 FAIL during converted Qwen3VL model construction: upstream submodule registration hook calls torch.nn.Module.to('meta'), rejected by public Framework. Owner and EngineCore exit 1; no embedding request completes.", "Native original qwen3_vl branch completes text, original cat_snow image, and image+text requests; three finite 2048-element vectors, CUDA BF16, owner/Core exit 0. Both backends used identical constructor settings and decoded original-image hash.", "Sibling vision_embedding_online.py is NOT_RUN because its converted pooling server has the same failed constructor prerequisite. Do not count unexecuted HTTP requests as additional client failures or assume they passed.", "L2 NOT_EVALUATED/NOT_COLLECTED: no Jittor embeddings, so Max/Mean/P99/RMSE/relative errors and cross-backend numerical/Token agreement are unavailable. Native vectors alone are not paired numerical evidence. Jittor fallback and post-load parameter placement were not captured.", "Representative Qwen3-VL-2B-Instruct with explicit convert=embed only; not the dedicated trained Qwen3-VL-Embedding-2B, VLM2Vec, CLIP, SigLIP or E5 checkpoints. No embedding-quality equivalence, default compilation, other dtype, or universal model claim.", "Known meta-conversion root in a newly affected workflow; safe Adapter-only alternative NOT_EVALUATED, not proven impossible. No draft PR #56/#68, stub opt-in, Framework edit or assertion change used."] |
| `example:examples/pooling/embed/vision_embedding_online.py` | {"models": [{"checkpoint": "Qwen/Qwen3-VL-2B-Instruct", "convert": "embed", "scope": "Planned same checkpoint as Offline, not the dedicated trained embedding model."}], "parameters": {"attention_backend": "TRITON_ATTN", "convert": "embed", "dtype": "bfloat16", "enforce_eager": true, "input": "Planned original qwen3_vl Online text/image/image+text messages; no Online HTTP request executed.", "runner": "pooling", "tensor_parallel_size": 1}} | {"backend": "Independent Native PyTorch-vLLM", "status": "NOT_RUN_FOR_ONLINE; Offline Native success is separate evidence."}; {"l2": "NOT_EVALUATED; both Online outputs NOT_COLLECTED."} | 98dff2a / 0a23c24 / 5ae6632 | ["No Online server or client run is claimed. The same selected Qwen3VL convert=embed constructor fails in actual Offline Jittor at Module.to('meta'); this is prerequisite evidence only, not an independently observed HTTP failure.", "Original Online qwen3_vl branch still requires model listing and all three text/image/image+text embedding requests. All are NOT_RUN; no Online fallback, device, exit or numerical observations are available.", "The original dedicated Qwen3-VL-Embedding-2B and alternative trained embedding checkpoints remain untested; no claim that every model or possible Adapter workaround is blocked."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/pooling/embed/vision_embedding_offline.py` / cuda | reason: Native completed all three selected original Offline calls; public Jittor converted-model constructor fails. Sibling Online remains prerequisite-blocked, not executed.; target_level: L2; command: python &lt;private-runner>/run_official.py jittor jittor_official_01; reference_command: python &lt;private-runner>/run_official.py native native_official_01 | Unverified (previous baseline: Blocked); ["Actual Jittor L1 FAIL during converted Qwen3VL model construction: upstream submodule registration hook calls torch.nn.Module.to('meta'), rejected by public Framework. Owner and EngineCore exit 1; no embedding request completes.", "Native original qwen3_vl branch completes text, original cat_snow image, and image+text requests; three finite 2048-element vectors, CUDA BF16, owner/Core exit 0. Both backends used identical constructor settings and decoded original-image hash.", "Sibling vision_embedding_online.py is NOT_RUN because its converted pooling server has the same failed constructor prerequisite. Do not count unexecuted HTTP requests as additional client failures or assume they passed.", "L2 NOT_EVALUATED/NOT_COLLECTED: no Jittor embeddings, so Max/Mean/P99/RMSE/relative errors and cross-backend numerical/Token agreement are unavailable. Native vectors alone are not paired numerical evidence. Jittor fallback and post-load parameter placement were not captured.", "Representative Qwen3-VL-2B-Instruct with explicit convert=embed only; not the dedicated trained Qwen3-VL-Embedding-2B, VLM2Vec, CLIP, SigLIP or E5 checkpoints. No embedding-quality equivalence, default compilation, other dtype, or universal model claim.", "Known meta-conversion root in a newly affected workflow; safe Adapter-only alternative NOT_EVALUATED, not proven impossible. No draft PR #56/#68, stub opt-in, Framework edit or assertion change used."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/pooling/embed/vision_embedding_online.py` / cuda | reason: Same declared BF16 converted-checkpoint pooling constructor already fails in Offline. Avoid repeating known initialization failure; retain exact Online requirements.; target_level: L2; command: python vision_embedding_online.py --model qwen3_vl; prerequisite: same declared Jittor pooling server, not launched; reference_command: python vision_embedding_online.py --model qwen3_vl; prerequisite: same declared Native pooling server, not launched | Blocked; ["No Online server or client run is claimed. The same selected Qwen3VL convert=embed constructor fails in actual Offline Jittor at Module.to('meta'); this is prerequisite evidence only, not an independently observed HTTP failure.", "Original Online qwen3_vl branch still requires model listing and all three text/image/image+text embedding requests. All are NOT_RUN; no Online fallback, device, exit or numerical observations are available.", "The original dedicated Qwen3-VL-Embedding-2B and alternative trained embedding checkpoints remain untested; no claim that every model or possible Adapter workaround is blocked."]; Prerequisite BLOCKED only; no run_id and no fabricated Online result. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-embed-openai-embedding-long-text"></a>

## Chunked long-text embeddings

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-classify"></a>

## Sequence classification

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r76 jittor classification offline](#execution-r76-jittor-classification-offline) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/basic/offline_inference/classify.py` | {"models": [{"checkpoint": "philschmid/tiny-bert-sst2-distilled", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-classification-b-r76/MODEL_IDENTITY.json", "file_manifest_sha256": "3d480019cd3f4c38290e17c6fbbcb298250b92bde64eda0d2ac47baa974734cc", "revision": "874eb28543ea7a7df80b6158bbf772d203efcab6", "weight_sha256": "e76203837509647859ac1f01a7cce7b48d09999ccae518040ec47f17cc31d58b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original four classification prompts,trained TinyBERT SST2 two-class checkpoint,FP32 TP1 eager pooling;Online original string/Token-ID client NOT_RUN.", "max_model_len": 128, "max_num_seqs": 2, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same frozen model/tokenizer and GPU4. Native four requests and two-class probabilities complete. Jittor has no probability outputs due engine initialization failure; no numerical equality or L2 completion claim.", "run_id": "r76_native_classification_offline"}; Not recorded | 98dff2a / 0a23c24 / 556b63d | ["L1 FAIL in Adapter buffers.py combined CUDA slot mapping:valid encoder-only pooling has num_kv_cache_groups0 and empty block tables,but wrapper indexes block_tables[0]. Native original explicitly handles zero groups.", "Native original four FP32 classification results,full input Token IDs,model parameter hashes and successful cleanup retained. Jittor33parameters are on CUDA,fallback0beforefailure;owner and EngineCore exit1.", "Official Online classification client is NOT_RUN because shared pooling EngineCore initialization fails. It is not recorded as an executed Online FAIL. No whole-task PASS.", "Jittor class probabilities and paired numerical differences NOT_COLLECTED;L2 NOT_EVALUATED. Classification outputs are probabilities/labels,not generated language Tokens.", "Native first run produced actual four outputs but B collector then failed; interrupted Jittor first supervisor lacks a final exit receipt. These attempts remain intact and are not used as successful official runs.", "Selected tiny trained SST2 checkpoint scope only;defaultQwen2.5-1.5B-apeach,othermodels/dtypes,visionclassification and performance not covered. No Framework or product fix included."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/basic/offline_inference/classify.py` / cuda | reason: Execute complete selected offline original before online;actual Adapter no-KV bug blocks engine initialization.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-classification-b-r76/run_classify.py jittor offline jittor_offline_02; reference_command: python /home/chk/jittor-lab/_state/support-classification-b-r76/run_classify.py native offline native_offline_02 | Unverified (previous baseline: Unsupported); ["L1 FAIL in Adapter buffers.py combined CUDA slot mapping:valid encoder-only pooling has num_kv_cache_groups0 and empty block tables,but wrapper indexes block_tables[0]. Native original explicitly handles zero groups.", "Native original four FP32 classification results,full input Token IDs,model parameter hashes and successful cleanup retained. Jittor33parameters are on CUDA,fallback0beforefailure;owner and EngineCore exit1.", "Official Online classification client is NOT_RUN because shared pooling EngineCore initialization fails. It is not recorded as an executed Online FAIL. No whole-task PASS.", "Jittor class probabilities and paired numerical differences NOT_COLLECTED;L2 NOT_EVALUATED. Classification outputs are probabilities/labels,not generated language Tokens.", "Native first run produced actual four outputs but B collector then failed; interrupted Jittor first supervisor lacks a final exit receipt. These attempts remain intact and are not used as successful official runs.", "Selected tiny trained SST2 checkpoint scope only;defaultQwen2.5-1.5B-apeach,othermodels/dtypes,visionclassification and performance not covered. No Framework or product fix included."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-classify-vision-classification-online-py"></a>

## Image classification

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-reward"></a>

## Sequence reward scoring

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r87 jittor sequence reward offline](#execution-r87-jittor-sequence-reward-offline) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/pooling/reward/sequence_reward_offline.py` | {"models": [{"checkpoint": "Skywork/Skywork-Reward-V2-Qwen3-0.6B", "revision": "8c14a4e9e6321deaf572544339b16b8d6bbe8886", "weight_sha256": "3d69b6b2547da609fabfe9fe21bf7f860bf7ceb5e0bb0a06fcf45005b7076988"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Four original offline prompts; original online input and chat messages, no generated-token output from pooling", "max_model_len": 1024, "max_num_seqs": 2, "runner": "pooling", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both Native originals complete; four Offline plus two Online finite scalar scores. No matched Jittor scores.", "run_id": "r87_native_sequence_reward_offline"}; {"l2": "NOT_EVALUATED: Jittor scalar rewards NOT_COLLECTED; no fabricated Max/Mean/P99/RMSE or threshold"} | 98dff2a / 0a23c24 / 81f5876 | ["Exact original default Skywork-Reward-V2-Qwen3-0.6B checkpoint used, not a substitute causal model. vLLM resolves its architecture via convert=classify; that path creates an unused LM head and calls to(meta), rejected by the public Framework.", "Jittor Offline original actually executed and failed before encode; Jittor Online client NOT_RUN after the same model-construction prerequisite. Do not count this as a second executed client FAIL.", "Native both unchanged originals completed: four offline FP32 scalar rewards, two online HTTP200 rewards. Native-only scores are not paired L2; Jittor values and successful placement/final fallback NOT_COLLECTED.", "Framework compatibility blocker established for this official checkpoint and selected configuration; no claim that an Adapter-local safe alternative is impossible. No Framework edit or stub opt-in.", "Earlier failed Transformers architecture probe reports missing torch.fx.proxy but discovery continued; final startup failure is meta conversion. Original log retained.", "Other dtypes/models/default precision, semantic reward quality and performance are unverified; exact original eager default retained. Classification PR56 remains separately Draft with unresolved SIGSEGV."] |
| `example:examples/pooling/reward/sequence_reward_online.py` | {"models": [{"checkpoint": "Skywork/Skywork-Reward-V2-Qwen3-0.6B", "revision": "8c14a4e9e6321deaf572544339b16b8d6bbe8886", "weight_sha256": "3d69b6b2547da609fabfe9fe21bf7f860bf7ceb5e0bb0a06fcf45005b7076988"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Four original offline prompts; original online input and chat messages, no generated-token output from pooling", "max_model_len": 1024, "max_num_seqs": 2, "runner": "pooling", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both Native originals complete; four Offline plus two Online finite scalar scores. No matched Jittor scores.", "run_id": "r87_native_sequence_reward_online"}; {"l2": "NOT_EVALUATED: Jittor scalar rewards NOT_COLLECTED; no fabricated Max/Mean/P99/RMSE or threshold"} | 98dff2a / 0a23c24 / 81f5876 | ["Exact original default Skywork-Reward-V2-Qwen3-0.6B checkpoint used, not a substitute causal model. vLLM resolves its architecture via convert=classify; that path creates an unused LM head and calls to(meta), rejected by the public Framework.", "Jittor Offline original actually executed and failed before encode; Jittor Online client NOT_RUN after the same model-construction prerequisite. Do not count this as a second executed client FAIL.", "Native both unchanged originals completed: four offline FP32 scalar rewards, two online HTTP200 rewards. Native-only scores are not paired L2; Jittor values and successful placement/final fallback NOT_COLLECTED.", "Framework compatibility blocker established for this official checkpoint and selected configuration; no claim that an Adapter-local safe alternative is impossible. No Framework edit or stub opt-in.", "Earlier failed Transformers architecture probe reports missing torch.fx.proxy but discovery continued; final startup failure is meta conversion. Original log retained.", "Other dtypes/models/default precision, semantic reward quality and performance are unverified; exact original eager default retained. Classification PR56 remains separately Draft with unresolved SIGSEGV."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/pooling/reward/sequence_reward_offline.py` / cuda | reason: Both official sequence reward sources and exact official default checkpoint selected; shared Jittor constructor failure bounded and retained.; target_level: L2; command: Official Offline original executed via unchanged CLI; Online NOT_RUN after shared model construction failure; reference_command: Official Offline original plus Online original client with both input styles; exact redacted command in Native execution records | Unverified (previous baseline: Blocked); ["Exact original default Skywork-Reward-V2-Qwen3-0.6B checkpoint used, not a substitute causal model. vLLM resolves its architecture via convert=classify; that path creates an unused LM head and calls to(meta), rejected by the public Framework.", "Jittor Offline original actually executed and failed before encode; Jittor Online client NOT_RUN after the same model-construction prerequisite. Do not count this as a second executed client FAIL.", "Native both unchanged originals completed: four offline FP32 scalar rewards, two online HTTP200 rewards. Native-only scores are not paired L2; Jittor values and successful placement/final fallback NOT_COLLECTED.", "Framework compatibility blocker established for this official checkpoint and selected configuration; no claim that an Adapter-local safe alternative is impossible. No Framework edit or stub opt-in.", "Earlier failed Transformers architecture probe reports missing torch.fx.proxy but discovery continued; final startup failure is meta conversion. Original log retained.", "Other dtypes/models/default precision, semantic reward quality and performance are unverified; exact original eager default retained. Classification PR56 remains separately Draft with unresolved SIGSEGV."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/pooling/reward/sequence_reward_online.py` / cuda | reason: Both official sequence reward sources and exact official default checkpoint selected; shared Jittor constructor failure bounded and retained.; target_level: L2; command: Official Offline original executed via unchanged CLI; Online NOT_RUN after shared model construction failure; reference_command: Official Offline original plus Online original client with both input styles; exact redacted command in Native execution records | Unverified (previous baseline: Blocked); ["Exact original default Skywork-Reward-V2-Qwen3-0.6B checkpoint used, not a substitute causal model. vLLM resolves its architecture via convert=classify; that path creates an unused LM head and calls to(meta), rejected by the public Framework.", "Jittor Offline original actually executed and failed before encode; Jittor Online client NOT_RUN after the same model-construction prerequisite. Do not count this as a second executed client FAIL.", "Native both unchanged originals completed: four offline FP32 scalar rewards, two online HTTP200 rewards. Native-only scores are not paired L2; Jittor values and successful placement/final fallback NOT_COLLECTED.", "Framework compatibility blocker established for this official checkpoint and selected configuration; no claim that an Adapter-local safe alternative is impossible. No Framework edit or stub opt-in.", "Earlier failed Transformers architecture probe reports missing torch.fx.proxy but discovery continued; final startup failure is meta conversion. Original log retained.", "Other dtypes/models/default precision, semantic reward quality and performance are unverified; exact original eager default retained. Classification PR56 remains separately Draft with unresolved SIGSEGV."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-reward-token-reward-offline-py"></a>

## Token-level reward scoring

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-speech-to-text-openai"></a>

## Speech transcription and translation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r77 jittor whisper service prerequisite](#execution-r77-jittor-whisper-service-prerequisite) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/speech_to_text/openai/openai_transcription_client.py` | {"models": [{"checkpoint": "openai/whisper-tiny", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-speech-openai-b-r77/MODEL_IDENTITY.json", "file_manifest_sha256": "94267e86dc7eed157c6b611dc53683cd4066b79d1970b498680c49fede367482", "revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "weight_sha256": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"}], "parameters": {"attention_backend": "TRITON_ATTN", "audio_assets": ["mary_had_lamb", "winning_call", "azacinto_foscolo"], "dtype": "float32", "enforce_eager": true, "input": "Unchanged original transcription main,synchronous and streaming paths with officialaudio;JittorclientsNOT_RUNbecause sharedencoderwarmupfails.", "max_model_len": 448, "max_num_batched_tokens": 2048, "max_num_seqs": 1, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same frozen Whisper-tiny checkpoint,audioassets,FP32 TP1 eager/TRITON_ATTN,physicalGPU andserverconfig. Native original sync/stream paths complete;Jittor service fails before requestso no pairedoutput.", "run_id": "r77_native_speech_transcription"}; {"l2": "NOT_EVALUATED;JittorLogits/textNOT_COLLECTED. Native four full first-step arrays preserved;no inventedmetrics or numericalPASS."} | 98dff2a / 0a23c24 / 71f102f | ["Shared vllm serve prerequisite genuinely fails in WhisperEncoder profiling:official unbatched(C,L)input is rejected by public Framework Conv1d requiring(N,C,L). Actual model139parameters are CUDA FP32;server/EngineCoreexit1.", "Jittor original synchronous/streaming clients were NOT_RUN because service never became ready;do not count these unexecutedrequests as separate clientFAILs. Bothofficialsources are dependencyBLOCKED,notaccepted.", "Native unmodified two original mains complete four realaudio requests. Full TokenIDs/text,rawfirst-stepLogits,JSON/SSE chunks and actualexit0 retained. Whisper-tiny is not a transcription/translation-quality benchmark.", "Native translation stream reaches the original model448Token sequence cap,produces444generatedTokens and finish_reason=length;this truncation remains explicit. No silent omission or qualityclaim.", "Selected publicWhisper-tiny FP32 TP1 eager scope only;defaultlarge-v3,othermodels/dtypes/TP,optionalhotwords/prompt,non-openai rawtranscriptionbranch anddefaultcompile unverified.", "Initial Native512tokenbudget and JittorNO_BUILD missingBLAS attempts are preparationerrors retained unchanged. OfficialCLI2048budget and explicitpublicbootstrap resolved them beforeacceptedmodelattempt.", "Cross-backendL2NOT_EVALUATED: noJittorRaw/Processed/Logprobs/text/Tokenoutputs. Nativearraysalone do notsupporterrorstatistics. Backwardnotapplicabletoinference. NoFramework/product/tolerancechange."] |
| `example:examples/speech_to_text/openai/openai_translation_client.py` | {"models": [{"checkpoint": "openai/whisper-tiny", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-speech-openai-b-r77/MODEL_IDENTITY.json", "file_manifest_sha256": "94267e86dc7eed157c6b611dc53683cd4066b79d1970b498680c49fede367482", "revision": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "weight_sha256": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"}], "parameters": {"attention_backend": "TRITON_ATTN", "audio_assets": ["mary_had_lamb", "winning_call", "azacinto_foscolo"], "dtype": "float32", "enforce_eager": true, "input": "Unchanged original translation main,synchronous and streaming paths with officialaudio;JittorclientsNOT_RUNbecause sharedencoderwarmupfails.", "max_model_len": 448, "max_num_batched_tokens": 2048, "max_num_seqs": 1, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same frozen Whisper-tiny checkpoint,audioassets,FP32 TP1 eager/TRITON_ATTN,physicalGPU andserverconfig. Native original sync/stream paths complete;Jittor service fails before requestso no pairedoutput.", "run_id": "r77_native_speech_translation"}; {"l2": "NOT_EVALUATED;JittorLogits/textNOT_COLLECTED. Native four full first-step arrays preserved;no inventedmetrics or numericalPASS."} | 98dff2a / 0a23c24 / 71f102f | ["Shared vllm serve prerequisite genuinely fails in WhisperEncoder profiling:official unbatched(C,L)input is rejected by public Framework Conv1d requiring(N,C,L). Actual model139parameters are CUDA FP32;server/EngineCoreexit1.", "Jittor original synchronous/streaming clients were NOT_RUN because service never became ready;do not count these unexecutedrequests as separate clientFAILs. Bothofficialsources are dependencyBLOCKED,notaccepted.", "Native unmodified two original mains complete four realaudio requests. Full TokenIDs/text,rawfirst-stepLogits,JSON/SSE chunks and actualexit0 retained. Whisper-tiny is not a transcription/translation-quality benchmark.", "Native translation stream reaches the original model448Token sequence cap,produces444generatedTokens and finish_reason=length;this truncation remains explicit. No silent omission or qualityclaim.", "Selected publicWhisper-tiny FP32 TP1 eager scope only;defaultlarge-v3,othermodels/dtypes/TP,optionalhotwords/prompt,non-openai rawtranscriptionbranch anddefaultcompile unverified.", "Initial Native512tokenbudget and JittorNO_BUILD missingBLAS attempts are preparationerrors retained unchanged. OfficialCLI2048budget and explicitpublicbootstrap resolved them beforeacceptedmodelattempt.", "Cross-backendL2NOT_EVALUATED: noJittorRaw/Processed/Logprobs/text/Tokenoutputs. Nativearraysalone do notsupporterrorstatistics. Backwardnotapplicabletoinference. NoFramework/product/tolerancechange."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/speech_to_text/openai/openai_transcription_client.py` / cuda | reason: Bothoriginalclientmains selected;independentNativecomplete but sharedJittorserviceinitialization fails on publicConv1dinputsemantics.; target_level: L2; command: python3.11 -B /home/chk/jittor-lab/_state/support-speech-openai-b-r77/run_speech.py jittor jittor_02; reference_command: python3.11 -B /home/chk/jittor-lab/_state/support-speech-openai-b-r77/run_speech.py native native_02 | Unverified (previous baseline: Blocked); ["Shared vllm serve prerequisite genuinely fails in WhisperEncoder profiling:official unbatched(C,L)input is rejected by public Framework Conv1d requiring(N,C,L). Actual model139parameters are CUDA FP32;server/EngineCoreexit1.", "Jittor original synchronous/streaming clients were NOT_RUN because service never became ready;do not count these unexecutedrequests as separate clientFAILs. Bothofficialsources are dependencyBLOCKED,notaccepted.", "Native unmodified two original mains complete four realaudio requests. Full TokenIDs/text,rawfirst-stepLogits,JSON/SSE chunks and actualexit0 retained. Whisper-tiny is not a transcription/translation-quality benchmark.", "Native translation stream reaches the original model448Token sequence cap,produces444generatedTokens and finish_reason=length;this truncation remains explicit. No silent omission or qualityclaim.", "Selected publicWhisper-tiny FP32 TP1 eager scope only;defaultlarge-v3,othermodels/dtypes/TP,optionalhotwords/prompt,non-openai rawtranscriptionbranch anddefaultcompile unverified.", "Initial Native512tokenbudget and JittorNO_BUILD missingBLAS attempts are preparationerrors retained unchanged. OfficialCLI2048budget and explicitpublicbootstrap resolved them beforeacceptedmodelattempt.", "Cross-backendL2NOT_EVALUATED: noJittorRaw/Processed/Logprobs/text/Tokenoutputs. Nativearraysalone do notsupporterrorstatistics. Backwardnotapplicabletoinference. NoFramework/product/tolerancechange."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/speech_to_text/openai/openai_translation_client.py` / cuda | reason: Bothoriginalclientmains selected;independentNativecomplete but sharedJittorserviceinitialization fails on publicConv1dinputsemantics.; target_level: L2; command: python3.11 -B /home/chk/jittor-lab/_state/support-speech-openai-b-r77/run_speech.py jittor jittor_02; reference_command: python3.11 -B /home/chk/jittor-lab/_state/support-speech-openai-b-r77/run_speech.py native native_02 | Unverified (previous baseline: Blocked); ["Shared vllm serve prerequisite genuinely fails in WhisperEncoder profiling:official unbatched(C,L)input is rejected by public Framework Conv1d requiring(N,C,L). Actual model139parameters are CUDA FP32;server/EngineCoreexit1.", "Jittor original synchronous/streaming clients were NOT_RUN because service never became ready;do not count these unexecutedrequests as separate clientFAILs. Bothofficialsources are dependencyBLOCKED,notaccepted.", "Native unmodified two original mains complete four realaudio requests. Full TokenIDs/text,rawfirst-stepLogits,JSON/SSE chunks and actualexit0 retained. Whisper-tiny is not a transcription/translation-quality benchmark.", "Native translation stream reaches the original model448Token sequence cap,produces444generatedTokens and finish_reason=length;this truncation remains explicit. No silent omission or qualityclaim.", "Selected publicWhisper-tiny FP32 TP1 eager scope only;defaultlarge-v3,othermodels/dtypes/TP,optionalhotwords/prompt,non-openai rawtranscriptionbranch anddefaultcompile unverified.", "Initial Native512tokenbudget and JittorNO_BUILD missingBLAS attempts are preparationerrors retained unchanged. OfficialCLI2048budget and explicitpublicbootstrap resolved them beforeacceptedmodelattempt.", "Cross-backendL2NOT_EVALUATED: noJittorRaw/Processed/Logprobs/text/Tokenoutputs. Nativearraysalone do notsupporterrorstatistics. Backwardnotapplicabletoinference. NoFramework/product/tolerancechange."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-speech-to-text-realtime"></a>

## Realtime speech recognition

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-prompt-embed"></a>

## Prompt embedding inputs

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r71 jittor prompt offline](#execution-r71-jittor-prompt-offline)<br>[Jittor — r71 jittor prompt online](#execution-r71-jittor-prompt-online) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-prompt-embed-b-r71/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float16", "embedding_dtype": "bfloat16", "enable_prompt_embeds": true, "enforce_eager": true, "input": "Unchanged official Chat user-content embedding and Completion fully chat-templated embedding; temperature=0, max_tokens=6, server max_model_len=4096.", "max_model_len": 4096, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same checkpoint, tokenizer, generation configuration, input embedding arrays, actual model positions/FP16 embedding inputs and physical GPU. Discrete output differences and full first-step Raw errors are retained.", "run_id": "r71_native_prompt_online"}; {"l2": "Descriptive BF16 embedding and FP16 Raw numerical audits are reported separately. This is not a threshold or bitwise verdict. Shape, dtype, enablement, HTTP, request count and lifecycle assertions remain exact."} | 98dff2a / 0a23c24 / cea32c9 | ["The unchanged official Online client uses the common independent Native CPU Python environment to construct and serialize payloads for both backends. Jittor server deserialization, model execution and API behavior are tested; executing that client itself under the Jittor frontend is NOT_RUN.", "Declared Qwen3-0.6B representative configuration only. Original gated meta-llama/Llama-3.2-1B-Instruct, default compilation, other models/dtypes/TP remain unverified. This does not claim the original Llama configuration passed.", "Actual Transformers producer embeddings are BF16; model computation and captured compute_logits output are FP16. Stored float32 arrays preserve these values, not FP32 computation. Full BF16 inputs and first scheduler-step Raw FP16 outputs only; later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED.", "No bitwise or universal numeric threshold is applied. Selected original scripts and all their required single/batch or Chat/Completion workflows are covered; output quality, performance and sparse prompt embeddings are not claimed.", "Only ordinary dense Torch ZIP archives with supported rebuild/storage globals are accepted online. Sparse COO/CSR and quantized archives are explicitly rejected, not silently treated as dense. Dynamic pickle globals and nonstandard serialization protocols remain unsupported.", "Native Offline emits the upstream destroy_process_group warning on process exit. Online Native and Jittor both log asynchronous output-handler EngineDeadError after requested SIGINT shutdown. All requests complete first and actual client/server/EngineCore exits are 0; raw logs retain this shared known shutdown anomaly. Agent A owns the separate shutdown investigation.", "Online client original responses omit Token IDs. Two separately labeled deterministic requests use return_token_ids and reproduce original text;these additional requests are not called official originals. Raw arrays cover only the two original requests."] |
| `example:examples/features/prompt_embed/prompt_embed_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-prompt-embed-b-r71/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float16", "embedding_dtype": "bfloat16", "enable_prompt_embeds": true, "enforce_eager": true, "input": "Unchanged official single prompt and three-request batch with actual BF16 prompt embeddings", "max_model_len": 40960, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same checkpoint, tokenizer, generation configuration, input embedding arrays, actual model positions/FP16 embedding inputs and physical GPU. Discrete output differences and full first-step Raw errors are retained.", "run_id": "r71_native_prompt_offline"}; {"l2": "Descriptive BF16 embedding and FP16 Raw numerical audits are reported separately. This is not a threshold or bitwise verdict. Shape, dtype, enablement, HTTP, request count and lifecycle assertions remain exact."} | 98dff2a / 0a23c24 / cea32c9 | ["The unchanged official Online client uses the common independent Native CPU Python environment to construct and serialize payloads for both backends. Jittor server deserialization, model execution and API behavior are tested; executing that client itself under the Jittor frontend is NOT_RUN.", "Declared Qwen3-0.6B representative configuration only. Original gated meta-llama/Llama-3.2-1B-Instruct, default compilation, other models/dtypes/TP remain unverified. This does not claim the original Llama configuration passed.", "Actual Transformers producer embeddings are BF16; model computation and captured compute_logits output are FP16. Stored float32 arrays preserve these values, not FP32 computation. Full BF16 inputs and first scheduler-step Raw FP16 outputs only; later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED.", "No bitwise or universal numeric threshold is applied. Selected original scripts and all their required single/batch or Chat/Completion workflows are covered; output quality, performance and sparse prompt embeddings are not claimed.", "Only ordinary dense Torch ZIP archives with supported rebuild/storage globals are accepted online. Sparse COO/CSR and quantized archives are explicitly rejected, not silently treated as dense. Dynamic pickle globals and nonstandard serialization protocols remain unsupported.", "Native Offline emits the upstream destroy_process_group warning on process exit. Online Native and Jittor both log asynchronous output-handler EngineDeadError after requested SIGINT shutdown. All requests complete first and actual client/server/EngineCore exits are 0; raw logs retain this shared known shutdown anomaly. Agent A owns the separate shutdown investigation.", "Original LLM.generate default sampling was preserved. Single and three-item batch each execute the original default 16-Token cap;finish_reason=length is intentional and all64 generated Token IDs are retained."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py` / cuda | reason: All official source workflows complete in explicitly declared Qwen3 dense prompt embedding scope;both group members required,not only one representative source.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-prompt-embed-b-r71/run_online_pair.py jittor jittor-online-r1; reference_command: python /home/chk/jittor-lab/_state/support-prompt-embed-b-r71/run_online_pair.py native native-online-r1 | Unverified (previous baseline: Verified); ["The unchanged official Online client uses the common independent Native CPU Python environment to construct and serialize payloads for both backends. Jittor server deserialization, model execution and API behavior are tested; executing that client itself under the Jittor frontend is NOT_RUN.", "Declared Qwen3-0.6B representative configuration only. Original gated meta-llama/Llama-3.2-1B-Instruct, default compilation, other models/dtypes/TP remain unverified. This does not claim the original Llama configuration passed.", "Actual Transformers producer embeddings are BF16; model computation and captured compute_logits output are FP16. Stored float32 arrays preserve these values, not FP32 computation. Full BF16 inputs and first scheduler-step Raw FP16 outputs only; later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED.", "No bitwise or universal numeric threshold is applied. Selected original scripts and all their required single/batch or Chat/Completion workflows are covered; output quality, performance and sparse prompt embeddings are not claimed.", "Only ordinary dense Torch ZIP archives with supported rebuild/storage globals are accepted online. Sparse COO/CSR and quantized archives are explicitly rejected, not silently treated as dense. Dynamic pickle globals and nonstandard serialization protocols remain unsupported.", "Native Offline emits the upstream destroy_process_group warning on process exit. Online Native and Jittor both log asynchronous output-handler EngineDeadError after requested SIGINT shutdown. All requests complete first and actual client/server/EngineCore exits are 0; raw logs retain this shared known shutdown anomaly. Agent A owns the separate shutdown investigation.", "Online client original responses omit Token IDs. Two separately labeled deterministic requests use return_token_ids and reproduce original text;these additional requests are not called official originals. Raw arrays cover only the two original requests."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/features/prompt_embed/prompt_embed_offline.py` / cuda | reason: All official source workflows complete in explicitly declared Qwen3 dense prompt embedding scope;both group members required,not only one representative source.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-prompt-embed-b-r71/run_pair.py jittor; reference_command: python /home/chk/jittor-lab/_state/support-prompt-embed-b-r71/run_pair.py native | Unverified (previous baseline: Verified); ["The unchanged official Online client uses the common independent Native CPU Python environment to construct and serialize payloads for both backends. Jittor server deserialization, model execution and API behavior are tested; executing that client itself under the Jittor frontend is NOT_RUN.", "Declared Qwen3-0.6B representative configuration only. Original gated meta-llama/Llama-3.2-1B-Instruct, default compilation, other models/dtypes/TP remain unverified. This does not claim the original Llama configuration passed.", "Actual Transformers producer embeddings are BF16; model computation and captured compute_logits output are FP16. Stored float32 arrays preserve these values, not FP32 computation. Full BF16 inputs and first scheduler-step Raw FP16 outputs only; later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED.", "No bitwise or universal numeric threshold is applied. Selected original scripts and all their required single/batch or Chat/Completion workflows are covered; output quality, performance and sparse prompt embeddings are not claimed.", "Only ordinary dense Torch ZIP archives with supported rebuild/storage globals are accepted online. Sparse COO/CSR and quantized archives are explicitly rejected, not silently treated as dense. Dynamic pickle globals and nonstandard serialization protocols remain unsupported.", "Native Offline emits the upstream destroy_process_group warning on process exit. Online Native and Jittor both log asynchronous output-handler EngineDeadError after requested SIGINT shutdown. All requests complete first and actual client/server/EngineCore exits are 0; raw logs retain this shared known shutdown anomaly. Agent A owns the separate shutdown investigation.", "Original LLM.generate default sampling was preserved. Single and three-item batch each execute the original default 16-Token cap;finish_reason=length is intentional and all64 generated Token IDs are retained."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-logits-processor"></a>

## Custom logits processing

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-pause-resume"></a>

## Pause and resume

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r56 jittor pause dp4](#execution-r56-jittor-pause-dp4)<br>[Jittor — r56 jittor pause offline](#execution-r56-jittor-pause-offline) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/pause_resume/data_parallel_pause_resume.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"data_parallel_size": 4, "dtype": "float16", "enforce_eager": true, "gpu_memory_utilization": 0.5, "input": "Unmodified official DP HTTP client; original story prompt,max_tokens50,streaming anddefault SamplingParams,OPT125M autoFP16,eager,DP4/TP1. Same public server memory utilization0.5 on GPU0/1/5/6; original3-second keep/resume. No script/allocator/assertion changes.", "seed": 0, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same official source/checkpoint/tokenizer,input,autoFP16,TP,eager,seed,DP/resource options andphysical GPU set. Compare pause/complete behavior andretain all actual output/lifecycle differences; no model-accuracy claim.", "run_id": "r56_native_pause_dp4"}; Not recorded | 98dff2a / 0a23c24 / 37fe802 | ["Complete selected DP4/TP1 official client workflow against matched public gpu-memory-utilization0.5 server. This budget is an existing public EngineArgs resource option, not a safety-assertion bypass.", "Default DP4 utilization0.92 is an actual failed configuration retained at jittor_dp4_01:16.48GiB free&lt;20.26GiB requested. No default-DP acceptance claim. Native default0.92 independently passes; this is an Adapter initialization/memory overhead limitation.", "Native pause gap3.07154s, Jittor16.91251s. HTTP resume200 precedes Jittor first resumed text by13.82533s versusNative0.01052s. Cause NOT_LOCALIZED; no latency/performance acceptance or unsupported attribution to a specific kernel.", "Client/server,four API owners andfour EngineCore processes exit0. Upstream shutdown intentionally SIGTERM-terminates its DP coordinator; both actual Process records are-15. Never relabeled0. Nested model-worker OS exit codes not separately collected; original executor logs all workers exited gracefully.", "Complete response text and final finish_reason captured. Nonempty text chunks are not token counts. The unchanged streaming client does not request Token IDs or Logprobs; those,first Token divergence andtensor nonfinite status remain NOT_COLLECTED.", "Task scope is scheduling/protocol behavior. Model Logits/Logprobs,tensor NaN/Inf andKV byte identity NOT_COLLECTED; numerical L2 not_applicable with reason,not descriptive_complete or threshold PASS. Other models/dtypes/TP andL3/L4 remain unverified."] |
| `example:examples/features/pause_resume/pause_resume_offline.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"data_parallel_size": 1, "dtype": "float16", "enforce_eager": true, "input": "Unmodified official offline main; original story prompt,30-token ignore_eos SamplingParams(temperature1),engine seed0,autoFP16/TP1/eager,original3-second pause keep/resume with gap>=2.7. Actual matched GPU4 Native/Jittor.", "seed": 0, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same official source/checkpoint/tokenizer,input,autoFP16,TP,eager,seed,DP/resource options andphysical GPU set. Compare pause/complete behavior andretain all actual output/lifecycle differences; no model-accuracy claim.", "run_id": "r56_native_pause_offline"}; Not recorded | 98dff2a / 0a23c24 / 37fe802 | ["Official default offline workflow completely passes. Native/Jittor sampled outputs first differ at token8; all30 tokens and texts retained. Jittor observed repeats exact; Native self-repeat NOT_RUN. After divergence later token differences are not independent arithmetic-error samples.", "Cold Jittor run01 gap16.99782s/elapsed310.36s, warm run02 gap3.09610s/elapsed68.49s; instrumented run03 gap3.26359s/elapsed106.78s. These include process/import/observer overhead and are not isolated kernel timings or performance acceptance.", "No Humming background GPU build processes observed; actual worker memory snapshots satisfy the unchanged safety inequality. Foreground NVRTC source build succeeds. Broader Humming launcher foreground load fails on both public main and candidate; this unquantized OPT/TRITON route does not use it.", "Task scope is scheduling/protocol behavior. Model Logits/Logprobs,tensor NaN/Inf andKV byte identity NOT_COLLECTED; numerical L2 not_applicable with reason,not descriptive_complete or threshold PASS. Other models/dtypes/TP andL3/L4 remain unverified."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/pause_resume/data_parallel_pause_resume.py` / cuda | reason: Complete every condition of this original official source in declared resource configuration; its sibling source is independently covered before whole-group support.; target_level: L1; command: B_DP_GPU_UTILIZATION=0.5 python /home/chk/jittor-lab/_state/support-pause-resume-pr34-b-r56/run_dp.py jittor jittor_dp4_half_02; reference_command: B_DP_GPU_UTILIZATION=0.5 python /home/chk/jittor-lab/_state/support-pause-resume-pr34-b-r56/run_dp.py native native_dp4_half_01 | Unverified (previous baseline: Verified); ["Complete selected DP4/TP1 official client workflow against matched public gpu-memory-utilization0.5 server. This budget is an existing public EngineArgs resource option, not a safety-assertion bypass.", "Default DP4 utilization0.92 is an actual failed configuration retained at jittor_dp4_01:16.48GiB free&lt;20.26GiB requested. No default-DP acceptance claim. Native default0.92 independently passes; this is an Adapter initialization/memory overhead limitation.", "Native pause gap3.07154s, Jittor16.91251s. HTTP resume200 precedes Jittor first resumed text by13.82533s versusNative0.01052s. Cause NOT_LOCALIZED; no latency/performance acceptance or unsupported attribution to a specific kernel.", "Client/server,four API owners andfour EngineCore processes exit0. Upstream shutdown intentionally SIGTERM-terminates its DP coordinator; both actual Process records are-15. Never relabeled0. Nested model-worker OS exit codes not separately collected; original executor logs all workers exited gracefully.", "Complete response text and final finish_reason captured. Nonempty text chunks are not token counts. The unchanged streaming client does not request Token IDs or Logprobs; those,first Token divergence andtensor nonfinite status remain NOT_COLLECTED.", "Task scope is scheduling/protocol behavior. Model Logits/Logprobs,tensor NaN/Inf andKV byte identity NOT_COLLECTED; numerical L2 not_applicable with reason,not descriptive_complete or threshold PASS. Other models/dtypes/TP andL3/L4 remain unverified."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/features/pause_resume/pause_resume_offline.py` / cuda | reason: Complete every condition of this original official source in declared resource configuration; its sibling source is independently covered before whole-group support.; target_level: L1; command: B_PAUSE_WARM_CACHE=1 python /home/chk/jittor-lab/_state/support-pause-resume-pr34-b-r56/monitor_pause.py jittor jittor_offline_03; reference_command: python /home/chk/jittor-lab/_state/support-pause-resume-pr34-b-r56/monitor_pause.py native native_offline_01 | Unverified (previous baseline: Verified); ["Official default offline workflow completely passes. Native/Jittor sampled outputs first differ at token8; all30 tokens and texts retained. Jittor observed repeats exact; Native self-repeat NOT_RUN. After divergence later token differences are not independent arithmetic-error samples.", "Cold Jittor run01 gap16.99782s/elapsed310.36s, warm run02 gap3.09610s/elapsed68.49s; instrumented run03 gap3.26359s/elapsed106.78s. These include process/import/observer overhead and are not isolated kernel timings or performance acceptance.", "No Humming background GPU build processes observed; actual worker memory snapshots satisfy the unchanged safety inequality. Foreground NVRTC source build succeeds. Broader Humming launcher foreground load fails on both public main and candidate; this unquantized OPT/TRITON route does not use it.", "Task scope is scheduling/protocol behavior. Model Logits/Logprobs,tensor NaN/Inf andKV byte identity NOT_COLLECTED; numerical L2 not_applicable with reason,not descriptive_complete or threshold PASS. Other models/dtypes/TP andL3/L4 remain unverified."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-reset-kv"></a>

## KV cache reset

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r48 reset api numeric](#execution-r48-reset-api-numeric) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/reset_kv/reset_kv_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Qwen3-0.6B FP32 TP1 TRITON_ATTN eager seed7; two 451-token repeated prompts max_tokens16; top_k/presence request max_tokens128; n2/top_p/frequency request max_tokens128", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same official source, checkpoint, FP32, TP1, seed, arguments and physical GPU; all returned numeric values audited", "run_id": "r48_native_reset"}; {"l2": "complete descriptive audit for required returned outputs; no atol/rtol or numerical threshold PASS"} | 98dff2a / 0a23c24 / e86157d | ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Four low-probability prompt-token rank differences are recorded; no top-1 candidate-set change, Token divergence or nonfinite value. The official main prints only the final n=2 completion event.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/reset_kv/reset_kv_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py jittor reset reset_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py native reset reset_native_01 | Unverified (previous baseline: Verified); ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Four low-probability prompt-token rank differences are recorded; no top-1 candidate-set change, Token divergence or nonfinite value. The official main prints only the final n=2 completion event.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-sharded-state"></a>

## Sharded state loading and saving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r55 sharded state completeness failure](#execution-r55-sharded-state-completeness-failure) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/sharded_state/load_sharded_state_offline.py` | {"models": [{"checkpoint": "/home/chk/models/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Official save/reload,150MB requested shard size, same single prompt16-token greedy;338 Native unique arrays versus226 Jittor;112 missing scale buffers.", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same GPU1/checkpoint/FP32.226 common arrays byte-identical and16 generated Token IDs exact; neither compensates for112 omitted persistent scale buffers."}; Not recorded | 98dff2a / 0a23c24 / 88e2c05 | ["L1 FAIL:112 registered Attention scale buffers missing from checkpoint. Native original filters the tied embedding/lm_head alias, hence338 unique arrays from339 model state entries; this intentional alias filtering is distinct from the112 omission.", "Both original commands and16-token inference exit0 with zero fallback; current traversal also hides missing buffers on reload, so success is insufficient. All four actual command receipts retained.", "Full L2 state audit incomplete because112 arrays do not exist.226 common FP32 arrays have exact hashes. No private Framework patch used; Adapter-local fix requested from A."] |
| `example:examples/features/sharded_state/save_sharded_state_offline.py` | {"models": [{"checkpoint": "/home/chk/models/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Official save/reload,150MB requested shard size, same single prompt16-token greedy;338 Native unique arrays versus226 Jittor;112 missing scale buffers.", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same GPU1/checkpoint/FP32.226 common arrays byte-identical and16 generated Token IDs exact; neither compensates for112 omitted persistent scale buffers."}; Not recorded | 98dff2a / 0a23c24 / 88e2c05 | ["L1 FAIL:112 registered Attention scale buffers missing from checkpoint. Native original filters the tied embedding/lm_head alias, hence338 unique arrays from339 model state entries; this intentional alias filtering is distinct from the112 omission.", "Both original commands and16-token inference exit0 with zero fallback; current traversal also hides missing buffers on reload, so success is insufficient. All four actual command receipts retained.", "Full L2 state audit incomplete because112 arrays do not exist.226 common FP32 arrays have exact hashes. No private Framework patch used; Adapter-local fix requested from A."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/sharded_state/load_sharded_state_offline.py` / cuda | reason: Run both official CLI save and reload on public Framework; verify persistent buffers rather than process return alone.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py jittor save jittor_save_01; python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py jittor load jittor_load_01; reference_command: python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py native save native_save_01; python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py native load native_load_01 | Unverified (previous baseline: Unsupported); ["L1 FAIL:112 registered Attention scale buffers missing from checkpoint. Native original filters the tied embedding/lm_head alias, hence338 unique arrays from339 model state entries; this intentional alias filtering is distinct from the112 omission.", "Both original commands and16-token inference exit0 with zero fallback; current traversal also hides missing buffers on reload, so success is insufficient. All four actual command receipts retained.", "Full L2 state audit incomplete because112 arrays do not exist.226 common FP32 arrays have exact hashes. No private Framework patch used; Adapter-local fix requested from A."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/features/sharded_state/save_sharded_state_offline.py` / cuda | reason: Run both official CLI save and reload on public Framework; verify persistent buffers rather than process return alone.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py jittor save jittor_save_01; python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py jittor load jittor_load_01; reference_command: python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py native save native_save_01; python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_shard.py native load native_load_01 | Unverified (previous baseline: Unsupported); ["L1 FAIL:112 registered Attention scale buffers missing from checkpoint. Native original filters the tied embedding/lm_head alias, hence338 unique arrays from339 model state entries; this intentional alias filtering is distinct from the112 omission.", "Both original commands and16-token inference exit0 with zero fallback; current traversal also hides missing buffers on reload, so success is insufficient. All four actual command receipts retained.", "Full L2 state audit incomplete because112 arrays do not exist.226 common FP32 arrays have exact hashes. No private Framework patch used; Adapter-local fix requested from A."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-tool-calling-openai-responses-client-with-mcp-tools-py"></a>

## MCP tool calling

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deployment-async-llm-streaming-py"></a>

## Asynchronous streaming engine

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r143 jittor official async streaming fp32 public 2e46](#execution-r143-jittor-official-async-streaming-fp32-public-2e46) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/deployment/async_llm_streaming.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "private-evidence:support-async-streaming-register-b-r144/MODEL_POSTRUN_IDENTITY.json", "file_manifest_sha256": "5ffdad3c948ee9fb24d3d3c56ba4da60bf8d40ba9d3766eefdeef16b141dd26d", "identity_timing": "Independent postrun read-only hash verification, not relabeled as runtime instrumentation", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"TVM_FFI_DISABLE_TORCH_C_DLPACK": 1, "VLLM_USE_FLASHINFER_SAMPLER": 0, "actual_core_client": "AsyncMPClient", "attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "engine_seed": 7, "gpu_memory_utilization": 0.5, "input": "All three unchanged official prompts/requestIDs sequentially; max100,temp0.8,top_p0.95,requestseed42,DELTA", "kv_cache_memory_bytes": 536870912, "max_model_len": 1024, "max_num_seqs": 4, "sampling": {"max_tokens": 100, "output_kind": "DELTA", "seed": 42, "temperature": 0.8, "top_p": 0.95}, "tp": 1}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "comparison": "Samecheckpoint/dtype/config/physicalGPU; actualforwardToken+position and Rawrow0 paired independently; completeDELTAorder and reconstruction", "run_id": "r143_native_official_async_streaming_fp32_public_2e46"}; {"policy": "Existing descriptiveL2, no additionalnumericalthreshold or bitwise/Token-equality requirement"} | 98dff2a / 2e46cfc / 5839a6f | ["Only declaredQwenFP32TP1eagerTRITON; gatedoriginalLlama,otherdtypes,defaultcompile and FlashInfer sampler NOT_VERIFIED.", "First rawposition per independent prompt only; laterRaw/Processed/Logprobs/KV NOT_COLLECTED.", "No concurrent request or cancellation workflow in original source; neither is claimed.", "Read-only observation includesCPUcopies/profile and may alter timing; raw wallseconds not a performance benchmark.", "Native chunk counts98/64/45 andJittor100/100/100 differ but legalDELTAcoalescing fully reconstructs identical300Token/text.", "HistoricalR63success remains actual0a23 execution; currentresult uses actual5839 andpublic2e.", "Hostfailinggenerator checks original print/reraise only; no cancellation or realCUDAexception claim."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/deployment/async_llm_streaming.py` / cuda | reason: Complete the single official Async source and alloriginal sequentialrequests using the existing declaredrepresentativeconfiguration on public2e; target_level: L2; command: python &lt;private-controller> jittor async_streaming; reference_command: python &lt;private-controller> native async_streaming | Verified (previous baseline: Verified); ["Only declaredQwenFP32TP1eagerTRITON; gatedoriginalLlama,otherdtypes,defaultcompile and FlashInfer sampler NOT_VERIFIED.", "First rawposition per independent prompt only; laterRaw/Processed/Logprobs/KV NOT_COLLECTED.", "No concurrent request or cancellation workflow in original source; neither is claimed.", "Read-only observation includesCPUcopies/profile and may alter timing; raw wallseconds not a performance benchmark.", "Native chunk counts98/64/45 andJittor100/100/100 differ but legalDELTAcoalescing fully reconstructs identical300Token/text.", "HistoricalR63success remains actual0a23 execution; currentresult uses actual5839 andpublic2e.", "Hostfailinggenerator checks original print/reraise only; no cancellation or realCUDAexception claim."]; Complete declared officialworkflow; cancellation/concurrency absent and notclaimed. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-deployment-llm-engine-example-py"></a>

## Synchronous engine integration

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r53 engine integrated](#execution-r53-engine-integrated) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/deployment/llm_engine_example.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Qwen3-0.6B FP32 TP1 TRITON_ATTN eager seed7; three original prompts, max_tokens=16; original SamplingParams", "numeric_audit_scope": "Every numeric value returned by the original workflow: 13 prompt logprobs, 16 generated logprobs, one cumulative logprob; four completed Token/text outputs. No internal Logits or holdout capture.", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same official source, checkpoint, FP32, TP1, seed, arguments and physical GPU; all returned numeric values audited", "run_id": "r48_native_engine"}; {"l2": "complete descriptive audit for required returned outputs; no atol/rtol or numerical threshold PASS"} | 98dff2a / 0a23c24 / 4290f5d | ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/deployment/llm_engine_example.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-batched-chat-pr30-b-r53/run_engine.py jittor engine engine_integration_01; reference_command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py native engine engine_native_01 | Unverified (previous baseline: Verified); ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-observability-metrics"></a>

## Inference metrics

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r64 jittor metrics](#execution-r64-jittor-metrics) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/observability/metrics/offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-metrics-b-r64/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_engine_config": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": true, "seed": 7, "tp": 1}, "attention_backend": "TRITON_ATTN", "disable_log_stats": false, "dtype": "float32", "effective_llm_kwargs": {"attention_config": {"backend": "TRITON_ATTN"}, "disable_log_stats": false, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "max_model_len": 512, "max_num_seqs": 4, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}, "enforce_eager": true, "input": "Four original prompts and SamplingParams;original typed get_metrics snapshot after complete generation", "max_tokens": 16, "sampling_seed": null, "seed": 7, "temperature": 0.8, "tensor_parallel_size": 1, "top_p": 0.95}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same full checkpoint/tokenizer,FP32,original prompts and SamplingParams,public constructor settings and physical GPU. Actual first-step model input tokens/positions matched;metric counters checked against each backend actual complete outputs.", "run_id": "r64_native_metrics"}; {"l2": "Descriptive FP32 Raw output statistics only;no bitwise or universal numeric threshold. Metric durations are observations,not equal-valued correctness or performance thresholds."} | 98dff2a / 0a23c24 / 468226b | ["Declared Qwen3-0.6B/FP32/TP1/eager/TRITON_ATTN representative configuration only. Original OPT checkpoint,default compilation,other dtypes/layouts remain unverified.", "All actual returned Gauge/Counter/Histogram objects and histogram invariants audited. Non-speculative configuration emits no accepted-token-position Vector;the speculative Vector branch is not claimed.", "Full raw metric labels/values and timing histograms retained. No duration equality,latency/speedup or L4 performance acceptance claim.", "L2 samples full FP32 Raw vocab at first step for four original requests. Later Raw,Processed Logits,Logprobs and KV bytes NOT_COLLECTED;no backward claim. Original stochastic temperature0.8/top_p0.95 and sampling seedNone remain unchanged;all output differences are recorded descriptively.", "This offline Metrics workflow does not establish the separate Prometheus/Grafana,dashboard or distributed observability tasks."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/observability/metrics/offline.py` / cuda | reason: Complete original four-request offline Metrics workflow and actual typed snapshot under the existing representative-configuration contract; target_level: L2; command: python /home/chk/jittor-lab/_state/support-metrics-b-r64/run_metrics.py jittor jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-metrics-b-r64/run_metrics.py native native_01 | Unverified (previous baseline: Verified); ["Declared Qwen3-0.6B/FP32/TP1/eager/TRITON_ATTN representative configuration only. Original OPT checkpoint,default compilation,other dtypes/layouts remain unverified.", "All actual returned Gauge/Counter/Histogram objects and histogram invariants audited. Non-speculative configuration emits no accepted-token-position Vector;the speculative Vector branch is not claimed.", "Full raw metric labels/values and timing histograms retained. No duration equality,latency/speedup or L4 performance acceptance claim.", "L2 samples full FP32 Raw vocab at first step for four original requests. Later Raw,Processed Logits,Logprobs and KV bytes NOT_COLLECTED;no backward claim. Original stochastic temperature0.8/top_p0.95 and sampling seedNone remain unchanged;all output differences are recorded descriptively.", "This offline Metrics workflow does not establish the separate Prometheus/Grafana,dashboard or distributed observability tasks."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-logging-configuration-md"></a>

## Inference logging configuration

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — jittor logging four modes](#execution-jittor-logging-four-modes) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/logging_configuration.md` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Hello; max_tokens=3; four official logging modes", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same GPU, model, prompt, dtype and modes; logger state and completion text agree", "run_id": "torch_logging_four_modes"}; {"behavior": "exact documented logger state and access filtering", "numeric_l2": "not_applicable"} | 98dff2a / 0a23c24 / 30264bd | ["Other models, dtypes and multi-GPU configurations not claimed"] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/logging_configuration.md` / cuda | reason: Qwen3-0.6B fits RTX4090; all four modes documented in the official source; target_level: L1; command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_logging.py logging &lt;run-id> &lt;mode>; reference_command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_logging_native.py logging &lt;run-id> &lt;mode> | Unverified (previous baseline: Verified); ["Other models, dtypes and multi-GPU configurations not claimed"]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-observability-prometheus-grafana"></a>

## Prometheus and Grafana monitoring deployment

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/prometheus_grafana)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r70 jittor prometheus grafana](#execution-r70-jittor-prometheus-grafana) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/observability/prometheus_grafana/README.md` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-prometheus-grafana-b-r70/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dataset_provenance_artifact": "/home/chk/jittor-lab/_state/support-prometheus-grafana-b-r70/standalone/DATASET_PROVENANCE.json", "dataset_provenance_sha256": "1bda50af9a41598578e5dff4d091b9da0140aef6a7c946356334209b8ed56656", "dtype": "float32", "enforce_eager": true, "input": "Four original ShareGPT completion prompts, selected by the official sampler with seed 7 from 32 complete original records at a fixed revision. Output cap 32 Tokens, request rate 3.0/s, temperature 0. Actual totals: 496 input and 128 generated Tokens per backend. The CLI defaults to ready_check_timeout_sec=0, so no preliminary inference was executed.", "kv_cache_memory_bytes": 536870912, "max_model_len": 2048, "max_num_seqs": 4, "monitoring": "Original 5-second scrape and 30-second evaluation intervals. Original grafana.json imported with datasource/model variable selection. All 27 original PromQL expressions queried through real Prometheus and Grafana datasource APIs. Dedicated loopback ports: vLLM 18070, Prometheus 19070, Grafana 13070.", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same Qwen weights/tokenizer, dtype, greedy sampling, seed, inputs, source and physical GPU. Complete original stream DELTA Token sequences/text compared by exact prompt identity. First full Raw tensor uses identical actual input tokens/positions. Metrics were observed independently; latency values are not expected to match.", "run_id": "r70_native_prometheus_grafana"}; {"l2": "Descriptive first-prefill Raw FP32 audit only. Max/Mean/P99/RMSE, relative error, nonfinite counts and discrete differences are retained. No universal threshold or bitwise requirement. Protocol, query data, exact metric counts, device placement and lifecycle assertions are checked separately."} | 98dff2a / 0a23c24 / 7d3517a | ["Selected Qwen3-0.6B FP32 TP1 eager TRITON_ATTN workflow only. The README Mistral-7B default, default compilation, other dtypes/models/TP, Docker/Compose and remote deployments remain unverified. The README explicitly permits other installation methods; real standalone services were used.", "A bounded subset of 32 exact original ShareGPT records was prepared from a pinned revision and the official sampler selected four requests. Each generated 32 Tokens and ended with length. This validates monitoring behavior, not answer quality, full-dataset accuracy or clean performance.", "All 27 original dashboard expressions were queried through the real Prometheus and Grafana datasource APIs. Datasource Save-and-Test health and original dashboard import were verified. Browser rendering, manual GUI interaction, alerts, persistence across restart and production availability are not claimed.", "Full first actual scored-request prefill Raw FP32 at identical input tokens/positions only. Later Raw, Processed Logits, Logprobs and elementwise KV bytes are NOT_COLLECTED. All four original complete streaming Token sequences, text and finish reasons are retained. Backward is not applicable to this inference/monitoring declaration.", "Previous rootless Podman uidmap permission failure and standalone preparation/controller errors remain outside the checkout. Native incomplete attempt stopped before official load; its real server1/EngineCore-15 exits remain preserved and do not contribute PASS. Grafana asynchronous Prometheus plugin installation errors were resolved by actual plugin readiness, not ignored.", "Any common upstream post-SIGINT asynchronous EngineDeadError is preserved in raw logs and is not hidden. All accepted requests and queries completed before requested shutdown; server, EngineCore, Prometheus and Grafana actual exits were checked. Agent A retains the independent shutdown followup."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/observability/prometheus_grafana/README.md` / cuda | reason: Complete documented monitoring workflow with real metric collection, datasource health, original dashboard import and all 27 panel queries.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-prometheus-grafana-b-r70/run_monitoring.py jittor jittor_monitoring_01; reference_command: python /home/chk/jittor-lab/_state/support-prometheus-grafana-b-r70/run_monitoring.py native native_monitoring_04 | Unverified (previous baseline: Verified); ["Selected Qwen3-0.6B FP32 TP1 eager TRITON_ATTN workflow only. The README Mistral-7B default, default compilation, other dtypes/models/TP, Docker/Compose and remote deployments remain unverified. The README explicitly permits other installation methods; real standalone services were used.", "A bounded subset of 32 exact original ShareGPT records was prepared from a pinned revision and the official sampler selected four requests. Each generated 32 Tokens and ended with length. This validates monitoring behavior, not answer quality, full-dataset accuracy or clean performance.", "All 27 original dashboard expressions were queried through the real Prometheus and Grafana datasource APIs. Datasource Save-and-Test health and original dashboard import were verified. Browser rendering, manual GUI interaction, alerts, persistence across restart and production availability are not claimed.", "Full first actual scored-request prefill Raw FP32 at identical input tokens/positions only. Later Raw, Processed Logits, Logprobs and elementwise KV bytes are NOT_COLLECTED. All four original complete streaming Token sequences, text and finish reasons are retained. Backward is not applicable to this inference/monitoring declaration.", "Previous rootless Podman uidmap permission failure and standalone preparation/controller errors remain outside the checkout. Native incomplete attempt stopped before official load; its real server1/EngineCore-15 exits remain preserved and do not contribute PASS. Grafana asynchronous Prometheus plugin installation errors were resolved by actual plugin readiness, not ignored.", "Any common upstream post-SIGINT asynchronous EngineDeadError is preserved in raw logs and is not hidden. All accepted requests and queries completed before requested shutdown; server, EngineCore, Prometheus and Grafana actual exits were checked. Agent A retains the independent shutdown followup."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-observability-dashboards"></a>

## Inference monitoring dashboards

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/dashboards)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 3 configurations; Host-only monitoring services | Unverified | [Jittor — r91 grafana jittor metric snapshot](#execution-r91-grafana-jittor-metric-snapshot) | Other nodes, models and devices |
| NVIDIA / CUDA | 3 configurations; Target CUDA workflow; new monitoring checks are host-only with historical CUDA metrics | Blocked | — | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/observability/dashboards/README.md` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "scope": "historical real CUDA metric producer only; no new model execution"}], "parameters": {"deployment": "loopback standalone services; Kubernetes operators untested", "dtype": "not_applicable_to_dashboard_protocol", "input": "two unchanged Grafana JSON dashboards and two unchanged Perses YAML resources; real historical Native/Jittor metric TSDB copies"}} | {"backend": "Native/Jittor metric producer histories, independently loaded by Prometheus; official original import/query protocol", "comparison": "70 actual Grafana queries, all finite; no claim that latency/throughput must equal across backends"}; {"L2": "not_applicable to file import/query protocol; historical model L2 remains separate, no new numerical threshold"} | 98dff2a / 0a23c24 / e2fea52 | ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."] |
| `example:examples/observability/dashboards/grafana/README.md` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "scope": "historical real CUDA metric producer only; no new model execution"}], "parameters": {"deployment": "loopback standalone services; Kubernetes operators untested", "dtype": "not_applicable_to_dashboard_protocol", "input": "two unchanged Grafana JSON dashboards and two unchanged Perses YAML resources; real historical Native/Jittor metric TSDB copies"}} | {"backend": "Native/Jittor metric producer histories, independently loaded by Prometheus; official original import/query protocol", "comparison": "70 actual Grafana queries, all finite; no claim that latency/throughput must equal across backends"}; {"L2": "not_applicable to file import/query protocol; historical model L2 remains separate, no new numerical threshold"} | 98dff2a / 0a23c24 / e2fea52 | ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."] |
| `example:examples/observability/dashboards/perses/README.md` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "scope": "historical real CUDA metric producer only; no new model execution"}], "parameters": {"deployment": "loopback standalone services; Kubernetes operators untested", "dtype": "not_applicable_to_dashboard_protocol", "input": "two unchanged Grafana JSON dashboards and two unchanged Perses YAML resources; real historical Native/Jittor metric TSDB copies"}} | {"backend": "Native/Jittor metric producer histories, independently loaded by Prometheus; official original import/query protocol", "comparison": "70 actual Grafana queries, all finite; no claim that latency/throughput must equal across backends"}; {"L2": "not_applicable to file import/query protocol; historical model L2 remains separate, no new numerical threshold"} | 98dff2a / 0a23c24 / 556b63d | ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/observability/dashboards/README.md` / cpu | reason: Complete standalone documented workflow selected;tool/file incompatibility prevents whole-task acceptance;all remaining Grafana original configurations actually completed.; target_level: Host; command: Grafana standalone: import both unchanged JSON dashboards via manual-import-equivalent API wrapper, query all original expressions; original raw-JSON API failures retained. Perses percli lint/apply original YAML, historical failures reused.; reference_command: Same two dashboards and35 queries independently for copied actual Native and Jittor TSDB; no new inference. | Unverified (previous baseline: Blocked); ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/observability/dashboards/README.md` / cuda | reason: Complete standalone documented workflow selected;tool/file incompatibility prevents whole-task acceptance;all remaining Grafana original configurations actually completed.; target_level: L1; command: Grafana standalone: import both unchanged JSON dashboards via manual-import-equivalent API wrapper, query all original expressions; original raw-JSON API failures retained. Perses percli lint/apply original YAML, historical failures reused.; reference_command: Same two dashboards and35 queries independently for copied actual Native and Jittor TSDB; no new inference. | Blocked; ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."]; No full CUDA Support PASS or new CUDA model L1 PASS; whole task closes BLOCKED by observed native tool/official file format prerequisite,not Jittor product failure. CUDA model workflow NOT_RUN this round; prerequisite evidence is Host-only and linked in case evidence, not misregistered as a CUDA execution. |
| `example:examples/observability/dashboards/grafana/README.md` / cpu | reason: Complete standalone documented workflow selected;tool/file incompatibility prevents whole-task acceptance;all remaining Grafana original configurations actually completed.; target_level: Host; command: Grafana standalone: import both unchanged JSON dashboards via manual-import-equivalent API wrapper, query all original expressions; original raw-JSON API failures retained. Perses percli lint/apply original YAML, historical failures reused.; reference_command: Same two dashboards and35 queries independently for copied actual Native and Jittor TSDB; no new inference. | Unverified (previous baseline: Blocked); ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/observability/dashboards/grafana/README.md` / cuda | reason: Complete standalone documented workflow selected;tool/file incompatibility prevents whole-task acceptance;all remaining Grafana original configurations actually completed.; target_level: L1; command: Grafana standalone: import both unchanged JSON dashboards via manual-import-equivalent API wrapper, query all original expressions; original raw-JSON API failures retained. Perses percli lint/apply original YAML, historical failures reused.; reference_command: Same two dashboards and35 queries independently for copied actual Native and Jittor TSDB; no new inference. | Blocked; ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."]; No full CUDA Support PASS or new CUDA model L1 PASS; whole task closes BLOCKED by observed native tool/official file format prerequisite,not Jittor product failure. CUDA model workflow NOT_RUN this round; prerequisite evidence is Host-only and linked in case evidence, not misregistered as a CUDA execution. |
| `example:examples/observability/dashboards/perses/README.md` / cpu | reason: Complete standalone documented workflow selected;tool/file incompatibility prevents whole-task acceptance;all remaining Grafana original configurations actually completed.; target_level: Host; command: Grafana standalone: import both unchanged JSON dashboards via manual-import-equivalent API wrapper, query all original expressions; original raw-JSON API failures retained. Perses percli lint/apply original YAML, historical failures reused.; reference_command: Same two dashboards and35 queries independently for copied actual Native and Jittor TSDB; no new inference. | Blocked; ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."]; Actual Host monitoring import/query checks; whole two-platform workflow blocked by preserved Perses original/tool mismatch. Not a Jittor tensor computation or CUDA placement claim. |
| `example:examples/observability/dashboards/perses/README.md` / cuda | reason: Complete standalone documented workflow selected;tool/file incompatibility prevents whole-task acceptance;all remaining Grafana original configurations actually completed.; target_level: L1; command: Grafana standalone: import both unchanged JSON dashboards via manual-import-equivalent API wrapper, query all original expressions; original raw-JSON API failures retained. Perses percli lint/apply original YAML, historical failures reused.; reference_command: Same two dashboards and35 queries independently for copied actual Native and Jittor TSDB; no new inference. | Blocked; ["Whole task remains BLOCKED by two original Perses YAML files using PersesDashboard, rejected by exact official percli0.55.1 standalone lint/apply after successful login. Original four failures retained without repeating.", "Grafana component: both original dashboards imported with manual-import-equivalent API wrapper; 21+14 expressions queried independently against each real prior backend TSDB,70 queries total,all finite/nonempty. No original PromQL changes.", "Root README raw-JSON API POST returnsHTTP400; original response retained. Recommended manual import succeeds through the documented dashboard import operation.", "Historical metrics were generated at7d3517a,not currentmain. Current monitoring protocol imports unchanged original bytes; no new model run, no new CUDA fallback/placement or numerical comparison.", "Kubernetes operator alternatives and other tool versions untested; no universal Perses incompatibility claim and no Jittor Adapter bug attribution."]; No full CUDA Support PASS or new CUDA model L1 PASS; whole task closes BLOCKED by observed native tool/official file format prerequisite,not Jittor product failure. CUDA model workflow NOT_RUN this round; prerequisite evidence is Host-only and linked in case evidence, not misregistered as a CUDA execution. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-data-parallel"></a>

## Data-parallel inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-torchrun"></a>

## Torchrun inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-serving-batch-llm-inference-py"></a>

## Ray offline batch inference

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | — | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/ray_serving/batch_llm_inference.py` | {"parameters": {"dtype": "float32", "input": "Original anonymous S3 source,preprocess,batch64,take10 planned but stopped at original import; no data/model processing sample", "tensor_parallel_size": 1}} | {"backend": "Native PyTorch-vLLM", "comparison": "Native original API import fails; Jittor NOT_RUN without valid functional control", "run_id": "r86_native_ray_batch_api_prerequisite"}; {"l2": "NOT_EVALUATED; no Native/Jittor model outputs"} | 98dff2a / 0a23c24 / 81f5876 | ["Installed Ray2.60 no longer exports original build_llm_processor API. Unchanged official file actually raises ImportError before creating processor/model. This is dependency/environment BLOCKED,not an evaluated Jittor L1 FAIL.", "Local Ray admitted one GPU resource and shut down; GPU allocation alone does not prove model CUDA execution. No model weights loaded, fallback measured or numerical outputs collected.", "Official S3 HTTPS preflight reads276900bytes/5800lines;this is input availability evidence only,not a claim that original Ray dataset workflow completed.", "Jittor NOT_RUN; no source rewrite, alias injection,dependency-version sweep or repeated identical failing configuration. A separately reviewed compatible Ray version may be considered later."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/ray_serving/batch_llm_inference.py` / cuda | reason: Single-source original selected with existing Qwen model and local GPU; installed Ray API fails in Native before processor construction.; target_level: L2; command: Jittor NOT_RUN; requires valid Native official workflow first; reference_command: python -B &lt;private-state>/official_entry.py;executes unchanged official batch_llm_inference.py; exact commands retained privately | Blocked; ["Installed Ray2.60 no longer exports original build_llm_processor API. Unchanged official file actually raises ImportError before creating processor/model. This is dependency/environment BLOCKED,not an evaluated Jittor L1 FAIL.", "Local Ray admitted one GPU resource and shut down; GPU allocation alone does not prove model CUDA execution. No model weights loaded, fallback measured or numerical outputs collected.", "Official S3 HTTPS preflight reads276900bytes/5800lines;this is input availability evidence only,not a claim that original Ray dataset workflow completed.", "Jittor NOT_RUN; no source rewrite, alias injection,dependency-version sweep or repeated identical failing configuration. A separately reviewed compatible Ray version may be considered later."]; Native dependency API BLOCKED, not Jittor product FAIL or whole-task PASS. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-ray-serving"></a>

## Ray serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-scale-out"></a>

## Serving scale-out

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r93 jittor scale out text](#execution-r93-jittor-scale-out-text)<br>[Jittor — r94 jittor scale out mm](#execution-r94-jittor-scale-out-mm) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/scale_out/example_mm_serve.py` | {"models": [{"checkpoint": "Qwen/Qwen3-VL-2B-Instruct", "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "bfloat16", "enforce_eager": true, "gpu_memory_utilization": 0.35, "input": "Original224x224solid-redimage and one-word color question", "max_model_len": 4096, "sampling": {"max_tokens": 20, "temperature": 0.0}, "seed": 7, "tensor_parallel_size": 1, "vision_attention_backend": "TORCH_SDPA"}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same checkpoint/tokenizer/image/prompt/model dtype and declared comparable execution config,all numeric and discrete differences preserved.", "run_id": "r94_native_scale_out_mm"}; {"L2": "Approved descriptive actual error audit only;no universal Max threshold/bitwise claim."} | 98dff2a / 0a23c24 / 41a7057 | ["Selected bfloat16 TP1 eager TRITON_ATTN model attention/TORCH_SDPA vision;other dtypes/models/default compilation/video/multiple images/distributed scaling unverified.", "First-generation-step Raw only;later Raw/ProcessedLogits/Logprobs/vision intermediate full tensors/KV bytes NOT_COLLECTED. Actual error and token divergence retained.", "Normal visual LayerNorm parameter dtype differs between backends;Jittor FP32 vsNative model dtype;allmain matrix weights and actual vision output verified in model dtype.", "Trusted CUDA SDK NVRTC and CUDART libraries explicitly preloaded for both backends;no Framework source/private patch.", "All outputs completed before normal shutdown;known post-shutdown EngineDead logs retained alongside actual parent/Core exit0.", "Historical R93 original placeholder/view failure retained unchanged;resolved only by exact PR71 candidate,not relabeled as old-run success.", "Common Native Python protocol client for both independent services;direct client underJittor Python not claimed."] |
| `example:examples/scale_out/token_generation_client.py` | {"models": [{"checkpoint": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Original31-token non-thinking EU question", "max_model_len": 2048, "sampling": {"detokenize": false, "max_tokens": 24, "temperature": 0.2}, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same exact official model,weights,tokenizer,input,configuration and GPU;preserve all actual numeric and discrete differences.", "run_id": "r93_native_scale_out_text"}; {"L2": "Descriptive actual first-step full-vocab errors,no universal numeric threshold;exact original API/composition/output/lifecycle checks retained."} | 98dff2a / 0a23c24 / 9d90097 | ["Selected original FP32 Qwen3-0.6B text token-generation workflow,original stochastic temperature0.2.", "Eager TP1 TRITON_ATTN;default compilation,other dtypes/models,distributed cluster/throughput/scaling claims NOT_TESTED.", "First-step complete Raw Logits only;later Raw,ProcessedLogits,Logprobs,KV bytes and vision intermediate tensors NOT_COLLECTED. Raw returned dtype recorded separately from stored float32 and model dtype.", "The common Native Python client constructs payloads for both servers. Jittor server/frontend/model execution is tested;direct client execution under Jittor Python NOT_RUN.", "Native and Jittor may log EngineDeadError during requested SIGINT shutdown;all requests finish first,actual owner/Core exits remain explicitly checked."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/scale_out/example_mm_serve.py` / cuda | reason: Both exact ScaleOut source members required and nowcomplete within declared representatives.; target_level: L2; command: Unmodified official example_mm_serve.py via recorded externalconfiguration;commands redacted inrun.; reference_command: Same original input and configuration on independent Native environment. | Unverified (previous baseline: Verified); ["Selected bfloat16 TP1 eager TRITON_ATTN model attention/TORCH_SDPA vision;other dtypes/models/default compilation/video/multiple images/distributed scaling unverified.", "First-generation-step Raw only;later Raw/ProcessedLogits/Logprobs/vision intermediate full tensors/KV bytes NOT_COLLECTED. Actual error and token divergence retained.", "Normal visual LayerNorm parameter dtype differs between backends;Jittor FP32 vsNative model dtype;allmain matrix weights and actual vision output verified in model dtype.", "Trusted CUDA SDK NVRTC and CUDART libraries explicitly preloaded for both backends;no Framework source/private patch.", "All outputs completed before normal shutdown;known post-shutdown EngineDead logs retained alongside actual parent/Core exit0.", "Historical R93 original placeholder/view failure retained unchanged;resolved only by exact PR71 candidate,not relabeled as old-run success.", "Common Native Python protocol client for both independent services;direct client underJittor Python not claimed."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/scale_out/token_generation_client.py` / cuda | reason: Both exact official group originals required;all selected original model/workflow conditions complete,not one representative source alone.; target_level: L2; command: Original token_generation_client.py on Jittor CUDA service;redacted complete server/client commands and immutable hashes in matched run.; reference_command: Same unmodified original token_generation_client.py and configuration on independent Native CUDA service. | Unverified (previous baseline: Verified); ["Selected original FP32 Qwen3-0.6B text token-generation workflow,original stochastic temperature0.2.", "Eager TP1 TRITON_ATTN;default compilation,other dtypes/models,distributed cluster/throughput/scaling claims NOT_TESTED.", "First-step complete Raw Logits only;later Raw,ProcessedLogits,Logprobs,KV bytes and vision intermediate tensors NOT_COLLECTED. Raw returned dtype recorded separately from stored float32 and model dtype.", "The common Native Python client constructs payloads for both servers. Jittor server/frontend/model execution is tested;direct client execution under Jittor Python NOT_RUN.", "Native and Jittor may log EngineDeadError during requested SIGINT shutdown;all requests finish first,actual owner/Core exits remain explicitly checked."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-deployment-chart-helm"></a>

## Kubernetes Helm deployment

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/chart-helm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 configurations;  | Unverified | — | Other nodes, models and devices |
| NVIDIA / CUDA | 1 configurations;  | Blocked | — | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/deployment/chart-helm/README.md` | {"parameters": {"dtype": "NOT_APPLICABLE_HOST_TEMPLATES", "input": "All5 original YAML test suites and10 assertions;originalchart values/templates unchanged"}} | {"backend": "Official helm-unittest expected YAML values;not a Native model comparison"}; {"policy": "Exact official Host assertions;no numericalmodelacceptance"} | 98dff2a / 0a23c24 / 46efe7a | ["All five original testfiles and ten helm-unittest assertions pass unchanged,plus lint andrender exit0. Hosttool execution is not Native/Jittor model or CUDA L1.", "No usable isolated Kubernetes/CUDA deployment environment was established;currenthost has no kubectl,docker orkind executables. No externalcluster orusercredentials accessed. Real Native/Jittor deployment,requests,device placement,fallback andshutdown NOT_RUN.", "Helm3.19.0 andhelm-unittest1.2.1 release assets are isolated andchecksumverified. Modelweights,Framework,officialtemplates,testsandassertions unchanged.", "No modelnumericoutputs,generatedTokenIDs or errorstatistics collected;L2not applicable to Hosttemplate assertions,CUDAmodelL2 remainsnot_evaluated.", "Hosttenassertions do notaddtenpytestnodes:existing303actual and255publicunique officialnodes unchanged. No wholeCUDASupportPASS claimed."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/deployment/chart-helm/README.md` / cpu | reason: Runall officialHelm YAMLassertions unmodified;Hosttoolsonly,no model/deviceinference; target_level: Host; command: helm unittest . --output-type JUnit --output-file &lt;PRIVATE_STATE>/junit.xml; reference_command: Original YAMLexpectedvalues evaluatedby helm-unittest;no Native/Jittor modelpair | Unverified; ["All five original testfiles and ten helm-unittest assertions pass unchanged,plus lint andrender exit0. Hosttool execution is not Native/Jittor model or CUDA L1.", "No usable isolated Kubernetes/CUDA deployment environment was established;currenthost has no kubectl,docker orkind executables. No externalcluster orusercredentials accessed. Real Native/Jittor deployment,requests,device placement,fallback andshutdown NOT_RUN.", "Helm3.19.0 andhelm-unittest1.2.1 release assets are isolated andchecksumverified. Modelweights,Framework,officialtemplates,testsandassertions unchanged.", "No modelnumericoutputs,generatedTokenIDs or errorstatistics collected;L2not applicable to Hosttemplate assertions,CUDAmodelL2 remainsnot_evaluated.", "Hosttenassertions do notaddtenpytestnodes:existing303actual and255publicunique officialnodes unchanged. No wholeCUDASupportPASS claimed."]; Official Hosttool contractPASS10/10,not Jittor CPUmodelacceptance |
| `example:examples/deployment/chart-helm/README.md` / cuda | reason: CompleteofficialHostworkflow executed;CUDAdeploymentprerequisite absent,do notfabricateGPUrun_id; target_level: L1; command: NOT_RUN:requiresactualisolatedKubernetes/CUDAdeployment andNative/Jittor image/environments; reference_command: NOT_RUN:sameactualdeploymentwithNativevLLM0.29.0 | Blocked; ["All five original testfiles and ten helm-unittest assertions pass unchanged,plus lint andrender exit0. Hosttool execution is not Native/Jittor model or CUDA L1.", "No usable isolated Kubernetes/CUDA deployment environment was established;currenthost has no kubectl,docker orkind executables. No externalcluster orusercredentials accessed. Real Native/Jittor deployment,requests,device placement,fallback andshutdown NOT_RUN.", "Helm3.19.0 andhelm-unittest1.2.1 release assets are isolated andchecksumverified. Modelweights,Framework,officialtemplates,testsandassertions unchanged.", "No modelnumericoutputs,generatedTokenIDs or errorstatistics collected;L2not applicable to Hosttemplate assertions,CUDAmodelL2 remainsnot_evaluated.", "Hosttenassertions do notaddtenpytestnodes:existing303actual and255publicunique officialnodes unchanged. No wholeCUDASupportPASS claimed."]; No real isolatedKubernetes CUDAdeployment orNative/Jittor modelpair;Hostresult cannotpromoteCUDA |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-rl"></a>

## Training-to-inference weight synchronization

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-disaggregated-serving"></a>

## Disaggregated serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 configurations; Linux x86_64 host | Unverified | [Jittor — r108 jittor mori connector dependency](#execution-r108-jittor-mori-connector-dependency) | Other nodes, models and devices |
| NVIDIA / CUDA | 5 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r107 jittor 01](#execution-r107-jittor-01)<br>[Jittor — r108 jittor events 01](#execution-r108-jittor-events-01)<br>[Jittor — r109 A original jittor multiturn r1](#execution-r109-a-original-jittor-multiturn-r1)<br>[Jittor — r109 A original jittor push r1](#execution-r109-a-original-jittor-push-r1) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py` | {"models": [{"model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "selection": "Officialproxy CLI permits modelselection;declaredQwen0.6B,notothermodels", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"KV_bytes_each_service": 536870912, "Raw_scope": "First actual compute_logits separatelyPrefill/Decode,each1x151936 FP32;firstactual modeltokenIDs/positions match acrossbackends", "async_scheduling": false, "attention_backend": "TRITON_ATTN", "connector": "ExampleConnector original disk transport kv_both", "device": "cuda", "dtype": "float32", "eager": true, "enable_prefix_caching": false, "gpu_memory_utilization": 0.25, "input": "Four fixed requests:completions/chat nonstream/stream;repeatlongcontext;fullpayload in private receipts", "max_model_len": 2048, "max_num_batched_tokens": 2048, "max_num_seqs": 2, "model": "Qwen/Qwen3-0.6B", "model_revision": "c1899de289a04d12100db370d81485cdf75e47ca", "sampling": {"chat_template_kwargs": {"enable_thinking": false}, "max_tokens": 16, "return_token_ids": true, "seed": 7, "temperature": 0}, "seed": 7, "topology": "onePrefill+oneDecode separate processes on same physicalGPU", "tp": 1, "vllm": "0.29.0", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "run_id": "r107_native_02"}; {"policy": "Existing descriptiveL2 only;noatol/rtol/bitwise orRawMax cutoff"} | 98dff2a / 0a23c24 / 46efe7a | ["One original proxy accepted;four other task originals awaiting Agent A delivery,wholegroup PARTIAL.", "Selected Qwen3-0.6B FP32 TP1 eager TRITON_ATTN onePrefill+oneDecode on samephysicalGPU only;not2P2D/multihost/otherdtype/defaultcompile.", "FullToken IDs/text/finishreasons preserved for four actual original-proxy requests;APIresponses are not evidence of rawtensor equality.", "Raw audit covers firstactual prefill/decode compute_logits only,each151936values,under matching firstforward tokenIDs/positions. LaterRaw/ProcessedLogits/Logprobs/KVbyteequality NOT_COLLECTED.", "Original CPU HTTP proxy in common Native environment;modelworkers independent Native/Jittor. Proxy intentionalSIGINT OSexit -2 unchanged;all modelAPI/Core exits0.", "Common upstream postSIGINT output_handler EngineDeadError retained with successful preceding requests and actualOS/Coreexit0;no shutdownfix claimed.", "FirstNative attempt blockedbeforeDecode modelbyGPUmemoryadmission;notJittor productFAIL. Owncache publicCore bootstrap restart is environment preparation,notmodel test.", "Dynamicregistration,APIauth,concurrentloadbalancing andfaultrecovery notclaimed."] |
| `example:examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py` | {"models": [{"model": "Qwen/Qwen3-0.6B", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"UCX_TLS": "tcp,sm,cuda_copy,cuda_ipc", "attention_backend": "TRITON_ATTN", "dtype": "float32", "eager": true, "input": "Two original chat requests on Native;Jittor fails prefill startup before proxy/request execution", "kv_bytes_per_role": 536870912, "max_model_len": 2048, "max_num_seqs": 2, "seed": 7, "tp": 1}} | {"backend": "Native PyTorch-vLLM0.29.0", "run_id": "r109_A_original_native_multiturn_r2", "scope": "Reference also fails Core lifecycle;not a valid end-to-end PASS oracle"}; {"policy": "Descriptive L2;no matched Jittor generated/numeric outputs available;no threshold or bitwise rule added"} | 98dff2a / 0a23c24 / 46efe7a | ["Actual original Jittor prefill startup fails NIXL_ERR_BACKEND before proxy or valid model generation;OS owner1 and EngineCore-11 retained. No valid paired L2 model outputs or original fallback count.", "B verified A raw receipt/log hashes,exact46efe7 source,28-layer metadata,96-byte controls and four SIGSEGV stacks;not an independent B model re-execution.", "Public Framework Storage.data_ptr returns Python object identity. Native 96-byte Storage/Tensor registration succeeds;Jittor Storage fails,actual Tensor pointer control succeeds. Small control is not a full KV fix.", "Twenty-eight KV views share one backing;per-view pointer,storage offset,allocation size,dedup,owner lifetime and transfer/Attention semantics requirejoint validation. No safe verified candidate;Adapter-local alternatives have not been ruled out.", "Separate Native/Jittor diagnostic finalization SIGSEGV in bundled libnl-route callee from system libnl-route destructor. Exact original Native Push Prefill Core matches;exact corrupt object/list mechanism unproven.", "Original spawned Jittor Core dumps unavailable;do not retroactively assign diagnostic native PCs to original Jittor exits. GDB controller0 doesnot imply target0.", "Native original Core exits are not hidden behind API owner0:Push Prefill andDecode-11;Multiturn Prefill-11,Decode stillalive/exitnull at capture.", "Native Multiturn .29 streaming response lacks kv_transfer_params;reverse D-to-P reuse wasnot observed. Separate from Jittor registration and dependency teardown.", "Original model source46efe7 retained;A investigation has no product patch,commit or PR. RepairBLOCKED;no request for further NIXL experiments."] |
| `example:examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py` | {"models": [{"model": "Qwen/Qwen3-0.6B", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"UCX_TLS": "tcp,sm,cuda_copy,cuda_ipc", "attention_backend": "TRITON_ATTN", "dtype": "float32", "eager": true, "input": "Two original chat requests on Native;Jittor fails prefill startup before proxy/request execution", "kv_bytes_per_role": 536870912, "max_model_len": 2048, "max_num_seqs": 2, "seed": 7, "tp": 1}} | {"backend": "Native PyTorch-vLLM0.29.0", "run_id": "r109_A_original_native_push_r1", "scope": "Reference also fails Core lifecycle;not a valid end-to-end PASS oracle"}; {"policy": "Descriptive L2;no matched Jittor generated/numeric outputs available;no threshold or bitwise rule added"} | 98dff2a / 0a23c24 / 46efe7a | ["Actual original Jittor prefill startup fails NIXL_ERR_BACKEND before proxy or valid model generation;OS owner1 and EngineCore-11 retained. No valid paired L2 model outputs or original fallback count.", "B verified A raw receipt/log hashes,exact46efe7 source,28-layer metadata,96-byte controls and four SIGSEGV stacks;not an independent B model re-execution.", "Public Framework Storage.data_ptr returns Python object identity. Native 96-byte Storage/Tensor registration succeeds;Jittor Storage fails,actual Tensor pointer control succeeds. Small control is not a full KV fix.", "Twenty-eight KV views share one backing;per-view pointer,storage offset,allocation size,dedup,owner lifetime and transfer/Attention semantics requirejoint validation. No safe verified candidate;Adapter-local alternatives have not been ruled out.", "Separate Native/Jittor diagnostic finalization SIGSEGV in bundled libnl-route callee from system libnl-route destructor. Exact original Native Push Prefill Core matches;exact corrupt object/list mechanism unproven.", "Original spawned Jittor Core dumps unavailable;do not retroactively assign diagnostic native PCs to original Jittor exits. GDB controller0 doesnot imply target0.", "Native original Core exits are not hidden behind API owner0:Push Prefill andDecode-11;Multiturn Prefill-11,Decode stillalive/exitnull at capture.", "Native Multiturn .29 streaming response lacks kv_transfer_params;reverse D-to-P reuse wasnot observed. Separate from Jittor registration and dependency teardown.", "Original model source46efe7 retained;A investigation has no product patch,commit or PR. RepairBLOCKED;no request for further NIXL experiments."] |
| `example:examples/disaggregated/disaggregated_serving/kv_events.sh` | {"models": [{"model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"KV_bytes": 536870912, "Raw_scope": "Firstactualprefill1x151936 FP32 under matchingTokenIDs/positions;laterRaw/Processed/Logprobs/fulloutputTokenIDs notcollected", "attention_backend": "TRITON_ATTN", "device": "cuda", "dtype": "float32", "eager": true, "gpu_memory_utilization": 0.8, "input": "Both original quantumcomputing prompts;each80greedy Tokens;payload unchanged exceptofficialHF_MODEL_NAMEenv selection", "isolation": "Verified separatePIDnamespace;originalpkill retained andtransparentobserver returnsactual0/1", "kv_events": "Original ZMQpublisher topic kv-events;byteidentical pinnedsubscriber explicitlysupplied because referencedrelativepath absent", "max_model_len": 100, "max_num_seqs": 2, "model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "seed": 7, "tp": 1, "vllm": "0.29.0", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}} | {"backend": "Independent Native PyTorch-vLLM0.29.0", "run_id": "r108_native_events_01"}; {"policy": "Descriptive realmetrics preserved;nonzero originalOSexit remainsfailedL1;no thresholdintroduced"} | 98dff2a / 0a23c24 / 46efe7a | ["Pristine fixedlayout references a missing same-directory kv_events_subscriber.py. Explicit samepinned features/kv_events subscriber is an externaldependencyfixture,notpristine layoutPASS.", "Bothbackends actualoriginalshell exits1:pkillpython0 thenpkillvllm1 triggersset-e beforefinalsuccessbanner. APIand subscriberareSIGKILL-9;Core0 followsnamespacecleanup,notfullnaturalshutdown.", "Tworequests160Tokenseachbackend and10decodedBlockStoredbatchescomplete;fulltextsandall10eventcontentsmatch. ThisdoesnotmakewholelauncherL1PASS.", "FirstprefillFP32Raw151936elements descriptiveMax0.006323814392089844 retained. LaterRaw/Processed/Logprobs/fullgeneratedTokenIDs andfirstToken divergence NOT_COLLECTED.", "NoJittor-specificproductfailure provenatthisboundary;commonoriginalscript/environmentlifecycle blocker."] |
| `example:examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py` | {"parameters": {"dtype": "NOT_RUN", "input": "Officialproxy --help afterisolated msgpack1.1.0 Quart0.20.0 install;actualmori.io dependencyimports fail"}} | {"backend": "Independent Native andactivatedJittor environments", "scope": "Hostadmission only;modelreferenceNOT_RUN"}; {"policy": "No modelnumericaloutputs collected"} | 98dff2a / 0a23c24 / 46efe7a | ["Missingmsgpack resolvedby normalisolatedinstall;both unchangedofficial--help exit0. ThisisHostadmission,not functionalMoRItransfer or CUDA PASS.", "BothactualvLLMMoRIconnector imports reportIOEngineunavailable;frommori.io failsNo module named mori.", "Pinnedofficialguide specifiesROCmMoRI-IO andamd_mori. CurrentPython3.11/Linux PyPIbinaryadmission findsno matchingamd_mori distribution. NoFramework/Torch/ROCm/globalreplacement attempted.", "Actualmodel/connectorCUDAworkflowandL2outputs NOT_RUN/NOT_COLLECTED becauseexternalruntimeisabsent;no JittorproductFAIL inferred."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py` / cuda | reason: One of five required official sources;existinglocalmodel/GPU/diskconnector. Otherfourremainunverified;wholegroupPARTIAL.; target_level: L2; command: '&lt;STATE>/native_venv/bin/python' -B '&lt;ADAPTER>/upstream/vllm/examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py' --model Qwen3-0.6B --prefill 127.0.0.1:40233 --decode 127.0.0.1:37017 --port 42489; reference_command: '&lt;STATE>/native_venv/bin/python' -B '&lt;ADAPTER>/upstream/vllm/examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py' --model Qwen3-0.6B --prefill 127.0.0.1:48247 --decode 127.0.0.1:32851 --port 59489 | Unverified (previous baseline: Verified); ["One original proxy accepted;four other task originals awaiting Agent A delivery,wholegroup PARTIAL.", "Selected Qwen3-0.6B FP32 TP1 eager TRITON_ATTN onePrefill+oneDecode on samephysicalGPU only;not2P2D/multihost/otherdtype/defaultcompile.", "FullToken IDs/text/finishreasons preserved for four actual original-proxy requests;APIresponses are not evidence of rawtensor equality.", "Raw audit covers firstactual prefill/decode compute_logits only,each151936values,under matching firstforward tokenIDs/positions. LaterRaw/ProcessedLogits/Logprobs/KVbyteequality NOT_COLLECTED.", "Original CPU HTTP proxy in common Native environment;modelworkers independent Native/Jittor. Proxy intentionalSIGINT OSexit -2 unchanged;all modelAPI/Core exits0.", "Common upstream postSIGINT output_handler EngineDeadError retained with successful preceding requests and actualOS/Coreexit0;no shutdownfix claimed.", "FirstNative attempt blockedbeforeDecode modelbyGPUmemoryadmission;notJittor productFAIL. Owncache publicCore bootstrap restart is environment preparation,notmodel test.", "Dynamicregistration,APIauth,concurrentloadbalancing andfaultrecovery notclaimed."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py` / cuda | reason: Original NIXL startup FAIL retained separately from Native-common teardown;no safe repair candidate;B read-only evidence audit only.; target_level: L1; command: '&lt;NATIVE_OR_JITTOR_VENV>/bin/python' -B '&lt;PRIVATE_STATE>/remote_cli_observer_r2.py' '&lt;PRIVATE_STATE>/manager_wait.json' serve '&lt;QWEN_CHECKPOINT>' --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 57597 --dtype float32 --tensor-parallel-size 1 --enforce-eager --compilation-config '{"mode":0}' --attention-config '{"backend":"TRITON_ATTN"}' --max-model-len 2048 --max-num-seqs 2 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 536870912 --gpu-memory-utilization .25 --no-enable-prefix-caching --no-async-scheduling --seed 7 --shutdown-timeout 30 --kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_producer", "engine_id": "prefill-agent-a-jittor-multiturn-r1", "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"num_threads": 1, "bidirectional_kv_xfer": true}}' --worker-extension-cls group_worker.GroupEvidence; reference_command: '&lt;NATIVE_OR_JITTOR_VENV>/bin/python' -B upstream/vllm/examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py --port 39493 --host 127.0.0.1 --prefiller-host 127.0.0.1 --prefiller-port 48779 --decoder-host 127.0.0.1 --decoder-port 50353 | Unverified (previous baseline: Blocked); ["Actual original Jittor prefill startup fails NIXL_ERR_BACKEND before proxy or valid model generation;OS owner1 and EngineCore-11 retained. No valid paired L2 model outputs or original fallback count.", "B verified A raw receipt/log hashes,exact46efe7 source,28-layer metadata,96-byte controls and four SIGSEGV stacks;not an independent B model re-execution.", "Public Framework Storage.data_ptr returns Python object identity. Native 96-byte Storage/Tensor registration succeeds;Jittor Storage fails,actual Tensor pointer control succeeds. Small control is not a full KV fix.", "Twenty-eight KV views share one backing;per-view pointer,storage offset,allocation size,dedup,owner lifetime and transfer/Attention semantics requirejoint validation. No safe verified candidate;Adapter-local alternatives have not been ruled out.", "Separate Native/Jittor diagnostic finalization SIGSEGV in bundled libnl-route callee from system libnl-route destructor. Exact original Native Push Prefill Core matches;exact corrupt object/list mechanism unproven.", "Original spawned Jittor Core dumps unavailable;do not retroactively assign diagnostic native PCs to original Jittor exits. GDB controller0 doesnot imply target0.", "Native original Core exits are not hidden behind API owner0:Push Prefill andDecode-11;Multiturn Prefill-11,Decode stillalive/exitnull at capture.", "Native Multiturn .29 streaming response lacks kv_transfer_params;reverse D-to-P reuse wasnot observed. Separate from Jittor registration and dependency teardown.", "Original model source46efe7 retained;A investigation has no product patch,commit or PR. RepairBLOCKED;no request for further NIXL experiments."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py` / cuda | reason: Original NIXL startup FAIL retained separately from Native-common teardown;no safe repair candidate;B read-only evidence audit only.; target_level: L1; command: '&lt;NATIVE_OR_JITTOR_VENV>/bin/python' -B '&lt;PRIVATE_STATE>/remote_cli_observer_r2.py' '&lt;PRIVATE_STATE>/manager_wait.json' serve '&lt;QWEN_CHECKPOINT>' --served-model-name Qwen3-0.6B --host 127.0.0.1 --port 36363 --dtype float32 --tensor-parallel-size 1 --enforce-eager --compilation-config '{"mode":0}' --attention-config '{"backend":"TRITON_ATTN"}' --max-model-len 2048 --max-num-seqs 2 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 536870912 --gpu-memory-utilization .25 --no-enable-prefix-caching --no-async-scheduling --seed 7 --shutdown-timeout 30 --kv-transfer-config '{"kv_connector": "NixlPushConnector", "kv_role": "kv_producer", "engine_id": "prefill-agent-a-jittor-push-r1", "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"num_threads": 1}}' --worker-extension-cls group_worker.GroupEvidence; reference_command: '&lt;NATIVE_OR_JITTOR_VENV>/bin/python' -B upstream/vllm/examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py --port 52347 --model Qwen3-0.6B --prefill 127.0.0.1:49291 --decode 127.0.0.1:50467 --prefill-engine-id prefill-agent-a-native-push-r1 --prefill-kv-host 127.0.0.1 --prefill-side-channel-port 52117 --prefill-tp-size 1 --prefill-pp-size 1 | Unverified (previous baseline: Blocked); ["Actual original Jittor prefill startup fails NIXL_ERR_BACKEND before proxy or valid model generation;OS owner1 and EngineCore-11 retained. No valid paired L2 model outputs or original fallback count.", "B verified A raw receipt/log hashes,exact46efe7 source,28-layer metadata,96-byte controls and four SIGSEGV stacks;not an independent B model re-execution.", "Public Framework Storage.data_ptr returns Python object identity. Native 96-byte Storage/Tensor registration succeeds;Jittor Storage fails,actual Tensor pointer control succeeds. Small control is not a full KV fix.", "Twenty-eight KV views share one backing;per-view pointer,storage offset,allocation size,dedup,owner lifetime and transfer/Attention semantics requirejoint validation. No safe verified candidate;Adapter-local alternatives have not been ruled out.", "Separate Native/Jittor diagnostic finalization SIGSEGV in bundled libnl-route callee from system libnl-route destructor. Exact original Native Push Prefill Core matches;exact corrupt object/list mechanism unproven.", "Original spawned Jittor Core dumps unavailable;do not retroactively assign diagnostic native PCs to original Jittor exits. GDB controller0 doesnot imply target0.", "Native original Core exits are not hidden behind API owner0:Push Prefill andDecode-11;Multiturn Prefill-11,Decode stillalive/exitnull at capture.", "Native Multiturn .29 streaming response lacks kv_transfer_params;reverse D-to-P reuse wasnot observed. Separate from Jittor registration and dependency teardown.", "Original model source46efe7 retained;A investigation has no product patch,commit or PR. RepairBLOCKED;no request for further NIXL experiments."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/disaggregated_serving/kv_events.sh` / cuda | reason: Bothoriginalrequests andactualeventsubscriptiontested;commonoriginalcleanupFAIL retained. Noassertion,pkillreturn orsourcebyteschanged.; target_level: L2; command: /usr/bin/unshare --user --map-root-user --pid --fork --mount-proc '&lt;STATE>/ns_reaper' '&lt;STATE>/jittor_events_01/source/kv_events.sh' '&lt;STATE>/jittor_events_01/namespace_waits.jsonl'; reference_command: /usr/bin/unshare --user --map-root-user --pid --fork --mount-proc '&lt;STATE>/ns_reaper' '&lt;STATE>/native_events_01/source/kv_events.sh' '&lt;STATE>/native_events_01/namespace_waits.jsonl' | Unverified (previous baseline: Blocked); ["Pristine fixedlayout references a missing same-directory kv_events_subscriber.py. Explicit samepinned features/kv_events subscriber is an externaldependencyfixture,notpristine layoutPASS.", "Bothbackends actualoriginalshell exits1:pkillpython0 thenpkillvllm1 triggersset-e beforefinalsuccessbanner. APIand subscriberareSIGKILL-9;Core0 followsnamespacecleanup,notfullnaturalshutdown.", "Tworequests160Tokenseachbackend and10decodedBlockStoredbatchescomplete;fulltextsandall10eventcontentsmatch. ThisdoesnotmakewholelauncherL1PASS.", "FirstprefillFP32Raw151936elements descriptiveMax0.006323814392089844 retained. LaterRaw/Processed/Logprobs/fullgeneratedTokenIDs andfirstToken divergence NOT_COLLECTED.", "NoJittor-specificproductfailure provenatthisboundary;commonoriginalscript/environmentlifecycle blocker."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py` / cpu | — | Unverified (previous baseline: Blocked); ["Missingmsgpack resolvedby normalisolatedinstall;both unchangedofficial--help exit0. ThisisHostadmission,not functionalMoRItransfer or CUDA PASS.", "BothactualvLLMMoRIconnector imports reportIOEngineunavailable;frommori.io failsNo module named mori.", "Pinnedofficialguide specifiesROCmMoRI-IO andamd_mori. CurrentPython3.11/Linux PyPIbinaryadmission findsno matchingamd_mori distribution. NoFramework/Torch/ROCm/globalreplacement attempted.", "Actualmodel/connectorCUDAworkflowandL2outputs NOT_RUN/NOT_COLLECTED becauseexternalruntimeisabsent;no JittorproductFAIL inferred."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py` / cuda | reason: Officialproxy dependencieschecked;msgpackfixed,realMoRIIO runtimeunavailable. Do not fabricate connectoror modelresults.; target_level: L1; command: '&lt;STATE>/jittor_venv/bin/python' -B '&lt;STATE>/mori_entry.py' jittor help '&lt;ADAPTER>/upstream/vllm/examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py'; reference_command: '&lt;STATE>/native_venv/bin/python' -B '&lt;STATE>/mori_entry.py' native help '&lt;ADAPTER>/upstream/vllm/examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py' | Blocked; ["Missingmsgpack resolvedby normalisolatedinstall;both unchangedofficial--help exit0. ThisisHostadmission,not functionalMoRItransfer or CUDA PASS.", "BothactualvLLMMoRIconnector imports reportIOEngineunavailable;frommori.io failsNo module named mori.", "Pinnedofficialguide specifiesROCmMoRI-IO andamd_mori. CurrentPython3.11/Linux PyPIbinaryadmission findsno matchingamd_mori distribution. NoFramework/Torch/ROCm/globalreplacement attempted.", "Actualmodel/connectorCUDAworkflowandL2outputs NOT_RUN/NOT_COLLECTED becauseexternalruntimeisabsent;no JittorproductFAIL inferred."]; BLOCKED_EXTERNAL_MORI_IO_RUNTIME beforeactualCUDAmodel/connector;GPUmodelNOT_RUN |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-disaggregated-disaggregated-encoder"></a>

## Disaggregated encoder

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-lmcache-cpu-offload-lmcache-py"></a>

## LMCache KV cache offload

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-lmcache-kv-cache-sharing-lmcache-v1-py"></a>

## LMCache KV cache sharing

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-lmcache-disagg-prefill-lmcache-v1"></a>

## LMCache prefill/decode disaggregation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-mooncake-connector"></a>

## Mooncake integration

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-flexkv-connector"></a>

## FlexKV integration

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-serving-elastic-ep"></a>

## Elastic expert-parallel serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deployment-sagemaker-entrypoint-sh"></a>

## SageMaker deployment

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r55 jittor sagemaker](#execution-r55-jittor-sagemaker) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/deployment/sagemaker-entrypoint.sh` | {"models": [{"checkpoint": "/home/chk/models/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original SageMaker shell maps SM_VLLM_* arguments. GET/POST ping; Completion/Chat x nonstream/stream invocations, fixed original request payloads,16-token cap, greedy, return_token_ids and Top2 Logprobs; chat nonthinking.", "port": 8080, "seed": 7, "supervisor_configuration": {"autorestart": true, "killasgroup": false, "reason": "vLLM API owner manages EngineCore shutdown; prevent a duplicate group SIGTERM", "stopasgroup": false}, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same original shell/checkpoint/FP32/TP1/TRITON/seed7/GPU0/supervisor deployment config. All4 Token sequences/text exact; sampled and Top2 returned Logprob metrics, finite values and all OS exits audited.", "run_id": "r55_native_sagemaker"}; Not recorded | 98dff2a / 0a23c24 / 88e2c05 | ["Complete selected local SageMaker entrypoint/API workflow, FP32 TP1 with real supervision. No AWS cloud provisioning, S3 model download or crash-recovery policy claim.", "Requires public supervisor program stopasgroup=false and killasgroup=false so vLLM API owner manages EngineCore shutdown. Default group-signaling Native run native_sagemaker_03 remains FAIL: API/supervisor0 but Core-15 from repeated SIGTERM; never relabeled PASS. Initial controller attempts01/02 also retained, not acceptance samples.", "Only returned API sampled/Top2 Logprobs and Token IDs audited. Raw/Processed Logits, prompt Logprobs and KV bytes NOT_COLLECTED. No numerical threshold or otherdtype/multiGPU claim."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/deployment/sagemaker-entrypoint.sh` / cuda | reason: Complete original environment-to-CLI task with all4 APIs and real supervisor lifecycle. Public single-parent stop configuration; all required assertions remain, including every OS exit0.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_sagemaker.py jittor jittor_sagemaker_01; reference_command: python /home/chk/jittor-lab/_state/support-next-tasks-b-r55/run_sagemaker.py native native_sagemaker_04 | Unverified (previous baseline: Verified); ["Complete selected local SageMaker entrypoint/API workflow, FP32 TP1 with real supervision. No AWS cloud provisioning, S3 model download or crash-recovery policy claim.", "Requires public supervisor program stopasgroup=false and killasgroup=false so vLLM API owner manages EngineCore shutdown. Default group-signaling Native run native_sagemaker_03 remains FAIL: API/supervisor0 but Core-15 from repeated SIGTERM; never relabeled PASS. Initial controller attempts01/02 also retained, not acceptance samples.", "Only returned API sampled/Top2 Logprobs and Token IDs audited. Raw/Processed Logits, prompt Logprobs and KV bytes NOT_COLLECTED. No numerical threshold or otherdtype/multiGPU claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-token-embed"></a>

## Token and multi-vector embeddings

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-token-classify"></a>

## Named entity recognition

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r89 jittor ner offline prerequisite](#execution-r89-jittor-ner-offline-prerequisite) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/pooling/token_classify/ner_offline.py` | {"models": [{"checkpoint": "boltuix/NeuroBERT-NER", "revision": "fdc13cd31d4abc10b1b54df348caf10727a1ad93", "weight_sha256": "47d98fff2eb6555e3f6cdc652d7f71fc514482bdfe2e455deaa001590ad23e82"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Unchanged official Barack Obama/Microsoft/Seattle/January2025 sentence,14 input tokens including special tokens", "max_model_len": 512, "max_num_seqs": 1, "pooling_task": "token_classify", "runner": "pooling", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both Native originals complete and return full14x37FP32 finite matrices/labels;Jittor has no returned matrix.", "run_id": "r89_native_ner_offline"}; {"l2": "NOT_EVALUATED;Jittor token scores NOT_COLLECTED. Native Offline/Online equality is self-end API consistency,not cross-end numerical acceptance."} | 98dff2a / 0a23c24 / 8b1e7a8 | ["Adapter product initialization failure on zero-KV encoder:compute_slot_mappings indexes empty block_tables[0]. This is not a missing-model,Framework meta-device or Gloo error.", "Offline Jittor original really executed and failed before encode;Online Jittor client NOT_RUN after identical model initialization prerequisite. Do not count it as a second executed FAIL.", "Jittor parent/Core exit1,notSIGSEGV in this run;metadata RPC never reached,so no parameter-placement/fallback0 claim or paired score audit.", "Native both unchanged originals completed:14inputtokens x37 class scores each,allfinite;Online original len(tokens)==len(predictions) assertion satisfied. Full matrices/inputIDs/labels and hashes retained privately.", "Read-only PR56 diff contains zero-group guard matching this access,but candidateNER was not executed and no candidate safety/success claim is made. Its independent Core SIGSEGV risk remains unresolved;no repeated stability matrix.", "Exact default NeuroBERT model used;other models/dtypes/default resource budgets,NER quality/performance are unverified. No gold-label threshold invented;generationToken/RawLogits not applicable to this pooling API."] |
| `example:examples/pooling/token_classify/ner_online.py` | {"models": [{"checkpoint": "boltuix/NeuroBERT-NER", "revision": "fdc13cd31d4abc10b1b54df348caf10727a1ad93", "weight_sha256": "47d98fff2eb6555e3f6cdc652d7f71fc514482bdfe2e455deaa001590ad23e82"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Unchanged official Barack Obama/Microsoft/Seattle/January2025 sentence,14 input tokens including special tokens", "max_model_len": 512, "max_num_seqs": 1, "pooling_task": "token_classify", "runner": "pooling", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Both Native originals complete and return full14x37FP32 finite matrices/labels;Jittor has no returned matrix.", "run_id": "r89_native_ner_online"}; {"l2": "NOT_EVALUATED;Jittor token scores NOT_COLLECTED. Native Offline/Online equality is self-end API consistency,not cross-end numerical acceptance."} | 98dff2a / 0a23c24 / 8b1e7a8 | ["Adapter product initialization failure on zero-KV encoder:compute_slot_mappings indexes empty block_tables[0]. This is not a missing-model,Framework meta-device or Gloo error.", "Offline Jittor original really executed and failed before encode;Online Jittor client NOT_RUN after identical model initialization prerequisite. Do not count it as a second executed FAIL.", "Jittor parent/Core exit1,notSIGSEGV in this run;metadata RPC never reached,so no parameter-placement/fallback0 claim or paired score audit.", "Native both unchanged originals completed:14inputtokens x37 class scores each,allfinite;Online original len(tokens)==len(predictions) assertion satisfied. Full matrices/inputIDs/labels and hashes retained privately.", "Read-only PR56 diff contains zero-group guard matching this access,but candidateNER was not executed and no candidate safety/success claim is made. Its independent Core SIGSEGV risk remains unresolved;no repeated stability matrix.", "Exact default NeuroBERT model used;other models/dtypes/default resource budgets,NER quality/performance are unverified. No gold-label threshold invented;generationToken/RawLogits not applicable to this pooling API."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/pooling/token_classify/ner_offline.py` / cuda | reason: Complete official NER Offline/Online task selected with exact default checkpoint;Native control complete,shared Jittor zero-KV startup product error bounded and retained.; target_level: L2; command: Unmodified official ner_offline.py with original CLI;ner_online.py NOT_RUN after same failed model startup;exact redacted argv in runs; reference_command: Unmodified official ner_offline.py plus ner_online.py against Native CUDA service,original model mapped to local identical checkpoint | Unverified (previous baseline: Blocked); ["Adapter product initialization failure on zero-KV encoder:compute_slot_mappings indexes empty block_tables[0]. This is not a missing-model,Framework meta-device or Gloo error.", "Offline Jittor original really executed and failed before encode;Online Jittor client NOT_RUN after identical model initialization prerequisite. Do not count it as a second executed FAIL.", "Jittor parent/Core exit1,notSIGSEGV in this run;metadata RPC never reached,so no parameter-placement/fallback0 claim or paired score audit.", "Native both unchanged originals completed:14inputtokens x37 class scores each,allfinite;Online original len(tokens)==len(predictions) assertion satisfied. Full matrices/inputIDs/labels and hashes retained privately.", "Read-only PR56 diff contains zero-group guard matching this access,but candidateNER was not executed and no candidate safety/success claim is made. Its independent Core SIGSEGV risk remains unresolved;no repeated stability matrix.", "Exact default NeuroBERT model used;other models/dtypes/default resource budgets,NER quality/performance are unverified. No gold-label threshold invented;generationToken/RawLogits not applicable to this pooling API."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/pooling/token_classify/ner_online.py` / cuda | reason: Complete official NER Offline/Online task selected with exact default checkpoint;Native control complete,shared Jittor zero-KV startup product error bounded and retained.; target_level: L2; command: Unmodified official ner_offline.py with original CLI;ner_online.py NOT_RUN after same failed model startup;exact redacted argv in runs; reference_command: Unmodified official ner_offline.py plus ner_online.py against Native CUDA service,original model mapped to local identical checkpoint | Unverified (previous baseline: Blocked); ["Adapter product initialization failure on zero-KV encoder:compute_slot_mappings indexes empty block_tables[0]. This is not a missing-model,Framework meta-device or Gloo error.", "Offline Jittor original really executed and failed before encode;Online Jittor client NOT_RUN after identical model initialization prerequisite. Do not count it as a second executed FAIL.", "Jittor parent/Core exit1,notSIGSEGV in this run;metadata RPC never reached,so no parameter-placement/fallback0 claim or paired score audit.", "Native both unchanged originals completed:14inputtokens x37 class scores each,allfinite;Online original len(tokens)==len(predictions) assertion satisfied. Full matrices/inputIDs/labels and hashes retained privately.", "Read-only PR56 diff contains zero-group guard matching this access,but candidateNER was not executed and no candidate safety/success claim is made. Its independent Core SIGSEGV risk remains unresolved;no repeated stability matrix.", "Exact default NeuroBERT model used;other models/dtypes/default resource budgets,NER quality/performance are unverified. No gold-label threshold invented;generationToken/RawLogits not applicable to this pooling API."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-token-classify-forced-alignment-offline-py"></a>

## Forced speech-text alignment

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-generate-trace-replay-offline-py"></a>

## Decode trace replay

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r56 trace guard regression](#execution-r56-trace-guard-regression) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/generate/trace_replay_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_selection": "automatic, Native FLASH_ATTN and Jittor TRITON_ATTN", "dtype": "bfloat16", "input": "Original Hello, my name is prompt; normal greedy8/logprobs1 then exact8-token replay/logprobs5; identical original CLI. Auto implementation Native FLASH_ATTN / Jittor TRITON_ATTN recorded separately.", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Identical checkpoint/input/original CLI/BF16/TP1/default seed0/same GPU4; exact trace assertion and all returned sparse logprob/rank/cumulative values audited; actual automatic implementations distinct.", "run_id": "r52_native_trace"}; {"l2": "Descriptive completion only; no numeric PASS threshold"} | 98dff2a / 0a23c24 / 37fe802 | ["Only the declared public Qwen3/BF16/TP1/eager automatic-backend configuration; other checkpoints/dtypes, invalid combinations, performance and full KV/logit equality not claimed.", "Both endpoints return40 replay top5 entries; errors use38 common keys. Two positions have different top5 membership,5 common-key rank changes; unmatched returned values are retained and the opposite value is NOT_RETURNED_TOP5. All8 positions have matching Top1/Top2 IDs and complete Token/text equality.", "Internal numeric tensor dtype and full-vocabulary Raw/Processed Logits NOT_COLLECTED. These are Python float API logprobs from a BF16 model, separate from R19/R22 FP32."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/generate/trace_replay_offline.py` / cuda | reason: Complete original normal generation and exact trace-replay workflow on public-PR23 minimal integration; target_level: L2; command: python /home/chk/jittor-lab/_state/support-pause-resume-pr34-b-r56/run_trace.py jittor trace_guard_01; reference_command: python /home/chk/jittor-lab/_state/support-trace-replay-b-r52/run_trace.py native native_01 | Unverified (previous baseline: Verified); ["Only the declared public Qwen3/BF16/TP1/eager automatic-backend configuration; other checkpoints/dtypes, invalid combinations, performance and full KV/logit equality not claimed.", "Both endpoints return40 replay top5 entries; errors use38 common keys. Two positions have different top5 membership,5 common-key rank changes; unmatched returned values are retained and the opposite value is NOT_RETURNED_TOP5. All8 positions have matching Top1/Top2 IDs and complete Token/text equality.", "Internal numeric tensor dtype and full-vocabulary Raw/Processed Logits NOT_COLLECTED. These are Python float API logprobs from a BF16 model, separate from R19/R22 FP32."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-profiling"></a>

## Inference profiling

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 5 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r47 profile both](#execution-r47-profile-both)<br>[Jittor — r47 profile decode](#execution-r47-profile-decode)<br>[Jittor — r47 profile none](#execution-r47-profile-none)<br>[Jittor — r47 profile prefill](#execution-r47-profile-prefill)<br>[Jittor — r47 simple profile default l1 fail](#execution-r47-simple-profile-default-l1-fail) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/profiling/run_one_batch_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile both", "profile": "both", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_both"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / 30264bd | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."] |
| `example:examples/features/profiling/simple_profiling_offline.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "tokenizer_identity_artifact": "/home/chk/jittor-lab/_state/support-offline-profiling-b-r47/OPT_MODEL_IDENTITY.json", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"dtype": "float16 default; Jittor failed before model execution", "input": "Four unmodified official prompts; original SamplingParams, default compilation, original OPT-125M", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_simple_profile"}; Not recorded | 98dff2a / 0a23c24 / d25872b | ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."] |
| `profiling-one-batch-none` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile none", "profile": "none", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_none"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."] |
| `profiling-one-batch-prefill` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile prefill", "profile": "prefill", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_prefill"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."] |
| `profiling-one-batch-decode` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile decode", "profile": "decode", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_decode"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/profiling/run_one_batch_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile both; exact command in /home/chk/jittor-lab/_state/support-complete-tasks-b-r46/profiling_both_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_both_native_01/receipt.json | Unverified (previous baseline: Partially verified); ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/features/profiling/simple_profiling_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor simple_profile simple_profile_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native simple_profile simple_profile_native_01 | Unverified (previous baseline: Unsupported); ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `profiling-one-batch-none` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile none; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_none_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_none_native_01/receipt.json | Unverified (previous baseline: Partially verified); ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `profiling-one-batch-prefill` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile prefill; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_prefill_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_prefill_native_01/receipt.json | Unverified (previous baseline: Partially verified); ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `profiling-one-batch-decode` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile decode; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_decode_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_decode_native_01/receipt.json | Unverified (previous baseline: Partially verified); ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed.", "Original L1 success and numerical/trace evidence remain valid at their recorded versions. PR28 changes the no-logprobs plain-greedy sampler path; this configuration has not been rerun on frozen 2e0871b, so current-version coverage is incomplete. No additional model experiment was run for this source review."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-batch-invariance"></a>

## Batch invariance

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r66 float16 bootstrap regression](#execution-r66-float16-bootstrap-regression) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/batch_invariance/reproducibility_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float16", "enable_prefix_caching": false, "enforce_eager": true, "input": "Four original prompts x16 Tokens;fixedseed42 full batch versus4 singletons", "original_effective_kwargs": {"actual_kwargs": "{'model': '/home/chk/models/Qwen3-0.6B', 'dtype': 'float16', 'tensor_parallel_size': 1, 'enforce_eager': True, 'compilation_config': {'mode': 0}, 'attention_config': {'backend': 'TRITON_ATTN'}, 'max_model_len': 1024, 'max_num_seqs': 4, 'max_num_batched_tokens': 1024, 'kv_cache_memory_bytes': 536870912, 'gpu_memory_utilization': 0.5, 'enable_chunked_prefill': False, 'enable_prefix_caching': False, 'async_scheduling': False, 'disable_custom_all_reduce': True, 'seed': 7}", "block_size": 16, "dtype": "torch.float16", "enable_prefix_caching": false, "gpu_memory_utilization": 0.5, "max_num_seqs": 4, "model": "/home/chk/models/Qwen3-0.6B"}, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same Qwen3 FP16 config,original prompts/SamplingParams andphysicalGPU;all official/fixedseedTokenIDs,text agree4/4.", "run_id": "r66_native_batch_reference"}; {"l1": "Original generated requests and fixed-seed crossbatch assertions complete. No floating L2 output captured by this bounded acceptance."} | 98dff2a / 0a23c24 / 9974a77 | ["Qwen3-0.6B FP16 TP1 eager TRITON_ATTN representative L1 only;not whole-task Support PASS.", "Official OPT-125M default Jittor compilation remains blocked at public Framework torch.fx._lazy_graph_module. Original A failure and runtime-tree equivalence retained in /home/chk/jittor-lab/_state/cuda-batch-invariance-a-r2/AGENT_B_HANDOFF.md;not rerun as a known blocker.", "No new Raw Logits,Logprobs or tensor-valued L2 pair collected for Batch Invariance. Exact Token agreement is not a bitwise numerical claim.", "Native/Jittor one independent process each in B;A repeated-process evidence retained with its actual SHA/environment,not relabeled as B runs."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/batch_invariance/reproducibility_offline.py` / cuda | reason: Independent exact PR42 candidate acceptance;default OPT compile and full task remain incomplete; target_level: L1; command: python /home/chk/jittor-lab/_state/support-batch-invariance-b-r66/run_case.py jittor jittor_02; reference_command: python /home/chk/jittor-lab/_state/support-batch-invariance-b-r66/run_case.py native native_02 | Unverified (previous baseline: Partially verified); ["Qwen3-0.6B FP16 TP1 eager TRITON_ATTN representative L1 only;not whole-task Support PASS.", "Official OPT-125M default Jittor compilation remains blocked at public Framework torch.fx._lazy_graph_module. Original A failure and runtime-tree equivalence retained in /home/chk/jittor-lab/_state/cuda-batch-invariance-a-r2/AGENT_B_HANDOFF.md;not rerun as a known blocker.", "No new Raw Logits,Logprobs or tensor-valued L2 pair collected for Batch Invariance. Exact Token agreement is not a bitwise numerical claim.", "Native/Jittor one independent process each in B;A repeated-process evidence retained with its actual SHA/environment,not relabeled as B runs."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-kv-events"></a>

## KV cache events

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r54 jittor kv events](#execution-r54-jittor-kv-events) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/kv_events/kv_events_subscriber.py` | {"models": [{"checkpoint": "/home/chk/models/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "consumer": "Unmodified official subscriber in independent Native Python; protocol-only consumer, not a model backend claim.", "dtype": "float32", "endpoint": "tcp://*:5557", "input": "Two identical 251-token prompts; four distinct 706-token cache-pressure prompts; successful public cache reset and original prompt again. All 7 max_tokens=16, greedy. Original ZMQ consumer unchanged.", "kv_cache_memory_bytes": 536870912, "max_model_len": 1024, "max_num_seqs": 2, "prefix_caching": true, "publisher": "zmq", "replay_endpoint": "tcp://*:5558", "seed": 7, "tensor_parallel_size": 1, "topic": "kv-events"}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same GPU/model/source/FP32/TP1/TRITON/config. Match every field of all 67 events in 15 batches, prefix hit 240/3577, seven output strings and actual normal exits. Direct replay contents equal the live event log.", "run_id": "r54_native_kv_events"}; Not recorded | 98dff2a / 0a23c24 / a4a0c8d | ["Complete declared live ZMQ subscription, real prefix hit/eviction/reset and all3 event variants on Qwen3 FP32 TP1. FP16, LoRA, KV offload and multi-GPU variants remain unverified.", "Direct replay endpoint is verified separately. Automatic missed-message recovery is not claimed: the unchanged pinned upstream consumer never updates last_seq on normal receives. No forced-loss recovery test, script patch or inference of recovery success.", "Common independent Native subscriber performs only msgspec/ZMQ protocol work and no model computation, as permitted by the official-example/API evidence contract. Direct import/run of this consumer under Jittor shim is not separately claimed.", "Model Logits/Logprobs, generated Token IDs and tensor NaN/Inf are NOT_COLLECTED. This task claims protocol/cache-event behavior, not model numerical accuracy; L2 not_applicable with reason. Each request intentionally reaches its fixed16-token cap; no final-answer completion claim.", "Actual model runs used a4a0c8d; subsequent PR30 bootstrap/CPU-grammar registration does not participate in these unconstrained requests. Bounded source review retains original SHA and reuses the genuine current4290 FP32 Engine regression."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/kv_events/kv_events_subscriber.py` / cuda | reason: Complete original live subscriber with all3 actual event types, same-GPU producer comparison, real cache hit/eviction/reset and direct replay. No floating-accuracy claim.; target_level: L1; command: python /home/chk/jittor-lab/_state/support-kv-events-b-r54/run_lifecycle.py jittor jittor_lifecycle_01; reference_command: python /home/chk/jittor-lab/_state/support-kv-events-b-r54/run_lifecycle.py native native_lifecycle_01 | Unverified (previous baseline: Verified); ["Complete declared live ZMQ subscription, real prefix hit/eviction/reset and all3 event variants on Qwen3 FP32 TP1. FP16, LoRA, KV offload and multi-GPU variants remain unverified.", "Direct replay endpoint is verified separately. Automatic missed-message recovery is not claimed: the unchanged pinned upstream consumer never updates last_seq on normal receives. No forced-loss recovery test, script patch or inference of recovery success.", "Common independent Native subscriber performs only msgspec/ZMQ protocol work and no model computation, as permitted by the official-example/API evidence contract. Direct import/run of this consumer under Jittor shim is not separately claimed.", "Model Logits/Logprobs, generated Token IDs and tensor NaN/Inf are NOT_COLLECTED. This task claims protocol/cache-event behavior, not model numerical accuracy; L2 not_applicable with reason. Each request intentionally reaches its fixed16-token cap; no final-answer completion claim.", "Actual model runs used a4a0c8d; subsequent PR30 bootstrap/CPU-grammar registration does not participate in these unconstrained requests. Bounded source review retains original SHA and reuses the genuine current4290 FP32 Engine regression."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-observability-opentelemetry"></a>

## Distributed tracing

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r69 jittor opentelemetry](#execution-r69-jittor-opentelemetry) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/observability/opentelemetry/dummy_client.py` | {"models": [{"checkpoint": "facebook/opt-125m", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-opentelemetry-b-r69/MODEL_IDENTITY.json", "file_manifest_sha256": "f443003abed31de6f57aa68f37355e586405b7ed697d921c10bb3acfa1e742dc", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"attention_backend": "TRITON_ATTN", "collector": "Standard OTLP/gRPC TraceService protocol receiver,raw original protobuf retained", "dtype": "float32", "enforce_eager": true, "input": "Original prompt San Francisco is a;original Beam Search n=3,max_tokens=10,temperature=0.0,use_beam_search string true. No payload edits.", "kv_cache_memory_bytes": 536870912, "max_model_len": 1024, "max_num_seqs": 2, "otlp_client_service": "client-service", "otlp_server_service": "vllm-server", "otlp_traces_endpoint": "grpc://127.0.0.1:15317", "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same original OPT weights/tokenizer, dtype, payload, Beam parameters and physical GPU. Actual first Raw input tokens/positions match. Original Trace/parent identities are checked within each run; full final Token/text differences and floating errors are retained.", "run_id": "r69_native_opentelemetry"}; {"l2": "Descriptive first beam-prefill Raw FP32 only;no universal threshold orbitwise requirement. Trace identity/parent linkage,metadata structure/counts,finitevalues,HTTP andoriginalworkflow conditions asserted independently."} | 98dff2a / 0a23c24 / 157c56c | ["Original OPT-125M FP32 TP1 eager TRITON_ATTN, one official client source and OTLP/gRPC declaration only. Default compilation and other model/dtype/TP configurations remain unverified.", "A real standard OTLP TraceService receiver was used. Jaeger UI/deployment, HTTP/protobuf transport and FastAPI automatic instrumentation were not tested. The client, exporter, server and protocol were not mocked or modified.", "Full 50,272-element first beam-prefill Raw FP32 output at identical five input tokens/positions only. Later Raw, Processed Logits, beam Logprobs and elementwise KV arrays are NOT_COLLECTED. All three final Token sequences, texts, finish reasons and trace messages are retained.", "The first Jittor attempt hit the B controller 180-second deadline and remains INCOMPLETE. A single bounded 600-second retry completed without changing the workflow. Native was not repeated. Observed client-span duration: Native 0.878773479 s, completed Jittor retry 40.883731877 s. These instrumented runs and legal warm-cache reuse are not a clean performance benchmark; the slow Beam path needs separate attribution.", "Both Native and Jittor log EngineDeadError from the asynchronous output handler after requested SIGINT shutdown. No request-stage ERROR occurred. Original HTTP output and all Trace exports completed before shutdown; Worker/Core shutdown returned normally, and server, EngineCore, client and collector exited 0. This common upstream shutdown log anomaly is preserved, not hidden.", "The launcher fixed the same physical GPU UUID through CUDA_VISIBLE_DEVICES before CUDA initialization; actual parameters on cuda:0 were verified. Native additionally exposes worker environment and PCI identity. The Jittor worker RPC does not itself expose a PCI/UUID field.", "The task has one official runnable source per tools/example_tasks.py. Its complete selected workflow is covered. This actual outer Beam request returns three 10-Token results and creates 28 internal one-Token requests; startup spans are kept separate. No bitwise or universal numeric threshold is applied.", "Both backends emit the upstream warning that disabling chunked prefill is not officially supported for this model. The selected five-token input completes; long inputs and alternate prefill/scheduling modes are not claimed."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/observability/opentelemetry/dummy_client.py` / cuda | reason: Complete byte-preserved official OTLP client workflow,not only HTTP200;allparent/trace metadata andlifecycle assertions audited.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-opentelemetry-b-r69/run_otel.py jittor jittor_opt_02; reference_command: python /home/chk/jittor-lab/_state/support-opentelemetry-b-r69/run_otel.py native native_opt_02 | Unverified (previous baseline: Verified); ["Original OPT-125M FP32 TP1 eager TRITON_ATTN, one official client source and OTLP/gRPC declaration only. Default compilation and other model/dtype/TP configurations remain unverified.", "A real standard OTLP TraceService receiver was used. Jaeger UI/deployment, HTTP/protobuf transport and FastAPI automatic instrumentation were not tested. The client, exporter, server and protocol were not mocked or modified.", "Full 50,272-element first beam-prefill Raw FP32 output at identical five input tokens/positions only. Later Raw, Processed Logits, beam Logprobs and elementwise KV arrays are NOT_COLLECTED. All three final Token sequences, texts, finish reasons and trace messages are retained.", "The first Jittor attempt hit the B controller 180-second deadline and remains INCOMPLETE. A single bounded 600-second retry completed without changing the workflow. Native was not repeated. Observed client-span duration: Native 0.878773479 s, completed Jittor retry 40.883731877 s. These instrumented runs and legal warm-cache reuse are not a clean performance benchmark; the slow Beam path needs separate attribution.", "Both Native and Jittor log EngineDeadError from the asynchronous output handler after requested SIGINT shutdown. No request-stage ERROR occurred. Original HTTP output and all Trace exports completed before shutdown; Worker/Core shutdown returned normally, and server, EngineCore, client and collector exited 0. This common upstream shutdown log anomaly is preserved, not hidden.", "The launcher fixed the same physical GPU UUID through CUDA_VISIBLE_DEVICES before CUDA initialization; actual parameters on cuda:0 were verified. Native additionally exposes worker environment and PCI identity. The Jittor worker RPC does not itself expose a PCI/UUID field.", "The task has one official runnable source per tools/example_tasks.py. Its complete selected workflow is covered. This actual outer Beam request returns three 10-Token results and creates 28 internal one-Token requests; startup spans are kept separate. No bitwise or universal numeric threshold is applied.", "Both backends emit the upstream warning that disabling chunked prefill is not officially supported for this model. The selected five-token input completes; long inputs and alternate prefill/scheduling modes are not claimed."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-rl-routed-experts-e2e-py"></a>

## MoE expert routing capture

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-rl-skip-loading-weights-in-engine-init-py"></a>

## Deferred inference weight loading

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — a rl jittor tp4 diagnosis](#execution-a-rl-jittor-tp4-diagnosis) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/rl/skip_loading_weights_in_engine_init.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "bfloat16", "enforce_eager": true, "input": "Original4prompts,dummyinit,update_configand reload_weights RPC,realweightgeneration;Jittorblockedbeforeconstructor", "seed": 7, "tensor_parallel_size": 4}} | {"backend": "independentNativePyTorch-vLLM", "comparison": "AgentArealTP4Native successversusJittorframeworksemanticfailure;Bhashauditonly.", "run_id": "a_rl_native_tp4_diagnosis"}; {"l2": "NOT_COLLECTED;Jittorblockedbeforemodel"} | 98dff2a / 0a23c24 / 382f38c | ["NCCL initialization passes with public AUTO_INIT and NCCL enabled. Public Framework _new_group ignores backend=gloo and returns NCCL. vLLM asserts: in_the_same_node_as should be tested with a non-NCCL group. Real CPU group semantics are required.", "L1 fails before the model constructor. Jittor dummy/real generation and weight reload did not execute. Final fallback count and L2 are NOT_COLLECTED. There is no Adapter patch or PR; Framework changes are forbidden.", "Initial missing-bootstrap and NCCL-disabled attempts remain configuration errors. B did not repeat RL initialization. Agent A owns KV failure recovery; Agent B owns Context Extension."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/rl/skip_loading_weights_in_engine_init.py` / cuda | reason: ExactlatestApublicFrameworkTP4diagnosisrecordedwithoutrepeatingknowninitialization.; target_level: L1; command: python /home/chk/jittor-lab/_state/cuda-deferred-weights-a-r1/run_case.py jittor jittor-nccl-r1; reference_command: python /home/chk/jittor-lab/_state/cuda-deferred-weights-a-r1/run_case.py native native-r1 | Unverified (previous baseline: Blocked); ["NCCL initialization passes with public AUTO_INIT and NCCL enabled. Public Framework _new_group ignores backend=gloo and returns NCCL. vLLM asserts: in_the_same_node_as should be tested with a non-NCCL group. Real CPU group semantics are required.", "L1 fails before the model constructor. Jittor dummy/real generation and weight reload did not execute. Final fallback count and L2 are NOT_COLLECTED. There is no Adapter patch or PR; Framework changes are forbidden.", "Initial missing-bootstrap and NCCL-disabled attempts remain configuration errors. B did not repeat RL initialization. Agent A owns KV failure recovery; Agent B owns Context Extension."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-disaggregated-kv-load-failure-recovery-offline"></a>

## KV load failure recovery

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-ec-both-encoder"></a>

## Encoder cache reuse

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r106 jittor ec both complete](#execution-r106-jittor-ec-both-complete) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/disaggregated/ec_both_encoder/ec_both_encoder.sh` | {"models": [{"model": "Qwen/Qwen3-VL-2B-Instruct", "revision": "89644892e4d85e24eaac8bacfd4f463576704203", "selection": "Official MODEL env override,declared Qwen3-VL2B representative;not defaultQwen2.5VL3B", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}], "parameters": {"KV_bytes": 536870912, "Raw_scope": "151936 full-vocab first cold-reload RawFP16 values,storedFP32;not laterpositions,ProcessedLogits orLogprobs", "attention_backend": "TRITON_ATTN", "dataset": "lmarena-ai/VisionArena-Chat", "dataset_revision": "1394b4f59ab6f1f2e5aff6bc15b448e15960e170", "declared_scope": "All one official source in task plusnecessaryrealcacheload checks;8prompts config permitted by originalNUM_PROMPTSenv", "device": "cuda", "dtype": "float16", "eager": true, "encoder_cache_scope": "8 original FP16 caches;4 original merger stages separated", "input": "8 original streamed VisionArena seed0 single-image prompts;2 separate identical-input cold-cache public API requests", "max_model_len": 4096, "max_num_batched_tokens": 4096, "max_num_seqs": 1, "model": "Qwen/Qwen3-VL-2B-Instruct", "model_revision": "89644892e4d85e24eaac8bacfd4f463576704203", "official_sampling": "Unchanged vllm bench original max128,server checkpoint defaults temperature0.7 top_p0.8 top_k20;not greedy", "pixels": {"max": 65536, "min": 1024}, "seed": 7, "supplemental_sampling": {"max_tokens": 16, "seed": 7, "temperature": 0.0, "top_p": 1.0}, "tp": 1, "vision_attention_backend": "TORCH_SDPA", "vllm": "0.29.0", "weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"}} | {"assertions": "Same original shell8requests and explicitsameinput2coldcache APIrequests", "backend": "Independent Native PyTorch-vLLM0.29.0", "run_id": "r106_native_ec_both_complete"}; {"policy": "Approved descriptive L2 only;no bitwise,atol,rtol orRawMax threshold. Preserve larger19encodererror andactualToken divergence."} | 98dff2a / 0a23c24 / 46efe7a | ["Declared Qwen3-VL2B FP16 TP1 eager representative;originalMODEL andNUM_PROMPTS overrides permitted by unchanged script. DefaultQwen2.5VL3B and200prompt performance are unverified.", "Numerical values are descriptive,no commonatol/rtol or bitwise acceptance threshold.", "Original8request generated texts and API token counts captured,fullTokenIDs/finish reasons NOT_COLLECTED by original benchmarktransport. Do not infer token equality from text. Two supplement requests have exactfullTokenIDs and finishreasons.", "Cold reload actually loads two unmodified saved caches on eachbackend,skips visionforward and preserves all8copiedcache hashes. Both independent API/Core OSexits0,fallback0.", "Reported encoder errorincludesmainanddeepstack concatenation;component stats separate. LargestFP16 difference18.99609375 preserved with originalvalues21.953125 vs2.95703125;no qualityequivalence claim.", "Originalscript internally suppresses API wait status;normalCLI return and Core0 observed. Independent supplement directly observes APIowner0 and Core0.", "One-time bounded observerextension preserved;official eightrequests not restarted. Initial missingclientdependency and initial preparationRPCshutdownrace plus supplementalportTIME_WAIT preserved as preparationerrors,not acceptedL1samples."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/disaggregated/ec_both_encoder/ec_both_encoder.sh` / cuda | reason: One-source unverified official task,existing localvisionmodel/GPU,officialMODEL/NUM_PROMPTS overrides. No knownfullgraph/Gloo prerequisite.; target_level: L2; command: MODEL='&lt;same-local-Qwen3-VL2B>' GPU='&lt;same-physical-index>' PORT='&lt;isolated-port>' NUM_PROMPTS=8 EC_SHARED_STORAGE_PATH='&lt;private-cache>' TIMEOUT=480 /bin/bash upstream/vllm/examples/disaggregated/ec_both_encoder/ec_both_encoder.sh --host 127.0.0.1 --shutdown-timeout 30 --dtype float16 --tensor-parallel-size 1 --compilation-config '{"mode":0}' --attention-config '{"backend":"TRITON_ATTN"}' --mm-encoder-attn-backend TORCH_SDPA --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-kwargs '{"min_pixels":1024,"max_pixels":65536}' --max-model-len 4096 --max-num-seqs 1 --max-num-batched-tokens 4096 --no-enable-prefix-caching --no-async-scheduling --disable-custom-all-reduce --gpu-memory-utilization 0.5 --kv-cache-memory-bytes 536870912 --seed 7 --worker-extension-cls mm_generation_extension.GenerationEvidenceExtension; reference_command: MODEL='&lt;same-local-Qwen3-VL2B>' GPU='&lt;same-physical-index>' PORT='&lt;isolated-port>' NUM_PROMPTS=8 EC_SHARED_STORAGE_PATH='&lt;private-cache>' TIMEOUT=480 /bin/bash upstream/vllm/examples/disaggregated/ec_both_encoder/ec_both_encoder.sh --host 127.0.0.1 --shutdown-timeout 30 --dtype float16 --tensor-parallel-size 1 --compilation-config '{"mode":0}' --attention-config '{"backend":"TRITON_ATTN"}' --mm-encoder-attn-backend TORCH_SDPA --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-kwargs '{"min_pixels":1024,"max_pixels":65536}' --max-model-len 4096 --max-num-seqs 1 --max-num-batched-tokens 4096 --no-enable-prefix-caching --no-async-scheduling --disable-custom-all-reduce --gpu-memory-utilization 0.5 --kv-cache-memory-bytes 536870912 --seed 7 --worker-extension-cls mm_generation_extension.GenerationEvidenceExtension | Unverified (previous baseline: Verified); ["Declared Qwen3-VL2B FP16 TP1 eager representative;originalMODEL andNUM_PROMPTS overrides permitted by unchanged script. DefaultQwen2.5VL3B and200prompt performance are unverified.", "Numerical values are descriptive,no commonatol/rtol or bitwise acceptance threshold.", "Original8request generated texts and API token counts captured,fullTokenIDs/finish reasons NOT_COLLECTED by original benchmarktransport. Do not infer token equality from text. Two supplement requests have exactfullTokenIDs and finishreasons.", "Cold reload actually loads two unmodified saved caches on eachbackend,skips visionforward and preserves all8copiedcache hashes. Both independent API/Core OSexits0,fallback0.", "Reported encoder errorincludesmainanddeepstack concatenation;component stats separate. LargestFP16 difference18.99609375 preserved with originalvalues21.953125 vs2.95703125;no qualityequivalence claim.", "Originalscript internally suppresses API wait status;normalCLI return and Core0 observed. Independent supplement directly observes APIowner0 and Core0.", "One-time bounded observerextension preserved;official eightrequests not restarted. Initial missingclientdependency and initial preparationRPCshutdownrace plus supplementalportTIME_WAIT preserved as preparationerrors,not acceptedL1samples."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-disaggregated-example-connector"></a>

## KV connector example

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 3 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r65 jittor example connector](#execution-r65-jittor-example-connector) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/disaggregated/example_connector/decode_example.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-connector-b-r65/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_engine_configs": {"decode_example": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": false, "seed": 7, "tp": 1}, "prefill_example": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": false, "seed": 7, "tp": 1}}, "attention_backend": "TRITON_ATTN", "dtype": "float32", "effective_configs": {"decode_example": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "kv_transfer_config": "KVTransferConfig(kv_connector='ExampleConnector', engine_id='e70d2b32-96c1-4990-ad23-5c254e4cf883', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': 'local_storage'}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail')", "max_model_len": 2048, "max_num_batched_tokens": 64, "max_num_seqs": 16, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}, "prefill_example": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "kv_transfer_config": "KVTransferConfig(kv_connector='ExampleConnector', engine_id='8a6120c0-049f-4ef9-977b-101bf629cc18', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': 'local_storage'}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail')", "max_model_len": 2048, "max_num_seqs": 16, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}}, "enforce_eager": true, "input": "Four unchanged long prompts;prefill1Token,original output.txt and strip handoff,decode10Tokens", "kv_cache_memory_bytes": 536870912, "kv_transfer_config": {"kv_connector": "ExampleConnector", "kv_role": "kv_both", "shared_storage_path": "local_storage"}, "max_model_len": 2048, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same checkpoint/tokenizer,dtype,prompts,SamplingParams,connector config and GPU. Actual cached input token slices/positions matched for each captured Raw row;complete output differences retained.", "run_id": "r65_native_example_connector"}; {"l2": "Descriptive FP32 Raw audit;no bitwise or universal numeric threshold. KV files/header integrity and actual load audited;KV float equality not claimed."} | 98dff2a / 0a23c24 / 45c0fbc | ["Qwen3-0.6B FP32 TP1 eager TRITON_ATTN declared representative only. Original gated Llama-3.2-1B-Instruct checkpoint,other dtypes/TP/connectors remain unverified.", "Full original shell,prefill and decode completed. Decode read_prompts intentionally strips whitespace;the prefill France token is a single space and is stripped by the original script on both backends. No prompt replacement or sampler change.", "First Raw full vocab rows for4 requests per phase audited with actual cached-prefix input positions. Later Raw,Processed Logits,Logprobs and KV elementwise arrays NOT_COLLECTED. Real disk KV file bytes/header metadata and actual load events retained.", "Original shell lacks set-e. Its real overall owner exit0 is recorded;individual Python subprocess exit statuses are not separately exposed. Both phase mains,observation assertions,public Core shutdown and no raw traceback were independently checked;no per-child OS status is fabricated.", "Original max_tokens caps produce length finish reasons;no task-quality,latency or performance claim."] |
| `example:examples/disaggregated/example_connector/prefill_example.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-connector-b-r65/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_engine_configs": {"decode_example": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": false, "seed": 7, "tp": 1}, "prefill_example": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": false, "seed": 7, "tp": 1}}, "attention_backend": "TRITON_ATTN", "dtype": "float32", "effective_configs": {"decode_example": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "kv_transfer_config": "KVTransferConfig(kv_connector='ExampleConnector', engine_id='e70d2b32-96c1-4990-ad23-5c254e4cf883', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': 'local_storage'}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail')", "max_model_len": 2048, "max_num_batched_tokens": 64, "max_num_seqs": 16, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}, "prefill_example": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "kv_transfer_config": "KVTransferConfig(kv_connector='ExampleConnector', engine_id='8a6120c0-049f-4ef9-977b-101bf629cc18', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': 'local_storage'}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail')", "max_model_len": 2048, "max_num_seqs": 16, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}}, "enforce_eager": true, "input": "Four unchanged long prompts;prefill1Token,original output.txt and strip handoff,decode10Tokens", "kv_cache_memory_bytes": 536870912, "kv_transfer_config": {"kv_connector": "ExampleConnector", "kv_role": "kv_both", "shared_storage_path": "local_storage"}, "max_model_len": 2048, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same checkpoint/tokenizer,dtype,prompts,SamplingParams,connector config and GPU. Actual cached input token slices/positions matched for each captured Raw row;complete output differences retained.", "run_id": "r65_native_example_connector"}; {"l2": "Descriptive FP32 Raw audit;no bitwise or universal numeric threshold. KV files/header integrity and actual load audited;KV float equality not claimed."} | 98dff2a / 0a23c24 / 45c0fbc | ["Qwen3-0.6B FP32 TP1 eager TRITON_ATTN declared representative only. Original gated Llama-3.2-1B-Instruct checkpoint,other dtypes/TP/connectors remain unverified.", "Full original shell,prefill and decode completed. Decode read_prompts intentionally strips whitespace;the prefill France token is a single space and is stripped by the original script on both backends. No prompt replacement or sampler change.", "First Raw full vocab rows for4 requests per phase audited with actual cached-prefix input positions. Later Raw,Processed Logits,Logprobs and KV elementwise arrays NOT_COLLECTED. Real disk KV file bytes/header metadata and actual load events retained.", "Original shell lacks set-e. Its real overall owner exit0 is recorded;individual Python subprocess exit statuses are not separately exposed. Both phase mains,observation assertions,public Core shutdown and no raw traceback were independently checked;no per-child OS status is fabricated.", "Original max_tokens caps produce length finish reasons;no task-quality,latency or performance claim."] |
| `example:examples/disaggregated/example_connector/run.sh` | {"models": [{"checkpoint": "Qwen3-0.6B", "file_manifest_artifact": "/home/chk/jittor-lab/_state/support-connector-b-r65/MODEL_IDENTITY.json", "file_manifest_sha256": "8e1733dbd52590149f74fee8f938414233c5f888510db735ab5c42e0f57f78eb", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"actual_engine_configs": {"decode_example": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": false, "seed": 7, "tp": 1}, "prefill_example": {"attention_backend": "AttentionBackendEnum.TRITON_ATTN", "dtype": "torch.float32", "enforce_eager": true, "log_stats": false, "seed": 7, "tp": 1}}, "attention_backend": "TRITON_ATTN", "dtype": "float32", "effective_configs": {"decode_example": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "kv_transfer_config": "KVTransferConfig(kv_connector='ExampleConnector', engine_id='e70d2b32-96c1-4990-ad23-5c254e4cf883', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': 'local_storage'}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail')", "max_model_len": 2048, "max_num_batched_tokens": 64, "max_num_seqs": 16, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}, "prefill_example": {"attention_config": {"backend": "TRITON_ATTN"}, "dtype": "float32", "enforce_eager": true, "gpu_memory_utilization": 0.5, "kv_cache_memory_bytes": 536870912, "kv_transfer_config": "KVTransferConfig(kv_connector='ExampleConnector', engine_id='8a6120c0-049f-4ef9-977b-101bf629cc18', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'shared_storage_path': 'local_storage'}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail')", "max_model_len": 2048, "max_num_seqs": 16, "model": "/home/chk/models/Qwen3-0.6B", "seed": 7, "tensor_parallel_size": 1}}, "enforce_eager": true, "input": "Four unchanged long prompts;prefill1Token,original output.txt and strip handoff,decode10Tokens", "kv_cache_memory_bytes": 536870912, "kv_transfer_config": {"kv_connector": "ExampleConnector", "kv_role": "kv_both", "shared_storage_path": "local_storage"}, "max_model_len": 2048, "seed": 7, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same checkpoint/tokenizer,dtype,prompts,SamplingParams,connector config and GPU. Actual cached input token slices/positions matched for each captured Raw row;complete output differences retained.", "run_id": "r65_native_example_connector"}; {"l2": "Descriptive FP32 Raw audit;no bitwise or universal numeric threshold. KV files/header integrity and actual load audited;KV float equality not claimed."} | 98dff2a / 0a23c24 / 45c0fbc | ["Qwen3-0.6B FP32 TP1 eager TRITON_ATTN declared representative only. Original gated Llama-3.2-1B-Instruct checkpoint,other dtypes/TP/connectors remain unverified.", "Full original shell,prefill and decode completed. Decode read_prompts intentionally strips whitespace;the prefill France token is a single space and is stripped by the original script on both backends. No prompt replacement or sampler change.", "First Raw full vocab rows for4 requests per phase audited with actual cached-prefix input positions. Later Raw,Processed Logits,Logprobs and KV elementwise arrays NOT_COLLECTED. Real disk KV file bytes/header metadata and actual load events retained.", "Original shell lacks set-e. Its real overall owner exit0 is recorded;individual Python subprocess exit statuses are not separately exposed. Both phase mains,observation assertions,public Core shutdown and no raw traceback were independently checked;no per-child OS status is fabricated.", "Original max_tokens caps produce length finish reasons;no task-quality,latency or performance claim."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/disaggregated/example_connector/decode_example.py` / cuda | reason: Complete declared local KV transfer workflow,all3 official runnable sources and disk save/load,not a single representative fragment; target_level: L2; command: python /home/chk/jittor-lab/_state/support-connector-b-r65/run_case.py jittor jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-connector-b-r65/run_case.py native native_02 | Unverified (previous baseline: Verified); ["Qwen3-0.6B FP32 TP1 eager TRITON_ATTN declared representative only. Original gated Llama-3.2-1B-Instruct checkpoint,other dtypes/TP/connectors remain unverified.", "Full original shell,prefill and decode completed. Decode read_prompts intentionally strips whitespace;the prefill France token is a single space and is stripped by the original script on both backends. No prompt replacement or sampler change.", "First Raw full vocab rows for4 requests per phase audited with actual cached-prefix input positions. Later Raw,Processed Logits,Logprobs and KV elementwise arrays NOT_COLLECTED. Real disk KV file bytes/header metadata and actual load events retained.", "Original shell lacks set-e. Its real overall owner exit0 is recorded;individual Python subprocess exit statuses are not separately exposed. Both phase mains,observation assertions,public Core shutdown and no raw traceback were independently checked;no per-child OS status is fabricated.", "Original max_tokens caps produce length finish reasons;no task-quality,latency or performance claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/example_connector/prefill_example.py` / cuda | reason: Complete declared local KV transfer workflow,all3 official runnable sources and disk save/load,not a single representative fragment; target_level: L2; command: python /home/chk/jittor-lab/_state/support-connector-b-r65/run_case.py jittor jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-connector-b-r65/run_case.py native native_02 | Unverified (previous baseline: Verified); ["Qwen3-0.6B FP32 TP1 eager TRITON_ATTN declared representative only. Original gated Llama-3.2-1B-Instruct checkpoint,other dtypes/TP/connectors remain unverified.", "Full original shell,prefill and decode completed. Decode read_prompts intentionally strips whitespace;the prefill France token is a single space and is stripped by the original script on both backends. No prompt replacement or sampler change.", "First Raw full vocab rows for4 requests per phase audited with actual cached-prefix input positions. Later Raw,Processed Logits,Logprobs and KV elementwise arrays NOT_COLLECTED. Real disk KV file bytes/header metadata and actual load events retained.", "Original shell lacks set-e. Its real overall owner exit0 is recorded;individual Python subprocess exit statuses are not separately exposed. Both phase mains,observation assertions,public Core shutdown and no raw traceback were independently checked;no per-child OS status is fabricated.", "Original max_tokens caps produce length finish reasons;no task-quality,latency or performance claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |
| `example:examples/disaggregated/example_connector/run.sh` / cuda | reason: Complete declared local KV transfer workflow,all3 official runnable sources and disk save/load,not a single representative fragment; target_level: L1; command: python /home/chk/jittor-lab/_state/support-connector-b-r65/run_case.py jittor jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-connector-b-r65/run_case.py native native_02 | Unverified (previous baseline: Verified); ["Qwen3-0.6B FP32 TP1 eager TRITON_ATTN declared representative only. Original gated Llama-3.2-1B-Instruct checkpoint,other dtypes/TP/connectors remain unverified.", "Full original shell,prefill and decode completed. Decode read_prompts intentionally strips whitespace;the prefill France token is a single space and is stripped by the original script on both backends. No prompt replacement or sampler change.", "First Raw full vocab rows for4 requests per phase audited with actual cached-prefix input positions. Later Raw,Processed Logits,Logprobs and KV elementwise arrays NOT_COLLECTED. Real disk KV file bytes/header metadata and actual load events retained.", "Original shell lacks set-e. Its real overall owner exit0 is recorded;individual Python subprocess exit statuses are not separately exposed. Both phase mains,observation assertions,public Core shutdown and no raw traceback were independently checked;no per-child OS status is fabricated.", "Original max_tokens caps produce length finish reasons;no task-quality,latency or performance claim."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-tensorize-vllm-model-py"></a>

## Model weight tensorization

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Unverified | [Jittor — r75 jittor tensorize serialize](#execution-r75-jittor-tensorize-serialize) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/tensorize_vllm_model.py` | {"models": [{"checkpoint": "/home/chk/models/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "enforce_eager": true, "input": "Official local unencrypted serialize command. No model inference input; deserialize and generated output NOT_RUN after Jittor save failure.", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Same Qwen checkpoint, FP32, TP1,eager,TRITON_ATTN,physicalGPU. Native completed save and CPU verified341stored tensors. Jittor save fails and pre-save state omits112private Attention scale buffers.", "run_id": "r75_native_tensorize_serialize"}; Not recorded | 98dff2a / 0a23c24 / 556b63d | ["L1 FAIL: Tensorizer2.10.1 iter(queue.get,None) compares a Jittor Tensor with None and raises __richcmp__ type error; official process exits1, EngineCore exits0, fallback remains0.", "Independent CUDA tiny Module/sentinel probe reproduces Native success and Jittor failure without vLLM model generation. No Framework/private patch used.", "Separate persistent-state blocker:112private Attention scale buffers omitted from public Framework traversal. Native pre-marker model state339 versus Jittor227. Fixing the sentinel alone cannot establish persistence correctness.", "Native341stored tensors include serializer marker, nonpersistent traversal and a module-level tied alias; this is distinct from339pre-marker state entries. File hash verification is not model reload or generation.", "Deserialize, restored generation, paired Logits/Logprobs and L2 statistics NOT_COLLECTED because Jittor save is incomplete. No invalid checkpoint used.", "Official deserialize function does not forward dtype/eager/budget CLI values into LLM; a future run must record actual configuration. S3,encryption,LoRA,other dtype/TP and default compile NOT_RUN.", "Initial Native absolute-path artifact metadata failure retained separately; explicit served-model-name and fixed revision resolve it using public CLI without modifying official source."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/tensorize_vllm_model.py` / cuda | reason: Complete selected local save/restore contract; actual first required operation fails, so record exact first error rather than assume restore succeeds.; target_level: L2; command: python /home/chk/jittor-lab/_state/support-tensorize-b-r75/run_tensorize.py jittor serialize jittor_serialize_01; reference_command: python /home/chk/jittor-lab/_state/support-tensorize-b-r75/run_tensorize.py native serialize native_serialize_02 | Unverified (previous baseline: Unsupported); ["L1 FAIL: Tensorizer2.10.1 iter(queue.get,None) compares a Jittor Tensor with None and raises __richcmp__ type error; official process exits1, EngineCore exits0, fallback remains0.", "Independent CUDA tiny Module/sentinel probe reproduces Native success and Jittor failure without vLLM model generation. No Framework/private patch used.", "Separate persistent-state blocker:112private Attention scale buffers omitted from public Framework traversal. Native pre-marker model state339 versus Jittor227. Fixing the sentinel alone cannot establish persistence correctness.", "Native341stored tensors include serializer marker, nonpersistent traversal and a module-level tied alias; this is distinct from339pre-marker state entries. File hash verification is not model reload or generation.", "Deserialize, restored generation, paired Logits/Logprobs and L2 statistics NOT_COLLECTED because Jittor save is incomplete. No invalid checkpoint used.", "Official deserialize function does not forward dtype/eager/budget CLI values into LLM; a future run must record actual configuration. S3,encryption,LoRA,other dtype/TP and default compile NOT_RUN.", "Initial Native absolute-path artifact metadata failure retained separately; explicit served-model-name and fixed revision resolve it using public CLI without modifying official source."]; Historical result at the preceding dependency pin; this device/configuration needs a new run. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-pooling-plugin"></a>

## Pooling plugins

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution results

| Environment | Recorded value |
|---|---|
| Python | 3.11.17 |
| OS | Linux x86_64 |
| GPU | NVIDIA GeForce RTX 4090 |
| Driver | 580.178.04 |
| CUDA toolkit | 13.0.88 |

- vLLM: [`98dff2a`](https://github.com/vllm-project/vllm/commit/98dff2a81d747d1dba01a47f939f48c3526d4206)
- Jittor core and compat: [`2e46cfc`](https://github.com/Jittor/jittor/commit/2e46cfc373953940817450afa7354f696419bef2)
- vLLM integration: [`d44a631`](https://github.com/JittorEcosystem/jittor-vllm/commit/d44a631132e56e2466916f25545f667f1ef2f11a)
Previous dependency baselines:

- [main (dd97083)](https://github.com/JittorEcosystem/jittor-vllm/blob/dd97083c71fbd1ff7fb98eb8cd920780c6776f41/docs/validation.en.md)
- [ngram (bfc5fd2)](https://github.com/JittorEcosystem/jittor-vllm/blob/bfc5fd20e09b91a78a999c30be6edd00fc6cf747/docs/validation.en.md)

<a id="execution-jittor-host"></a>

### Jittor — Parameters and data structures

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 71 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 4 |
| [tests/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 7 |
| [tests/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 1 |
| [tests/test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 24 |
| [tests/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 11 |
| [tests/test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 12 |
| [tests/v1/sample/test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 12 |

<a id="execution-jittor-outputs"></a>

### Jittor — Output contracts and comparison count

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Scope: CPU data structures and CUDA operations.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 1 |
| [tests/v1/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 13 |

<a id="execution-torch-host"></a>

### PyTorch — Parameters and data structures

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 71 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 4 |
| [tests/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 7 |
| [tests/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 1 |
| [tests/test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 24 |
| [tests/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 11 |
| [tests/test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 12 |
| [tests/v1/sample/test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 12 |

<a id="execution-torch-outputs"></a>

### PyTorch — Output contracts and comparison count

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Scope: CPU data structures and CUDA operations.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 1 |
| [tests/v1/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 13 |

<a id="execution-jittor-logging-four-modes"></a>

### Jittor — jittor logging four modes

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-torch-logging-four-modes"></a>

### PyTorch — torch logging four modes

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r42-llm-engine-fp32"></a>

### Jittor — r42 llm engine fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r42-offline-generate-fp32"></a>

### Jittor — r42 offline generate fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r42-reset-kv-fp32"></a>

### Jittor — r42 reset kv fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r43-trace-default-bf16-failure"></a>

### Jittor — r43 trace default bf16 failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r22-native-frozen-fp32"></a>

### PyTorch — r22 native frozen fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r43-llm-engine-fp32-first5-l2"></a>

### Jittor — r43 llm engine fp32 first5 l2

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Original first-five same-history FP32 full-vocabulary Raw/Processed Logits audit. Positions 6–16 and full-vocabulary Logprobs NOT_COLLECTED; returned API top-k Logprobs from the saved stdout are audited separately in r46_llm_engine_api_numeric.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw_logits (float32) | 0.024219751358032227 | 0.0029387923799019076 | 0.010730743408203125 | 0.0037912155892054467 | 0.040278861041914624 |
| processed_logits (float32) | 0.024219751358032227 | 0.0029387923799019076 | 0.010730743408203125 | 0.0037912155892054467 | 0.040278861041914624 |

Discrete: {"first_token_divergence_1based": null, "token_equal_count": 16, "token_total": 16, "top1_equal_positions": 5, "top2_equal_positions": 5}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r46-native-llm-engine-api"></a>

### PyTorch — r46 native llm engine api

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r46-llm-engine-api-numeric"></a>

### Jittor — r46 llm engine api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values printed/returned by the official main: prompt/generation/cumulative Logprobs. Original first-five full Raw/Processed Logits audit remains additional evidence.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions_count": 4, "all_completions_text_equal": 4, "all_completions_tokens_equal": 4, "final_request_outputs": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "first_token_divergence_1based": null, "rank_changes": [], "returned_token_set_changes": [], "total_completion_tokens": 64}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r46-native-reset-kv-api"></a>

### PyTorch — r46 native reset kv api

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r46-reset-kv-api-numeric"></a>

### Jittor — r46 reset kv api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED in original receipt; Framework 2.0.2 source pinned.

Descriptive L2 audit (no numerical PASS threshold)

All public numerical values in four final RequestOutputs printed by unchanged official main. It prints only the final completion event for the n=2 request; unprinted intermediate events and KV bytes are not part of this output contract.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.00571209192276001 | 5.9884383375427444e-05 | 0.0013562917709350447 | 0.0003579235930881274 | 0.027908609725045705 |
| generated_logprobs (float32 returned as Python float) | 0.0008295774459838867 | 9.67211071838392e-05 | 0.0008288383483886719 | 0.00026143007449147966 | 0.005940410248364964 |
| cumulative_logprob (float32 returned as Python float) | 0.0013912910435465164 | 0.0007668527832720429 | 0.001378802278341027 | 0.0009889319147983293 | 0.0006460598568785667 |

Discrete: {"final_request_outputs": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 2, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 3, "text_equal": true, "tokens_equal": true}], "first_token_divergence_1based": null, "rank_changes": [{"jittor": 1407, "native": 1406, "path": "request/0/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/0/prompt", "position": 9, "token_id": 362}, {"jittor": 1407, "native": 1406, "path": "request/1/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/1/prompt", "position": 9, "token_id": 362}], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r46-basic-opt125m-missing"></a>

### Jittor — r46 basic opt125m missing

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-r46-profiling-both"></a>

### Jittor — r46 profiling both

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED in receipt; pinned compat source.


<a id="execution-r47-basic-default-l1-fail"></a>

### Jittor — r47 basic default l1 fail

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-basic"></a>

### PyTorch — r47 native basic

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-simple-profile-default-l1-fail"></a>

### Jittor — r47 simple profile default l1 fail

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-simple-profile"></a>

### PyTorch — r47 native simple profile

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-offline-chat"></a>

### Jittor — r47 offline chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Predeclared first-next-token full-vocabulary Raw/Processed Logits for every official request, plus complete final Token/text output. No reserved second-token or positions6-16 Raw Logits captured.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw (float32) | 0.022588729858398438 | 0.002781486450671804 | 0.009371757507324219 | 0.003532987078142348 | 0.013509552122459564 |
| processed (float32) | 0.022588729858398438 | 0.002781486450671804 | 0.009371757507324219 | 0.003532987078142348 | 0.013509552122459564 |

Discrete: {"completions": 21, "first_token_divergence_1based": null, "texts_equal": 21, "token_sequences_equal": 21}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r47-native-offline-chat"></a>

### PyTorch — r47 native offline chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-both"></a>

### Jittor — r47 profile both

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED.


<a id="execution-r47-native-profile-both"></a>

### PyTorch — r47 native profile both

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-none"></a>

### Jittor — r47 profile none

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-none"></a>

### PyTorch — r47 native profile none

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-prefill"></a>

### Jittor — r47 profile prefill

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-prefill"></a>

### PyTorch — r47 native profile prefill

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-decode"></a>

### Jittor — r47 profile decode

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-decode"></a>

### PyTorch — r47 native profile decode

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-online-completion"></a>

### Jittor — r47 online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.0025577785747233207 | 0.010168271064758304 | 0.0035471598141271123 | 0.008426176400243061 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.008405029773712158 | 0.0013259218144412444 | 0.007844431996345517 | 0.002209328591783569 | 0.009275365171140111 |

Discrete: {"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r47-native-online-completion"></a>

### PyTorch — r47 native online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-online-chat-completion"></a>

### Jittor — r47 online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r47-native-online-chat-completion"></a>

### PyTorch — r47 native online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-online-completion"></a>

### Jittor — r48 online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.002248747732403736 | 0.009318656921386724 | 0.003165903864605882 | 0.0063911191610845795 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.006331205368041992 | 0.0010511825373669126 | 0.005239224433898921 | 0.0016204073266380598 | 0.008261817283295236 |

Discrete: {"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-native-online-completion"></a>

### PyTorch — r48 native online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-online-chat-completion"></a>

### Jittor — r48 online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r48-native-online-chat-completion"></a>

### PyTorch — r48 native online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-engine-api-numeric"></a>

### Jittor — r48 engine api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-native-engine"></a>

### PyTorch — r48 native engine

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-reset-api-numeric"></a>

### Jittor — r48 reset api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.00571209192276001 | 5.9884383375427444e-05 | 0.0013562917709350447 | 0.0003579235930881274 | 0.027908609725045705 |
| generated_logprobs (float32 returned as Python float) | 0.0008295774459838867 | 9.67211071838392e-05 | 0.0008288383483886719 | 0.00026143007449147966 | 0.005940410248364964 |
| cumulative_logprob (float32 returned as Python float) | 0.0013912910435465164 | 0.0007668527832720429 | 0.001378802278341027 | 0.0009889319147983293 | 0.0006460598568785667 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 128}, "native": {"finish_reason": "length", "token_count": 128}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 128}, "native": {"finish_reason": "length", "token_count": 128}, "request_id": "3", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "token_count": 128}, "native": {"finish_reason": "length", "token_count": 128}, "request_id": "3", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 2, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 3, "text_equal": true, "tokens_equal": true}], "rank_changes": [{"jittor": 1407, "native": 1406, "path": "request/0/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/0/prompt", "position": 9, "token_id": 362}, {"jittor": 1407, "native": 1406, "path": "request/1/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/1/prompt", "position": 9, "token_id": 362}], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-native-reset"></a>

### PyTorch — r48 native reset

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-latest-online-completion"></a>

### Jittor — r48 latest online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.0025577785747233207 | 0.010168271064758304 | 0.0035471598141271123 | 0.008426176400243061 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.008405029773712158 | 0.0013259218144412444 | 0.007844431996345517 | 0.002209328591783569 | 0.009275365171140111 |

Discrete: {"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-latest-native-online-completion"></a>

### PyTorch — r48 latest native online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-latest-online-chat-completion"></a>

### Jittor — r48 latest online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r48-latest-native-online-chat-completion"></a>

### PyTorch — r48 latest native online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-engine-public-flag-scope"></a>

### Jittor — r48 engine public flag scope

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r49-batched-chat-jittor-fail"></a>

### Jittor — r49 batched chat jittor fail

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API.


<a id="execution-r49-batched-chat-native-limit-fail"></a>

### PyTorch — r49 batched chat native limit fail

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r50-engine-api-numeric"></a>

### Jittor — r50 engine api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r52-engine-explicit-attention"></a>

### Jittor — r52 engine explicit attention

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r52-native-trace"></a>

### PyTorch — r52 native trace

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual BF16 model parameters on cuda:0, pinned visible physical GPU4; original in-process Uniproc owner OS exit0 after public cleanup. No fabricated worker child exit.


<a id="execution-r52-jittor-trace"></a>

### Jittor — r52 jittor trace

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Actual BF16 model parameters on cuda:0, pinned visible physical GPU4; original in-process Uniproc owner OS exit0 after public cleanup. No fabricated worker child exit.

Descriptive L2 audit (no numerical PASS threshold)

Every public normal/replay logprob, rank and cumulative value from two unchanged official generate calls, with all 8 prompt/history positions matched and exact original trace assertion. Model is BF16, not R19/R22 FP32. Replay paired errors use38 common top5 keys; all40 entries per endpoint and unmatched values at two positions remain in original observations.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| normal_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.023733973503112793 | 0.007010500878095627 | 0.02284207224845886 | 0.010033228036702018 | 0.013612612289669479 |
| normal_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |
| trace_replay_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.11804819107055664 | 0.01714626974181125 | 0.10156259536743176 | 0.03121515907358761 | 0.019870064325848577 |
| trace_replay_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |

Discrete: {"outputs": [{"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "normal", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "trace_replay", "text_equal": true, "tokens_equal": true}], "paired_counts": {"cumulative": 2, "normal_logprobs": 8, "replay_logprobs": 38}, "rank_changes": [{"jittor_rank": 2, "native_rank": 1, "phase": "trace_replay", "position": 1, "token_id": 40135}, {"jittor_rank": 1, "native_rank": 3, "phase": "trace_replay", "position": 1, "token_id": 444}, {"jittor_rank": 3, "native_rank": 2, "phase": "trace_replay", "position": 1, "token_id": 8515}, {"jittor_rank": 4, "native_rank": 5, "phase": "trace_replay", "position": 5, "token_id": 1366}, {"jittor_rank": 5, "native_rank": 4, "phase": "trace_replay", "position": 5, "token_id": 4249}], "returned_counts_per_backend": {"cumulative": 2, "normal_logprobs": 8, "replay_logprobs": 40}, "returned_key_changes": [{"jittor_only": ["20445"], "jittor_only_values": {"20445": {"decoded_token": " Sarah", "logprob": -4.387552738189697, "rank": 5}}, "native_only": ["362"], "native_only_values": {"362": {"decoded_token": " A", "logprob": -4.439060211181641, "rank": 5}}, "phase": "trace_replay", "position": 1, "unpaired_reason": "Opposite-endpoint values NOT_RETURNED_TOP5; no cross-error fabricated; complete returned maps retained."}, {"jittor_only": ["1156"], "jittor_only_values": {"1156": {"decoded_token": " first", "logprob": -3.7293155193328857, "rank": 5}}, "native_only": ["4843"], "native_only_values": {"4843": {"decoded_token": " third", "logprob": -3.7055816650390625, "rank": 5}}, "phase": "trace_replay", "position": 7, "unpaired_reason": "Opposite-endpoint values NOT_RETURNED_TOP5; no cross-error fabricated; complete returned maps retained."}], "top1_top2": [{"jittor": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "native": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "position": 1}, {"jittor": {"logprob_gap": 0.25, "top1": 2210, "top2": 10524}, "native": {"logprob_gap": 0.25000011920928955, "top1": 2210, "top2": 10524}, "position": 2}, {"jittor": {"logprob_gap": 0.3750000596046448, "top1": 13, "top2": 11}, "native": {"logprob_gap": 0.375, "top1": 13, "top2": 11}, "position": 3}, {"jittor": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "native": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "position": 4}, {"jittor": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "native": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "position": 5}, {"jittor": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "native": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "position": 6}, {"jittor": {"logprob_gap": 0.5, "top1": 220, "top2": 5458}, "native": {"logprob_gap": 0.5000001192092896, "top1": 220, "top2": 5458}, "position": 7}, {"jittor": {"logprob_gap": 1.5, "top1": 17, "top2": 16}, "native": {"logprob_gap": 1.4999999701976776, "top1": 17, "top2": 16}, "position": 8}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r51-api-four-configurations"></a>

### Jittor — r51 api four configurations

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 2 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Two valid n1 original client modes pass; both predeclared positive n2 modes fail because vLLM rejects n2 with the official client greedy sampling. This is Native-shared invalid configuration, not a Jittor-only capability failure. Controller final framing assertion also exposes an async-generator observer limitation, separate from official client results.


<a id="execution-r53-engine-integrated"></a>

### Jittor — r53 engine integrated

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "token_count": 16}, "native": {"finish_reason": "length", "token_count": 16}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r53-trace-integrated"></a>

### Jittor — r53 trace integrated

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Actual BF16 model parameters on cuda:0, pinned visible physical GPU4; original in-process Uniproc owner OS exit0 after public cleanup. No fabricated worker child exit.

Descriptive L2 audit (no numerical PASS threshold)

Every public normal/replay logprob, rank and cumulative value from two unchanged official generate calls, with all 8 prompt/history positions matched and exact original trace assertion. Model is BF16, not R19/R22 FP32. All40 replay top5 values per endpoint retained; paired errors cover38 common keys, unmatched values/ranks retained.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| normal_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.023733973503112793 | 0.007010500878095627 | 0.02284207224845886 | 0.010033228036702018 | 0.013612612289669479 |
| normal_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |
| trace_replay_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.11804819107055664 | 0.01714626974181125 | 0.10156259536743176 | 0.03121515907358761 | 0.019870064325848577 |
| trace_replay_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |

Discrete: {"outputs": [{"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "normal", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "trace_replay", "text_equal": true, "tokens_equal": true}], "paired_counts": {"cumulative": 2, "normal_logprobs": 8, "replay_logprobs": 38}, "rank_changes": [{"jittor_rank": 2, "native_rank": 1, "phase": "trace_replay", "position": 1, "token_id": 40135}, {"jittor_rank": 1, "native_rank": 3, "phase": "trace_replay", "position": 1, "token_id": 444}, {"jittor_rank": 3, "native_rank": 2, "phase": "trace_replay", "position": 1, "token_id": 8515}, {"jittor_rank": 4, "native_rank": 5, "phase": "trace_replay", "position": 5, "token_id": 1366}, {"jittor_rank": 5, "native_rank": 4, "phase": "trace_replay", "position": 5, "token_id": 4249}], "returned_counts_per_backend": {"cumulative": 2, "normal_logprobs": 8, "replay_logprobs": 40}, "returned_key_changes": [{"jittor_only": ["20445"], "jittor_only_values": {"20445": {"decoded_token": " Sarah", "logprob": -4.387552738189697, "rank": 5}}, "native_only": ["362"], "native_only_values": {"362": {"decoded_token": " A", "logprob": -4.439060211181641, "rank": 5}}, "phase": "trace_replay", "position": 1, "unpaired_reason": "Opposite-endpoint values NOT_RETURNED_TOP5; no cross-error fabricated."}, {"jittor_only": ["1156"], "jittor_only_values": {"1156": {"decoded_token": " first", "logprob": -3.7293155193328857, "rank": 5}}, "native_only": ["4843"], "native_only_values": {"4843": {"decoded_token": " third", "logprob": -3.7055816650390625, "rank": 5}}, "phase": "trace_replay", "position": 7, "unpaired_reason": "Opposite-endpoint values NOT_RETURNED_TOP5; no cross-error fabricated."}], "top1_top2": [{"jittor": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "native": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "position": 1}, {"jittor": {"logprob_gap": 0.25, "top1": 2210, "top2": 10524}, "native": {"logprob_gap": 0.25000011920928955, "top1": 2210, "top2": 10524}, "position": 2}, {"jittor": {"logprob_gap": 0.3750000596046448, "top1": 13, "top2": 11}, "native": {"logprob_gap": 0.375, "top1": 13, "top2": 11}, "position": 3}, {"jittor": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "native": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "position": 4}, {"jittor": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "native": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "position": 5}, {"jittor": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "native": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "position": 6}, {"jittor": {"logprob_gap": 0.5, "top1": 220, "top2": 5458}, "native": {"logprob_gap": 0.5000001192092896, "top1": 220, "top2": 5458}, "position": 7}, {"jittor": {"logprob_gap": 1.5, "top1": 17, "top2": 16}, "native": {"logprob_gap": 1.4999999701976776, "top1": 17, "top2": 16}, "position": 8}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r53-native-batched-chat"></a>

### PyTorch — r53 native batched chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

All five original requests on actual CUDA model; client, server owner and its actual owned EngineCore exit0. Sparse floating model outputs not requested; behavior scope only.


<a id="execution-r53-jittor-batched-chat"></a>

### Jittor — r53 jittor batched chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

All five original requests on actual CUDA model; client, server owner and its actual owned EngineCore exit0. Sparse floating model outputs not requested; behavior scope only.


<a id="execution-r54-native-kv-events"></a>

### PyTorch — r54 native kv events

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

One complete unchanged official live-subscription workflow,7 HTTP stimuli,15 real batches with all3 event variants; same GPU Native producer reference and common independent protocol-only consumer. CUDA parameters verified; original consumer/server/owned EngineCore exits0. Not7 official task IDs; no floating model-accuracy or automatic loss-recovery claim.


<a id="execution-r54-jittor-kv-events"></a>

### Jittor — r54 jittor kv events

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

One complete unchanged official live-subscription workflow,7 HTTP stimuli,15 real batches with all3 event variants; same GPU Native producer reference and common independent protocol-only consumer. CUDA parameters verified; original consumer/server/owned EngineCore exits0. Not7 official task IDs; no floating model-accuracy or automatic loss-recovery claim.


<a id="execution-r55-trace-guard-regression"></a>

### Jittor — r55 trace guard regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Actual BF16 model parameters on cuda:0, pinned visible physical GPU4; original in-process Uniproc owner OS exit0 after public cleanup. No fabricated worker child exit.

Descriptive L2 audit (no numerical PASS threshold)

Every public normal/replay logprob, rank and cumulative value from two unchanged official generate calls, with all 8 prompt/history positions matched and exact original trace assertion. Model is BF16, not R19/R22 FP32.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| normal_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.023733973503112793 | 0.007010500878095627 | 0.02284207224845886 | 0.010033228036702018 | 0.013612612289669479 |
| normal_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |
| trace_replay_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.11804819107055664 | 0.01714626974181125 | 0.10156259536743176 | 0.03121515907358761 | 0.019870064325848577 |
| trace_replay_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |

Discrete: {"outputs": [{"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "normal", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "trace_replay", "text_equal": true, "tokens_equal": true}], "rank_changes": [{"jittor_rank": 2, "native_rank": 1, "phase": "trace_replay", "position": 1, "token_id": 40135}, {"jittor_rank": 1, "native_rank": 3, "phase": "trace_replay", "position": 1, "token_id": 444}, {"jittor_rank": 3, "native_rank": 2, "phase": "trace_replay", "position": 1, "token_id": 8515}, {"jittor_rank": 4, "native_rank": 5, "phase": "trace_replay", "position": 5, "token_id": 1366}, {"jittor_rank": 5, "native_rank": 4, "phase": "trace_replay", "position": 5, "token_id": 4249}], "returned_key_changes": [{"jittor_only": ["20445"], "native_only": ["362"], "phase": "trace_replay", "position": 1}, {"jittor_only": ["1156"], "native_only": ["4843"], "phase": "trace_replay", "position": 7}], "top1_top2": [{"jittor": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "native": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "position": 1}, {"jittor": {"logprob_gap": 0.25, "top1": 2210, "top2": 10524}, "native": {"logprob_gap": 0.25000011920928955, "top1": 2210, "top2": 10524}, "position": 2}, {"jittor": {"logprob_gap": 0.3750000596046448, "top1": 13, "top2": 11}, "native": {"logprob_gap": 0.375, "top1": 13, "top2": 11}, "position": 3}, {"jittor": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "native": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "position": 4}, {"jittor": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "native": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "position": 5}, {"jittor": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "native": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "position": 6}, {"jittor": {"logprob_gap": 0.5, "top1": 220, "top2": 5458}, "native": {"logprob_gap": 0.5000001192092896, "top1": 220, "top2": 5458}, "position": 7}, {"jittor": {"logprob_gap": 1.5, "top1": 17, "top2": 16}, "native": {"logprob_gap": 1.4999999701976776, "top1": 17, "top2": 16}, "position": 8}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r55-native-sagemaker"></a>

### PyTorch — r55 native sagemaker

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

One official entrypoint task;4 real inference configurations plus GET/POST ping. Original shell and installed standard-supervisor/supervisord, same CUDA model. Public stopasgroup=false/killasgroup=false lets API owner terminate Core once. Actual parent-owned OS waits and supervisor child exit logs all0; no AWS provisioning or crash-recovery claim.


<a id="execution-r55-jittor-sagemaker"></a>

### Jittor — r55 jittor sagemaker

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

One official entrypoint task;4 real inference configurations plus GET/POST ping. Original shell and installed standard-supervisor/supervisord, same CUDA model. Public stopasgroup=false/killasgroup=false lets API owner terminate Core once. Actual parent-owned OS waits and supervisor child exit logs all0; no AWS provisioning or crash-recovery claim.

Descriptive L2 audit (no numerical PASS threshold)

All4 completion/chat x stream/nonstream invocations of original local SageMaker entrypoint. All returned sampled and common Top2 Logprobs at identical histories; every unmatched returned key reported. No full-vocab Raw/Processed Logits or internal KV-byte claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| completion_nonstream_sampled_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.0016347765922546387 | 0.0003330653125885874 | 0.0016274720430374146 | 0.0006271026352714866 | 0.002767535918174191 |
| completion_nonstream_returned_top_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.005155086517333984 | 0.0007141019013943151 | 0.004332433938980106 | 0.001269141392735018 | 0.0026720084988257516 |
| completion_stream_sampled_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.0016347765922546387 | 0.0003330653125885874 | 0.0016274720430374146 | 0.0006271026352714866 | 0.002767535918174191 |
| completion_stream_returned_top_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.005155086517333984 | 0.0007141019013943151 | 0.004332433938980106 | 0.001269141392735018 | 0.0026720084988257516 |
| chat_nonstream_sampled_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.0001660957932472229 | 4.6284467134682925e-05 | 0.00016332607716321946 | 7.777669005947348e-05 | 0.015417021383431888 |
| chat_nonstream_returned_top_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.006014823913574219 | 0.0016135312468577468 | 0.005937089920043945 | 0.0026974934290608043 | 0.01476940625494597 |
| chat_stream_sampled_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.0001660957932472229 | 4.6284467134682925e-05 | 0.00016332607716321946 | 7.777669005947348e-05 | 0.015417021383431888 |
| chat_stream_returned_top_logprobs (Public Python float Logprobs from FP32 model; internal Logprob tensor dtype NOT_COLLECTED) | 0.006014823913574219 | 0.0016135312468577468 | 0.005937089920043945 | 0.0026974934290608043 | 0.01476940625494597 |

Discrete: {"outputs": [{"configuration": "completion_nonstream", "first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081, 13], "native_finish": "length", "native_token_ids": [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081, 13], "text_equal": true, "token_ids_equal": true}, {"configuration": "completion_stream", "first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081, 13], "native_finish": "length", "native_token_ids": [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081, 13], "text_equal": true, "token_ids_equal": true}, {"configuration": "chat_nonstream", "first_token_divergence_1based": null, "jittor_finish": "stop", "jittor_token_ids": [785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645], "native_finish": "stop", "native_token_ids": [785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645], "text_equal": true, "token_ids_equal": true}, {"configuration": "chat_stream", "first_token_divergence_1based": null, "jittor_finish": "stop", "jittor_token_ids": [785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645], "native_finish": "stop", "native_token_ids": [785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645], "text_equal": true, "token_ids_equal": true}], "returned_key_changes": [], "top1_top2": [{"configuration": "completion_nonstream", "jittor": {"gap": 3.173948258161545, "top1": "token_id:12095", "top2": "token_id:7407"}, "native": {"gap": 3.1738490164279938, "top1": "token_id:12095", "top2": "token_id:7407"}, "position": 1}, {"configuration": "completion_nonstream", "jittor": {"gap": 0.1939849853515625, "top1": "token_id:13", "top2": "token_id:11"}, "native": {"gap": 0.19425201416015625, "top1": "token_id:13", "top2": "token_id:11"}, "position": 2}, {"configuration": "completion_nonstream", "jittor": {"gap": 1.4689513444900513, "top1": "token_id:576", "top2": "token_id:15920"}, "native": {"gap": 1.4665956497192383, "top1": "token_id:576", "top2": "token_id:15920"}, "position": 3}, {"configuration": "completion_nonstream", "jittor": {"gap": 3.4427137672901154, "top1": "token_id:6722", "top2": "token_id:7042"}, "native": {"gap": 3.442168176174164, "top1": "token_id:6722", "top2": "token_id:7042"}, "position": 4}, {"configuration": "completion_nonstream", "jittor": {"gap": 2.4410037100315094, "top1": "token_id:315", "top2": "token_id:374"}, "native": {"gap": 2.4414233043789864, "top1": "token_id:315", "top2": "token_id:374"}, "position": 5}, {"configuration": "completion_nonstream", "jittor": {"gap": 0.020174026489257812, "top1": "token_id:15344", "top2": "token_id:9625"}, "native": {"gap": 0.024261474609375, "top1": "token_id:15344", "top2": "token_id:9625"}, "position": 6}, {"configuration": "completion_nonstream", "jittor": {"gap": 5.261104488745332, "top1": "token_id:374", "top2": "token_id:572"}, "native": {"gap": 5.260751946829259, "top1": "token_id:374", "top2": "token_id:572"}, "position": 7}, {"configuration": "completion_nonstream", "jittor": {"gap": 3.7082062885165215, "top1": "token_id:21718", "top2": "token_id:38755"}, "native": {"gap": 3.707466185092926, "top1": "token_id:21718", "top2": "token_id:38755"}, "position": 8}, {"configuration": "completion_nonstream", "jittor": {"gap": 3.37869069352746, "top1": "token_id:13", "top2": "token_id:11"}, "native": {"gap": 3.380342535674572, "top1": "token_id:13", "top2": "token_id:11"}, "position": 9}, {"configuration": "completion_nonstream", "jittor": {"gap": 2.0733526945114136, "top1": "token_id:576", "top2": "token_id:15920"}, "native": {"gap": 2.0729867219924927, "top1": "token_id:576", "top2": "token_id:15920"}, "position": 10}, {"configuration": "completion_nonstream", "jittor": {"gap": 4.253950033336878, "top1": "token_id:6722", "top2": "token_id:92999"}, "native": {"gap": 4.252321247011423, "top1": "token_id:6722", "top2": "token_id:92999"}, "position": 11}, {"configuration": "completion_nonstream", "jittor": {"gap": 6.428636688739061, "top1": "token_id:315", "top2": "token_id:374"}, "native": {"gap": 6.428543846588582, "top1": "token_id:315", "top2": "token_id:374"}, "position": 12}, {"configuration": "completion_nonstream", "jittor": {"gap": 0.9274349212646484, "top1": "token_id:17689", "top2": "token_id:6323"}, "native": {"gap": 0.9263306260108948, "top1": "token_id:17689", "top2": "token_id:6323"}, "position": 13}, {"configuration": "completion_nonstream", "jittor": {"gap": 6.288082113023847, "top1": "token_id:374", "top2": "token_id:572"}, "native": {"gap": 6.287759954575449, "top1": "token_id:374", "top2": "token_id:572"}, "position": 14}, {"configuration": "completion_nonstream", "jittor": {"gap": 4.844921104609966, "top1": "token_id:24081", "top2": "token_id:1345"}, "native": {"gap": 4.843019641935825, "top1": "token_id:24081", "top2": "token_id:1345"}, "position": 15}, {"configuration": "completion_nonstream", "jittor": {"gap": 4.220024023205042, "top1": "token_id:13", "top2": "token_id:11"}, "native": {"gap": 4.2252655029296875, "top1": "token_id:13", "top2": "token_id:11"}, "position": 16}, {"configuration": "completion_stream", "jittor": {"gap": 3.173948258161545, "top1": "token_id:12095", "top2": "token_id:7407"}, "native": {"gap": 3.1738490164279938, "top1": "token_id:12095", "top2": "token_id:7407"}, "position": 1}, {"configuration": "completion_stream", "jittor": {"gap": 0.1939849853515625, "top1": "token_id:13", "top2": "token_id:11"}, "native": {"gap": 0.19425201416015625, "top1": "token_id:13", "top2": "token_id:11"}, "position": 2}, {"configuration": "completion_stream", "jittor": {"gap": 1.4689513444900513, "top1": "token_id:576", "top2": "token_id:15920"}, "native": {"gap": 1.4665956497192383, "top1": "token_id:576", "top2": "token_id:15920"}, "position": 3}, {"configuration": "completion_stream", "jittor": {"gap": 3.4427137672901154, "top1": "token_id:6722", "top2": "token_id:7042"}, "native": {"gap": 3.442168176174164, "top1": "token_id:6722", "top2": "token_id:7042"}, "position": 4}, {"configuration": "completion_stream", "jittor": {"gap": 2.4410037100315094, "top1": "token_id:315", "top2": "token_id:374"}, "native": {"gap": 2.4414233043789864, "top1": "token_id:315", "top2": "token_id:374"}, "position": 5}, {"configuration": "completion_stream", "jittor": {"gap": 0.020174026489257812, "top1": "token_id:15344", "top2": "token_id:9625"}, "native": {"gap": 0.024261474609375, "top1": "token_id:15344", "top2": "token_id:9625"}, "position": 6}, {"configuration": "completion_stream", "jittor": {"gap": 5.261104488745332, "top1": "token_id:374", "top2": "token_id:572"}, "native": {"gap": 5.260751946829259, "top1": "token_id:374", "top2": "token_id:572"}, "position": 7}, {"configuration": "completion_stream", "jittor": {"gap": 3.7082062885165215, "top1": "token_id:21718", "top2": "token_id:38755"}, "native": {"gap": 3.707466185092926, "top1": "token_id:21718", "top2": "token_id:38755"}, "position": 8}, {"configuration": "completion_stream", "jittor": {"gap": 3.37869069352746, "top1": "token_id:13", "top2": "token_id:11"}, "native": {"gap": 3.380342535674572, "top1": "token_id:13", "top2": "token_id:11"}, "position": 9}, {"configuration": "completion_stream", "jittor": {"gap": 2.0733526945114136, "top1": "token_id:576", "top2": "token_id:15920"}, "native": {"gap": 2.0729867219924927, "top1": "token_id:576", "top2": "token_id:15920"}, "position": 10}, {"configuration": "completion_stream", "jittor": {"gap": 4.253950033336878, "top1": "token_id:6722", "top2": "token_id:92999"}, "native": {"gap": 4.252321247011423, "top1": "token_id:6722", "top2": "token_id:92999"}, "position": 11}, {"configuration": "completion_stream", "jittor": {"gap": 6.428636688739061, "top1": "token_id:315", "top2": "token_id:374"}, "native": {"gap": 6.428543846588582, "top1": "token_id:315", "top2": "token_id:374"}, "position": 12}, {"configuration": "completion_stream", "jittor": {"gap": 0.9274349212646484, "top1": "token_id:17689", "top2": "token_id:6323"}, "native": {"gap": 0.9263306260108948, "top1": "token_id:17689", "top2": "token_id:6323"}, "position": 13}, {"configuration": "completion_stream", "jittor": {"gap": 6.288082113023847, "top1": "token_id:374", "top2": "token_id:572"}, "native": {"gap": 6.287759954575449, "top1": "token_id:374", "top2": "token_id:572"}, "position": 14}, {"configuration": "completion_stream", "jittor": {"gap": 4.844921104609966, "top1": "token_id:24081", "top2": "token_id:1345"}, "native": {"gap": 4.843019641935825, "top1": "token_id:24081", "top2": "token_id:1345"}, "position": 15}, {"configuration": "completion_stream", "jittor": {"gap": 4.220024023205042, "top1": "token_id:13", "top2": "token_id:11"}, "native": {"gap": 4.2252655029296875, "top1": "token_id:13", "top2": "token_id:11"}, "position": 16}, {"configuration": "chat_nonstream", "jittor": {"gap": 3.5968780517578125, "top1": "token_id:785", "top2": "token_id:49000"}, "native": {"gap": 3.595157705247402, "top1": "token_id:785", "top2": "token_id:49000"}, "position": 1}, {"configuration": "chat_nonstream", "jittor": {"gap": 8.556772360694595, "top1": "token_id:6722", "top2": "token_id:18374"}, "native": {"gap": 8.562257297686301, "top1": "token_id:6722", "top2": "token_id:18374"}, "position": 2}, {"configuration": "chat_nonstream", "jittor": {"gap": 8.316803223919123, "top1": "token_id:315", "top2": "token_id:3283"}, "native": {"gap": 8.313234217639547, "top1": "token_id:315", "top2": "token_id:3283"}, "position": 3}, {"configuration": "chat_nonstream", "jittor": {"gap": 10.096374158674735, "top1": "token_id:9625", "top2": "token_id:49000"}, "native": {"gap": 10.095645551497, "top1": "token_id:9625", "top2": "token_id:49000"}, "position": 4}, {"configuration": "chat_nonstream", "jittor": {"gap": 7.589939163299277, "top1": "token_id:374", "top2": "token_id:26753"}, "native": {"gap": 7.583921360899694, "top1": "token_id:374", "top2": "token_id:26753"}, "position": 5}, {"configuration": "chat_nonstream", "jittor": {"gap": 1.6770419925451279, "top1": "token_id:3070", "top2": "token_id:12095"}, "native": {"gap": 1.6762123107910156, "top1": "token_id:3070", "top2": "token_id:12095"}, "position": 6}, {"configuration": "chat_nonstream", "jittor": {"gap": 3.8731613904237747, "top1": "token_id:59604", "top2": "token_id:33"}, "native": {"gap": 3.872928537428379, "top1": "token_id:59604", "top2": "token_id:33"}, "position": 7}, {"configuration": "chat_nonstream", "jittor": {"gap": 3.4100093208253384, "top1": "token_id:334", "top2": "token_id:13"}, "native": {"gap": 3.4060097113251686, "top1": "token_id:334", "top2": "token_id:13"}, "position": 8}, {"configuration": "chat_nonstream", "jittor": {"gap": 11.744541287536777, "top1": "token_id:13", "top2": "token_id:320"}, "native": {"gap": 11.748623252025936, "top1": "token_id:13", "top2": "token_id:320"}, "position": 9}, {"configuration": "chat_nonstream", "jittor": {"gap": 11.79095053680794, "top1": "token_id:151645", "top2": "token_id:11162"}, "native": {"gap": 11.796556353647247, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 10}, {"configuration": "chat_stream", "jittor": {"gap": 3.5968780517578125, "top1": "token_id:785", "top2": "token_id:49000"}, "native": {"gap": 3.595157705247402, "top1": "token_id:785", "top2": "token_id:49000"}, "position": 1}, {"configuration": "chat_stream", "jittor": {"gap": 8.556772360694595, "top1": "token_id:6722", "top2": "token_id:18374"}, "native": {"gap": 8.562257297686301, "top1": "token_id:6722", "top2": "token_id:18374"}, "position": 2}, {"configuration": "chat_stream", "jittor": {"gap": 8.316803223919123, "top1": "token_id:315", "top2": "token_id:3283"}, "native": {"gap": 8.313234217639547, "top1": "token_id:315", "top2": "token_id:3283"}, "position": 3}, {"configuration": "chat_stream", "jittor": {"gap": 10.096374158674735, "top1": "token_id:9625", "top2": "token_id:49000"}, "native": {"gap": 10.095645551497, "top1": "token_id:9625", "top2": "token_id:49000"}, "position": 4}, {"configuration": "chat_stream", "jittor": {"gap": 7.589939163299277, "top1": "token_id:374", "top2": "token_id:26753"}, "native": {"gap": 7.583921360899694, "top1": "token_id:374", "top2": "token_id:26753"}, "position": 5}, {"configuration": "chat_stream", "jittor": {"gap": 1.6770419925451279, "top1": "token_id:3070", "top2": "token_id:12095"}, "native": {"gap": 1.6762123107910156, "top1": "token_id:3070", "top2": "token_id:12095"}, "position": 6}, {"configuration": "chat_stream", "jittor": {"gap": 3.8731613904237747, "top1": "token_id:59604", "top2": "token_id:33"}, "native": {"gap": 3.872928537428379, "top1": "token_id:59604", "top2": "token_id:33"}, "position": 7}, {"configuration": "chat_stream", "jittor": {"gap": 3.4100093208253384, "top1": "token_id:334", "top2": "token_id:13"}, "native": {"gap": 3.4060097113251686, "top1": "token_id:334", "top2": "token_id:13"}, "position": 8}, {"configuration": "chat_stream", "jittor": {"gap": 11.744541287536777, "top1": "token_id:13", "top2": "token_id:320"}, "native": {"gap": 11.748623252025936, "top1": "token_id:13", "top2": "token_id:320"}, "position": 9}, {"configuration": "chat_stream", "jittor": {"gap": 11.79095053680794, "top1": "token_id:151645", "top2": "token_id:11162"}, "native": {"gap": 11.796556353647247, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 10}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r55-sharded-state-completeness-failure"></a>

### Jittor — r55 sharded state completeness failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 1 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Both original save and load commands exit0 on actual CUDA; two command lifecycle checks passed. One required external saved-state completeness assertion FAIL:112 persistent buffers omitted. Aggregated audit, not3 pytest nodes or3 Support tasks.


<a id="execution-r56-fp32-worker-regression"></a>

### Jittor — r56 fp32 worker regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Necessary current-source startup/worker regression only. Unchanged official main: original3 prompts,4 finished completions including n=2,actual CUDA Jittor FP32 parameters,zero fallback and owner OS0 after public cleanup. No new whole-task or L2 claim.


<a id="execution-r56-trace-guard-regression"></a>

### Jittor — r56 trace guard regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Actual BF16 model parameters on cuda:0, pinned visible physical GPU4; original in-process Uniproc owner OS exit0 after public cleanup. No fabricated worker child exit.

Descriptive L2 audit (no numerical PASS threshold)

Every public normal/replay logprob, rank and cumulative value from two unchanged official generate calls, with all 8 prompt/history positions matched and exact original trace assertion. Model is BF16, not R19/R22 FP32.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| normal_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.023733973503112793 | 0.007010500878095627 | 0.02284207224845886 | 0.010033228036702018 | 0.013612612289669479 |
| normal_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |
| trace_replay_returned_logprobs (Public Python float logprobs from BF16 model; internal tensor dtype NOT_COLLECTED) | 0.11804819107055664 | 0.01714626974181125 | 0.10156259536743176 | 0.03121515907358761 | 0.019870064325848577 |
| trace_replay_cumulative_logprob (Public Python float cumulative logprob from BF16 model) | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.022951751947402954 | 0.002055916937424433 |

Discrete: {"outputs": [{"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "normal", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "jittor_finish": "length", "jittor_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "native_finish": "length", "native_token_ids": [444, 2210, 13, 358, 2776, 264, 220, 17], "phase": "trace_replay", "text_equal": true, "tokens_equal": true}], "rank_changes": [{"jittor_rank": 2, "native_rank": 1, "phase": "trace_replay", "position": 1, "token_id": 40135}, {"jittor_rank": 1, "native_rank": 3, "phase": "trace_replay", "position": 1, "token_id": 444}, {"jittor_rank": 3, "native_rank": 2, "phase": "trace_replay", "position": 1, "token_id": 8515}, {"jittor_rank": 4, "native_rank": 5, "phase": "trace_replay", "position": 5, "token_id": 1366}, {"jittor_rank": 5, "native_rank": 4, "phase": "trace_replay", "position": 5, "token_id": 4249}], "returned_key_changes": [{"jittor_only": ["20445"], "native_only": ["362"], "phase": "trace_replay", "position": 1}, {"jittor_only": ["1156"], "native_only": ["4843"], "phase": "trace_replay", "position": 7}], "top1_top2": [{"jittor": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "native": {"logprob_gap": 0.0, "top1": 444, "top2": 40135}, "position": 1}, {"jittor": {"logprob_gap": 0.25, "top1": 2210, "top2": 10524}, "native": {"logprob_gap": 0.25000011920928955, "top1": 2210, "top2": 10524}, "position": 2}, {"jittor": {"logprob_gap": 0.3750000596046448, "top1": 13, "top2": 11}, "native": {"logprob_gap": 0.375, "top1": 13, "top2": 11}, "position": 3}, {"jittor": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "native": {"logprob_gap": 2.75, "top1": 358, "top2": 11201}, "position": 4}, {"jittor": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "native": {"logprob_gap": 0.25, "top1": 2776, "top2": 1079}, "position": 5}, {"jittor": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "native": {"logprob_gap": 0.75, "top1": 264, "top2": 220}, "position": 6}, {"jittor": {"logprob_gap": 0.5, "top1": 220, "top2": 5458}, "native": {"logprob_gap": 0.5000001192092896, "top1": 220, "top2": 5458}, "position": 7}, {"jittor": {"logprob_gap": 1.5, "top1": 17, "top2": 16}, "native": {"logprob_gap": 1.4999999701976776, "top1": 17, "top2": 16}, "position": 8}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r56-native-pause-offline"></a>

### PyTorch — r56 native pause offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original selected scheduler/protocol workflow;1 audited example workflow,not a pytest node or whole69 count. Single Native worker CUDA verified by original V2/CUDA model logs,actual GPU process andmemory snapshots; parameter-list probe NOT_COLLECTED.


<a id="execution-r56-jittor-pause-offline"></a>

### Jittor — r56 jittor pause offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Original selected scheduler/protocol workflow;1 audited example workflow,not a pytest node or whole69 count. Actual parameter-device observations plus CUDA memory and zero-fallback worker scope.


<a id="execution-r56-native-pause-dp4"></a>

### PyTorch — r56 native pause dp4

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original selected scheduler/protocol workflow;1 audited example workflow,not a pytest node or whole69 count. Actual parameter-device observations plus CUDA memory and zero-fallback worker scope.


<a id="execution-r56-jittor-pause-dp4"></a>

### Jittor — r56 jittor pause dp4

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Original selected scheduler/protocol workflow;1 audited example workflow,not a pytest node or whole69 count. Actual parameter-device observations plus CUDA memory and zero-fallback worker scope.


<a id="execution-r57-native-openai-batch"></a>

### PyTorch — r57 native openai batch

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

One official documented task;four selected file/transport modes,not pytest nodes. All real model parameters are CUDA FP32. Native independent realTorch;Jittor Var ownership,core SHA,fallback0 andactual parent-owned Core OS exits audited.


<a id="execution-r57-jittor-openai-batch"></a>

### Jittor — r57 jittor openai batch

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

One official documented task;four selected file/transport modes,not pytest nodes. All real model parameters are CUDA FP32. Native independent realTorch;Jittor Var ownership,core SHA,fallback0 andactual parent-owned Core OS exits audited.

Descriptive L2 audit (no numerical PASS threshold)

All requested sampled andTop2 public Logprobs at all returned positions of2 valid chat requests pereach4 transport modes. Same prompt tokens andentire generated history verified before floating comparison. Expected unsupported endpoint400 audited separately,not skipped or counted asunexpected failure. No full internal logits/KV,other models/dtypes/AWS credentials orfullBatchREST service claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| local_sampled_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.003957509994506836 | 0.0008010115307115484 | 0.0037774032354354853 | 0.0015233426161558121 | 0.009072994128237382 |
| local_top2_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.008753061294555664 | 0.0022303311070572818 | 0.008501899242401122 | 0.003427739244195464 | 0.008713353029753138 |
| remote_sampled_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.003957509994506836 | 0.0008010115307115484 | 0.0037774032354354853 | 0.0015233426161558121 | 0.009072994128237382 |
| remote_top2_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.008753061294555664 | 0.0022303311070572818 | 0.008501899242401122 | 0.003427739244195464 | 0.008713353029753138 |
| put_memory_sampled_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.003957509994506836 | 0.0008010115307115484 | 0.0037774032354354853 | 0.0015233426161558121 | 0.009072994128237382 |
| put_memory_top2_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.008753061294555664 | 0.0022303311070572818 | 0.008501899242401122 | 0.003427739244195464 | 0.008713353029753138 |
| put_file_sampled_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.003957509994506836 | 0.0008010115307115484 | 0.0037774032354354853 | 0.0015233426161558121 | 0.009072994128237382 |
| put_file_top2_logprobs (FP32 model;public Python float Logprobs,internal tensor dtype NOT_COLLECTED) | 0.008753061294555664 | 0.0022303311070572818 | 0.008501899242401122 | 0.003427739244195464 | 0.008713353029753138 |

Discrete: {"requests": [{"custom_id": "request-1", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "local", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-2", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "local", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-1", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "remote", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-2", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "remote", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-1", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "put_memory", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-2", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "put_memory", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-1", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "put_file", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}, {"custom_id": "request-2", "first_token_divergence_1based": null, "intentional_token_cap": 16, "jittor_finish_reason": "stop", "jittor_token_ids": [9707, 1879, 0, 151645], "mode": "put_file", "native_finish_reason": "stop", "native_token_ids": [9707, 1879, 0, 151645], "text_equal": true, "token_ids_equal": true}], "returned_key_changes": [], "top1_top2": [{"custom_id": "request-1", "jittor": {"logprob_gap": 10.670749786950182, "top1": "token_id:9707", "top2": "token_id:14990"}, "mode": "local", "native": {"logprob_gap": 10.667035821563331, "top1": "token_id:9707", "top2": "token_id:14990"}, "position": 1}, {"custom_id": "request-1", "jittor": {"logprob_gap": 1.9571170657873154, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "local", "native": {"logprob_gap": 1.9469794481992722, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-1", "jittor": {"logprob_gap": 7.935416969994549, "top1": "token_id:0", "top2": "token_id:2219"}, "mode": "local", "native": {"logprob_gap": 7.933759603416547, "top1": "token_id:0", "top2": "token_id:2219"}, "position": 3}, {"custom_id": "request-1", "jittor": {"logprob_gap": 0.6165237426757812, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "local", "native": {"logprob_gap": 0.6086082458496094, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-2", "jittor": {"logprob_gap": 9.595891982549801, "top1": "token_id:9707", "top2": "token_id:13048"}, "mode": "local", "native": {"logprob_gap": 9.592750341224018, "top1": "token_id:9707", "top2": "token_id:13048"}, "position": 1}, {"custom_id": "request-2", "jittor": {"logprob_gap": 0.24644851684570312, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "local", "native": {"logprob_gap": 0.24672317504882812, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-2", "jittor": {"logprob_gap": 7.749475271790288, "top1": "token_id:0", "top2": "token_id:374"}, "mode": "local", "native": {"logprob_gap": 7.756557493063156, "top1": "token_id:0", "top2": "token_id:374"}, "position": 3}, {"custom_id": "request-2", "jittor": {"logprob_gap": 1.0953331589698792, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "local", "native": {"logprob_gap": 1.0970954895019531, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-1", "jittor": {"logprob_gap": 10.670749786950182, "top1": "token_id:9707", "top2": "token_id:14990"}, "mode": "remote", "native": {"logprob_gap": 10.667035821563331, "top1": "token_id:9707", "top2": "token_id:14990"}, "position": 1}, {"custom_id": "request-1", "jittor": {"logprob_gap": 1.9571170657873154, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "remote", "native": {"logprob_gap": 1.9469794481992722, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-1", "jittor": {"logprob_gap": 7.935416969994549, "top1": "token_id:0", "top2": "token_id:2219"}, "mode": "remote", "native": {"logprob_gap": 7.933759603416547, "top1": "token_id:0", "top2": "token_id:2219"}, "position": 3}, {"custom_id": "request-1", "jittor": {"logprob_gap": 0.6165237426757812, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "remote", "native": {"logprob_gap": 0.6086082458496094, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-2", "jittor": {"logprob_gap": 9.595891982549801, "top1": "token_id:9707", "top2": "token_id:13048"}, "mode": "remote", "native": {"logprob_gap": 9.592750341224018, "top1": "token_id:9707", "top2": "token_id:13048"}, "position": 1}, {"custom_id": "request-2", "jittor": {"logprob_gap": 0.24644851684570312, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "remote", "native": {"logprob_gap": 0.24672317504882812, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-2", "jittor": {"logprob_gap": 7.749475271790288, "top1": "token_id:0", "top2": "token_id:374"}, "mode": "remote", "native": {"logprob_gap": 7.756557493063156, "top1": "token_id:0", "top2": "token_id:374"}, "position": 3}, {"custom_id": "request-2", "jittor": {"logprob_gap": 1.0953331589698792, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "remote", "native": {"logprob_gap": 1.0970954895019531, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-1", "jittor": {"logprob_gap": 10.670749786950182, "top1": "token_id:9707", "top2": "token_id:14990"}, "mode": "put_memory", "native": {"logprob_gap": 10.667035821563331, "top1": "token_id:9707", "top2": "token_id:14990"}, "position": 1}, {"custom_id": "request-1", "jittor": {"logprob_gap": 1.9571170657873154, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "put_memory", "native": {"logprob_gap": 1.9469794481992722, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-1", "jittor": {"logprob_gap": 7.935416969994549, "top1": "token_id:0", "top2": "token_id:2219"}, "mode": "put_memory", "native": {"logprob_gap": 7.933759603416547, "top1": "token_id:0", "top2": "token_id:2219"}, "position": 3}, {"custom_id": "request-1", "jittor": {"logprob_gap": 0.6165237426757812, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "put_memory", "native": {"logprob_gap": 0.6086082458496094, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-2", "jittor": {"logprob_gap": 9.595891982549801, "top1": "token_id:9707", "top2": "token_id:13048"}, "mode": "put_memory", "native": {"logprob_gap": 9.592750341224018, "top1": "token_id:9707", "top2": "token_id:13048"}, "position": 1}, {"custom_id": "request-2", "jittor": {"logprob_gap": 0.24644851684570312, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "put_memory", "native": {"logprob_gap": 0.24672317504882812, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-2", "jittor": {"logprob_gap": 7.749475271790288, "top1": "token_id:0", "top2": "token_id:374"}, "mode": "put_memory", "native": {"logprob_gap": 7.756557493063156, "top1": "token_id:0", "top2": "token_id:374"}, "position": 3}, {"custom_id": "request-2", "jittor": {"logprob_gap": 1.0953331589698792, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "put_memory", "native": {"logprob_gap": 1.0970954895019531, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-1", "jittor": {"logprob_gap": 10.670749786950182, "top1": "token_id:9707", "top2": "token_id:14990"}, "mode": "put_file", "native": {"logprob_gap": 10.667035821563331, "top1": "token_id:9707", "top2": "token_id:14990"}, "position": 1}, {"custom_id": "request-1", "jittor": {"logprob_gap": 1.9571170657873154, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "put_file", "native": {"logprob_gap": 1.9469794481992722, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-1", "jittor": {"logprob_gap": 7.935416969994549, "top1": "token_id:0", "top2": "token_id:2219"}, "mode": "put_file", "native": {"logprob_gap": 7.933759603416547, "top1": "token_id:0", "top2": "token_id:2219"}, "position": 3}, {"custom_id": "request-1", "jittor": {"logprob_gap": 0.6165237426757812, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "put_file", "native": {"logprob_gap": 0.6086082458496094, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}, {"custom_id": "request-2", "jittor": {"logprob_gap": 9.595891982549801, "top1": "token_id:9707", "top2": "token_id:13048"}, "mode": "put_file", "native": {"logprob_gap": 9.592750341224018, "top1": "token_id:9707", "top2": "token_id:13048"}, "position": 1}, {"custom_id": "request-2", "jittor": {"logprob_gap": 0.24644851684570312, "top1": "token_id:1879", "top2": "token_id:0"}, "mode": "put_file", "native": {"logprob_gap": 0.24672317504882812, "top1": "token_id:1879", "top2": "token_id:0"}, "position": 2}, {"custom_id": "request-2", "jittor": {"logprob_gap": 7.749475271790288, "top1": "token_id:0", "top2": "token_id:374"}, "mode": "put_file", "native": {"logprob_gap": 7.756557493063156, "top1": "token_id:0", "top2": "token_id:374"}, "position": 3}, {"custom_id": "request-2", "jittor": {"logprob_gap": 1.0953331589698792, "top1": "token_id:151645", "top2": "token_id:11162"}, "mode": "put_file", "native": {"logprob_gap": 1.0970954895019531, "top1": "token_id:151645", "top2": "token_id:11162"}, "position": 4}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r59-float32-buffers-regression"></a>

### Jittor — r59 float32 buffers regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Necessary same-dtype current-source boundary regression after PR38 buffers.py changes. Preserves original historical model runs and their numerical comparisons. Not a new whole Support task, cross-GPU paired L2 run, or numerical-threshold PASS.


<a id="execution-r59-float16-buffers-regression"></a>

### Jittor — r59 float16 buffers regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Necessary same-dtype current-source boundary regression after PR38 buffers.py changes. Preserves original historical model runs and their numerical comparisons. Not a new whole Support task, cross-GPU paired L2 run, or numerical-threshold PASS.


<a id="execution-r59-bfloat16-buffers-regression"></a>

### Jittor — r59 bfloat16 buffers regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Necessary same-dtype current-source boundary regression after PR38 buffers.py changes. Preserves original historical model runs and their numerical comparisons. Not a new whole Support task, cross-GPU paired L2 run, or numerical-threshold PASS.


<a id="execution-r59-native-ngram"></a>

### PyTorch — r59 native ngram

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original official ngram four-request workflow;BF16 CUDA;actual InprocClient/Uniproc EngineCore owner OS0;no invented child worker exit.


<a id="execution-r59-jittor-ngram"></a>

### Jittor — r59 jittor ngram

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Original official ngram four-request workflow;BF16 CUDA;actual InprocClient/Uniproc EngineCore owner OS0;no invented child worker exit.

Descriptive L2 audit (no numerical PASS threshold)

Matched4 first-prefill complete vocab rows plus actual request3 generatedposition49 complete vocab under identical128prompt+48generatedhistory and actual batch input/positions. Later divergent histories are not compared as independent errors. BF16 Raw Logits only;Processed Logits,Logprobs,all other positions and KVbytes NOT_COLLECTED. Bothoriginal backends recorded,not identicalAttentionimplementation. No official quantitative threshold.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw_bf16_first_prefill_vocab (BF16 compute_logits return,losslessly stored as FP32 NumPy;not FP32 computation) | 0.5078125 | 0.04589444249349575 | 0.234375 | 0.06598005747767607 | 1.3472222222222223 |
| raw_bf16_request3_position49_vocab (BF16 compute_logits return,losslessly stored as FP32 NumPy;not FP32 computation) | 0.2421875 | 0.04128372422776482 | 0.140625 | 0.05272250336230011 | 0.991031553398055 |

Discrete: {"native_repeated_outputs_equal": true, "position49": {"jittor": {"selected_rank_strictly_greater_plus1": 1, "selected_token49": 25, "top1_id": 25, "top1_top2_gap": 0.0, "top2_id": 389}, "native": {"selected_rank_strictly_greater_plus1": 1, "selected_token49": 389, "top1_id": 389, "top1_top2_gap": 0.25, "top2_id": 1}}, "position49_token_logits": {"25": {"jittor": 18.25, "native": 18.125}, "389": {"jittor": 18.25, "native": 18.375}}, "prefill_top1_top2": [{"jittor": {"gap": 0.125, "selected_first_token": 781, "top1_id": 781, "top2_id": 78}, "native": {"gap": 0.0, "selected_first_token": 781, "top1_id": 781, "top2_id": 115117}, "position_1based": 1, "request_id": "0"}, {"jittor": {"gap": 3.25, "selected_first_token": 1419, "top1_id": 1419, "top2_id": 851}, "native": {"gap": 3.25, "selected_first_token": 1419, "top1_id": 1419, "top2_id": 851}, "position_1based": 1, "request_id": "1"}, {"jittor": {"gap": 0.0625, "selected_first_token": 77, "top1_id": 77, "top2_id": 67}, "native": {"gap": 0.125, "selected_first_token": 77, "top1_id": 77, "top2_id": 67}, "position_1based": 1, "request_id": "2"}, {"jittor": {"gap": 0.0625, "selected_first_token": 128076, "top1_id": 128076, "top2_id": 23364}, "native": {"gap": 0.0625, "selected_first_token": 128076, "top1_id": 128076, "top2_id": 23364}, "position_1based": 1, "request_id": "3"}], "requests": [{"complete_token_ids_equal": true, "first_token_divergence_1based": null, "intentional_output_cap": 64, "jittor_finish": "length", "jittor_text": "oint point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point", "jittor_token_ids": [781, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459], "native_finish": "length", "native_text": "oint point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point point", "native_token_ids": [781, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459, 1459], "request_id": "0", "text_equal": true}, {"complete_token_ids_equal": true, "first_token_divergence_1based": null, "intentional_output_cap": 64, "jittor_finish": "length", "jittor_text": "back.  100000000000000000000000000000000000000000000000000000000000", "jittor_token_ids": [1419, 13, 220, 220, 16, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15], "native_finish": "length", "native_text": "back.  100000000000000000000000000000000000000000000000000000000000", "native_token_ids": [1419, 13, 220, 220, 16, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15], "request_id": "1", "text_equal": true}, {"complete_token_ids_equal": true, "first_token_divergence_1based": null, "intentional_output_cap": 64, "jittor_finish": "length", "jittor_text": "n变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变", "jittor_token_ids": [77, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040], "native_finish": "length", "native_text": "n变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变变", "native_token_ids": [77, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040, 74040], "request_id": "2", "text_equal": true}, {"complete_token_ids_equal": false, "first_token_divergence_1based": 49, "intentional_output_cap": 64, "jittor_finish": "length", "jittor_text": " материал\n\nOkay, let's see. The user provided a Russian text that seems to be a mix of various elements. First, I need to parse it correctly. The text starts with \"Platform: Wi-Fi\" and mentions \"First role: On the Russian platform\" and \"Approximately 10000", "jittor_token_ids": [128076, 271, 32313, 11, 1077, 594, 1490, 13, 576, 1196, 3897, 264, 8522, 1467, 429, 4977, 311, 387, 264, 6514, 315, 5257, 5424, 13, 5512, 11, 358, 1184, 311, 4715, 432, 12440, 13, 576, 1467, 8471, 448, 330, 17296, 25, 17220, 26299, 1, 323, 33845, 330, 5338, 3476, 25, 1913, 279, 8522, 5339, 1, 323, 330, 69520, 7108, 220, 16, 15, 15, 15, 15], "native_finish": "length", "native_text": " материал\n\nOkay, let's see. The user provided a Russian text that seems to be a mix of various elements. First, I need to parse it correctly. The text starts with \"Platform: Wi-Fi\" and mentions \"First role on the platform\" and \"Russian platform\". Then there's a mention of \"", "native_token_ids": [128076, 271, 32313, 11, 1077, 594, 1490, 13, 576, 1196, 3897, 264, 8522, 1467, 429, 4977, 311, 387, 264, 6514, 315, 5257, 5424, 13, 5512, 11, 358, 1184, 311, 4715, 432, 12440, 13, 576, 1467, 8471, 448, 330, 17296, 25, 17220, 26299, 1, 323, 33845, 330, 5338, 3476, 389, 279, 5339, 1, 323, 330, 47707, 5339, 3263, 5005, 1052, 594, 264, 6286, 315, 330], "request_id": "3", "text_equal": false}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r60-native-reasoning"></a>

### PyTorch — r60 native reasoning

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Nine original requests across four original clients. Chat/stream use the completed 2048 budget; Tool/Responses reuse complete 1024 runs. Actual FP16 CUDA parameters and owned EngineCore OS exit0. Initial truncations are retained.


<a id="execution-r60-jittor-reasoning"></a>

### Jittor — r60 jittor reasoning

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Nine original requests across four original clients. Chat/stream use the completed 2048 budget; Tool/Responses reuse complete 1024 runs. Actual FP16 CUDA parameters and owned EngineCore OS exit0. Initial truncations are retained.

Descriptive L2 audit (no numerical PASS threshold)

Original Chat nonstream2rounds/stream1 with2048 budget;original tool auto/named x stream/nonstream4requests and Responses2turns with1024 budget. Nine original requests per endpoint. Separate matched9.11 public numerical API has128 budget andreturned token IDs/logprobs2;compare onlysame-input-history positions. Full Raw/Processed Logits,KVbytes and numeric traces ofotheroriginalrequests NOT_COLLECTED. No tolerance orbitwise criterion.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| selected_token_logprobs (Returned Python-float Logprobs from FP16 model;internal logprob tensor dtype NOT_COLLECTED) | 0.01381063461303711 | 0.0007890609930925052 | 0.011961200833320619 | 0.0024717205359570875 | 0.04364723783740036 |
| common_returned_top2_logprobs (Returned Python-float Logprobs from FP16 model;internal logprob tensor dtype NOT_COLLECTED) | 0.0625 | 0.007297963039004429 | 0.06246118545532226 | 0.014822092063574856 | 0.03876653418944549 |

Discrete: {"full_arrays_artifact": "/home/chk/jittor-lab/_state/support-reasoning-b-r60/REASONING_COMPLETE_AUDIT.json", "numerical_api": {"equal_input_history_positions": 128, "first_divergence_1based": null, "full_text_equal": true, "full_tokens_equal": true, "jittor_finish": "length", "jittor_token_count": 128, "native_finish": "length", "native_token_count": 128}, "official_workflows": [{"all_fields_equal": false, "per_response_equal": [false, false], "responses": 2, "source": "openai_chat_completion_with_reasoning.py"}, {"all_fields_equal": false, "per_response_equal": [false], "responses": 1, "source": "openai_chat_completion_with_reasoning_streaming.py"}, {"all_fields_equal": true, "per_response_equal": [true, true, true, true], "responses": 4, "source": "openai_chat_completion_tool_calls_with_reasoning.py"}, {"all_fields_equal": false, "per_response_equal": [false, false], "responses": 2, "source": "openai_responses_client.py"}], "original_first_token_divergence": "NOT_COLLECTED; text differences are retained and not re-encoded into invented token histories", "original_token_ids": "NOT_COLLECTED: original clients do not request Token IDs", "returned_top2_key_changes": [], "top1_top2_summary": {"different_ids": [], "positions": 128, "top1_equal": 128, "top2_equal": 128}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r61-native-structured-client"></a>

### PyTorch — r61 native structured client

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Original Client concurrent five constraints in both transports on BF16 CUDA; all response content/schema constraints checked. Actual API owner and EngineCore child exit0. Five separate public numerical probes are explicitly additional to the original Client.


<a id="execution-r61-jittor-structured-client"></a>

### Jittor — r61 jittor structured client

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Original Client concurrent five constraints in both transports on BF16 CUDA; all response content/schema constraints checked. Actual API owner and EngineCore child exit0. Five separate public numerical probes are explicitly additional to the original Client.

Descriptive L2 audit (no numerical PASS threshold)

Five unchanged official Client constraints in both transports. Separate matched greedy seed7 publicAPI probes requestmax128 andreturnedTokenIDs/logprobs2;numeric comparisons only identical prompt/output-prefix histories. Remaining post-divergence values retained,not paired as independent errors. No full Raw/Processed Logits,KVbyte equality or other dtype/model claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| choice_selected_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.004930436611175537 | 0.0024652183055877686 | 0.004881132245063782 | 0.0034863451619726433 | 0.12047382282618808 |
| choice_common_top2_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.12006950378417969 | 0.031249985098838806 | 0.11661533176898953 | 0.06008534543496434 | 0.11913469518531125 |
| regex_selected_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.2153458595275879 | 0.03211514356856545 | 0.2034908056259155 | 0.07519925617143546 | 0.35841223788479615 |
| regex_common_top2_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.2477116584777832 | 0.07311842277542585 | 0.24336688041687007 | 0.11417964070127258 | 0.3571145151413955 |
| json_selected_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.03528672456741333 | 0.002169162521521752 | 0.027921591885387852 | 0.007123488668477607 | 0.23575857617346235 |
| json_common_top2_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.25 | 0.05000997662587544 | 0.24999595642089845 | 0.0899351578730383 | 0.22631293179687847 |
| grammar_selected_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.0943688452243805 | 0.007471857987111434 | 0.08121527075767507 | 0.021163459356424212 | 0.21766292304493806 |
| grammar_common_top2_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.24297690391540527 | 0.029689461450907402 | 0.20048072099685652 | 0.06115530787719784 | 0.21457202561651506 |
| structural_tag_selected_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.03563013672828674 | 0.002423348135469927 | 0.03133657634258268 | 0.00719249219179276 | 0.9999998807907033 |
| structural_tag_common_top2_logprobs (Returned Python-float API Logprobs from BF16 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.37469911575317383 | 0.05116980111585994 | 0.37388200759887696 | 0.10289546802305186 | 0.9999998807907033 |

Discrete: {"both_endpoints_constraints_valid": true, "full_arrays_artifact": "/home/chk/jittor-lab/_state/support-structured-outputs-b-r61/STRUCTURED_CLIENT_COMPLETE_AUDIT.json", "numerical_probes": [{"constraint": "choice", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "jittor_output": "positive", "jittor_token_count": 2, "jittor_token_ids_sha256": "7c1975d779ba3305353a686304728edbd0059b495e96dbba9b80546abba37070", "native_finish": "stop", "native_output": "positive", "native_token_count": 2, "native_token_ids_sha256": "7c1975d779ba3305353a686304728edbd0059b495e96dbba9b80546abba37070", "returned_top2_key_changes": [], "same_input_history_positions": 2, "top1_top2_summary": {"positions": 2, "top1_equal": 2, "top2_equal": 2}}, {"constraint": "regex", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "jittor_output": "alan.turing@enigma.com\n", "jittor_token_count": 9, "jittor_token_ids_sha256": "06486323a7a2423c511f097a21f82d91d1a8197d7b3985e24a98231880e530d2", "native_finish": "stop", "native_output": "alan.turing@enigma.com\n", "native_token_count": 9, "native_token_ids_sha256": "06486323a7a2423c511f097a21f82d91d1a8197d7b3985e24a98231880e530d2", "returned_top2_key_changes": [], "same_input_history_positions": 9, "top1_top2_summary": {"positions": 9, "top1_equal": 9, "top2_equal": 9}}, {"constraint": "json", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "jittor_output": "{\n  \"brand\": \"Ford\",\n  \"model\": \"Mustang\",\n  \"car_type\": \"SUV\"\n}", "jittor_token_count": 27, "jittor_token_ids_sha256": "ce12b967392f898800bf35dd84e1725ac702ac3e991313e637c2c13d9f8a89f1", "native_finish": "stop", "native_output": "{\n  \"brand\": \"Ford\",\n  \"model\": \"Mustang\",\n  \"car_type\": \"SUV\"\n}", "native_token_count": 27, "native_token_ids_sha256": "ce12b967392f898800bf35dd84e1725ac702ac3e991313e637c2c13d9f8a89f1", "returned_top2_key_changes": [], "same_input_history_positions": 27, "top1_top2_summary": {"positions": 27, "top1_equal": 27, "top2_equal": 27}}, {"constraint": "grammar", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "jittor_output": "SELECT col_1  from table_2  where col_1 = 1 ", "jittor_token_count": 25, "jittor_token_ids_sha256": "863988b952ecb521c82fc3cdb8d54ecc73c32a32861140fd42c055b5fb4ef6a2", "native_finish": "stop", "native_output": "SELECT col_1  from table_2  where col_1 = 1 ", "native_token_count": 25, "native_token_ids_sha256": "863988b952ecb521c82fc3cdb8d54ecc73c32a32861140fd42c055b5fb4ef6a2", "returned_top2_key_changes": [], "same_input_history_positions": 25, "top1_top2_summary": {"positions": 25, "top1_equal": 25, "top2_equal": 25}}, {"constraint": "structural_tag", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "jittor_output": "&lt;function=get_weather>{\"city\": \"New York City\"}&lt;/function>\n&lt;function=get_weather>{\"city\": \"Boston\"}&lt;/function>\n&lt;function=get_weather>{\"city\": \"San Francisco\"}&lt;/function>", "jittor_token_count": 43, "jittor_token_ids_sha256": "bc3eef89d85c60d84bf959ea023a081980e4d6a523fefd0b4e761f8952982051", "native_finish": "stop", "native_output": "&lt;function=get_weather>{\"city\": \"New York City\"}&lt;/function>\n&lt;function=get_weather>{\"city\": \"Boston\"}&lt;/function>\n&lt;function=get_weather>{\"city\": \"San Francisco\"}&lt;/function>", "native_token_count": 43, "native_token_ids_sha256": "bc3eef89d85c60d84bf959ea023a081980e4d6a523fefd0b4e761f8952982051", "returned_top2_key_changes": [{"jittor_only": ["token_id:515"], "native_only": ["token_id:3564"], "position": 1}], "same_input_history_positions": 43, "top1_top2_summary": {"positions": 43, "top1_equal": 43, "top2_equal": 42}}], "numerical_stage": {"grammar_order": "Pinned V2 model runner applies grammar bitmask before sampler call. Do not label these values generic Processed Logprobs or unconstrained Raw Logits.", "live_sampler_mode": "NOT_COLLECTED", "observed": "API returned Logprobs, not captured full Raw or Processed Logits", "source_default": "raw_logprobs; inferred from pinned ModelConfig and recorded command without an override", "source_sha256": {"config/model.py": "de2309f4f710f04588ac0835e1cfd215e1310bcb136bf53142685c926256a27c", "v1/worker/gpu/model_runner.py": "d7bae5b05a2a9f02c1ba29f0b4b32434cee43c3b369d3985505d3f8ed89b461b"}}, "official_constraints_per_transport": 5, "original_text_equal": {"nonstream": {"choice": true, "grammar": true, "json": true, "regex": true, "structural_tag": true}, "stream": {"choice": true, "grammar": true, "json": true, "regex": true, "structural_tag": true}}, "transports": ["nonstream", "stream"]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r61-native-structured-offline"></a>

### PyTorch — r61 native structured offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Byte-preserved original Offline main and all four original SamplingParams/prompts. A recorded constructor wrapper supplies representative public LLM model/dtype/eager/resource arguments. Default3B and defaultcompile are not claimed. Actual in-process EngineCore owner exits0 after public cleanup.


<a id="execution-r61-jittor-structured-offline"></a>

### Jittor — r61 jittor structured offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Byte-preserved original Offline main and all four original SamplingParams/prompts. A recorded constructor wrapper supplies representative public LLM model/dtype/eager/resource arguments. Default3B and defaultcompile are not claimed. Actual in-process EngineCore owner exits0 after public cleanup.

Descriptive L2 audit (no numerical PASS threshold)

Four original prompts/SamplingParams and call order,original max_model_len100,explicit Qwen3-0.6B/FP32/TP1/eager/seed7/TRITON_ATTN constructor kwargs. Compare four full151936-vocab compute_logits outputs atfirst generation positions with matched complete prompt andactualmodeltokens/positions. Later Raw Logits,Processed Logits,Logprobs andKVbytes NOT_COLLECTED. Temperature remains original1.0;selected tokens are subject to structural masking andsampling,not constrained to Raw argmax. Default3B/defaultcompile notexecuted orclaimed.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| all_four_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.012963294982910156 | 0.0011275968145963162 | 0.005010502338409412 | 0.0015419040556147094 | 0.0319541637435358 |
| choice_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.005354404449462891 | 0.0008597357121717264 | 0.0028595089912414537 | 0.0010884918105968035 | 0.02854876181224899 |
| regex_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.012963294982910156 | 0.0018297822463578014 | 0.006516724824905392 | 0.0023621013860744503 | 0.05601443390996614 |
| json_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0067768096923828125 | 0.0010602361681901421 | 0.0035587906837463365 | 0.0013472713431200447 | 0.02429427690281275 |
| grammar_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0042743682861328125 | 0.000760633131665595 | 0.0025516241788864098 | 0.0009645698601245643 | 0.020874288526596025 |

Discrete: {"outputs": [{"constraint": "choice", "first_divergence_1based": null, "jittor": {"constraint": "choice", "constraint_valid": true, "finish_reason": "stop", "prompt": "Classify this sentiment: vLLM is wonderful!", "prompt_token_ids": [1957, 1437, 419, 25975, 25, 348, 4086, 44, 374, 11117, 0], "stop_reason": 151643, "text": "Negative", "token_ids": [38489, 151643]}, "native": {"constraint": "choice", "constraint_valid": true, "finish_reason": "stop", "prompt": "Classify this sentiment: vLLM is wonderful!", "prompt_token_ids": [1957, 1437, 419, 25975, 25, 348, 4086, 44, 374, 11117, 0], "stop_reason": 151643, "text": "Negative", "token_ids": [38489, 151643]}, "raw_top1_top2": {"jittor": {"gap": 0.2085123062133789, "selected_first_token": 38489, "top1_id": 358, "top2_id": 1084}, "native": {"gap": 0.2086811065673828, "selected_first_token": 38489, "top1_id": 358, "top2_id": 1084}}, "text_equal": true, "tokens_equal": true}, {"constraint": "regex", "first_divergence_1based": null, "jittor": {"constraint": "regex", "constraint_valid": true, "finish_reason": "stop", "prompt": "Generate an email address for Alan Turing, who works in Enigma.End in .com and new line. Example result:alan.turing@enigma.com\n", "prompt_token_ids": [31115, 458, 2551, 2621, 369, 25282, 94430, 11, 879, 4278, 304, 2925, 11491, 18569, 304, 659, 874, 323, 501, 1555, 13, 13383, 1102, 25, 32283, 734, 1677, 31, 268, 11491, 905, 198], "stop_reason": "\n", "text": "Answeriomkesruit@lletco.com", "token_ids": [16141, 33595, 12556, 2672, 275, 31, 75, 1149, 1015, 905, 198]}, "native": {"constraint": "regex", "constraint_valid": true, "finish_reason": "stop", "prompt": "Generate an email address for Alan Turing, who works in Enigma.End in .com and new line. Example result:alan.turing@enigma.com\n", "prompt_token_ids": [31115, 458, 2551, 2621, 369, 25282, 94430, 11, 879, 4278, 304, 2925, 11491, 18569, 304, 659, 874, 323, 501, 1555, 13, 13383, 1102, 25, 32283, 734, 1677, 31, 268, 11491, 905, 198], "stop_reason": "\n", "text": "Answeriomkesruit@lletco.com", "token_ids": [16141, 33595, 12556, 2672, 275, 31, 75, 1149, 1015, 905, 198]}, "raw_top1_top2": {"jittor": {"gap": 1.1127243041992188, "selected_first_token": 16141, "top1_id": 16141, "top2_id": 32313}, "native": {"gap": 1.111135482788086, "selected_first_token": 16141, "top1_id": 16141, "top2_id": 32313}}, "text_equal": true, "tokens_equal": true}, {"constraint": "json", "first_divergence_1based": null, "jittor": {"constraint": "json", "constraint_valid": true, "finish_reason": "stop", "prompt": "Generate a JSON with the brand, model and car_type of the most iconic car from the 90's", "prompt_token_ids": [31115, 264, 4718, 448, 279, 6741, 11, 1614, 323, 1803, 1819, 315, 279, 1429, 26277, 1803, 504, 279, 220, 24, 15, 594], "stop_reason": 151643, "text": "{\n\n    \"brand\": \"Tesla\",\n    \"model\": \"Model S\",\n    \"car_type\": \"SUV\"\n    }", "token_ids": [4257, 262, 330, 13473, 788, 330, 89441, 756, 262, 330, 2528, 788, 330, 1712, 328, 756, 262, 330, 6918, 1819, 788, 330, 50, 22246, 698, 262, 335, 151643]}, "native": {"constraint": "json", "constraint_valid": true, "finish_reason": "stop", "prompt": "Generate a JSON with the brand, model and car_type of the most iconic car from the 90's", "prompt_token_ids": [31115, 264, 4718, 448, 279, 6741, 11, 1614, 323, 1803, 1819, 315, 279, 1429, 26277, 1803, 504, 279, 220, 24, 15, 594], "stop_reason": 151643, "text": "{\n\n    \"brand\": \"Tesla\",\n    \"model\": \"Model S\",\n    \"car_type\": \"SUV\"\n    }", "token_ids": [4257, 262, 330, 13473, 788, 330, 89441, 756, 262, 330, 2528, 788, 330, 1712, 328, 756, 262, 330, 6918, 1819, 788, 330, 50, 22246, 698, 262, 335, 151643]}, "raw_top1_top2": {"jittor": {"gap": 0.11071395874023438, "selected_first_token": 4257, "top1_id": 624, "top2_id": 382}, "native": {"gap": 0.11075210571289062, "selected_first_token": 4257, "top1_id": 624, "top2_id": 382}}, "text_equal": true, "tokens_equal": true}, {"constraint": "grammar", "first_divergence_1based": null, "jittor": {"constraint": "grammar", "constraint_valid": true, "finish_reason": "stop", "prompt": "Generate an SQL query to show the 'username' and 'email' from the 'users' table.", "prompt_token_ids": [31115, 458, 7870, 3239, 311, 1473, 279, 364, 5113, 6, 323, 364, 2332, 6, 504, 279, 364, 4218, 6, 1965, 13], "stop_reason": null, "text": "SELECT col_1  from table_1  where col_2 = 1 ", "token_ids": [4858, 220, 1015, 75, 62, 16, 220, 504, 1965, 62, 16, 256, 2870, 220, 2074, 62, 17, 284, 220, 16, 220, 151645]}, "native": {"constraint": "grammar", "constraint_valid": true, "finish_reason": "stop", "prompt": "Generate an SQL query to show the 'username' and 'email' from the 'users' table.", "prompt_token_ids": [31115, 458, 7870, 3239, 311, 1473, 279, 364, 5113, 6, 323, 364, 2332, 6, 504, 279, 364, 4218, 6, 1965, 13], "stop_reason": null, "text": "SELECT col_1  from table_1  where col_2 = 1 ", "token_ids": [4858, 220, 1015, 75, 62, 16, 220, 504, 1965, 62, 16, 256, 2870, 220, 2074, 62, 17, 284, 220, 16, 220, 151645]}, "raw_top1_top2": {"jittor": {"gap": 0.4232521057128906, "selected_first_token": 4858, "top1_id": 7281, "top2_id": 4710}, "native": {"gap": 0.4232501983642578, "selected_first_token": 4858, "top1_id": 7281, "top2_id": 4710}}, "text_equal": true, "tokens_equal": true}], "sampling": "Original temperature1.0 and structured constraints;selected tokens need not equal unmasked Raw argmax"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r62-native-apc-table"></a>

### PyTorch — r62 native apc table

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Original byte-preserved official main,original prompts,SamplingParams and call order. Explicit representative public constructor settings,actual CUDA parameters,prefix-cache counters and ownerOSexit0. No original-model/default-compile/speedup claim.


<a id="execution-r62-jittor-apc-table"></a>

### Jittor — r62 jittor apc table

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Original byte-preserved official main,original prompts,SamplingParams and call order. Explicit representative public constructor settings,actual CUDA parameters,prefix-cache counters and ownerOSexit0. No original-model/default-compile/speedup claim.

Descriptive L2 audit (no numerical PASS threshold)

Full FP32 compute_logits output at first scheduler step of every generate call,with identical complete logical prompt and actual model input token/position arrays across Native/Jittor. Full output Token IDs and actual RequestOutput cache-hit counters for all original requests. Later Raw/Processed Logits,Logprobs and KV bytes NOT_COLLECTED. No backward or timing/speedup acceptance claim. Explicit-off is supplemental and never relabeled as original default.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| all_first_scheduler_step_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.008896827697753906 | 0.0012345216970304957 | 0.004519516229629504 | 0.001593840671502491 | 0.043734927741327444 |

Discrete: {"cache_counts": {"jittor": [[0], [1600]], "native": [[0], [1600]]}, "requests": [{"call": 0, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 100, "native_finish_reason": "length", "native_tokens": 100, "num_cached_tokens": 0, "prompt_tokens": 1614, "request": 0, "text_equal": true, "token_ids_equal": true}, {"call": 1, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 100, "native_finish_reason": "length", "native_tokens": 100, "num_cached_tokens": 1600, "prompt_tokens": 1614, "request": 0, "text_equal": true, "token_ids_equal": true}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r62-native-apc-second"></a>

### PyTorch — r62 native apc second

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Original byte-preserved official main,original prompts,SamplingParams and call order. Explicit representative public constructor settings,actual CUDA parameters,prefix-cache counters and ownerOSexit0. No original-model/default-compile/speedup claim.


<a id="execution-r62-jittor-apc-second"></a>

### Jittor — r62 jittor apc second

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Original byte-preserved official main,original prompts,SamplingParams and call order. Explicit representative public constructor settings,actual CUDA parameters,prefix-cache counters and ownerOSexit0. No original-model/default-compile/speedup claim.

Descriptive L2 audit (no numerical PASS threshold)

Full FP32 compute_logits output at first scheduler step of every generate call,with identical complete logical prompt and actual model input token/position arrays across Native/Jittor. Full output Token IDs and actual RequestOutput cache-hit counters for all original requests. Later Raw/Processed Logits,Logprobs and KV bytes NOT_COLLECTED. No backward or timing/speedup acceptance claim. Explicit-off is supplemental and never relabeled as original default.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| all_first_scheduler_step_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.012973785400390625 | 0.0012990963208038147 | 0.0052945065498352095 | 0.0017480266183081041 | 0.025087129646080637 |

Discrete: {"cache_counts": {"jittor": [[0, 112, 112, 112], [0], [112, 112, 112, 112]], "native": [[0, 112, 112, 112], [0], [112, 112, 112, 112]]}, "requests": [{"call": 0, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 0, "prompt_tokens": 119, "request": 0, "text_equal": true, "token_ids_equal": true}, {"call": 0, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 121, "request": 1, "text_equal": true, "token_ids_equal": true}, {"call": 0, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 119, "request": 2, "text_equal": true, "token_ids_equal": true}, {"call": 0, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 119, "request": 3, "text_equal": true, "token_ids_equal": true}, {"call": 1, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 0, "prompt_tokens": 119, "request": 0, "text_equal": true, "token_ids_equal": true}, {"call": 2, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 119, "request": 0, "text_equal": true, "token_ids_equal": true}, {"call": 2, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 121, "request": 1, "text_equal": true, "token_ids_equal": true}, {"call": 2, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 119, "request": 2, "text_equal": true, "token_ids_equal": true}, {"call": 2, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "num_cached_tokens": 112, "prompt_tokens": 119, "request": 3, "text_equal": true, "token_ids_equal": true}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r63-native-async-streaming"></a>

### PyTorch — r63 native async streaming

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Unmodified official full main;transparent public AsyncEngineArgs representative model/dtype/resource settings. Original sequential requests and all SamplingParams retained. Actual separate EngineCore Process exits0 after original public shutdown;no forced cleanup replacement. Host error branch is separate from CUDA samples.


<a id="execution-r63-jittor-async-streaming"></a>

### Jittor — r63 jittor async streaming

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Unmodified official full main;transparent public AsyncEngineArgs representative model/dtype/resource settings. Original sequential requests and all SamplingParams retained. Actual separate EngineCore Process exits0 after original public shutdown;no forced cleanup replacement. Host error branch is separate from CUDA samples.

Descriptive L2 audit (no numerical PASS threshold)

Three original sequential DELTA requests and all original SamplingParams. Complete per-event TokenIDs/text,terminal andfinalization states,full reconstructed text andrequest ordering checked. Full FP32 Raw vocab at first position of each independent original prompt;actual prompt andmodelinputtokens/positions match. Later Raw,Processed Logits,Logprobs andKVbytes NOT_COLLECTED. Temperature0.8 andtop_p0.95 remainunchanged;cross-backend sampled Token differences are descriptive,not anautomatic L1 failure. No concurrent,cancellation,backward orperformance claim. Original error propagation separately validated as Hostonly.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| stream-example-1_first_raw_logits (FP32 compute_logits before sampling;storedfloat32) | 0.006527423858642578 | 0.0011436678745385485 | 0.003749468922615051 | 0.0014396593899346632 | 0.020616296099572353 |
| stream-example-2_first_raw_logits (FP32 compute_logits before sampling;storedfloat32) | 0.010609745979309082 | 0.0020738009923005713 | 0.006594491004943845 | 0.0025802940650748387 | 0.05823269957802516 |
| stream-example-3_first_raw_logits (FP32 compute_logits before sampling;storedfloat32) | 0.004086732864379883 | 0.000693853267269125 | 0.002269661426544188 | 0.0008708562171998527 | 0.01734567981691697 |
| all_three_first_position_raw_logits (FP32 compute_logits before sampling;storedfloat32) | 0.010609745979309082 | 0.0013037740447027484 | 0.005569918155670164 | 0.0017784756743086778 | 0.03151947302750796 |

Discrete: {"requests": [{"first_token_divergence_1based": null, "jittor_chunk_count": 100, "jittor_finish_reason": "length", "jittor_token_count": 100, "native_chunk_count": 98, "native_finish_reason": "length", "native_token_count": 100, "raw_top1_top2": {"jittor": {"gap": 0.9773435592651367, "top1_id": 264, "top2_id": 537}, "native": {"gap": 0.9749641418457031, "top1_id": 264, "top2_id": 537}}, "request_id": "stream-example-1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "jittor_chunk_count": 100, "jittor_finish_reason": "length", "jittor_token_count": 100, "native_chunk_count": 62, "native_finish_reason": "length", "native_token_count": 100, "raw_top1_top2": {"jittor": {"gap": 6.7722673416137695, "top1_id": 11, "top2_id": 1052}, "native": {"gap": 6.773444175720215, "top1_id": 11, "top2_id": 1052}}, "request_id": "stream-example-2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "jittor_chunk_count": 100, "jittor_finish_reason": "length", "jittor_token_count": 100, "native_chunk_count": 43, "native_finish_reason": "length", "native_token_count": 100, "raw_top1_top2": {"jittor": {"gap": 2.1342411041259766, "top1_id": 311, "top2_id": 279}, "native": {"gap": 2.134455680847168, "top1_id": 311, "top2_id": 279}}, "request_id": "stream-example-3", "text_equal": true, "tokens_equal": true}], "sampling": "SamplingParams(n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, temperature=0.8, top_p=0.95, top_k=0, min_p=0.0, seed=42, stop=[], stop_token_ids=[], bad_words=[], thinking_token_budget=None, include_stop_str_in_output=False, ignore_eos=False, max_tokens=100, min_tokens=0, logprobs=None, prompt_logprobs=None, skip_special_tokens=True, spaces_between_special_tokens=True, structured_outputs=None, extra_args=None)"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r64-native-metrics"></a>

### PyTorch — r64 native metrics

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Byte-preserved official Metrics main;original four prompts,SamplingParams and disable_log_stats=False. Explicit public representative constructor settings. Actual CUDA,typed metric snapshot,public in-process cleanup and real owner exit0.


<a id="execution-r64-jittor-metrics"></a>

### Jittor — r64 jittor metrics

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Byte-preserved official Metrics main;original four prompts,SamplingParams and disable_log_stats=False. Explicit public representative constructor settings. Actual CUDA,typed metric snapshot,public in-process cleanup and real owner exit0.

Descriptive L2 audit (no numerical PASS threshold)

Byte-preserved complete original Metrics main,all four original prompts/SamplingParams andactual typed get_metrics snapshot. Counts checked against actual complete generated requests;histogram bucket/count/sum invariants checked. Four complete FP32 first-position Raw vocab rows compared with same complete prompts andactual modelinputtokens/positions. Later Raw,Processed Logits,Logprobs andKVbytes NOT_COLLECTED. Duration scalars retained separately as observational data,not equal-valued correctness orL4 performance claims. No Vector emitted by non-speculative configuration;speculative Vector branch unverified.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| all_four_first_position_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.010343551635742188 | 0.0013141516013015382 | 0.004970073699951172 | 0.001723948172085987 | 0.026034192019913274 |
| request_0_first_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.005340576171875 | 0.0007781815126094192 | 0.0025508165359496987 | 0.0009695126471562427 | 0.02120855957105451 |
| request_1_first_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.007869720458984375 | 0.0016962029461583348 | 0.004958307743072508 | 0.002067378985760443 | 0.03559936829945799 |
| request_2_first_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.010343551635742188 | 0.0018195631145936082 | 0.006021761894226055 | 0.0022789475970460714 | 0.025826348107507405 |
| request_3_first_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.005746603012084961 | 0.0009626588318447904 | 0.0032101333141326856 | 0.001216707198266131 | 0.021290718785473513 |

Discrete: {"metric_invariants": {"jittor": {"all_metric_data_finite": true, "generation_tokens": 64, "histogram_bucket_invariants": true, "metric_objects": 45, "prompt_tokens": 22, "request_success": 4, "running": 0, "timing_scope": "Duration values retained verbatim;no cross-backend equality or performance threshold.", "types": ["Counter", "Gauge", "Histogram"], "vector_emitted": false, "waiting": 0}, "native": {"all_metric_data_finite": true, "generation_tokens": 64, "histogram_bucket_invariants": true, "metric_objects": 45, "prompt_tokens": 22, "request_success": 4, "running": 0, "timing_scope": "Duration values retained verbatim;no cross-backend equality or performance threshold.", "types": ["Counter", "Gauge", "Histogram"], "vector_emitted": false, "waiting": 0}}, "requests": [{"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "raw_top1_top2": {"jittor": {"gap": 0.013519287109375, "top1_id": 444, "top2_id": 40135}, "native": {"gap": 0.013059616088867188, "top1_id": 444, "top2_id": 40135}}, "request_index": 0, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "raw_top1_top2": {"jittor": {"gap": 0.2743721008300781, "top1_id": 279, "top2_id": 264}, "native": {"gap": 0.2739419937133789, "top1_id": 279, "top2_id": 264}}, "request_index": 1, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "raw_top1_top2": {"jittor": {"gap": 3.176158905029297, "top1_id": 12095, "top2_id": 7407}, "native": {"gap": 3.1716861724853516, "top1_id": 12095, "top2_id": 7407}}, "request_index": 2, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": 16, "native_finish_reason": "length", "native_tokens": 16, "raw_top1_top2": {"jittor": {"gap": 0.2695198059082031, "top1_id": 537, "top2_id": 264}, "native": {"gap": 0.2707700729370117, "top1_id": 537, "top2_id": 264}}, "request_index": 3, "text_equal": true, "tokens_equal": true}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r65-native-example-connector"></a>

### PyTorch — r65 native example connector

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Original shell launches unchanged prefill/decode in original order;declared Qwen3 FP32 representative. Both official mains and public Core shutdowns completed;actual shell owner exit0. Individual first child OS status not separately recorded by original shell,which lacks set-e;both phase observation assertions and complete raw stdout independently checked instead of using shell0 alone.


<a id="execution-r65-jittor-example-connector"></a>

### Jittor — r65 jittor example connector

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Original shell launches unchanged prefill/decode in original order;declared Qwen3 FP32 representative. Both official mains and public Core shutdowns completed;actual shell owner exit0. Individual first child OS status not separately recorded by original shell,which lacks set-e;both phase observation assertions and complete raw stdout independently checked instead of using shell0 alone.

Descriptive L2 audit (no numerical PASS threshold)

Original run.sh executes byte-preserved prefill and decode in original order. Existing Qwen3 FP32 eager representative only. 4 original prompts prefill1/decode10,56 actual disk KV files,same headers,external cache hits and cache injection verified. First full vocab Raw row for each of4 requests in each phase (8x151936) compared only under identical actual model token histories and positions. Later Raw,Processed Logits,Logprobs and KV elementwise comparisons NOT_COLLECTED. Complete outputIDs/text/finish reasons retained;no output quality/performance or bitwise claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prefill_example_first_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.006358623504638672 | 0.0009097304441481625 | 0.003274287283420555 | 0.00117604646257329 | 0.02398030543210024 |
| decode_example_first_raw_logits (FP32 compute_logits output before sampling;stored float32) | 0.005100369453430176 | 0.0007786023651661426 | 0.00267791748046875 | 0.0009928541477402443 | 0.01955335706578545 |

Discrete: [{"first_divergence_1based": null, "jittor_cached_tokens": 0, "jittor_finish_reason": "length", "jittor_tokens": 1, "native_cached_tokens": 0, "native_finish_reason": "length", "native_tokens": 1, "phase": "prefill_example", "raw_top1_top2": {"jittor": {"gap": 0.052412986755371094, "top1_id": 17599, "top2_id": 3757}, "native": {"gap": 0.05192756652832031, "top1_id": 17599, "top2_id": 3757}}, "request": 0, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 992, "jittor_finish_reason": "length", "jittor_tokens": 1, "native_cached_tokens": 992, "native_finish_reason": "length", "native_tokens": 1, "phase": "prefill_example", "raw_top1_top2": {"jittor": {"gap": 0.004694938659667969, "top1_id": 220, "top2_id": 279}, "native": {"gap": 0.004864692687988281, "top1_id": 220, "top2_id": 279}}, "request": 1, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 0, "jittor_finish_reason": "length", "jittor_tokens": 1, "native_cached_tokens": 0, "native_finish_reason": "length", "native_tokens": 1, "phase": "prefill_example", "raw_top1_top2": {"jittor": {"gap": 1.1424341201782227, "top1_id": 1112, "top2_id": 537}, "native": {"gap": 1.1411819458007812, "top1_id": 1112, "top2_id": 537}}, "request": 2, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 496, "jittor_finish_reason": "length", "jittor_tokens": 1, "native_cached_tokens": 496, "native_finish_reason": "length", "native_tokens": 1, "phase": "prefill_example", "raw_top1_top2": {"jittor": {"gap": 0.13967609405517578, "top1_id": 279, "top2_id": 220}, "native": {"gap": 0.1397228240966797, "top1_id": 279, "top2_id": 220}}, "request": 3, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 992, "jittor_finish_reason": "length", "jittor_tokens": 10, "native_cached_tokens": 992, "native_finish_reason": "length", "native_tokens": 10, "phase": "decode_example", "raw_top1_top2": {"jittor": {"gap": 0.22733402252197266, "top1_id": 13, "top2_id": 11}, "native": {"gap": 0.22623825073242188, "top1_id": 13, "top2_id": 11}}, "request": 0, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 992, "jittor_finish_reason": "length", "jittor_tokens": 10, "native_cached_tokens": 992, "native_finish_reason": "length", "native_tokens": 10, "phase": "decode_example", "raw_top1_top2": {"jittor": {"gap": 0.007615089416503906, "top1_id": 220, "top2_id": 279}, "native": {"gap": 0.006978034973144531, "top1_id": 220, "top2_id": 279}}, "request": 1, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 496, "jittor_finish_reason": "length", "jittor_tokens": 10, "native_cached_tokens": 496, "native_finish_reason": "length", "native_tokens": 10, "phase": "decode_example", "raw_top1_top2": {"jittor": {"gap": 0.4286003112792969, "top1_id": 14019, "top2_id": 1077}, "native": {"gap": 0.42731475830078125, "top1_id": 14019, "top2_id": 1077}}, "request": 2, "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_cached_tokens": 496, "jittor_finish_reason": "length", "jittor_tokens": 10, "native_cached_tokens": 496, "native_finish_reason": "length", "native_tokens": 10, "phase": "decode_example", "raw_top1_top2": {"jittor": {"gap": 1.2600173950195312, "top1_id": 6722, "top2_id": 3283}, "native": {"gap": 1.2601213455200195, "top1_id": 6722, "top2_id": 3283}}, "request": 3, "text_equal": true, "tokens_equal": true}]
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r66-float32-bootstrap-regression"></a>

### Jittor — r66 float32 bootstrap regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary actual same-dtype current-source startup boundary after bootstrap registry delta;full original workflow and real owner exit0,zero fallback. FP32 Engine4 outputs;FP16 official Batch4x16 plusfixedseedcrossbatch;BF16 original Trace8+8 assertion. Not replacement L2 pair or full-task numerical acceptance.


<a id="execution-r66-float16-bootstrap-regression"></a>

### Jittor — r66 float16 bootstrap regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary actual same-dtype current-source startup boundary after bootstrap registry delta;full original workflow and real owner exit0,zero fallback. FP32 Engine4 outputs;FP16 official Batch4x16 plusfixedseedcrossbatch;BF16 original Trace8+8 assertion. Not replacement L2 pair or full-task numerical acceptance.


<a id="execution-r66-bfloat16-bootstrap-regression"></a>

### Jittor — r66 bfloat16 bootstrap regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary actual same-dtype current-source startup boundary after bootstrap registry delta;full original workflow and real owner exit0,zero fallback. FP32 Engine4 outputs;FP16 official Batch4x16 plusfixedseedcrossbatch;BF16 original Trace8+8 assertion. Not replacement L2 pair or full-task numerical acceptance.


<a id="execution-r66-native-batch-reference"></a>

### PyTorch — r66 native batch reference

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Independent Native FP16 official original and fixed-seed crossbatch pairing on same GPU;not a new floating L2 audit.


<a id="execution-r67-native-context-official"></a>

### PyTorch — r67 native context official

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Unmodified official source with public constructor resource/FP16/eager configuration;original model,YaRN,chat andSamplingParams preserved. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.


<a id="execution-r67-jittor-context-official"></a>

### Jittor — r67 jittor context official

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Unmodified official source with public constructor resource/FP16/eager configuration;original model,YaRN,chat andSamplingParams preserved. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.

Descriptive L2 audit (no numerical PASS threshold)

Official37-token chat orseparatelyidentified32769/40961-token supplementalinput asmodeindicates. Full Raw FP16 vocabulary atfirst generated position only. Actualcomplete input histories0..N-1 matched. Later Raw,Processed Logits,Logprobs,Attention intermediate andKVelementwiseoutputs NOT_COLLECTED. No131Kfulllength,1Mworkflow,quality,performance,bitwise orapprovedthreshold claim. Native actual source382f retained;current Jittor source7c50d only forR68 runs;oldR67 runs are not relabeled.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_generated_position_raw_logits (FP16 compute_logits return before sampling;stored float16;not FP32 Raw orFP16 Attention intermediate) | 0.076171875 | 0.012315628034076022 | 0.041015625 | 0.01576584041725171 | 0.11002635610491478 |

Discrete: {"first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_token_ids": [151667, 2303, 9707, 11, 1246, 646, 358, 7789, 498, 3351, 30, 151645], "native_finish_reason": "stop", "native_token_ids": [151667, 2303, 9707, 11, 1246, 646, 358, 7789, 498, 3351, 30, 151645], "prompt_tokens": 37, "raw_top1_top2": {"jittor": {"gap": 7.0625, "top1_id": 151667, "top2_id": 126472}, "native": {"gap": 7.078125, "top1_id": 151667, "top2_id": 126472}}, "text_equal": true, "tokens_equal": true}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r67-native-context-long"></a>

### PyTorch — r67 native context long

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Separate long-input probe,not execution of official source;does not replace Qwen1M workflow. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.


<a id="execution-r67-jittor-context-long"></a>

### Jittor — r67 jittor context long

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Separate long-input probe,not execution of official source;does not replace Qwen1M workflow. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.

Descriptive L2 audit (no numerical PASS threshold)

Official37-token chat orseparatelyidentified32769/40961-token supplementalinput asmodeindicates. Full Raw FP16 vocabulary atfirst generated position only. Actualcomplete input histories0..N-1 matched. Later Raw,Processed Logits,Logprobs,Attention intermediate andKVelementwiseoutputs NOT_COLLECTED. No131Kfulllength,1Mworkflow,quality,performance,bitwise orapprovedthreshold claim. Native actual source382f retained;current Jittor source7c50d only forR68 runs;oldR67 runs are not relabeled.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_generated_position_raw_logits (FP16 compute_logits return before sampling;stored float16;not FP32 Raw orFP16 Attention intermediate) | 0.0390625 | 0.007593419089389254 | 0.01953125 | 0.009028406006041666 | 0.1213640456618348 |

Discrete: {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [21806], "native_finish_reason": "length", "native_token_ids": [21806], "prompt_tokens": 32769, "raw_top1_top2": {"jittor": {"gap": 0.046875, "top1_id": 21806, "top2_id": 14582}, "native": {"gap": 0.046875, "top1_id": 21806, "top2_id": 14582}}, "text_equal": true, "tokens_equal": true}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r67-native-context-checkpoint-cap"></a>

### PyTorch — r67 native context checkpoint cap

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Separate long-input probe,not execution of official source;does not replace Qwen1M workflow. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.


<a id="execution-r67-jittor-context-checkpoint-cap"></a>

### Jittor — r67 jittor context checkpoint cap

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Separate long-input probe,not execution of official source;does not replace Qwen1M workflow. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.

Descriptive L2 audit (no numerical PASS threshold)

Official37-token chat orseparatelyidentified32769/40961-token supplementalinput asmodeindicates. Full Raw FP16 vocabulary atfirst generated position only. Actualcomplete input histories0..N-1 matched. Later Raw,Processed Logits,Logprobs,Attention intermediate andKVelementwiseoutputs NOT_COLLECTED. No131Kfulllength,1Mworkflow,quality,performance,bitwise orapprovedthreshold claim. Native actual source382f retained;current Jittor source7c50d only forR68 runs;oldR67 runs are not relabeled.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_generated_position_raw_logits (FP16 compute_logits return before sampling;stored float16;not FP32 Raw orFP16 Attention intermediate) | 0.0234375 | 0.005452722380849475 | 0.013671875 | 0.006400485799949748 | 0.13061211501389097 |

Discrete: {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [21806], "native_finish_reason": "length", "native_token_ids": [21806], "prompt_tokens": 40961, "raw_top1_top2": {"jittor": {"gap": 0.046875, "top1_id": 21806, "top2_id": 14582}, "native": {"gap": 0.046875, "top1_id": 21806, "top2_id": 14582}}, "text_equal": true, "tokens_equal": true}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r68-jittor-context-official"></a>

### Jittor — r68 jittor context official

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Unmodified official source with public constructor resource/FP16/eager configuration;original model,YaRN,chat andSamplingParams preserved. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.

Descriptive L2 audit (no numerical PASS threshold)

Official37-token chat orseparatelyidentified32769/40961-token supplementalinput asmodeindicates. Full Raw FP16 vocabulary atfirst generated position only. Actualcomplete input histories0..N-1 matched. Later Raw,Processed Logits,Logprobs,Attention intermediate andKVelementwiseoutputs NOT_COLLECTED. No131Kfulllength,1Mworkflow,quality,performance,bitwise orapprovedthreshold claim. Native actual source382f retained;current Jittor source7c50d only forR68 runs;oldR67 runs are not relabeled.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_generated_position_raw_logits (FP16 compute_logits return before sampling;stored float16;not FP32 Raw orFP16 Attention intermediate) | 0.076171875 | 0.012315628034076022 | 0.041015625 | 0.01576584041725171 | 0.11002635610491478 |

Discrete: {"first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_token_ids": [151667, 2303, 9707, 11, 1246, 646, 358, 7789, 498, 3351, 30, 151645], "native_finish_reason": "stop", "native_token_ids": [151667, 2303, 9707, 11, 1246, 646, 358, 7789, 498, 3351, 30, 151645], "prompt_tokens": 37, "raw_top1_top2": {"jittor": {"gap": 7.0625, "top1_id": 151667, "top2_id": 126472}, "native": {"gap": 7.078125, "top1_id": 151667, "top2_id": 126472}}, "text_equal": true, "tokens_equal": true}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r68-jittor-context-checkpoint-cap"></a>

### Jittor — r68 jittor context checkpoint cap

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Separate long-input probe,not execution of official source;does not replace Qwen1M workflow. Actual raw output is FP16 compute_logits before sampling,not FP32 orAttention intermediate. Actual run SHA retained.

Descriptive L2 audit (no numerical PASS threshold)

Official37-token chat orseparatelyidentified32769/40961-token supplementalinput asmodeindicates. Full Raw FP16 vocabulary atfirst generated position only. Actualcomplete input histories0..N-1 matched. Later Raw,Processed Logits,Logprobs,Attention intermediate andKVelementwiseoutputs NOT_COLLECTED. No131Kfulllength,1Mworkflow,quality,performance,bitwise orapprovedthreshold claim. Native actual source382f retained;current Jittor source7c50d only forR68 runs;oldR67 runs are not relabeled.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_generated_position_raw_logits (FP16 compute_logits return before sampling;stored float16;not FP32 Raw orFP16 Attention intermediate) | 0.0234375 | 0.005452722380849475 | 0.013671875 | 0.006400485799949748 | 0.13061211501389097 |

Discrete: {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [21806], "native_finish_reason": "length", "native_token_ids": [21806], "prompt_tokens": 40961, "raw_top1_top2": {"jittor": {"gap": 0.046875, "top1_id": 21806, "top2_id": 14582}, "native": {"gap": 0.046875, "top1_id": 21806, "top2_id": 14582}}, "text_equal": true, "tokens_equal": true}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r68-float32-current-source-regression"></a>

### Jittor — r68 float32 current source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary actual current-source same-dtype regression for PR44 default async-output and staged-transfer/block-table changes. Full original workflow and ownerexit0,zero fallback. FP32 original LLMEngine4 outputs orBF16 original Trace8+8 assertion. No new full-task numerical acceptance or rewriting of historical L2.


<a id="execution-r68-bfloat16-current-source-regression"></a>

### Jittor — r68 bfloat16 current source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary actual current-source same-dtype regression for PR44 default async-output and staged-transfer/block-table changes. Full original workflow and ownerexit0,zero fallback. FP32 original LLMEngine4 outputs orBF16 original Trace8+8 assertion. No new full-task numerical acceptance or rewriting of historical L2.


<a id="execution-r67-native-qwen1m-prerequisite"></a>

### PyTorch — r67 native qwen1m prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

BLOCKED modelprecondition:uncachedoriginalQwen2.5-7B-Instruct-1M underfrozenofflineenv. No modelconstruction/input/generation,no productFAILorL2sample. Publicmetadataand600kinputHTTP200;not an accessdenial. SeparateTP4GloopublicFrameworkblocker audited fromRL,not falsely attributedtothisrun.


<a id="execution-r67-jittor-qwen1m-prerequisite"></a>

### Jittor — r67 jittor qwen1m prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

BLOCKED modelprecondition:uncachedoriginalQwen2.5-7B-Instruct-1M underfrozenofflineenv. No modelconstruction/input/generation,no productFAILorL2sample. Publicmetadataand600kinputHTTP200;not an accessdenial. SeparateTP4GloopublicFrameworkblocker audited fromRL,not falsely attributedtothisrun.


<a id="execution-a-rl-native-tp4-diagnosis"></a>

### PyTorch — a rl native tp4 diagnosis

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

AgentAactualTP4diagnosis,independentlyreadandhashedbyB;not rerun. NativecompletesdummyandrealweightgenerationsandbothRPCs. JittorNCCLinitializes,butCPUgrouprequestedGlooisNCCLandoriginalnonNCCLassertionfailsbeforemodel;no finalfallback/modelCUDAclaim.


<a id="execution-a-rl-jittor-tp4-diagnosis"></a>

### Jittor — a rl jittor tp4 diagnosis

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

AgentAactualTP4diagnosis,independentlyreadandhashedbyB;not rerun. NativecompletesdummyandrealweightgenerationsandbothRPCs. JittorNCCLinitializes,butCPUgrouprequestedGlooisNCCLandoriginalnonNCCLassertionfailsbeforemodel;no finalfallback/modelCUDAclaim.


<a id="execution-r68-adapter-replay-runtime-contracts"></a>

### Jittor — r68 adapter replay runtime contracts

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Three actual Jittor tensor tests were incorrectly classified as Host in PR44. Moved only their file to Runtime; all test bytes/assertions unchanged and all three executed on real CUDA with public Framework,zero fallback,owner exit0. These are Adapter contracts,not official vLLM task evidence or additional Support PASS. Product runtime source7c50d is unchanged; tested local policy hash recorded separately.


<a id="execution-r69-native-opentelemetry"></a>

### PyTorch — r69 native opentelemetry

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Unmodified official dummy_client.py with the original OPT-125M checkpoint and exact Beam Search payload. Real OTLP/gRPC client and server exporters send to a standard local TraceService receiver. All three final sequences and each internal beam-request span are retained in hashed external artifacts. Real CUDA parameters and owner/EngineCore/client/collector exit 0; Jittor fallback 0. A common post-SIGINT EngineDead log is preserved separately from successful request execution. No Jaeger UI or clean performance benchmark claim.


<a id="execution-r69-jittor-opentelemetry"></a>

### Jittor — r69 jittor opentelemetry

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED.

Unmodified official dummy_client.py with the original OPT-125M checkpoint and exact Beam Search payload. Real OTLP/gRPC client and server exporters send to a standard local TraceService receiver. All three final sequences and each internal beam-request span are retained in hashed external artifacts. Real CUDA parameters and owner/EngineCore/client/collector exit 0; Jittor fallback 0. A common post-SIGINT EngineDead log is preserved separately from successful request execution. No Jaeger UI or clean performance benchmark claim.

Descriptive L2 audit (no numerical PASS threshold)

Same original OPT-125M checkpoint, FP32 TP1 eager TRITON_ATTN, physical GPU, original client prompt and Beam Search configuration. Full 50,272-element Raw output at the first beam prefill with identical five input tokens/positions only. Later Raw, Processed Logits, beam Logprobs and elementwise KV outputs NOT_COLLECTED. Standard OTLP/gRPC receiver retains original protobuf messages and each actual server request linked to the original client span. Jaeger UI/deployment, HTTP/protobuf transport, FastAPI automatic instrumentation and default compilation remain unverified. No latency performance or bitwise claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_beam_prefill_raw_logits (FP32 compute_logits return before sampling;stored float32) | 0.00033664703369140625 | 6.148974666992033e-05 | 0.0002009868621826172 | 7.733506796853688e-05 | 0.0003342339841160822 |

Discrete: {"choices": {"0": {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": [372, 343, 7, 697, 11, 6, 53, 24, 18, 45], "native_finish_reason": "length", "native_tokens": [372, 343, 7, 697, 11, 6, 53, 24, 18, 45], "text_equal": true, "tokens_equal": true}, "1": {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": [372, 343, 7, 697, 11, 6, 53, 24, 18, 67], "native_finish_reason": "length", "native_tokens": [372, 343, 7, 697, 11, 6, 53, 24, 18, 67], "text_equal": true, "tokens_equal": true}, "2": {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_tokens": [372, 343, 7, 697, 11, 6, 53, 24, 18, 10], "native_finish_reason": "length", "native_tokens": [372, 343, 7, 697, 11, 6, 53, 24, 18, 10], "text_equal": true, "tokens_equal": true}}, "generated_tokens_each_backend": {"jittor": 30, "native": 30}, "http_choices": 3, "raw_top1_top2": {"jittor": {"gap": 0.22619342803955078, "top1_id": 372, "top2_id": 343}, "native": {"gap": 0.22620582580566406, "top1_id": 372, "top2_id": 343}}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r71-native-prompt-offline"></a>

### PyTorch — r71 native prompt offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Independent B exact-candidate real CUDA pair of byte-preserved official offline source;declared Qwen substitute/FP16 eager only. API payload BF16 inputs and FP16 Raw outputs captured separately. All original and labeled supplemental outputs retained.


<a id="execution-r71-jittor-prompt-offline"></a>

### Jittor — r71 jittor prompt offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Independent B exact-candidate real CUDA pair of byte-preserved official offline source;declared Qwen substitute/FP16 eager only. API payload BF16 inputs and FP16 Raw outputs captured separately. All original and labeled supplemental outputs retained.

Descriptive L2 audit (no numerical PASS threshold)

All declared BF16 input embedding arrays and first scheduler-step full Raw FP16 arrays for each original offline generation call;later positions/Processed/Logprobs/KV NOT_COLLECTED. Online IDs from separate labeled deterministic supplemental requests. No numeric threshold or holdout.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| offline_0_raw (FP16 compute_logits return before sampling;stored float32) | 0.05859375 | 0.01090297560351128 | 0.033203125 | 0.013579229409507617 | 0.05792153422111113 |
| offline_1_raw (FP16 compute_logits return before sampling;stored float32) | 0.06640625 | 0.011931344481513043 | 0.0390625 | 0.015036422990859891 | 0.06744661504395756 |
| offline_input_embedding_0_0 (BF16 actual producer embedding;stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| offline_input_embedding_1_0 (BF16 actual producer embedding;stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| offline_input_embedding_1_1 (BF16 actual producer embedding;stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| offline_input_embedding_1_2 (BF16 actual producer embedding;stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"offline": [{"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [151667, 198, 32313, 11, 279, 1196, 4588, 911, 279, 6722, 315, 9625, 13, 6771, 752, 1191], "native_finish_reason": "length", "native_token_ids": [151667, 198, 32313, 11, 279, 1196, 4588, 911, 279, 6722, 315, 9625, 13, 6771, 752, 1191], "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [151667, 198, 32313, 11, 279, 1196, 374, 10161, 911, 279, 6722, 315, 9625, 13, 358, 1184], "native_finish_reason": "length", "native_token_ids": [151667, 198, 32313, 11, 279, 1196, 374, 10161, 911, 279, 6722, 315, 9625, 13, 358, 1184], "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [151667, 198, 32313, 11, 279, 1196, 374, 10161, 979, 279, 1899, 374, 279, 22032, 13, 358], "native_finish_reason": "length", "native_token_ids": [151667, 198, 32313, 11, 279, 1196, 374, 10161, 979, 279, 1899, 374, 279, 22032, 13, 358], "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [151667, 198, 32313, 11, 279, 1196, 374, 10161, 3425, 279, 17788, 374, 11243, 1091, 279, 7015], "native_finish_reason": "length", "native_token_ids": [151667, 198, 32313, 11, 279, 1196, 374, 10161, 3425, 279, 17788, 374, 11243, 1091, 279, 7015], "text_equal": true, "tokens_equal": true}]}
Nonfinite: {"offline_0_raw": {"jittor": 0, "native": 0}, "offline_1_raw": {"jittor": 0, "native": 0}, "offline_input_embedding_0_0": {"jittor": 0, "native": 0}, "offline_input_embedding_1_0": {"jittor": 0, "native": 0}, "offline_input_embedding_1_1": {"jittor": 0, "native": 0}, "offline_input_embedding_1_2": {"jittor": 0, "native": 0}}


<a id="execution-r71-native-prompt-online"></a>

### PyTorch — r71 native prompt online

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Independent B exact-candidate real CUDA pair of byte-preserved official online source;declared Qwen substitute/FP16 eager only. API payload BF16 inputs and FP16 Raw outputs captured separately. All original and labeled supplemental outputs retained.


<a id="execution-r71-jittor-prompt-online"></a>

### Jittor — r71 jittor prompt online

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Independent B exact-candidate real CUDA pair of byte-preserved official online source;declared Qwen substitute/FP16 eager only. API payload BF16 inputs and FP16 Raw outputs captured separately. All original and labeled supplemental outputs retained.

Descriptive L2 audit (no numerical PASS threshold)

All declared BF16 input embedding arrays and first scheduler-step full Raw FP16 arrays for each original online generation call;later positions/Processed/Logprobs/KV NOT_COLLECTED. Online IDs from separate labeled deterministic supplemental requests. No numeric threshold or holdout.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| online_chat_raw (FP16 compute_logits return before sampling;stored float32) | 0.05859375 | 0.01090297560351128 | 0.033203125 | 0.013579229409507617 | 0.05792153422111113 |
| online_completion_raw (FP16 compute_logits return before sampling;stored float32) | 0.05859375 | 0.01090297560351128 | 0.033203125 | 0.013579229409507617 | 0.05792153422111113 |
| online_input_embedding_0 (BF16 actual producer embedding;stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| online_input_embedding_1 (BF16 actual producer embedding;stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"online": [{"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [151667, 198, 32313, 11, 279, 1196], "native_finish_reason": "length", "native_token_ids": [151667, 198, 32313, 11, 279, 1196], "payload_sha256": "821cdf1ea52a692642a5c00e2c189c54ccb1979368fd9ca3addb59213b88828b", "text_equal": true, "token_id_scope": "separate supplemental deterministic requests", "tokens_equal": true}, {"first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_token_ids": [151667, 198, 32313, 11, 279, 1196], "native_finish_reason": "length", "native_token_ids": [151667, 198, 32313, 11, 279, 1196], "payload_sha256": "59b07339ae0c708ad1ad47af5e1b2e039fe70b9d79ca396d6a2ab00b4f422011", "text_equal": true, "token_id_scope": "separate supplemental deterministic requests", "tokens_equal": true}]}
Nonfinite: {"online_chat_raw": {"jittor": 0, "native": 0}, "online_completion_raw": {"jittor": 0, "native": 0}, "online_input_embedding_0": {"jittor": 0, "native": 0}, "online_input_embedding_1": {"jittor": 0, "native": 0}}


<a id="execution-r71-float32-current-source-regression"></a>

### Jittor — r71 float32 current source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary same-dtype exact-source startup/serialization boundary regression for new bootstrap and Msgpack wrapper;not new task acceptance or L2 survey. No holdout vectors collected.


<a id="execution-r71-bfloat16-current-source-regression"></a>

### Jittor — r71 bfloat16 current source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Necessary same-dtype exact-source startup/serialization boundary regression for new bootstrap and Msgpack wrapper;not new task acceptance or L2 survey. No holdout vectors collected.


<a id="execution-r70-native-prometheus-grafana"></a>

### PyTorch — r70 native prometheus grafana

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Complete documented monitoring workflow using actual standalone Prometheus/Grafana services,original dashboard and all27original panel expressions. Original vLLM serve/bench serve,4real ShareGPT requests and128generatedTokens. SameGPU FP32 Qwen configuration;realCUDA,allprocesses exit0,Jittor fallback0. READMEpermits nonDockerinstallation. No screenshot/manualGUI orperformanceclaim.


<a id="execution-r70-jittor-prometheus-grafana"></a>

### Jittor — r70 jittor prometheus grafana

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Complete documented monitoring workflow using actual standalone Prometheus/Grafana services,original dashboard and all27original panel expressions. Original vLLM serve/bench serve,4real ShareGPT requests and128generatedTokens. SameGPU FP32 Qwen configuration;realCUDA,allprocesses exit0,Jittor fallback0. READMEpermits nonDockerinstallation. No screenshot/manualGUI orperformanceclaim.

Descriptive L2 audit (no numerical PASS threshold)

Full original documented Prometheus/Grafana workflow on declared Qwen3-0.6B FP32 TP1 eager TRITON_ATTN sameGPU. Original ShareGPT records with bounded4-request official CLI load ;officialreadycheckdefault0,noinitialinferenceprobe. First actual request first-prefill fullRaw at identical input tokens/positions only. LaterRaw,Processed,Logprobs,KVbytes NOT_COLLECTED. Metric latencies are real observed values,not required equal or interpreted as clean performance results.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_bench_scored_request_prefill_raw_logits (FP32 compute_logits return before sampling;stored float32) | 0.0058345794677734375 | 0.0007796351025327738 | 0.002611714601516723 | 0.000989041911300016 | 0.022814927557827755 |

Discrete: {"full_sequence_matches": 4, "raw_top1_top2": {"jittor": [{"gap": 1.9977188110351562, "top1_id": 576, "top2_id": 2379}], "native": [{"gap": 1.9979267120361328, "top1_id": 576, "top2_id": 2379}]}, "requests": [{"first_divergence_1based": null, "jittor": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [40, 1079, 14589, 11, 714, 279, 2711, 3239, 3897, 374, 537, 3322, 1995, 311, 3060, 264, 10435, 13, 16503, 498, 4486, 3410, 803, 2266, 30, 1084, 1035, 387, 10950], "text": " to know what you are looking for. \n\nThis is a response to a user's query. The user is asking for help with a specific task, but the", "token_ids": [311, 1414, 1128, 498, 525, 3330, 369, 13, 4710, 1986, 374, 264, 2033, 311, 264, 1196, 594, 3239, 13, 576, 1196, 374, 10161, 369, 1492, 448, 264, 3151, 3383, 11, 714, 279]}, "native": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [40, 1079, 14589, 11, 714, 279, 2711, 3239, 3897, 374, 537, 3322, 1995, 311, 3060, 264, 10435, 13, 16503, 498, 4486, 3410, 803, 2266, 30, 1084, 1035, 387, 10950], "text": " to know what you are looking for. \n\nThis is a response to a user's query. The user is asking for help with a specific task, but the", "token_ids": [311, 1414, 1128, 498, 525, 3330, 369, 13, 4710, 1986, 374, 264, 2033, 311, 264, 1196, 594, 3239, 13, 576, 1196, 374, 10161, 369, 1492, 448, 264, 3151, 3383, 11, 714, 279]}, "request_index": 0, "role": "original_bench_scored_request", "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [785, 6203, 2562, 48481, 323, 608, 84, 11295, 81, 2200, 19316, 3161, 862, 10435, 24392, 96226, 79021, 57603, 13, 608, 84, 11295, 81, 2200, 19316, 18404, 279, 821, 389, 279, 5257, 9963, 5110, 5815, 448, 96226, 11, 1741, 438, 220, 16, 15, 16, 6673, 17542, 11860, 15262, 323, 220, 16, 16, 56745, 3424, 39815, 15262, 13, 576, 48481, 8388, 429, 1493, 9963, 5110, 525, 4363, 1483, 369, 1931, 12394, 23491, 323, 9329, 6240, 553, 96226, 13, 2379, 1083, 4263, 5110, 1075, 220, 16, 17, 20, 467, 35941, 15262, 323, 220, 16, 17, 20, 467, 35941, 17542, 11860, 15262, 11, 1398, 15486, 429, 807, 1231, 614, 1012, 738, 705, 29193, 311, 220, 16, 20, 16, 467, 35941, 11, 15262, 323, 220, 16, 20, 16, 467, 35941, 17542, 11860, 15262, 11, 323, 13581, 1483, 369, 5163, 3550, 369, 96226, 624, 6865, 1083, 6286, 220, 16, 19, 56745, 3424, 39815, 15262, 11, 892, 572, 31662, 304, 6156, 220, 17, 15, 17, 15, 714, 49582, 304, 6527, 220, 17, 15, 17, 17, 11, 1398, 15486, 429, 432, 572, 537, 1483, 1576, 279, 3343, 572, 5644, 553, 2441, 15262, 1573, 432, 572, 6088, 304, 6527, 220, 17, 15, 17, 17, 13, 2379, 1083, 4263, 5110, 1075, 220, 16, 21, 467, 1715, 9441, 17542, 11860, 15262, 323, 220, 16, 24, 15, 28415, 19522, 17542, 11860, 15262, 892, 1033, 9963, 5110, 369, 5888, 304, 93228, 11, 7284, 323, 279, 6203, 8388, 429, 1493, 5888, 1033, 4363, 1483, 369, 20161, 10415, 476, 1008, 2477, 64013, 5435, 9895, 624, 6865, 1083, 4263, 279, 220, 16, 969, 10842, 15262, 11, 220, 16, 40211, 23337, 26870, 15262, 11, 220, 16, 38, 8485, 67243, 15262, 11, 220, 16, 38, 8485, 15262, 11, 220, 16, 80120, 17542, 11860, 15262, 11, 892, 279, 6203, 8388, 429, 1493, 5110, 525, 4363, 1483, 369, 2477, 74795, 12394, 2562, 65624, 315, 96226, 79021, 57603, 624, 80486, 11, 807, 6286, 220, 17, 18, 16, 22, 19, 7856, 220, 19, 16, 784, 26773, 15262, 11, 892, 374, 264, 9963, 2813, 369, 264, 3343, 429, 374, 949, 315, 279, 41509, 23198, 64303, 10140, 11, 264, 36000, 12481, 448, 15223, 1419, 19837, 323, 10441, 9833, 323, 279, 6203, 8388, 429, 419, 3343, 1231, 387, 1483, 369, 45944, 323, 16517, 9895, 553, 96226, 79021, 57603, 624, 27489, 11, 279, 10435, 1948, 608, 84, 11295, 81, 2200, 19316, 323, 279, 6203, 2562, 48481, 5707, 458, 304, 30310, 6358, 315, 279, 5257, 9963, 5110, 5815, 448, 96226, 79021, 57603, 323, 862, 4650, 9895, 323, 5711, 13], "text": " The expert business investigator presents the data and highlights the different holding companies and their associated purposes, which are likely to be used for real estate purchases and asset management,", "token_ids": [576, 6203, 2562, 48481, 18404, 279, 821, 323, 21314, 279, 2155, 9963, 5110, 323, 862, 5815, 9895, 11, 892, 525, 4363, 311, 387, 1483, 369, 1931, 12394, 23491, 323, 9329, 6240, 11]}, "native": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [785, 6203, 2562, 48481, 323, 608, 84, 11295, 81, 2200, 19316, 3161, 862, 10435, 24392, 96226, 79021, 57603, 13, 608, 84, 11295, 81, 2200, 19316, 18404, 279, 821, 389, 279, 5257, 9963, 5110, 5815, 448, 96226, 11, 1741, 438, 220, 16, 15, 16, 6673, 17542, 11860, 15262, 323, 220, 16, 16, 56745, 3424, 39815, 15262, 13, 576, 48481, 8388, 429, 1493, 9963, 5110, 525, 4363, 1483, 369, 1931, 12394, 23491, 323, 9329, 6240, 553, 96226, 13, 2379, 1083, 4263, 5110, 1075, 220, 16, 17, 20, 467, 35941, 15262, 323, 220, 16, 17, 20, 467, 35941, 17542, 11860, 15262, 11, 1398, 15486, 429, 807, 1231, 614, 1012, 738, 705, 29193, 311, 220, 16, 20, 16, 467, 35941, 11, 15262, 323, 220, 16, 20, 16, 467, 35941, 17542, 11860, 15262, 11, 323, 13581, 1483, 369, 5163, 3550, 369, 96226, 624, 6865, 1083, 6286, 220, 16, 19, 56745, 3424, 39815, 15262, 11, 892, 572, 31662, 304, 6156, 220, 17, 15, 17, 15, 714, 49582, 304, 6527, 220, 17, 15, 17, 17, 11, 1398, 15486, 429, 432, 572, 537, 1483, 1576, 279, 3343, 572, 5644, 553, 2441, 15262, 1573, 432, 572, 6088, 304, 6527, 220, 17, 15, 17, 17, 13, 2379, 1083, 4263, 5110, 1075, 220, 16, 21, 467, 1715, 9441, 17542, 11860, 15262, 323, 220, 16, 24, 15, 28415, 19522, 17542, 11860, 15262, 892, 1033, 9963, 5110, 369, 5888, 304, 93228, 11, 7284, 323, 279, 6203, 8388, 429, 1493, 5888, 1033, 4363, 1483, 369, 20161, 10415, 476, 1008, 2477, 64013, 5435, 9895, 624, 6865, 1083, 4263, 279, 220, 16, 969, 10842, 15262, 11, 220, 16, 40211, 23337, 26870, 15262, 11, 220, 16, 38, 8485, 67243, 15262, 11, 220, 16, 38, 8485, 15262, 11, 220, 16, 80120, 17542, 11860, 15262, 11, 892, 279, 6203, 8388, 429, 1493, 5110, 525, 4363, 1483, 369, 2477, 74795, 12394, 2562, 65624, 315, 96226, 79021, 57603, 624, 80486, 11, 807, 6286, 220, 17, 18, 16, 22, 19, 7856, 220, 19, 16, 784, 26773, 15262, 11, 892, 374, 264, 9963, 2813, 369, 264, 3343, 429, 374, 949, 315, 279, 41509, 23198, 64303, 10140, 11, 264, 36000, 12481, 448, 15223, 1419, 19837, 323, 10441, 9833, 323, 279, 6203, 8388, 429, 419, 3343, 1231, 387, 1483, 369, 45944, 323, 16517, 9895, 553, 96226, 79021, 57603, 624, 27489, 11, 279, 10435, 1948, 608, 84, 11295, 81, 2200, 19316, 323, 279, 6203, 2562, 48481, 5707, 458, 304, 30310, 6358, 315, 279, 5257, 9963, 5110, 5815, 448, 96226, 79021, 57603, 323, 862, 4650, 9895, 323, 5711, 13], "text": " The expert business investigator presents the data and highlights the different holding companies and their associated purposes, which are likely to be used for real estate purchases and asset management,", "token_ids": [576, 6203, 2562, 48481, 18404, 279, 821, 323, 21314, 279, 2155, 9963, 5110, 323, 862, 5815, 9895, 11, 892, 525, 4363, 311, 387, 1483, 369, 1931, 12394, 23491, 323, 9329, 6240, 11]}, "request_index": 1, "role": "original_bench_scored_request", "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [4814, 498, 2884, 264, 44780, 1849, 4428, 389, 1246, 5943, 2011, 1521, 30, 358, 1184, 264, 10916, 23251, 389, 1246, 432, 1265, 975, 11, 4518, 315, 1910, 3550, 582, 990, 279, 13954, 4647, 330, 55769, 1, 1380, 3847, 646, 633, 803, 20141, 369, 1449, 220, 18, 4780, 807, 6934, 13], "text": " Also, the system should be able to handle multiple users and be scalable. Let me know if you can help with that.\n**Answer**\n**Answer:**\n", "token_ids": [7281, 11, 279, 1849, 1265, 387, 2952, 311, 3705, 5248, 3847, 323, 387, 68211, 13, 6771, 752, 1414, 421, 498, 646, 1492, 448, 429, 624, 334, 16141, 1019, 334, 16141, 25, 1019]}, "native": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [4814, 498, 2884, 264, 44780, 1849, 4428, 389, 1246, 5943, 2011, 1521, 30, 358, 1184, 264, 10916, 23251, 389, 1246, 432, 1265, 975, 11, 4518, 315, 1910, 3550, 582, 990, 279, 13954, 4647, 330, 55769, 1, 1380, 3847, 646, 633, 803, 20141, 369, 1449, 220, 18, 4780, 807, 6934, 13], "text": " Also, the system should be able to handle multiple users and be scalable. Let me know if you can help with that.\n**Answer**\n**Answer:**\n", "token_ids": [7281, 11, 279, 1849, 1265, 387, 2952, 311, 3705, 5248, 3847, 323, 387, 68211, 13, 6771, 752, 1414, 421, 498, 646, 1492, 448, 429, 624, 334, 16141, 1019, 334, 16141, 25, 1019]}, "request_index": 2, "role": "original_bench_scored_request", "text_equal": true, "tokens_equal": true}, {"first_divergence_1based": null, "jittor": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [38164, 34878, 34878, 67084, 603], "text": " (PEEK) is a polymer that is used in various applications, including aerospace, automotive, and consumer electronics. PEEK is a polymer that is used in", "token_ids": [320, 1740, 71133, 8, 374, 264, 46293, 429, 374, 1483, 304, 5257, 8357, 11, 2670, 77064, 11, 39408, 11, 323, 11502, 30491, 13, 393, 32262, 374, 264, 46293, 429, 374, 1483, 304]}, "native": {"events": 32, "finish_reason": "length", "finished": true, "prompt_token_ids": [38164, 34878, 34878, 67084, 603], "text": " (PEEK) is a polymer that is used in various applications, including aerospace, automotive, and consumer electronics. PEEK is a polymer that is used in", "token_ids": [320, 1740, 71133, 8, 374, 264, 46293, 429, 374, 1483, 304, 5257, 8357, 11, 2670, 77064, 11, 39408, 11, 323, 11502, 30491, 13, 393, 32262, 374, 264, 46293, 429, 374, 1483, 304]}, "request_index": 3, "role": "original_bench_scored_request", "text_equal": true, "tokens_equal": true}], "text_matches": 4, "total": 4}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r73-native-chatbot-legacy"></a>

### PyTorch — r73 native chatbot legacy

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original build_demo/http_bot, real Gradio queue HTTP API, two independent original stream=True/max_tokens=128 inputs. This source has no conversation history feature. Actual original SamplingParams temperature=1.0 is retained. Model parameters execute on actual CUDA. Normal server/EngineCore/UI/client exits and zero Jittor fallback verified. UI HTTP clients use a common independent Python environment, not the Jittor model frontend.


<a id="execution-r73-jittor-chatbot-legacy"></a>

### Jittor — r73 jittor chatbot legacy

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED.

Original build_demo/http_bot, real Gradio queue HTTP API, two independent original stream=True/max_tokens=128 inputs. This source has no conversation history feature. Actual original SamplingParams temperature=1.0 is retained. Model parameters execute on actual CUDA. Normal server/EngineCore/UI/client exits and zero Jittor fallback verified. UI HTTP clients use a common independent Python environment, not the Jittor model frontend.

Descriptive L2 audit (no numerical PASS threshold)

Complete selected gradio_webserver.py workflow. Full first-prefill Raw FP32 at matched actual input tokens/positions for legacy_turn1, legacy_turn2. Later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED. Original build_demo/http_bot, real Gradio queue HTTP API, two independent original stream=True/max_tokens=128 inputs. This source has no conversation history feature. Actual original SamplingParams temperature=1.0 is retained.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| legacy_turn1 (FP32 compute_logits return before sampling;stored float32) | 0.007893681526184082 | 0.0013732958703376189 | 0.004559516906738281 | 0.0017255159034619523 | 0.023425383295298047 |
| legacy_turn2 (FP32 compute_logits return before sampling;stored float32) | 0.0049440860748291016 | 0.0007349025013473312 | 0.0024450957775115946 | 0.0009307699784416042 | 0.01851613504357201 |

Discrete: {"requests": [{"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_text": " Paris, and the capital of Belgium is Brussels. Which would be the final answer: France if Belgium is __________, and Belgium has Brussels as its capital. \nA.  political option \nB.  political option  think process\n\nOkay, let's try to figure out this question. So the question is about the capitals of France and Belgium, and then it asks which would be the final answer, saying that if Belgium is __________ and has Brussels as its capital, then what would be the final answer. The options are given as A. political option and B. option? Wait, maybe the options aren't listed here,", "jittor_token_ids": [12095, 11, 323, 279, 6722, 315, 32961, 374, 37169, 13, 15920, 1035, 387, 279, 1590, 4226, 25, 9625, 421, 32961, 374, 1304, 3979, 11, 323, 32961, 702, 37169, 438, 1181, 6722, 13, 715, 32, 13, 220, 4948, 2999, 715, 33, 13, 220, 4948, 2999, 220, 1744, 1882, 271, 32313, 11, 1077, 594, 1430, 311, 7071, 700, 419, 3405, 13, 2055, 279, 3405, 374, 911, 279, 92999, 315, 9625, 323, 32961, 11, 323, 1221, 432, 17064, 892, 1035, 387, 279, 1590, 4226, 11, 5488, 429, 421, 32961, 374, 1304, 3979, 323, 702, 37169, 438, 1181, 6722, 11, 1221, 1128, 1035, 387, 279, 1590, 4226, 13, 576, 2606, 525, 2661, 438, 362, 13, 4948, 2999, 323, 425, 13, 2999, 30, 13824, 11, 7196, 279, 2606, 7629, 944, 10007, 1588, 11], "native_finish_reason": "length", "native_text": " Paris, and the capital of Belgium is Brussels. Which would be the final answer: France if Belgium is __________, and Belgium has Brussels as its capital. \nA.  political option \nB.  political option  think process\n\nOkay, let's try to figure out this question. So the question is about the capitals of France and Belgium, and then it asks which would be the final answer, saying that if Belgium is __________ and has Brussels as its capital, then what would be the final answer. The options are given as A. political option and B. option? Wait, maybe the options aren't listed here,", "native_token_ids": [12095, 11, 323, 279, 6722, 315, 32961, 374, 37169, 13, 15920, 1035, 387, 279, 1590, 4226, 25, 9625, 421, 32961, 374, 1304, 3979, 11, 323, 32961, 702, 37169, 438, 1181, 6722, 13, 715, 32, 13, 220, 4948, 2999, 715, 33, 13, 220, 4948, 2999, 220, 1744, 1882, 271, 32313, 11, 1077, 594, 1430, 311, 7071, 700, 419, 3405, 13, 2055, 279, 3405, 374, 911, 279, 92999, 315, 9625, 323, 32961, 11, 323, 1221, 432, 17064, 892, 1035, 387, 279, 1590, 4226, 11, 5488, 429, 421, 32961, 374, 1304, 3979, 323, 702, 37169, 438, 1181, 6722, 11, 1221, 1128, 1035, 387, 279, 1590, 4226, 13, 576, 2606, 525, 2661, 438, 362, 13, 4948, 2999, 323, 425, 13, 2999, 30, 13824, 11, 7196, 279, 2606, 7629, 944, 10007, 1588, 11], "phase": "legacy_turn1", "raw_top1_top2": {"jittor": {"gap": 3.173948287963867, "top1_id": 12095, "top2_id": 7407}, "native": {"gap": 3.173849105834961, "top1_id": 12095, "top2_id": 7407}}, "text_equal": true, "tokens_equal": true}, {"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "length", "jittor_text": " made during the first request.\n\nThen, the user completes the first request with manipulating the gesture during the request.\n\nThe user completes the first request with a complete sentence.\n\nThen, during the second request the user makes a control table from the first request.\n\nThen, during the third request the user narrates the content to the assistant.\n\n### Dialogue:\n[Examples are provided as input, not as apostrophes or other markings.]\nNow, after the first request completes, the user will say [explain variable] or [explain array] or [explain object] or [explain class] or [explain function] or [explain structure].\n\n", "jittor_token_ids": [1865, 2337, 279, 1156, 1681, 382, 12209, 11, 279, 1196, 44595, 279, 1156, 1681, 448, 62514, 279, 30157, 2337, 279, 1681, 382, 785, 1196, 44595, 279, 1156, 1681, 448, 264, 4583, 11652, 382, 12209, 11, 2337, 279, 2086, 1681, 279, 1196, 3643, 264, 2524, 1965, 504, 279, 1156, 1681, 382, 12209, 11, 2337, 279, 4843, 1681, 279, 1196, 13408, 973, 279, 2213, 311, 279, 17847, 382, 14374, 69489, 510, 58, 40381, 525, 3897, 438, 1946, 11, 537, 438, 38471, 21990, 288, 476, 1008, 64072, 13, 921, 7039, 11, 1283, 279, 1156, 1681, 44595, 11, 279, 1196, 686, 1977, 508, 327, 20772, 3890, 60, 476, 508, 94344, 1334, 60, 476, 508, 94344, 1633, 60, 476, 508, 94344, 536, 60, 476, 508, 94344, 729, 60, 476, 508, 94344, 5944, 29562], "native_finish_reason": "length", "native_text": " made during the first request.\n\nThen, the user completes the first request with manipulating the gesture during the request.\n\nThe user completes the first request with a complete sentence.\n\nThen, during the second request the user makes a control table from the first request.\n\nThen, during the third request the user narrates the content to the assistant.\n\n### Dialogue:\n[Examples are provided as input, not as apostrophes or other markings.]\nNow, after the first request completes, the user will say [explain variable] or [explain array] or [explain object] or [explain class] or [explain function] or [explain structure].\n\n", "native_token_ids": [1865, 2337, 279, 1156, 1681, 382, 12209, 11, 279, 1196, 44595, 279, 1156, 1681, 448, 62514, 279, 30157, 2337, 279, 1681, 382, 785, 1196, 44595, 279, 1156, 1681, 448, 264, 4583, 11652, 382, 12209, 11, 2337, 279, 2086, 1681, 279, 1196, 3643, 264, 2524, 1965, 504, 279, 1156, 1681, 382, 12209, 11, 2337, 279, 4843, 1681, 279, 1196, 13408, 973, 279, 2213, 311, 279, 17847, 382, 14374, 69489, 510, 58, 40381, 525, 3897, 438, 1946, 11, 537, 438, 38471, 21990, 288, 476, 1008, 64072, 13, 921, 7039, 11, 1283, 279, 1156, 1681, 44595, 11, 279, 1196, 686, 1977, 508, 327, 20772, 3890, 60, 476, 508, 94344, 1334, 60, 476, 508, 94344, 1633, 60, 476, 508, 94344, 536, 60, 476, 508, 94344, 729, 60, 476, 508, 94344, 5944, 29562], "phase": "legacy_turn2", "raw_top1_top2": {"jittor": {"gap": 0.7725305557250977, "top1_id": 2661, "top2_id": 264}, "native": {"gap": 0.7750062942504883, "top1_id": 2661, "top2_id": 264}}, "text_equal": true, "tokens_equal": true}], "summary": {"full_text_matches": 2, "full_token_matches": 2, "generated_tokens_each_backend": {"jittor": 256, "native": 256}, "requests": 2}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r73-native-chatbot-chat"></a>

### PyTorch — r73 native chatbot chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original parse_args/build_gradio_interface/predict, real Gradio queue HTTP API and one persistent client session. CLI-selected temperature 0 and default empty stop IDs. Two turns forward actual system/user/assistant/user history. Model parameters execute on actual CUDA. Normal server/EngineCore/UI/client exits and zero Jittor fallback verified. UI HTTP clients use a common independent Python environment, not the Jittor model frontend.


<a id="execution-r73-jittor-chatbot-chat"></a>

### Jittor — r73 jittor chatbot chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED.

Original parse_args/build_gradio_interface/predict, real Gradio queue HTTP API and one persistent client session. CLI-selected temperature 0 and default empty stop IDs. Two turns forward actual system/user/assistant/user history. Model parameters execute on actual CUDA. Normal server/EngineCore/UI/client exits and zero Jittor fallback verified. UI HTTP clients use a common independent Python environment, not the Jittor model frontend.

Descriptive L2 audit (no numerical PASS threshold)

Complete selected gradio_openai_chatbot_webserver.py workflow. Full first-prefill Raw FP32 at matched actual input tokens/positions for chat_turn1, chat_turn2. Later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED. Original parse_args/build_gradio_interface/predict, real Gradio queue HTTP API and one persistent client session. CLI-selected temperature 0 and default empty stop IDs. Two turns forward actual system/user/assistant/user history.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| chat_turn1 (FP32 compute_logits return before sampling;stored float32) | 0.009328365325927734 | 0.0016084771241252048 | 0.005224972963333126 | 0.002015239382975655 | 0.02324897639199019 |
| chat_turn2 (FP32 compute_logits return before sampling;stored float32) | 0.013010025024414062 | 0.0016680251531848815 | 0.005725061893463133 | 0.0021206449045996006 | 0.0310770762129795 |

Discrete: {"requests": [{"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_text": "Hello, Alice! How can I assist you today?", "jittor_token_ids": [9707, 11, 29405, 0, 2585, 646, 358, 7789, 498, 3351, 30, 151645], "native_finish_reason": "stop", "native_text": "Hello, Alice! How can I assist you today?", "native_token_ids": [9707, 11, 29405, 0, 2585, 646, 358, 7789, 498, 3351, 30, 151645], "phase": "chat_turn1", "raw_top1_top2": {"jittor": {"gap": 1.4944801330566406, "top1_id": 9707, "top2_id": 13048}, "native": {"gap": 1.4940299987792969, "top1_id": 9707, "top2_id": 13048}}, "text_equal": true, "tokens_equal": true}, {"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_text": "Alice.", "jittor_token_ids": [61686, 13, 151645], "native_finish_reason": "stop", "native_text": "Alice.", "native_token_ids": [61686, 13, 151645], "phase": "chat_turn2", "raw_top1_top2": {"jittor": {"gap": 4.267826080322266, "top1_id": 61686, "top2_id": 5050}, "native": {"gap": 4.267423629760742, "top1_id": 61686, "top2_id": 5050}}, "text_equal": true, "tokens_equal": true}], "summary": {"full_text_matches": 2, "full_token_matches": 2, "generated_tokens_each_backend": {"jittor": 15, "native": 15}, "requests": 2}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r73-native-chatbot-streamlit"></a>

### PyTorch — r73 native chatbot streamlit

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original streamlit run HTTP service plus the official public AppTest executing the unchanged file with live model HTTP calls. Automatic model/reasoning probe, two streaming turns, New Session, switch back and API URL rerun. HTTP service and AppTest are distinct actual sessions, not a claimed browser connection. Model parameters execute on actual CUDA. Normal server/EngineCore/UI/client exits and zero Jittor fallback verified. UI HTTP clients use a common independent Python environment, not the Jittor model frontend.


<a id="execution-r73-jittor-chatbot-streamlit"></a>

### Jittor — r73 jittor chatbot streamlit

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED.

Original streamlit run HTTP service plus the official public AppTest executing the unchanged file with live model HTTP calls. Automatic model/reasoning probe, two streaming turns, New Session, switch back and API URL rerun. HTTP service and AppTest are distinct actual sessions, not a claimed browser connection. Model parameters execute on actual CUDA. Normal server/EngineCore/UI/client exits and zero Jittor fallback verified. UI HTTP clients use a common independent Python environment, not the Jittor model frontend.

Descriptive L2 audit (no numerical PASS threshold)

Complete selected streamlit_openai_chatbot_webserver.py workflow. Full first-prefill Raw FP32 at matched actual input tokens/positions for streamlit_initial_probe, streamlit_turn1, streamlit_turn2. Later Raw, Processed Logits, Logprobs and KV bytes NOT_COLLECTED. Original streamlit run HTTP service plus the official public AppTest executing the unchanged file with live model HTTP calls. Automatic model/reasoning probe, two streaming turns, New Session, switch back and API URL rerun. HTTP service and AppTest are distinct actual sessions, not a claimed browser connection.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| streamlit_initial_probe (FP32 compute_logits return before sampling;stored float32) | 0.01036691665649414 | 0.001708587376023631 | 0.005631962418556206 | 0.0021554772302261266 | 0.025534910510687885 |
| streamlit_turn1 (FP32 compute_logits return before sampling;stored float32) | 0.014719009399414062 | 0.0020754131804157218 | 0.006854212284088133 | 0.0026034317714668746 | 0.03329169679075986 |
| streamlit_turn2 (FP32 compute_logits return before sampling;stored float32) | 0.014429092407226562 | 0.0020539043772430767 | 0.00697214603424072 | 0.0026112552398156502 | 0.03581929274350794 |

Discrete: {"requests": [{"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_text": "Hello! How can I assist you today?", "jittor_token_ids": [9707, 0, 2585, 646, 358, 7789, 498, 3351, 30, 151645], "native_finish_reason": "stop", "native_text": "Hello! How can I assist you today?", "native_token_ids": [9707, 0, 2585, 646, 358, 7789, 498, 3351, 30, 151645], "phase": "streamlit_initial_probe", "raw_top1_top2": {"jittor": {"gap": 2.2032737731933594, "top1_id": 9707, "top2_id": 13048}, "native": {"gap": 2.2000732421875, "top1_id": 9707, "top2_id": 13048}}, "text_equal": true, "tokens_equal": true}, {"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_text": "My favorite color is cobalt.", "jittor_token_ids": [5050, 6930, 1894, 374, 33828, 3145, 13, 151645], "native_finish_reason": "stop", "native_text": "My favorite color is cobalt.", "native_token_ids": [5050, 6930, 1894, 374, 33828, 3145, 13, 151645], "phase": "streamlit_turn1", "raw_top1_top2": {"jittor": {"gap": 2.125886917114258, "top1_id": 5050, "top2_id": 40}, "native": {"gap": 2.1287269592285156, "top1_id": 5050, "top2_id": 40}}, "text_equal": true, "tokens_equal": true}, {"actual_input_history_matches": true, "first_divergence_1based": null, "jittor_finish_reason": "stop", "jittor_text": "cobalt", "jittor_token_ids": [85556, 3145, 151645], "native_finish_reason": "stop", "native_text": "cobalt", "native_token_ids": [85556, 3145, 151645], "phase": "streamlit_turn2", "raw_top1_top2": {"jittor": {"gap": 6.789466857910156, "top1_id": 85556, "top2_id": 1015}, "native": {"gap": 6.787315368652344, "top1_id": 85556, "top2_id": 1015}}, "text_equal": true, "tokens_equal": true}], "summary": {"full_text_matches": 3, "full_token_matches": 3, "generated_tokens_each_backend": {"jittor": 21, "native": 21}, "requests": 3}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r75-native-tensorize-serialize"></a>

### PyTorch — r75 native tensorize serialize

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual Qwen3 FP32 CUDA official serialize. Native saves successfully; Jittor exits1 in Tensorizer queue sentinel Tensor/None comparison. A preallocated .tensors file is not a valid completed checkpoint. No restore or generated-output claim.


<a id="execution-r75-jittor-tensorize-serialize"></a>

### Jittor — r75 jittor tensorize serialize

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Actual Qwen3 FP32 CUDA official serialize. Native saves successfully; Jittor exits1 in Tensorizer queue sentinel Tensor/None comparison. A preallocated .tensors file is not a valid completed checkpoint. No restore or generated-output claim.


<a id="execution-r76-native-classification-offline"></a>

### PyTorch — r76 native classification offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual trained TinyBERT FP32 pooling model parameters on CUDA. Native original four probability outputs complete with exit0; Jittor engine warmup fails before requests at Adapter zero-KV indexing, owner/EngineCoreexit1. No Jittor numerical completion claim.


<a id="execution-r76-jittor-classification-offline"></a>

### Jittor — r76 jittor classification offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Actual trained TinyBERT FP32 pooling model parameters on CUDA. Native original four probability outputs complete with exit0; Jittor engine warmup fails before requests at Adapter zero-KV indexing, owner/EngineCoreexit1. No Jittor numerical completion claim.


<a id="execution-r77-jittor-whisper-service-prerequisite"></a>

### Jittor — r77 jittor whisper service prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

139 Whisper parameters actually on CUDA FP32,fallback0atmodel_load. Encoder profiling fails at unbatched Conv1d. This is not a successful audio request or completed client execution.


<a id="execution-r77-native-speech-transcription"></a>

### PyTorch — r77 native speech transcription

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Unmodified original client main with both sync/stream audio requests on real Native CUDA Whisper. One shared model server,two distinct official client executions. Translation stream length cap retained;noqualityclaim.


<a id="execution-r77-native-speech-translation"></a>

### PyTorch — r77 native speech translation

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Unmodified original client main with both sync/stream audio requests on real Native CUDA Whisper. One shared model server,two distinct official client executions. Translation stream length cap retained;noqualityclaim.


<a id="execution-r85-native-rag-langchain"></a>

### PyTorch — r85 native rag langchain

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Both unchanged official modes run against actual Native CUDA Qwen embedding/generation services; actual Milvus persisted counts and retrieved context verified. Not a quality benchmark.


<a id="execution-r85-native-rag-llamaindex"></a>

### PyTorch — r85 native rag llamaindex

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Both unchanged official modes run against actual Native CUDA Qwen embedding/generation services; actual Milvus persisted counts and retrieved context verified. Not a quality benchmark.


<a id="execution-r85-jittor-rag-embedding-prerequisite"></a>

### Jittor — r85 jittor rag embedding prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

GPU selected, but converted embedding model was not constructed; no successful model placement or request execution claimed.


<a id="execution-r86-float32-replay-off-source-regression"></a>

### Jittor — r86 float32 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r86-float16-replay-off-source-regression"></a>

### Jittor — r86 float16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r86-bfloat16-replay-off-source-regression"></a>

### Jittor — r86 bfloat16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r86-native-ray-batch-api-prerequisite"></a>

### PyTorch — r86 native ray batch api prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

One local Ray GPU resource admitted; no actual model placement or forward execution verified. Jittor NOT_RUN; no L2 arrays.


<a id="execution-r87-native-sequence-reward-offline"></a>

### PyTorch — r87 native sequence reward offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r87-native-sequence-reward-online"></a>

### PyTorch — r87 native sequence reward online

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r87-jittor-sequence-reward-offline"></a>

### Jittor — r87 jittor sequence reward offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Real CUDA selected and EngineCore initialization attempted, but model construction did not complete; not a successful device-executed request.


<a id="execution-r89-native-ner-offline"></a>

### PyTorch — r89 native ner offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r89-native-ner-online"></a>

### PyTorch — r89 native ner online

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r89-jittor-ner-offline-prerequisite"></a>

### Jittor — r89 jittor ner offline prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

GPU selected and real CUDA initialization/model loading logged,but parameter-placement metadata RPC was not reached;do not claim a verified successful model request.


<a id="execution-r91-grafana-native-metric-snapshot"></a>

### PyTorch — r91 grafana native metric snapshot

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Host-only Grafana/Prometheus protocol; historical CUDA metric snapshots; cpu.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Protocol validation against copied genuine historical Native/Jittor TSDB; zero new CUDA inference samples, no current-source model placement claim. UI-import-equivalent API wrapper, dashboard IDs reset only; queries unchanged. Root README raw JSON POST returns HTTP400 and is retained, not silently counted as success.


<a id="execution-r91-grafana-jittor-metric-snapshot"></a>

### Jittor — r91 grafana jittor metric snapshot

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Host-only Grafana/Prometheus protocol; historical CUDA metric snapshots; cpu.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Protocol validation against copied genuine historical Native/Jittor TSDB; zero new CUDA inference samples, no current-source model placement claim. UI-import-equivalent API wrapper, dashboard IDs reset only; queries unchanged. Root README raw JSON POST returns HTTP400 and is retained, not silently counted as success.


<a id="execution-r74-perses-original-import-prerequisite"></a>

### PyTorch — r74 perses original import prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 4 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Host-only Perses/percli 0.55.1; cpu.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Native monitoring file/tool format prerequisite. No Jittor or CUDA model execution and no Adapter product-failure attribution.


<a id="execution-r90-native-candidate-rag-langchain"></a>

### PyTorch — r90 native candidate rag langchain

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Actual independent B Native CUDA control on exact unmerged PR68 source;not latest-main execution or paired L2 by itself. Both original CLI modes preserved,interactive two questions then quit.


<a id="execution-r90-native-candidate-rag-llamaindex"></a>

### PyTorch — r90 native candidate rag llamaindex

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Actual independent B Native CUDA control on exact unmerged PR68 source;not latest-main execution or paired L2 by itself. Both original CLI modes preserved,interactive two questions then quit.


<a id="execution-r90-jittor-candidate-rag-core-sigsegv"></a>

### Jittor — r90 jittor candidate rag core sigsegv

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Genuine official RAG first embedding request runtime failure on unmerged PR68 candidate,not an environment import failure. Actual CUDA before request verified. API parent0 cannot override real Core-11. No crash rerun or input reduction performed.


<a id="execution-r93-native-scale-out-text"></a>

### PyTorch — r93 native scale out text

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r93-jittor-scale-out-text"></a>

### Jittor — r93 jittor scale out text

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Descriptive full vocab at first generation step only,matching original user input;model float32. Later Raw/ProcessedLogits/Logprobs/KV and multimodal encoder intermediates NOT_COLLECTED;no threshold or bitwise verdict.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_step_raw_logits (FP32 compute_logits return before sampling;stored float32) | 0.013469219207763672 | 0.002761805678969649 | 0.008032268285751338 | 0.00335669595227817 | 0.02732343584587953 |

Discrete: {"finish_reason": {"jittor": "stop", "native": "stop"}, "first_divergence_1based": null, "full_tokens_equal": true, "generated_tokens_each_backend": 16, "jittor_text": "The European Union (EU) consists of **27 member states**.&lt;/im_end/>", "jittor_tokens": [785, 7513, 9145, 320, 38807, 8, 17167, 315, 3070, 17, 22, 4462, 5302, 334, 13, 151645], "native_text": "The European Union (EU) consists of **27 member states**.&lt;/im_end/>", "native_tokens": [785, 7513, 9145, 320, 38807, 8, 17167, 315, 3070, 17, 22, 4462, 5302, 334, 13, 151645], "text_equal": true, "top1_top2": {"jittor": {"gap": 2.243377685546875, "top1": 785, "top2": 3862}, "native": {"gap": 2.2459239959716797, "top1": 785, "top2": 3862}}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r93-native-scale-out-mm"></a>

### PyTorch — r93 native scale out mm

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r93-jittor-scale-out-mm-prerequisite"></a>

### Jittor — r93 jittor scale out mm prerequisite

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-r94-float32-replay-off-source-regression"></a>

### Jittor — r94 float32 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r94-float16-replay-off-source-regression"></a>

### Jittor — r94 float16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r94-bfloat16-replay-off-source-regression"></a>

### Jittor — r94 bfloat16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r94-native-scale-out-mm"></a>

### PyTorch — r94 native scale out mm

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r94-jittor-scale-out-mm"></a>

### Jittor — r94 jittor scale out mm

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Complete first-generation-step vocab only,matching original prompt/image and model positions. Returned Raw is bfloat16,stored float32. Later Raw,ProcessedLogits,Logprobs,vision intermediate full tensors and KV bytes NOT_COLLECTED. No numeric-threshold or bitwise verdict.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_step_raw_logits (Model bfloat16;compute_logits returns bfloat16 before sampling;stored float32) | 0.59375 | 0.1432270074801452 | 0.375 | 0.16970814216095134 | 1.515728828096774 |

Discrete: {"finish_reason": {"jittor": "stop", "native": "stop"}, "first_divergence_1based": null, "full_tokens_equal": true, "jittor_text": " red", "jittor_tokens": [2518, 151645], "native_text": " red", "native_tokens": [2518, 151645], "text_equal": true, "top1_top2": {"jittor": {"gap": 4.0, "top1": 2518, "top2": 3731}, "native": {"gap": 4.25, "top1": 2518, "top2": 3731}}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r94-native-vl-fp16-offline"></a>

### PyTorch — r94 native vl fp16 offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r94-jittor-vl-fp16-offline"></a>

### Jittor — r94 jittor vl fp16 offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Complete first-generation-step vocab only,matching original prompt/image and model positions. Returned Raw is float16,stored float32. Later Raw,ProcessedLogits,Logprobs,vision intermediate full tensors and KV bytes NOT_COLLECTED. No numeric-threshold or bitwise verdict.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_step_raw_logits (Model float16;compute_logits returns float16 before sampling;stored float32) | 1.0546875 | 0.0991910996026161 | 0.33988342285156214 | 0.12662207371115727 | 2.1484040071640846 |

Discrete: {"finish_reason": {"jittor": "length", "native": "length"}, "first_divergence_1based": 34, "full_tokens_equal": false, "jittor_text": "Based on the image provided, here is a detailed description of its content:\n\nThe image captures a scenic view of a tall, modern tower, known as the **Sky Tower** (or **Sky Tower of Tokyo**), seen through a foreground of vibrant cherry blossoms. The photograph is taken from a low angle, looking", "jittor_tokens": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 2213, 1447, 785, 2168, 40155, 264, 60981, 1651, 315, 264, 16217, 11, 6481, 21271, 11, 3881, 438, 279, 3070, 45948, 21938, 334, 320, 269, 3070, 45948, 21938, 315, 26194, 334, 701, 3884, 1526, 264, 39305, 315, 32976, 40880, 49723, 6940, 13, 576, 10300, 374, 4429, 504, 264, 3347, 9210, 11, 3330], "native_text": "Based on the image provided, here is a detailed description of its content:\n\nThe image captures a scenic view of a tall, modern tower, known as the **Skytree**, located in **Tokyo, Japan**. The photograph is taken from a low angle, looking up through a dense canopy of cherry blossom trees in", "native_tokens": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 2213, 1447, 785, 2168, 40155, 264, 60981, 1651, 315, 264, 16217, 11, 6481, 21271, 11, 3881, 438, 279, 3070, 45948, 9344, 97219, 7407, 304, 3070, 52854, 16032, 11, 6323, 334, 13, 576, 10300, 374, 4429, 504, 264, 3347, 9210, 11, 3330, 705, 1526, 264, 27950, 62971, 315, 40880, 88758, 12408, 304], "text_equal": false, "top1_top2": {"jittor": {"gap": 0.21875, "top1": 28715, "top2": 1986}, "native": {"gap": 0.46875, "top1": 28715, "top2": 1986}}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r95-native-official-host-admissible-01"></a>

### PyTorch — r95 native official host admissible 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 86 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/test_access_log_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_access_log_filter.py) | 19 |
| [tests/test_sequence.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sequence.py) | 1 |
| [tests/utils_/test_collection_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_collection_utils.py) | 10 |
| [tests/utils_/test_func_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_func_utils.py) | 10 |
| [tests/utils_/test_jsontree.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_jsontree.py) | 1 |
| [tests/v1/sample/test_thinking_budget_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_thinking_budget_state.py) | 2 |
| [tests/v1/test_kv_cache_spec_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_kv_cache_spec_registry.py) | 43 |

<a id="execution-r95-jittor-official-host-admissible-01"></a>

### Jittor — r95 jittor official host admissible 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 86 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/test_access_log_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_access_log_filter.py) | 19 |
| [tests/test_sequence.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sequence.py) | 1 |
| [tests/utils_/test_collection_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_collection_utils.py) | 10 |
| [tests/utils_/test_func_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_func_utils.py) | 10 |
| [tests/utils_/test_jsontree.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_jsontree.py) | 1 |
| [tests/v1/sample/test_thinking_budget_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_thinking_budget_state.py) | 2 |
| [tests/v1/test_kv_cache_spec_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_kv_cache_spec_registry.py) | 43 |

<a id="execution-r95-native-gpu-states-01"></a>

### PyTorch — r95 native gpu states 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 24 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_logit_bias.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_logit_bias.py) | 4 |
| [tests/v1/worker/test_gpu_thinking_budget.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_thinking_budget.py) | 13 |
| [tests/v1/worker/test_gpu_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_trace_replay.py) | 7 |

<a id="execution-r95-jittor-gpu-admissible-01"></a>

### Jittor — r95 jittor gpu admissible 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 11 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Four exact official logit-bias helper returns (640 FP32 elements);finite errors and intentional -Inf masks audited separately. No model Raw/Logprobs/KV or generation claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| logit_bias_helper_returns (FP32 processed isolated test-helper logits before sampler;not model Raw Logits) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"all_original_selected_assertions_pass": true, "intentional_infinity_masks_equal": true, "token_generation": "NOT_APPLICABLE;no model generation in these isolated tests"}
Nonfinite: {"jittor": {"nan": 0, "neginf": 637, "posinf": 0}, "native": {"nan": 0, "neginf": 637, "posinf": 0}}

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_logit_bias.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_logit_bias.py) | 4 |
| [tests/v1/worker/test_gpu_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_trace_replay.py) | 7 |

<a id="execution-r95-jittor-gpu-states-01"></a>

### Jittor — r95 jittor gpu states 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 5 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_logit_bias.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_logit_bias.py) | 4 |
| [tests/v1/worker/test_gpu_thinking_budget.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_thinking_budget.py) | 13 |
| [tests/v1/worker/test_gpu_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_trace_replay.py) | 7 |

<a id="execution-r95-native-official-host-extra-01"></a>

### PyTorch — r95 native official host extra 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 93 | 6 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/test_access_log_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_access_log_filter.py) | 19 |
| [tests/test_sequence.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sequence.py) | 1 |
| [tests/test_version.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_version.py) | 13 |
| [tests/utils_/test_collection_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_collection_utils.py) | 10 |
| [tests/utils_/test_func_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_func_utils.py) | 10 |
| [tests/utils_/test_jsontree.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_jsontree.py) | 1 |
| [tests/v1/sample/test_thinking_budget_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_thinking_budget_state.py) | 2 |
| [tests/v1/test_kv_cache_spec_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_kv_cache_spec_registry.py) | 43 |

<a id="execution-r95-jittor-official-host-extra-01"></a>

### Jittor — r95 jittor official host extra 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 93 | 6 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/test_access_log_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_access_log_filter.py) | 19 |
| [tests/test_sequence.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sequence.py) | 1 |
| [tests/test_version.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_version.py) | 13 |
| [tests/utils_/test_collection_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_collection_utils.py) | 10 |
| [tests/utils_/test_func_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_func_utils.py) | 10 |
| [tests/utils_/test_jsontree.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_jsontree.py) | 1 |
| [tests/v1/sample/test_thinking_budget_state.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_thinking_budget_state.py) | 2 |
| [tests/v1/test_kv_cache_spec_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_kv_cache_spec_registry.py) | 43 |

<a id="execution-r96-float32-replay-off-source-regression"></a>

### Jittor — r96 float32 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r96-float16-replay-off-source-regression"></a>

### Jittor — r96 float16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r96-bfloat16-replay-off-source-regression"></a>

### Jittor — r96 bfloat16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r96-native-vl-online-url-base64"></a>

### PyTorch — r96 native vl online url base64

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r96-jittor-vl-online-url-base64"></a>

### Jittor — r96 jittor vl online url base64

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Two complete151936-vocab BF16 compute_logits returns at matching first-prefill inputs;stored float32. Actual mixed visual LayerNorm parameter dtype explicitly recorded. Full generated sequences/texts compared with first divergence22(URL) and1(base64);not a deterministic-greedy claim. LaterRaw,Processed,Logprobs,fullvisionintermediates,KVbytes NOT_COLLECTED.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_prefill_raw_logits (Requested model BF16;compute_logits returns BF16;stored float32) | 0.5 | 0.09121361825059669 | 0.2919921875 | 0.11454281731820093 | 1.5194805194805194 |

Discrete: {"complete_tokens_equal": 0, "details": [{"finish_reasons": ["length", "length"], "first_divergence_1based": 22, "jittor_text": "Based on the image provided, here is a detailed description of its contents:\n\nThe image captures a serene and expansive natural landscape, dominated by a wooden boardwalk that", "jittor_token_ids": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 8794, 1447, 785, 2168, 40155, 264, 94763, 323, 60738, 5810, 18414, 11, 29701, 553, 264, 22360, 4479, 19059, 429], "later_tokens_after_first_divergence_not_independent_math_errors": true, "native_text": "Based on the image provided, here is a detailed description of its contents:\n\nThe image captures a serene and picturesque natural landscape, dominated by a wooden boardwalk that", "native_token_ids": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 8794, 1447, 785, 2168, 40155, 264, 94763, 323, 73901, 5810, 18414, 11, 29701, 553, 264, 22360, 4479, 19059, 429], "text_equal": false, "token_ids_equal": false, "variant": "URL"}, {"finish_reasons": ["length", "length"], "first_divergence_1based": 1, "jittor_text": "Based on the image provided, here is a detailed description of its contents:\n\nThe image captures a serene and expansive natural landscape, likely a wetland or marsh,", "jittor_token_ids": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 8794, 1447, 785, 2168, 40155, 264, 94763, 323, 60738, 5810, 18414, 11, 4363, 264, 14401, 1933, 476, 31996, 11], "later_tokens_after_first_divergence_not_independent_math_errors": true, "native_text": "This image captures a serene and picturesque natural landscape. Here's a breakdown of what's in the scene:\n\n- **The Wooden Boardwalk**: A wooden boardwalk", "native_token_ids": [1986, 2168, 40155, 264, 94763, 323, 73901, 5810, 18414, 13, 5692, 594, 264, 29985, 315, 1128, 594, 304, 279, 6109, 1447, 12, 3070, 785, 62492, 8751, 19059, 95518, 362, 22360, 4479, 19059], "text_equal": false, "token_ids_equal": false, "variant": "base64"}], "finish_reasons": ["length", "length"], "first_divergences_1based": [22, 1], "paired_requests": 2}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r97-jittor-test-cache-01"></a>

### Jittor — r97 jittor test cache 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r97-jittor-test-cache-02"></a>

### Jittor — r97 jittor test cache 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_cache.py) | 2 |

<a id="execution-r97-jittor-test-gc-utils-01"></a>

### Jittor — r97 jittor test gc utils 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_gc_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_gc_utils.py) | 3 |

<a id="execution-r97-jittor-test-hashing-01"></a>

### Jittor — r97 jittor test hashing 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r97-jittor-test-hashing-02"></a>

### Jittor — r97 jittor test hashing 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_hashing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_hashing.py) | 4 |

<a id="execution-r97-jittor-test-import-utils-01"></a>

### Jittor — r97 jittor test import utils 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r97-jittor-test-import-utils-02"></a>

### Jittor — r97 jittor test import utils 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_import_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_import_utils.py) | 6 |

<a id="execution-r97-jittor-test-system-utils-01"></a>

### Jittor — r97 jittor test system utils 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_system_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_system_utils.py) | 2 |

<a id="execution-r97-native-test-cache-01"></a>

### PyTorch — r97 native test cache 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_cache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_cache.py) | 2 |

<a id="execution-r97-native-test-gc-utils-01"></a>

### PyTorch — r97 native test gc utils 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_gc_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_gc_utils.py) | 3 |

<a id="execution-r97-native-test-hashing-01"></a>

### PyTorch — r97 native test hashing 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_hashing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_hashing.py) | 4 |

<a id="execution-r97-native-test-import-utils-01"></a>

### PyTorch — r97 native test import utils 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_import_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_import_utils.py) | 6 |

<a id="execution-r97-native-test-system-utils-01"></a>

### PyTorch — r97 native test system utils 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/utils_/test_system_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/utils_/test_system_utils.py) | 2 |

<a id="execution-r98-jittor-test-gpu-bad-words-01"></a>

### Jittor — r98 jittor test gpu bad words 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Four complete original384-element FP32 synthetic bad-word logits mask returns afterCUDA computation,1536elements total;1533finite errors and3intentionalnegative-infinity locations audited separately. Allfinite referenceszero,relativeerrorundefined reportednull. Not modelRawLogits or generation;no new threshold. No gradients declared.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| synthetic_bad_words_processed_logits (FP32 synthetic processed bad-word mask logits after CUDA application,returnedCPU;not modelRawLogits) | 0.0 | 0.0 | 0.0 | 0.0 | None |

Discrete: {"Token_generation": "NOT_APPLICABLE;isolatedmaskhelper", "all_actual_output_elements_equal_observation": true, "intentional_negative_infinity_locations_equal": true, "original_4_assertions_pass": true}
Nonfinite: {"jittor": {"nan": 0, "neginf": 3, "posinf": 0}, "native": {"nan": 0, "neginf": 3, "posinf": 0}}

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_bad_words.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_bad_words.py) | 4 |

<a id="execution-r98-jittor-test-gpu-block-table-01"></a>

### Jittor — r98 jittor test gpu block table 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 8 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_block_table.py) | 9 |

<a id="execution-r98-jittor-test-gpu-input-batch-v2-01"></a>

### Jittor — r98 jittor test gpu input batch v2 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_input_batch_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_input_batch_v2.py) | 4 |

<a id="execution-r98-jittor-test-gpu-sampler-flags-01"></a>

### Jittor — r98 jittor test gpu sampler flags 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 13 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_sampler_flags.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_sampler_flags.py) | 13 |

<a id="execution-r98-native-test-gpu-bad-words-01"></a>

### PyTorch — r98 native test gpu bad words 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_bad_words.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_bad_words.py) | 4 |

<a id="execution-r98-native-test-gpu-block-table-01"></a>

### PyTorch — r98 native test gpu block table 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 9 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_block_table.py) | 9 |

<a id="execution-r98-native-test-gpu-input-batch-v2-01"></a>

### PyTorch — r98 native test gpu input batch v2 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_input_batch_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_input_batch_v2.py) | 4 |

<a id="execution-r98-native-test-gpu-sampler-flags-01"></a>

### PyTorch — r98 native test gpu sampler flags 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 13 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_sampler_flags.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_sampler_flags.py) | 13 |

<a id="execution-r99-native-vision-embedding-offline"></a>

### PyTorch — r99 native vision embedding offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Every Native embedding call verified CUDA BF16 parameters before/after; three 2048-element vectors and actual owner/Core exit 0.


<a id="execution-r99-jittor-vision-embedding-offline"></a>

### Jittor — r99 jittor vision embedding offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

CUDA initialization and worker setup logged; converted-model construction fails before weight loading completes, any embedding output, or post-load parameter/fallback probe.


<a id="execution-r101-float32-replay-off-source-regression"></a>

### Jittor — r101 float32 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r101-float16-replay-off-source-regression"></a>

### Jittor — r101 float16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r101-bfloat16-replay-off-source-regression"></a>

### Jittor — r101 bfloat16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r101-jittor-block-table-01"></a>

### Jittor — r101 jittor block table 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 9 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_block_table.py) | 9 |

<a id="execution-r101-jittor-input-batch-v2-01"></a>

### Jittor — r101 jittor input batch v2 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_input_batch_v2.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_input_batch_v2.py) | 4 |

<a id="execution-r100-native-multi-image-generate"></a>

### PyTorch — r100 native multi image generate

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Each original generation call observed CUDA FP16 matrix parameters; actual vision computation and complete output retained.


<a id="execution-r100-native-multi-image-chat"></a>

### PyTorch — r100 native multi image chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Each original generation call observed CUDA FP16 matrix parameters; actual vision computation and complete output retained.


<a id="execution-r100-jittor-multi-image-generate"></a>

### Jittor — r100 jittor multi image generate

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

CUDA worker/model load proceeds to two-image encoder warmup; no successful request or final parameter/fallback probe. Do not infer fallback=0 from missing data.


<a id="execution-r103-float32-replay-off-source-regression"></a>

### Jittor — r103 float32 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r103-float16-replay-off-source-regression"></a>

### Jittor — r103 float16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r103-bfloat16-replay-off-source-regression"></a>

### Jittor — r103 bfloat16 replay off source regression

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Minimal dtype-bound current-source certificate regression: four original prompts x4 tokens, replay explicitly disabled. No new Offline whole-task PASS, Raw L2 or performance claim.


<a id="execution-r103-native-multi-image-frozen-reference"></a>

### PyTorch — r103 native multi image frozen reference

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Declared original two-image Generate+Chat,FP16 TP1 eager;both real CUDA vision/model paths and clean exits. No default Qwen2.5-VL-3B,compilation,video or arbitrary image-count claim.


<a id="execution-r103-jittor-multi-image-generate-chat"></a>

### Jittor — r103 jittor multi image generate chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Declared original two-image Generate+Chat,FP16 TP1 eager;both real CUDA vision/model paths and clean exits. No default Qwen2.5-VL-3B,compilation,video or arbitrary image-count claim.

Descriptive L2 audit (no numerical PASS threshold)

Two separate first-prefill FP16 Raw compute_logits vectors,151936 elements each,stored float32;full Token/text/finish comparisons at original caps. Matching prompt/image/model position history at measured prefill. LaterRaw,Processed,Logprobs,fullvision intermediates,KV bytes NOT_COLLECTED. Nonzero errors incl Max2.763671875/2.671875 and first Token divergence4/20 retained;no bitwise,numericalthreshold or quality parity verdict.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| generate_first_prefill_raw_logits (FP16 compute_logits return;stored float32) | 2.763671875 | 0.35174080824029097 | 1.2109375 | 0.4482018797709484 | 7.899439200549416 |
| chat_first_prefill_raw_logits (FP16 compute_logits return;stored float32) | 2.671875 | 0.3771804562587803 | 1.245849609375 | 0.47694060773918684 | 8.09089477335246 |

Discrete: {"chat": {"both_outputs_describe_duck_and_lion": true, "first_divergence_1based": 20, "jittor_finish_reason": "stop", "jittor_token_count": 97, "native_finish_reason": "stop", "native_token_count": 147, "text_equal": false, "tokens_equal": false, "top1_top2": {"jittor": {"gap": 1.65625, "top1": 785, "top2": 12}, "native": {"gap": 1.5625, "top1": 785, "top2": 12}}}, "generate": {"both_outputs_describe_duck_and_lion": true, "first_divergence_1based": 4, "jittor_finish_reason": "stop", "jittor_token_count": 119, "native_finish_reason": "stop", "native_token_count": 127, "text_equal": false, "tokens_equal": false, "top1_top2": {"jittor": {"gap": 1.1875, "top1": 785, "top2": 12}, "native": {"gap": 0.875, "top1": 785, "top2": 12}}}}
Nonfinite: {"chat": {"jittor": 0, "native": 0}, "generate": {"jittor": 0, "native": 0}}


<a id="execution-r107-native-02"></a>

### PyTorch — r107 native 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r107-jittor-01"></a>

### Jittor — r107 jittor 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Firstactual Prefill/Decode FP32 compute_logits,each151936values;actual modeltokenIDs andpositions matchedperrole. FourfullgeneratedTokenIDs/text/finishreasons anddirectKVmetadata audited. LaterRaw/ProcessedLogits/Logprobs/KVbyteequality NOT_COLLECTED. ModelAPI/CoreOSexits0;original CPUproxySIGINT-2 retained. No quantitative threshold.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prefill (FP32 compute_logits before sampler;storedfloat32) | 0.0062808990478515625 | 0.0010449893693050794 | 0.003414070606231688 | 0.0013102881127451326 | 0.0369607762556109 |
| decode (FP32 compute_logits before sampler;storedfloat32) | 0.0045740604400634766 | 0.0007991297083600638 | 0.0026832401752471917 | 0.001014666921667375 | 0.02839244499231721 |

Discrete: {"direct_layer_injections": 112, "direct_real_external_KV_hits": 4, "four_requests": [{"first_token_divergence_1based": null, "jittor_generated_tokens": 16, "native_generated_tokens": 16, "payload_equal": true, "text_equal": true, "token_ids_equal": true}, {"first_token_divergence_1based": null, "jittor_generated_tokens": 16, "native_generated_tokens": 16, "payload_equal": true, "text_equal": true, "token_ids_equal": true}, {"first_token_divergence_1based": null, "jittor_generated_tokens": 9, "native_generated_tokens": 9, "payload_equal": true, "text_equal": true, "token_ids_equal": true}, {"first_token_divergence_1based": null, "jittor_generated_tokens": 9, "native_generated_tokens": 9, "payload_equal": true, "text_equal": true, "token_ids_equal": true}], "original_proxy_OS_exit_code": -2}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r108-native-events-01"></a>

### PyTorch — r108 native events 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r108-jittor-events-01"></a>

### Jittor — r108 jittor events 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r108-native-mori-help"></a>

### PyTorch — r108 native mori help

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 host; cpu.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r108-native-mori-connector-dependency"></a>

### PyTorch — r108 native mori connector dependency

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 host; cpu.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r108-jittor-mori-help"></a>

### Jittor — r108 jittor mori help

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 host; cpu.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r108-jittor-mori-connector-dependency"></a>

### Jittor — r108 jittor mori connector dependency

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 host; cpu.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r109-a-original-native-multiturn-r2"></a>

### PyTorch — r109 A original native multiturn r2

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | -11 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r109-a-original-native-push-r1"></a>

### PyTorch — r109 A original native push r1

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | -11 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r109-a-original-jittor-multiturn-r1"></a>

### Jittor — r109 A original jittor multiturn r1

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r109-a-original-jittor-push-r1"></a>

### Jittor — r109 A original jittor push r1

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r110-helm-official-host-01"></a>

### PyTorch — r110 helm official host 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 10 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 host; cpu.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r106-native-official-02"></a>

### PyTorch — r106 native official 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r106-native-cache-reload-02"></a>

### PyTorch — r106 native cache reload 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r106-native-ec-both-complete"></a>

### PyTorch — r106 native ec both complete

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, PyTorch Not recorded.


<a id="execution-r106-jittor-official-01"></a>

### Jittor — r106 jittor official 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r106-jittor-cache-reload-01"></a>

### Jittor — r106 jittor cache reload 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r106-jittor-ec-both-complete"></a>

### Jittor — r106 jittor ec both complete

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Actual8 original FP16 encoder caches,3563520elements,mainand3deepstack stages separate;first coldreloadRawFP16 fullvocab151936storedFP32 under exactmatching fullpromptTokenIDs. Original8fulltokens/finishreasons andpixelarrays NOT_COLLECTED;two supplementfullTokenIDs/finishreasons captured. LaterRaw,ProcessedLogits,Logprobs notcollected. Erroroutliers and actualgreedyposition9 divergence retained;no quantitative tolerance introduced.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| official_fp16_encoder_cache (FP16 actual Qwen3-VL vision encoder cache saved by official ECExampleConnector;not full-model logits) | 18.99609375 | 0.12439424381716827 | 0.90576171875 | 0.22808891274851095 | 21.12164050139903 |
| cold_reload_first_raw_logits (FP16 compute_logits output before sampling;stored FP32;first explicit cold-reload request only) | 0.16015625 | 0.016473481156992733 | 0.0546875 | 0.02092380608267652 | 0.12942288468137686 |
| encoder_main_vision_merger (FP16 vision merger output;separate original concatenation stage) | 18.99609375 | 0.2194499940610753 | 1.375 | 0.37334060413576003 | 31.10704876822562 |
| encoder_deepstack_merger_0 (FP16 vision merger output;separate original concatenation stage) | 0.94921875 | 0.04295112954100712 | 0.19775390625 | 0.061366834559849204 | 10.975658075019592 |
| encoder_deepstack_merger_1 (FP16 vision merger output;separate original concatenation stage) | 2.953125 | 0.08466583937433302 | 0.4289694976806615 | 0.12668601825703013 | 19.006237802204797 |
| encoder_deepstack_merger_2 (FP16 vision merger output;separate original concatenation stage) | 8.0234375 | 0.15051001229225766 | 0.7149658203125 | 0.22113291517325193 | 23.263511886224368 |

Discrete: {"first_Raw_top1_top2": {"jittor": {"gap": 1.6875, "top1_id": 127472, "top2_id": 69682}, "native": {"gap": 1.71875, "top1_id": 127472, "top2_id": 69682}}, "no_quality_equivalence_claim": true, "original_finish_reason": "NOT_COLLECTED by benchmarkobserver", "original_full_token_IDs": "NOT_COLLECTED;not reconstructed", "original_paired_requests": 8, "original_text_equal": 2, "supplemental_requests": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish_reason": "length", "jittor_token_ids": [127472, 135910, 68785, 126298, 125007, 63415, 129520, 31073, 77273, 53710, 124131, 56794, 124146, 12653, 330, 49], "matched_prompt_tokens": 92, "matched_request_sha256": "e7b10c2fcfb9e3c079c8468e54510421110950f7d220ffb0f4e28f29f44a45d7", "native_finish_reason": "length", "native_token_ids": [127472, 135910, 68785, 126298, 125007, 63415, 129520, 31073, 77273, 53710, 124131, 56794, 124146, 12653, 330, 49], "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": 9, "index": 1, "jittor_finish_reason": "stop", "jittor_token_ids": [32, 3100, 18217, 1212, 35531, 20112, 448, 11294, 1182, 13, 151645], "matched_prompt_tokens": 194, "matched_request_sha256": "26977a4d57c23c6474477841b1645454a390659024d016d2113faf37b33b5be9", "native_finish_reason": "stop", "native_token_ids": [32, 3100, 18217, 1212, 35531, 20112, 448, 11294, 25374, 13, 151645], "text_equal": false, "tokens_equal": false}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r105-native-test-gpu-rejection-sampler-chunking-01"></a>

### PyTorch — r105 native test gpu rejection sampler chunking 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_rejection_sampler_chunking.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_rejection_sampler_chunking.py) | 5 |

<a id="execution-r105-jittor-test-gpu-rejection-sampler-chunking-02"></a>

### Jittor — r105 jittor test gpu rejection sampler chunking 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Four original FP32 raw_logits/processed_logits/raw_logprobs/processed_logprobs modes,30 selected output values each;24 integer arrays and cumulative counts. Original test _verify is a fake,not a model or full speculative arithmetic.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw_logits (FP32 synthetic raw_logits returned by original rejection sampler;not full model output) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| processed_logits (FP32 synthetic processed_logits returned by original rejection sampler;not full model output) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| raw_logprobs (FP32 synthetic raw_logprobs returned by original rejection sampler;not full model output) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| processed_logprobs (FP32 synthetic processed_logprobs returned by original rejection sampler;not full model output) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"cumulative_counts_equal": true, "generation_tokens": "NOT_APPLICABLE", "integer24_arrays_equal": true}
Nonfinite: {"jittor": 0, "native": 0}

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_rejection_sampler_chunking.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_rejection_sampler_chunking.py) | 5 |

<a id="execution-r105-native-test-gpu-warmup-blocks-02"></a>

### PyTorch — r105 native test gpu warmup blocks 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 26 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_warmup_blocks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_warmup_blocks.py) | 26 |

<a id="execution-r105-jittor-test-gpu-warmup-blocks-02"></a>

### Jittor — r105 jittor test gpu warmup blocks 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 26 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_gpu_warmup_blocks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_warmup_blocks.py) | 26 |

<a id="execution-r104-native-mm-cache-cpu-02"></a>

### PyTorch — r104 native mm cache cpu 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 17 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_encoder_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_encoder_runner.py) | 13 |
| [tests/v1/worker/test_gpu_model_runner_mm_gather.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner_mm_gather.py) | 4 |

<a id="execution-r104-jittor-mm-cache-cpu-01"></a>

### Jittor — r104 jittor mm cache cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 17 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Twelve original CPU FP32 gather return arrays and7bool masks from successful methods;descriptive floating metrics and exact masks recorded. Exception branches validated by unchanged official assertions. No CUDA model arithmetic,Token or fullunit-tests acceptance claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| cpu_float32_gather_returns (Original CPU float32 gather return tensors;not modelLogits) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"both_17_original_assertions_pass": true, "generation_tokens": "NOT_APPLICABLE", "seven_bool_masks_equal": true}
Nonfinite: {"jittor": 0, "native": 0}

| Original test file | Selected nodes |
|---|---|
| [tests/v1/worker/test_encoder_runner.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_encoder_runner.py) | 13 |
| [tests/v1/worker/test_gpu_model_runner_mm_gather.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_model_runner_mm_gather.py) | 4 |

<a id="execution-r102-native-extract-hidden-states"></a>

### PyTorch — r102 native extract hidden states

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.

Both original requests run with actual CUDA FP16 model parameters; two saved FP16 hidden-state arrays finite, shapes6x4x4096 and13x4x4096; copies and complete outputs privately retained.


<a id="execution-r102-jittor-extract-hidden-states"></a>

### Jittor — r102 jittor extract hidden states

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

CUDA core/worker initialization logged; V2 speculator import fails before model load or request execution. No completed inference, final parameter placement or zero-fallback claim.


<a id="execution-r121-native-cpu-01"></a>

### PyTorch — r121 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 16 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

CPU default and probe; original MockInputBatch algorithm, not Adapter BlockTables cache.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_batch_reordering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_batch_reordering.py) | 16 |

<a id="execution-r121-jittor-cpu-02"></a>

### Jittor — r121 jittor cpu 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 16 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

CPU default and probe; original MockInputBatch algorithm, not Adapter BlockTables cache.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_batch_reordering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_batch_reordering.py) | 16 |

<a id="execution-r121-native-cuda-01"></a>

### PyTorch — r121 native cuda 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 10 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Explicit original test default device, actual CUDA probe and own GPU allocations; individual tensor object device snapshots NOT_COLLECTED. No official assertion changed.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_kv_head_stride_canonicalization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_kv_head_stride_canonicalization.py) | 10 |

<a id="execution-r121-jittor-cuda-01"></a>

### Jittor — r121 jittor cuda 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 7 | 3 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Explicit original test default device, actual CUDA probe and own GPU allocations; individual tensor object device snapshots NOT_COLLECTED. No official assertion changed.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_kv_head_stride_canonicalization.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_kv_head_stride_canonicalization.py) | 10 |

<a id="execution-r121-torch-generate"></a>

### PyTorch — r121 torch generate

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r121-jittor-generate"></a>

### Jittor — r121 jittor generate

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

First actual sampling encounter per runtime request at Qwen3ForCausalLM.compute_logits return before selection; later full vectors not captured. Prefix-cached first requests included as recorded. Native/Jittor exact frontend prompt tokens checked. No later vectors,KV bytes,quality or performance claim. No numeric threshold.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_sampling_raw_fp32 (FP32 compute_logits return before selection;stored FP32) | 0.010343551635742188 | 0.0013141516013015382 | 0.004970073699951172 | 0.001723948172085987 | 0.026034192019913274 |

Discrete: {"all_first_raw_argmax_equal": true, "finish_reasons": {"length": 4}, "first_divergence_1based": [null, 2, 2, 2], "full_sequences_equal": 1, "requests": 4, "same_backend_branch_consistency": null}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r121-torch-chat"></a>

### PyTorch — r121 torch chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r121-jittor-chat"></a>

### Jittor — r121 jittor chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

First actual sampling encounter per runtime request at Qwen3ForCausalLM.compute_logits return before selection; later full vectors not captured. Prefix-cached first requests included as recorded. Native/Jittor exact frontend prompt tokens checked. No later vectors,KV bytes,quality or performance claim. No numeric threshold.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_sampling_raw_fp32 (FP32 compute_logits return before selection;stored FP32) | 0.018749237060546875 | 0.002919757088103927 | 0.009613037109375 | 0.00367173109336802 | 0.013821991448014444 |

Discrete: {"all_first_raw_argmax_equal": true, "finish_reasons": {"length": 21}, "first_divergence_1based": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null], "full_sequences_equal": 21, "requests": 21, "same_backend_branch_consistency": {"jittor": "all ten batch outputs equal single and explicit-template branch; not independent-run stability proof", "native": "all ten batch outputs equal single and explicit-template branch; not independent-run stability proof"}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r122-native-generate-float32"></a>

### PyTorch — r122 native generate float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.


<a id="execution-r122-jittor-generate-float32"></a>

### Jittor — r122 jittor generate float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.

Descriptive L2 audit (no numerical PASS threshold)

Full vocabulary first actual sampling step per original request; Chat separately real Raw and Sampler.sample returned Processed; basic second Raw audit is supplemental greedy B2 strict matched run, not this original stochastic trajectory. No full later vector coverage claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw (FP32 returned vectors, stored float32; audit float64) | 0.010343551635742188 | 0.0013141516013015382 | 0.004970073699951172 | 0.001723948172085987 | 0.026034192019913274 |

Discrete: {"first_divergence_1based": [null, null, null, null], "requests": 4, "texts_equal": 4, "token_sequences_equal": 4}
Nonfinite: {"raw": {"jittor": 0, "native": 0}}


<a id="execution-r122-native-chat-float32"></a>

### PyTorch — r122 native chat float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.


<a id="execution-r122-jittor-chat-float32"></a>

### Jittor — r122 jittor chat float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.

Descriptive L2 audit (no numerical PASS threshold)

Full vocabulary first actual sampling step per original request; Chat separately real Raw and Sampler.sample returned Processed; basic second Raw audit is supplemental greedy B2 strict matched run, not this original stochastic trajectory. No full later vector coverage claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw (FP32 returned vectors, stored float32; audit float64) | 0.018749237060546875 | 0.002919757088103927 | 0.009613037109375 | 0.0036717310933680187 | 0.013821991448014444 |
| processed (FP32 returned vectors, stored float32; audit float64) | 0.018749237060546875 | 0.002919757088103927 | 0.009613037109375 | 0.0036717310933680187 | 0.013821991448014444 |

Discrete: {"first_divergence_1based": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null], "requests": 21, "texts_equal": 21, "token_sequences_equal": 21}
Nonfinite: {"processed": {"jittor": 0, "native": 0}, "raw": {"jittor": 0, "native": 0}}


<a id="execution-r122-native-basic-float32"></a>

### PyTorch — r122 native basic float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.


<a id="execution-r122-jittor-basic-float32"></a>

### Jittor — r122 jittor basic float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.

Descriptive L2 audit (no numerical PASS threshold)

Full vocabulary first actual sampling step per original request; Chat separately real Raw and Sampler.sample returned Processed; basic second Raw audit is supplemental greedy B2 strict matched run, not this original stochastic trajectory. No full later vector coverage claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw (FP32 returned vectors, stored float32; audit float64) | 0.0013933181762695312 | 0.000175169893011497 | 0.0006333017349243186 | 0.00022504186909917654 | 0.0007453956192370936 |

Discrete: {"first_divergence_1based": [null, null, null, null], "requests": 4, "texts_equal": 4, "token_sequences_equal": 4}
Nonfinite: {"raw": {"jittor": 0, "native": 0}}


<a id="execution-r122-jittor-generate-float16"></a>

### Jittor — r122 jittor generate float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.


<a id="execution-r122-jittor-generate-bfloat16"></a>

### Jittor — r122 jittor generate bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Exact candidate; original official source byte unchanged; actual model parameter CUDA placement and dtype captured; owner/Core shutdown returned, owner exit0; physical GPU identity and full commands private.


<a id="execution-b1-r122-jittor-cpu-01"></a>

### Jittor — b1 r122 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 8 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/model_loader/test_checkpoint_weight_patch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_checkpoint_weight_patch.py) | 1 |
| [tests/model_executor/model_loader/test_filter_duplicate_safetensors.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_filter_duplicate_safetensors.py) | 2 |
| [tests/model_executor/model_loader/test_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_registry.py) | 6 |

<a id="execution-b1-r122-native-cpu-01"></a>

### PyTorch — b1 r122 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 9 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/model_loader/test_checkpoint_weight_patch.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_checkpoint_weight_patch.py) | 1 |
| [tests/model_executor/model_loader/test_filter_duplicate_safetensors.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_filter_duplicate_safetensors.py) | 2 |
| [tests/model_executor/model_loader/test_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_registry.py) | 6 |

<a id="execution-b1-r123-jittor-cpu-01"></a>

### Jittor — b1 r123 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 4 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_head_dtype.py) | 6 |
| [tests/v1/sample/test_topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_topk_topp_sampler.py) | 1 |

<a id="execution-b1-r123-jittor-cpu-noflashinfer-03"></a>

### Jittor — b1 r123 jittor cpu noflashinfer 03

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_topk_topp_sampler.py) | 1 |

<a id="execution-b1-r123-jittor-cpu-retry-02"></a>

### Jittor — b1 r123 jittor cpu retry 02

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_head_dtype.py) | 3 |

<a id="execution-b1-r123-native-cpu-01"></a>

### PyTorch — b1 r123 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 7 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_head_dtype.py) | 6 |
| [tests/v1/sample/test_topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_topk_topp_sampler.py) | 1 |

<a id="execution-b1-r123-native-cpu-noflashinfer-03"></a>

### PyTorch — b1 r123 native cpu noflashinfer 03

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_topk_topp_sampler.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_topk_topp_sampler.py) | 1 |

<a id="execution-b1-r124-jittor-cpu-01"></a>

### Jittor — b1 r124 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 15 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/model_loader/test_mtp_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_mtp_validation.py) | 1 |
| [tests/v1/core/test_single_type_kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_single_type_kv_cache_manager.py) | 14 |

<a id="execution-b1-r124-native-cpu-01"></a>

### PyTorch — b1 r124 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 15 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/model_loader/test_mtp_validation.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_mtp_validation.py) | 1 |
| [tests/v1/core/test_single_type_kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_single_type_kv_cache_manager.py) | 14 |

<a id="execution-b1-r125-jittor-cpu-01"></a>

### Jittor — b1 r125 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_sharing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_sharing.py) | 3 |
| [tests/v1/core/test_worker_slot_overflow.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_worker_slot_overflow.py) | 3 |

<a id="execution-b1-r125-native-cpu-01"></a>

### PyTorch — b1 r125 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_sharing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_sharing.py) | 3 |
| [tests/v1/core/test_worker_slot_overflow.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_worker_slot_overflow.py) | 3 |

<a id="execution-b1-r126-jittor-cpu-01"></a>

### Jittor — b1 r126 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_deferred_block_free.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_deferred_block_free.py) | 12 |
| [tests/v1/core/test_swa_inflight_window_free.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_swa_inflight_window_free.py) | 7 |

<a id="execution-b1-r126-native-cpu-01"></a>

### PyTorch — b1 r126 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_deferred_block_free.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_deferred_block_free.py) | 12 |
| [tests/v1/core/test_swa_inflight_window_free.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_swa_inflight_window_free.py) | 7 |

<a id="execution-b1-r127-jittor-cpu-01"></a>

### Jittor — b1 r127 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 25 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_output.py) | 7 |
| [tests/v1/core/test_repetition_detection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_repetition_detection.py) | 19 |

<a id="execution-b1-r127-native-cpu-01"></a>

### PyTorch — b1 r127 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 26 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_output.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_output.py) | 7 |
| [tests/v1/core/test_repetition_detection.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_repetition_detection.py) | 19 |

<a id="execution-b1-r129-jittor-cpu-01"></a>

### Jittor — b1 r129 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 16 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_metrics.py) | 16 |

<a id="execution-b1-r129-native-cpu-01"></a>

### PyTorch — b1 r129 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 16 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_metrics.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_metrics.py) | 16 |

<a id="execution-b1-r130-jittor-cpu-01"></a>

### Jittor — b1 r130 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_encoder_cache_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_encoder_cache_manager.py) | 19 |

<a id="execution-b1-r130-native-cpu-01"></a>

### PyTorch — b1 r130 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_encoder_cache_manager.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_encoder_cache_manager.py) | 19 |

<a id="execution-b1-r131-jittor-cpu-01"></a>

### Jittor — b1 r131 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/test_request.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_request.py) | 2 |
| [tests/v1/worker/test_kv_cache_allocation_scope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_kv_cache_allocation_scope.py) | 3 |

<a id="execution-b1-r131-native-cpu-01"></a>

### PyTorch — b1 r131 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Actual CPU probe; original unchanged CPU tensor/metadata fixtures. No CUDA claim.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/test_request.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_request.py) | 2 |
| [tests/v1/worker/test_kv_cache_allocation_scope.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_kv_cache_allocation_scope.py) | 3 |

<a id="execution-r124-native-tools-auto"></a>

### PyTorch — r124 native tools auto

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r124-jittor-tools-auto"></a>

### Jittor — r124 jittor tools auto

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Sameencodedprompt/positions/counters firstRaw plus actualfullworkersamples/APItext/functions;notcompleteacceptedIDcapture

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| firstRaw (Original compute_logits returned FP16; storedfloat32 and auditedfloat64) | 0.0625 | 0.01058174064892902 | 0.03515625 | 0.013401620720817351 | 0.054227443432800004 |

Discrete: [{"API_text_equal": true, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.0625, "mean_abs": 0.010485872197911934, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.03515625, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 1157.0, "mean": 0.015908428317203037, "p99": 0.050758690030884936, "zero_reference_count": 0}, "rmse": 0.013349865072408058}, "call_index": 0, "case": "auto", "first_token_divergence_1based": null, "full_actual_sampled_tokens_equal": true, "jittor_finish": ["tool_calls"], "jittor_request_id": "chatcmpl-bf18398d084b20a7-869cdeaf", "jittor_token_count": 161, "native_finish": ["tool_calls"], "native_request_id": "chatcmpl-985b947c89b6a2fc-b91e641f", "native_token_count": 161, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}, {"API_text_equal": true, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.0625, "mean_abs": 0.010284377969707274, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.0322265625, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 301.4, "mean": 0.008868431106319448, "p99": 0.04982491035410125, "zero_reference_count": 0}, "rmse": 0.013032615265007621}, "call_index": 1, "case": "auto", "first_token_divergence_1based": null, "full_actual_sampled_tokens_equal": true, "jittor_finish": ["tool_calls"], "jittor_request_id": "chatcmpl-86f45cd2ce9f97a1-b8a7131c", "jittor_token_count": 164, "native_finish": ["tool_calls"], "native_request_id": "chatcmpl-abb14a230773f173-804a2123", "native_token_count": 164, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}, {"API_text_equal": false, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.0625, "mean_abs": 0.010974971779167854, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.03515625, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 33.972644376899694, "mean": 0.008172555898657915, "p99": 0.06288151329287182, "zero_reference_count": 0}, "rmse": 0.013810950573248486}, "call_index": 2, "case": "auto", "first_token_divergence_1based": 74, "full_actual_sampled_tokens_equal": false, "jittor_finish": ["stop"], "jittor_request_id": "chatcmpl-bca4587ea3800213-bf874cb1", "jittor_token_count": 140, "native_finish": ["stop"], "native_request_id": "chatcmpl-88abd4ff9ff0ffc9-ad81363d", "native_token_count": 159, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}]
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r124-native-tools-required"></a>

### PyTorch — r124 native tools required

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r124-jittor-tools-required"></a>

### Jittor — r124 jittor tools required

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Sameencodedprompt/positions/counters firstRaw plus actualfullworkersamples/APItext/functions;notcompleteacceptedIDcapture

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| firstRaw (Original compute_logits returned FP16; storedfloat32 and auditedfloat64) | 0.06640625 | 0.011213388299866067 | 0.03515625 | 0.014146460568170278 | 0.05750798722044728 |

Discrete: [{"API_text_equal": true, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.06640625, "mean_abs": 0.01052030564145371, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.03515625, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 261.3308270676692, "mean": 0.008136313363999758, "p99": 0.05557606471139744, "zero_reference_count": 0}, "rmse": 0.013584047164213315}, "call_index": 0, "case": "required", "first_token_divergence_1based": null, "full_actual_sampled_tokens_equal": true, "jittor_finish": ["tool_calls"], "jittor_request_id": "chatcmpl-9ceadacce2804bbc-bda1250d", "jittor_token_count": 35, "native_finish": ["tool_calls"], "native_request_id": "chatcmpl-9b5d1a91bc450421-ab7bbeb0", "native_token_count": 35, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}, {"API_text_equal": true, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.05859375, "mean_abs": 0.011906470958278424, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.03515625, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 319.4551724137931, "mean": 0.01201185981340982, "p99": 0.059131234954490075, "zero_reference_count": 0}, "rmse": 0.014687353602811544}, "call_index": 1, "case": "required", "first_token_divergence_1based": null, "full_actual_sampled_tokens_equal": true, "jittor_finish": ["tool_calls"], "jittor_request_id": "chatcmpl-9466c2f1c64c32dc-bdfad7b0", "jittor_token_count": 35, "native_finish": ["tool_calls"], "native_request_id": "chatcmpl-846441da194e9818-acd61c53", "native_token_count": 35, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}]
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r124-native-tools-responses"></a>

### PyTorch — r124 native tools responses

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r124-jittor-tools-responses"></a>

### Jittor — r124 jittor tools responses

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Sameencodedprompt/positions/counters firstRaw plus actualfullworkersamples/APItext/functions;notcompleteacceptedIDcapture

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| firstRaw (Original compute_logits returned FP16; storedfloat32 and auditedfloat64) | 0.0791015625 | 0.01417412560138139 | 0.04345703125 | 0.017609589470497122 | 0.08050836587984214 |

Discrete: [{"API_text_equal": true, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.078125, "mean_abs": 0.013517785525512775, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.04296875, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 83.38568588469185, "mean": 0.009302136351549986, "p99": 0.06873727608563501, "zero_reference_count": 0}, "rmse": 0.01682861468360848}, "call_index": 0, "case": "responses", "first_token_divergence_1based": null, "full_actual_sampled_tokens_equal": true, "jittor_finish": "completed", "jittor_request_id": "resp_ad5d070d1e5dc981_0-a5c643f1", "jittor_token_count": 38, "native_finish": "completed", "native_request_id": "resp_ab29e3e88bfcf8fd_0-a36a57a6", "native_token_count": 38, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}, {"API_text_equal": true, "Raw_first": {"dtype": "Original compute_logits returned FP16; storedfloat32 and auditedfloat64", "elements": 151936, "finite_paired_elements": 151936, "max_abs": 0.0791015625, "mean_abs": 0.014830465677250004, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 0.046875, "relative_error": {"definition": "abs(J-N)/abs(N), finiteNative!=0;no floor", "max": 215.67469879518072, "mean": 0.014933146740541673, "p99": 0.09401266551525611, "zero_reference_count": 0}, "rmse": 0.018357369377705594}, "call_index": 1, "case": "responses", "first_token_divergence_1based": null, "full_actual_sampled_tokens_equal": true, "jittor_finish": "completed", "jittor_request_id": "resp_8eeef360cbbdb185_0-8c305ef9", "jittor_token_count": 151, "native_finish": "completed", "native_request_id": "resp_bd969e464c4c54ed_0-98ee6e1c", "native_token_count": 151, "normalized_tool_names_and_arguments_equal": true, "same_encoded_prompt": true}]
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-ngram-native-official"></a>

### PyTorch — ngram native official

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Unmodified official N-gram example, Qwen3-0.6B BF16 TP1 eager, four 128-token inputs and 64 outputs each. Native default FLASH_ATTN and Jittor TRITON_ATTN are recorded separately. Both baseline counts and outputs reproduced the historical record. Core source is 0a23c24. This run's compat source is recorded explicitly in source_compat_commit; final compat is supplied in the evidence bundle.


<a id="execution-ngram-jittor-original"></a>

### Jittor — ngram jittor original

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Unmodified official N-gram example, Qwen3-0.6B BF16 TP1 eager, four 128-token inputs and 64 outputs each. Native default FLASH_ATTN and Jittor TRITON_ATTN are recorded separately. Both baseline counts and outputs reproduced the historical record. Core source is 0a23c24. This run's compat source is recorded explicitly in source_compat_commit; final compat is supplied in the evidence bundle.


<a id="execution-ngram-jittor-official-final"></a>

### Jittor — ngram jittor official final

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Unmodified official N-gram example, Qwen3-0.6B BF16 TP1 eager, four 128-token inputs and 64 outputs each. Native default FLASH_ATTN and Jittor TRITON_ATTN are recorded separately. Both baseline counts and outputs reproduced the historical record. Core source is 0a23c24. This run's compat source is recorded explicitly in source_compat_commit; final compat is supplied in the evidence bundle.


<a id="execution-ngram-native-numerical"></a>

### PyTorch — ngram native numerical

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-ngram-jittor-numerical"></a>

### Jittor — ngram jittor numerical

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Final adapter e247e4e with original Jittor core 0a23c24 and separately packaged compat 0616074. The compat patch provides mark_unbacked eager annotations and reuses Triton JITFunction.signature. The official-script run is ngram_jittor_official_final; this supplemental run deliberately matches every initial registered buffer value.

Descriptive L2 audit (no numerical PASS threshold)

Frozen 15-request workload repeated twice, same RTX 4090, vLLM source, weights, BF16 and TRITON_ATTN. All initial 226 parameter and 113 registered buffer value hashes match in the controlled pair. Full-vocabulary Raw logits at all 1,098 matching request/history verification rows and common returned top-5 logprobs are compared. Rows after input-history divergence are retained but excluded from paired arithmetic errors. All target-greedy acceptance/rejection decisions, next-step token histories, EOS/length limits and repeat outputs were checked. Private buffer names were read from registration records because baseline named_buffers omits them. Elementwise KV cache contents and stochastic decoding were not collected. No universal numerical tolerance is declared.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw_logits (BF16 logits, losslessly stored as float32) | 0.9375 | 0.05600682675732521 | 0.234375 | 0.07599949255811188 | 0.8278985507246377 |
| common_returned_logprobs (API logprobs from BF16 model) | 0.5 | 0.06217210674258606 | 0.37424038887023936 | 0.098543039956125 | 0.20382112698950192 |

Discrete: {"cross_backend_equal_sequences": 20, "first_divergences": [{"batch": "official_random", "finish_equal": true, "first_divergence_1based": 1, "index": 0, "lengths": [64, 64], "repeat": 0, "text_equal": false, "tokens_equal": false}, {"batch": "official_random", "finish_equal": true, "first_divergence_1based": 49, "index": 3, "lengths": [64, 64], "repeat": 0, "text_equal": false, "tokens_equal": false}, {"batch": "natural", "finish_equal": true, "first_divergence_1based": 53, "index": 1, "lengths": [54, 57], "repeat": 0, "text_equal": false, "tokens_equal": false}, {"batch": "changed_context", "finish_equal": true, "first_divergence_1based": 43, "index": 1, "lengths": [48, 48], "repeat": 0, "text_equal": false, "tokens_equal": false}, {"batch": "changed_context", "finish_equal": true, "first_divergence_1based": 24, "index": 2, "lengths": [32, 32], "repeat": 0, "text_equal": false, "tokens_equal": false}], "optimization_logprobs_max_abs": 0, "optimization_raw_elements_equal": 201163264, "repeat_matches_per_configuration": 15, "same_backend_ngram_on_off": {"jittor_equal": 22, "native_equal": 28, "sequences": 30}, "sequences": 30}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-ngram-metadata-float32"></a>

### Jittor — ngram metadata float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Bounded current-source V1 ordinary-decoding regression after extending NumPy metadata mirrors to speculative_config=None. The N-gram branch and V2 runner are unchanged. Historical task outputs retain their original source and scope; this is a dtype-bound metadata regression.


<a id="execution-ngram-metadata-float16"></a>

### Jittor — ngram metadata float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Bounded current-source V1 ordinary-decoding regression after extending NumPy metadata mirrors to speculative_config=None. The N-gram branch and V2 runner are unchanged. Historical task outputs retain their original source and scope; this is a dtype-bound metadata regression.


<a id="execution-ngram-metadata-bfloat16"></a>

### Jittor — ngram metadata bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Bounded current-source V1 ordinary-decoding regression after extending NumPy metadata mirrors to speculative_config=None. The N-gram branch and V2 runner are unchanged. Historical task outputs retain their original source and scope; this is a dtype-bound metadata regression.


<a id="execution-ngram-logprobs-missing-decorators"></a>

### Jittor — ngram logprobs missing decorators

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Preserved negative evidence. Public logprob gathering failed at missing torch._dynamo.decorators; fixed in compat 302f9d5.


<a id="execution-ngram-plain-metadata-failure"></a>

### Jittor — ngram plain metadata failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Preserved negative evidence. V1 ordinary decoding failed at NumPy subtract(out=Var); a targeted test reproduced failure before e247e4e and all 24 metadata runtime tests passed after it.


<a id="execution-bf16-precision-legacy-float32"></a>

### Jittor — bf16 precision legacy float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Four single-token ordinary decodes in the original legacy environment compared before/after, with complete raw logits. No historical workflow rerun is implied.


<a id="execution-bf16-precision-legacy-float16"></a>

### Jittor — bf16 precision legacy float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Four single-token ordinary decodes in the original legacy environment compared before/after, with complete raw logits. No historical workflow rerun is implied.


<a id="execution-bf16-precision-legacy-bfloat16"></a>

### Jittor — bf16 precision legacy bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Four single-token ordinary decodes in the original legacy environment compared before/after, with complete raw logits. No historical workflow rerun is implied.


<a id="execution-fp32-logprob-legacy-float32"></a>

### Jittor — fp32 logprob legacy float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Four single-token ordinary decodes in the original legacy environment compared before/after, with complete raw logits. No historical workflow rerun is implied.


<a id="execution-fp32-logprob-legacy-float16"></a>

### Jittor — fp32 logprob legacy float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Four single-token ordinary decodes in the original legacy environment compared before/after, with complete raw logits. No historical workflow rerun is implied.


<a id="execution-fp32-logprob-legacy-bfloat16"></a>

### Jittor — fp32 logprob legacy bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Four single-token ordinary decodes in the original legacy environment compared before/after, with complete raw logits. No historical workflow rerun is implied.


<a id="execution-ngram-merged-official-native"></a>

### PyTorch — ngram merged official native

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Executed the pinned official script, four requests, greedy N-gram, 256 emitted tokens. Separate matched-history audits in maintenance_regressions.ngram_merged_default.


<a id="execution-ngram-merged-official-jittor"></a>

### Jittor — ngram merged official jittor

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 API.

Executed the pinned official script, four requests, greedy N-gram, 256 emitted tokens. Separate matched-history audits in maintenance_regressions.ngram_merged_default.


<a id="execution-ngram-merged-official-native-triton"></a>

### PyTorch — ngram merged official native triton

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Executed the pinned official script, four requests, greedy N-gram, 256 emitted tokens. Separate matched-history audits in maintenance_regressions.ngram_merged_default.


<a id="execution-b1-r138-jittor-cpu-attention-01"></a>

### Jittor — b1 r138 jittor cpu attention 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mm_prefix.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mm_prefix.py) | 4 |

<a id="execution-b1-r138-jittor-cpu-head-01"></a>

### Jittor — b1 r138 jittor cpu head 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/layers/test_pooler_heads.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_pooler_heads.py) | 14 |

<a id="execution-b1-r138-native-cpu-attention-01"></a>

### PyTorch — b1 r138 native cpu attention 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mm_prefix.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mm_prefix.py) | 4 |

<a id="execution-b1-r138-native-cpu-head-01"></a>

### PyTorch — b1 r138 native cpu head 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/layers/test_pooler_heads.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/layers/test_pooler_heads.py) | 14 |

<a id="execution-b1-r139-jittor-cpu-01"></a>

### Jittor — b1 r139 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/model_loader/test_ep_weight_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_ep_weight_filter.py) | 5 |

<a id="execution-b1-r139-native-cpu-01"></a>

### PyTorch — b1 r139 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/model_executor/model_loader/test_ep_weight_filter.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/model_executor/model_loader/test_ep_weight_filter.py) | 5 |

<a id="execution-b1-r140-jittor-cpu-01"></a>

### Jittor — b1 r140 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_attention_splitting.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_attention_splitting.py) | 3 |

<a id="execution-b1-r140-native-cpu-01"></a>

### PyTorch — b1 r140 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors observed; GPUhidden, noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_attention_splitting.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_attention_splitting.py) | 3 |

<a id="execution-b1-r143-jittor-cpu-01"></a>

### Jittor — b1 r143 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mla_noncausal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_noncausal.py) | 6 |

<a id="execution-b1-r143-native-cpu-01"></a>

### PyTorch — b1 r143 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mla_noncausal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_noncausal.py) | 6 |

<a id="execution-b1-r144-jittor-cpu-01"></a>

### Jittor — b1 r144 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 45 | 1 | 4 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_group_head_counts.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_group_head_counts.py) | 5 |
| [tests/v1/attention/test_group_sliding_window.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_group_sliding_window.py) | 3 |
| [tests/v1/attention/test_mla_context_chunks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_context_chunks.py) | 11 |
| [tests/v1/attention/test_mla_prefill_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_registry.py) | 9 |
| [tests/v1/attention/test_mla_prefill_selector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_selector.py) | 22 |

<a id="execution-b1-r144-native-cpu-01"></a>

### PyTorch — b1 r144 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 35 | 11 | 4 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_group_head_counts.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_group_head_counts.py) | 5 |
| [tests/v1/attention/test_group_sliding_window.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_group_sliding_window.py) | 3 |
| [tests/v1/attention/test_mla_context_chunks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_context_chunks.py) | 11 |
| [tests/v1/attention/test_mla_prefill_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_registry.py) | 9 |
| [tests/v1/attention/test_mla_prefill_selector.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_prefill_selector.py) | 22 |

<a id="execution-b1-r145-jittor-cpu-01"></a>

### Jittor — b1 r145 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 71 | 22 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | 93 |

<a id="execution-b1-r145-native-cpu-01"></a>

### PyTorch — b1 r145 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 71 | 22 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | 93 |

<a id="execution-b1-r146-jittor-cpu-01"></a>

### Jittor — b1 r146 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 10 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

CPU tensors/Host metadata only; CUDA driver visible for pinned-host prerequisite

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mla_context_chunks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_context_chunks.py) | 10 |

<a id="execution-b1-r146-native-cpu-01"></a>

### PyTorch — b1 r146 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 10 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

CPU tensors/Host metadata only; CUDA driver visible for pinned-host prerequisite

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mla_context_chunks.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mla_context_chunks.py) | 10 |

<a id="execution-b1-r147-jittor-cpu-01"></a>

### Jittor — b1 r147 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | 19 |

<a id="execution-b1-r147-native-cpu-01"></a>

### PyTorch — b1 r147 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 19 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | 19 |

<a id="execution-b1-r148-jittor-cpu-01"></a>

### Jittor — b1 r148 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | 3 |

<a id="execution-b1-r148-native-cpu-01"></a>

### PyTorch — b1 r148 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU/default tensors; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/test_kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_kv_cache_utils.py) | 3 |

<a id="execution-b1-r150-native-cpu-01"></a>

### PyTorch — b1 r150 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 146 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Original CPU BlockPool/KVManager/cache state only; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py) | 40 |
| [tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py) | 14 |
| [tests/v1/core/test_prefix_caching.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_prefix_caching.py) | 92 |

<a id="execution-b1-r150-jittor-cpu-01"></a>

### Jittor — b1 r150 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 146 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Original CPU BlockPool/KVManager/cache state only; GPUhidden; noCUDA claim

| Original test file | Selected nodes |
|---|---|
| [tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py) | 40 |
| [tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py) | 14 |
| [tests/v1/core/test_prefix_caching.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_prefix_caching.py) | 92 |

<a id="execution-b1-r156-jittor-cpu-01"></a>

### Jittor — b1 r156 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 75 | 7 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

OriginalCPU tensors/Host lifecycle andmetadata; driver visible for pinned-host only inr157/r158

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_linear_attention_metadata_builder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_linear_attention_metadata_builder.py) | 4 |
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | 7 |
| [tests/v1/core/test_contiguous_kv_packing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_contiguous_kv_packing.py) | 21 |
| [tests/v1/core/test_mamba_align_chunk_split.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_mamba_align_chunk_split.py) | 33 |
| [tests/v1/engine/test_input_processor_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_input_processor_trace_replay.py) | 5 |
| [tests/v1/engine/test_logprobs_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_logprobs_processor.py) | 2 |
| [tests/v1/worker/test_gpu_batch_ordering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_batch_ordering.py) | 10 |

<a id="execution-b1-r156-native-cpu-01"></a>

### PyTorch — b1 r156 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 77 | 5 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

OriginalCPU tensors/Host lifecycle andmetadata; driver visible for pinned-host only inr157/r158

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_linear_attention_metadata_builder.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_linear_attention_metadata_builder.py) | 4 |
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | 7 |
| [tests/v1/core/test_contiguous_kv_packing.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_contiguous_kv_packing.py) | 21 |
| [tests/v1/core/test_mamba_align_chunk_split.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/core/test_mamba_align_chunk_split.py) | 33 |
| [tests/v1/engine/test_input_processor_trace_replay.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_input_processor_trace_replay.py) | 5 |
| [tests/v1/engine/test_logprobs_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/engine/test_logprobs_processor.py) | 2 |
| [tests/v1/worker/test_gpu_batch_ordering.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/worker/test_gpu_batch_ordering.py) | 10 |

<a id="execution-b1-r157-jittor-cpu-01"></a>

### Jittor — b1 r157 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

OriginalCPU tensors/Host lifecycle andmetadata; driver visible for pinned-host only inr157/r158

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | 1 |

<a id="execution-b1-r157-native-cpu-01"></a>

### PyTorch — b1 r157 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

OriginalCPU tensors/Host lifecycle andmetadata; driver visible for pinned-host only inr157/r158

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | 1 |

<a id="execution-b1-r158-jittor-cpu-01"></a>

### Jittor — b1 r158 jittor cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 2 | 0 | 1 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

OriginalCPU tensors/Host lifecycle andmetadata; driver visible for pinned-host only inr157/r158

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | 2 |

<a id="execution-b1-r158-native-cpu-01"></a>

### PyTorch — b1 r158 native cpu 01

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Historical execution at the recorded versions.

Device record: Linux x86_64 CPU; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

OriginalCPU tensors/Host lifecycle andmetadata; driver visible for pinned-host only inr157/r158

| Original test file | Selected nodes |
|---|---|
| [tests/v1/attention/test_mamba_update_block_table.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/attention/test_mamba_update_block_table.py) | 2 |

<a id="execution-b-r139-native-head-cuda"></a>

### PyTorch — b r139 native head cuda

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 7 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_head_dtype.py) | 7 |

<a id="execution-b-r139-jittor-head-cuda"></a>

### Jittor — b r139 jittor head cuda

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 7 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Eight declared deterministic FP16/BF16 projection fixtures plus two updated-weight outputs only. No model Raw Logits, Processed Logits, Logprobs, sequence quality or full-vocabulary coverage claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| float16_matrix_output (FP32 output, stored float32; operands float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_bias_3d_output (FP32 output, stored float32; operands float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_precision_trap_output (FP32 output, stored float32; operands float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_weight_update_output (FP32 output, stored float32; operands float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_weight_update_updated_output (FP32 output, stored float32; operands float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_matrix_output (FP32 output, stored float32; operands bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_bias_3d_output (FP32 output, stored float32; operands bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_precision_trap_output (FP32 output, stored float32; operands bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_weight_update_output (FP32 output, stored float32; operands bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_weight_update_updated_output (FP32 output, stored float32; operands bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"generated_tokens": "NOT_APPLICABLE: selected operator fixtures, not model requests", "global_torch_mm_unchanged": true, "input_weight_dtypes_preserved": true, "official_nodes": "7/7 each backend", "output_dtype": "FP32", "precision_trap_postcast_loses_bits": true, "weight_update_visible": true}
Nonfinite: {"jittor": 0, "native": 0}

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_head_dtype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_head_dtype.py) | 7 |

<a id="execution-b-r139-jittor-ngram-impact-blocked"></a>

### Jittor — b r139 jittor ngram impact blocked

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-b-r140-native-merge-cuda"></a>

### PyTorch — b r140 native merge cuda

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 24 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 18 |
| [tests/kernels/attention/test_merge_attn_states.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_merge_attn_states.py) | 6 |

<a id="execution-b-r140-jittor-merge-cuda"></a>

### Jittor — b r140 jittor merge cuda

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 24 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Actual original six both-empty nodes and 18 declared deterministic compiled-ABI fixture outputs/LSE after two calls. Optional LSE intentional infinities counted separately. No model/KV, FP8, backend or full attention-suite claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| float32_cutoff_None_lse_False_out (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_None_lse_False_out (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_None_lse_False_out (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_0_lse_False_out (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_0_lse_False_out (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_0_lse_False_out (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_4_lse_False_out (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_4_lse_False_out (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_4_lse_False_out (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_None_lse_True_out (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_None_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_None_lse_True_out (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_None_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_None_lse_True_out (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_None_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_0_lse_True_out (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_0_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | None |
| float16_cutoff_0_lse_True_out (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_0_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | None |
| bfloat16_cutoff_0_lse_True_out (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_0_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | None |
| float32_cutoff_4_lse_True_out (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_cutoff_4_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_4_lse_True_out (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_cutoff_4_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_4_lse_True_out (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_cutoff_4_lse_True_lse (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"adapter_owned_cases_each_backend": 18, "official_nodes_each_backend": 6, "output_dtype_matches_inputs": true, "pointer_checks_all_pass": true, "tokens": "NOT_APPLICABLE: operator fixtures", "two_calls_each": true}
Nonfinite: {"intentional_lse_infinities": "Per-array Native/Jittor +Inf/-Inf counts retained in outputs; corresponding masks agree", "nan_count": 0, "nonfinite_mask_mismatches": 0}

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 18 |
| [tests/kernels/attention/test_merge_attn_states.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_merge_attn_states.py) | 6 |

<a id="execution-b-r140-jittor-unchanged-head-api"></a>

### Jittor — b r140 jittor unchanged head api

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 3 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r142-native-batched-rmsnorm"></a>

### PyTorch — b r142 native batched rmsnorm

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 16 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 3 |
| [tests/kernels/core/test_batched_weight_rms_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_batched_weight_rms_norm.py) | 13 |

<a id="execution-b-r142-jittor-batched-rmsnorm"></a>

### Jittor — b r142 jittor batched rmsnorm

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 25 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Three deterministic rank4 fixed output fixtures, FP16/BF16/FP32; officialrandominputsindependentlyassertrowloopbitwise withinbackend; their RNG draws are not assumed matching. Rank2 regression and invalidshape tests Jittor-only, not Nativepaired.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| float16_3_2_5_17 (torch.float16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_3_2_5_17 (torch.bfloat16) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_3_2_5_17 (torch.float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"candidate_extra_regressions": 12, "input_weight_unchanged": "PASS", "official_nodes_each": 13, "original_zero_tolerance_row_loop_assertions": "PASS unchanged", "output_storage_alias_guards": "PASS"}
Nonfinite: {"jittor": 0, "native": 0}

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 12 |
| [tests/kernels/core/test_batched_weight_rms_norm.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/core/test_batched_weight_rms_norm.py) | 13 |

<a id="execution-b-r142-jittor-unchanged-head-merge-api"></a>

### Jittor — b r142 jittor unchanged head merge api

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r142-native-official-basic-fp32-public-2e46"></a>

### PyTorch — r142 native official basic fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r142-jittor-official-basic-fp32-public-2e46"></a>

### Jittor — r142 jittor official basic fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw_step1 (float32) | 0.0017275810241699219 | 0.00020827667762920792 | 0.000850677490234375 | 0.0002791962966821482 | 0.0009626614578917165 |
| raw_step2 (float32) | 0.001476287841796875 | 0.00019024333862768916 | 0.0006844997406005859 | 0.00024276525665634089 | 0.0020016774329328748 |

Discrete: {"finish_reasons": ["length", "length", "length", "length"], "first_divergence_1based": [null, null, null, null], "generated_tokens": 64, "requests": 4, "tokens_and_texts_equal": true}
Nonfinite: {"raw_step1": {"jittor": 0, "native": 0}, "raw_step2": {"jittor": 0, "native": 0}}


<a id="execution-r141-native-official-generate-fp32-public-2e46"></a>

### PyTorch — r141 native official generate fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r141-jittor-official-generate-fp32-public-2e46"></a>

### Jittor — r141 jittor official generate fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_raw (float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"finish_reasons": ["length", "length", "length", "length"], "first_divergence_1based": [null, null, null, null], "generated_tokens": 64, "requests": 4, "tokens_and_texts_equal": true}
Nonfinite: {"first_raw": {"jittor": 0, "native": 0}}


<a id="execution-r142-native-official-chat-fp32-public-2e46"></a>

### PyTorch — r142 native official chat fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r142-jittor-official-chat-fp32-public-2e46"></a>

### Jittor — r142 jittor official chat fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Basic strict first2compute_logits boundaries with actual input/position/request mapping; Generate firstRaw4; Chat firstRaw21 + genuine Sampler.sample returnedProcessed21, no fulltrajectory claim

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_raw (float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_processed (float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"finish_reasons": ["length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length", "length"], "first_divergence_1based": [null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null], "generated_tokens": 336, "requests": 21, "tokens_and_texts_equal": true}
Nonfinite: {"first_processed": {"jittor": 0, "native": 0}, "first_raw": {"jittor": 0, "native": 0}}


<a id="execution-b-r143-jittor-current-rmsnorm-model-impact"></a>

### Jittor — b r143 jittor current rmsnorm model impact

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r143-native-official-async-streaming-fp32-public-2e46"></a>

### PyTorch — r143 native official async streaming fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r143-jittor-official-async-streaming-fp32-public-2e46"></a>

### Jittor — r143 jittor official async streaming fp32 public 2e46

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Complete full-vocabulary FP32Raw at first position of allthree original prompts; actualinputTokens,positions,requestID/row0 and stage strictly match. No fulltrajectory claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| stream-example-1_first_raw (FP32 compute_logits return before sampling; stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| stream-example-2_first_raw (FP32 compute_logits return before sampling; stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| stream-example-3_first_raw (FP32 compute_logits return before sampling; stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all_three_first_raw (FP32 compute_logits return before sampling; stored float32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"chunk_grouping": "Different legal coalescing; order and full reconstruction verified", "finish_reason": ["length", "length", "length"], "first_divergence_1based": [null, null, null], "full_tokens_and_text_equal": true, "jittor_chunks": [100, 100, 100], "native_chunks": [98, 64, 45], "requests": 3, "tokens_each": 300}
Nonfinite: {"all_three_first_raw": {"jittor": 0, "native": 0}, "stream-example-1_first_raw": {"jittor": 0, "native": 0}, "stream-example-2_first_raw": {"jittor": 0, "native": 0}, "stream-example-3_first_raw": {"jittor": 0, "native": 0}}


<a id="execution-r146-new-framework-native-online-completion"></a>

### PyTorch — r146 new framework native online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r146-new-framework-jittor-online-completion"></a>

### Jittor — r146 new framework jittor online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

All64selected and195returned top Completion Logprobs at matching actual inputhistories plus four first-prefill fullFP32Raw rows

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| completion_first_prefill_raw (FP32 returned Raw before sampling; storedfloat32) | 0.018337249755859375 | 0.001789120919585273 | 0.009901318550109839 | 0.0031164787169314398 | 0.034992625807790695 |
| completion_selected_logprobs (HTTP returned Python float logprobs; float64 descriptive accumulation) | 0.0069609880447387695 | 0.0008093949768408493 | 0.006452172994613646 | 0.001798162685317092 | 0.005517443864431192 |
| completion_top_logprobs (HTTP returned Python float logprobs; float64 descriptive accumulation) | 0.007946968078613281 | 0.0011938163068873856 | 0.007357916831970216 | 0.002313930137099499 | 0.005241409067542488 |

Discrete: {"complete_actual_token_sequences_equal": true, "complete_text_equal": true, "finish_reason": "length at original declared16-token servercap", "first_divergence_1based": [null, null, null, null], "outputs": 4, "requests": 2, "tokens_each": 64}
Nonfinite: {"completion_first_prefill_raw": {"jittor": 0, "native": 0}, "completion_selected_logprobs": {"jittor": 0, "native": 0}, "completion_top_logprobs": {"jittor": 0, "native": 0}}


<a id="execution-r146-new-framework-native-online-chat-completion"></a>

### PyTorch — r146 new framework native online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r146-new-framework-jittor-online-chat-completion"></a>

### Jittor — r146 new framework jittor online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Both full-vocabulary first-prefill FP32Raw rows at strictly matched actual 61Tokeninput/position; two complete actual outputToken/text sequences and stream lifecycle. LaterRaw/Processed/Logprobs/KV uncollected.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| chat_completion_first_prefill_raw (FP32 returned Raw before sampling; storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"complete_actual_token_sequences_equal": true, "complete_text_equal": true, "finish_reason": "length at original declared16-token servercap", "first_divergence_1based": [null, null], "outputs": 2, "requests": 2, "tokens_each": 32}
Nonfinite: {"chat_completion_first_prefill_raw": {"jittor": 0, "native": 0}}


<a id="execution-r147-new-framework-native-batched-chat"></a>

### PyTorch — r147 new framework native batched chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r147-new-framework-jittor-batched-chat-profiled-timeout"></a>

### Jittor — r147 new framework jittor batched chat profiled timeout

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-r148-new-framework-jittor-batched-chat-low-profile"></a>

### Jittor — r148 new framework jittor batched chat low profile

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Fresh original five-request low-profile L1/actual813Token/discrete and four structuredJSONinteger values; separately audited priorR147 nine first-prefill FP32Raw rows from exactly matching model/source/config/prompt, whose producer later failed officialBooktimeout(client1). FreshR148 Raw NOT_COLLECTED; no latertrajectory claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| historical_R147_first_prefill_raw (FP32 from R147 actual compute_logits first-prefill; independent of later timeout) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| fresh_original_JSON_integer_fields (Four original structured JSON integer fields: Person ages and Book pagecounts; float64 descriptive accumulation) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"actual_tokens_each_backend": 813, "all_actual_tokens_and_text_equal": true, "all_finish_stop": true, "first_divergence_1based": [null, null, null, null, null, null, null, null, null], "fresh_JSON_integer_fields_each_backend": [30, 25, 328, 193], "original_schema_valid_outputs": 4, "outputs": 9, "regex_fullmatches": 2, "requests": 5}
Nonfinite: {"fresh_original_JSON_integer_fields": {"jittor": 0, "native": 0}, "historical_R147_first_prefill_raw": {"jittor": 0, "native": 0}}


<a id="execution-r149-new-framework-native-openai-batch"></a>

### PyTorch — r149 new framework native openai batch

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Four actual same-GPU paired model transport modes, not pytest nodes; public FP32 CUDA parameters and actual owned EngineCore process exits. Full commands and physical GPU identity verified privately.


<a id="execution-r149-new-framework-jittor-openai-batch"></a>

### Jittor — r149 new framework jittor openai batch

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Four actual same-GPU paired model transport modes, not pytest nodes; public FP32 CUDA parameters and actual owned EngineCore process exits. Full commands and physical GPU identity verified privately.

Descriptive L2 audit (no numerical PASS threshold)

All32 selected and64 Top2 original public Logprobs at every returned position of two valid Chat requests in each of four transport modes. Match actual prompt and all prior generated Token IDs before each numerical comparison. Expected unsupported endpoint400 retained separately. Raw/Processed Logits/internal Logprob tensor dtype/KV NOT_COLLECTED; pure inference, gradients not applicable.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| selected_logprobs (FP32 model; public Python float Logprobs, compared as float64; internal tensor dtype NOT_COLLECTED) | 0.005041360855102539 | 0.000599135269112594 | 0.005041360855102539 | 0.0014340074292772374 | 0.008541201580866237 |
| top2_logprobs (FP32 model; public Python float Logprobs, compared as float64; internal tensor dtype NOT_COLLECTED) | 0.01281118392944336 | 0.001364924291465286 | 0.01281118392944336 | 0.003004234021492079 | 0.008512704625637357 |

Discrete: {"actual_generated_Tokens_each_backend": 32, "all_finish_stop": true, "expected_unsupported_HTTP400_each_backend": 4, "first_divergence_1based": [null, null, null, null, null, null, null, null], "full_Token_and_text_equal_requests": 8, "prompt_history_match": 8, "returned_Top2_key_changes": 0, "valid_requests_each_backend": 8}
Nonfinite: {"selected_logprobs": {"jittor": 0, "native": 0}, "top2_logprobs": {"jittor": 0, "native": 0}}


<a id="execution-r149-native-openai-batch-put-file-harness-failure"></a>

### PyTorch — r149 native openai batch put file harness failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r151-native-structured-original-client-controller-failure"></a>

### PyTorch — r151 native structured original client controller failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r151-native-structured-client-numeric-supplement"></a>

### PyTorch — r151 native structured client numeric supplement

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 5 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r151-jittor-structured-client"></a>

### Jittor — r151 jittor structured client

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Five unchanged official Client constraints in both transports. Separate matched greedy seed7 publicAPI probes requestmax128 andreturnedTokenIDs/logprobs2;numeric comparisons only identical prompt/output-prefix histories. Remaining post-divergence values retained,not paired as independent errors. No full Raw/Processed Logits,KVbyte equality or other dtype/model claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| choice_selected_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| choice_common_top2_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| regex_selected_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 1.1920928955078125e-07 | 5.2716738233963646e-08 | 1.1920463293790818e-07 | 7.907669922030401e-08 | 0.00023309978348398368 |
| regex_common_top2_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 2.384185791015625e-07 | 3.96038457337353e-08 | 2.1815299987792948e-07 | 7.927502692701245e-08 | 0.00021249204889355392 |
| json_selected_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 2.382439561188221e-07 | 3.5600653565855583e-08 | 2.0372390281409035e-07 | 7.191023190989389e-08 | 0.3617390725501599 |
| json_common_top2_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 4.76837158203125e-07 | 3.369489872303196e-08 | 3.361701965332023e-07 | 9.093889493911921e-08 | 0.21360239649925386 |
| grammar_selected_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 1.043081283569336e-07 | 4.011851090651292e-09 | 7.82310962677002e-08 | 2.0456506996859434e-08 | 1.1743327682624093e-06 |
| grammar_common_top2_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 1.043081283569336e-07 | 2.005925545325646e-09 | 5.111098289489767e-08 | 1.4464934816869362e-08 | 8.01983353935307e-07 |
| structural_tag_selected_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 2.3655593395233154e-07 | 4.7991902007993303e-08 | 2.0056962966918957e-07 | 7.591920457741255e-08 | 0.00322822707491376 |
| structural_tag_common_top2_logprobs (Returned Python-float API Logprobs from FP32 model;internal dtype and live sampler mode NOT_COLLECTED) | 9.5367431640625e-07 | 4.89088298749607e-08 | 4.76837158203125e-07 | 1.1913127160910477e-07 | 0.002143690059350833 |

Discrete: [{"actual_probe_tokens_jittor": 2, "actual_probe_tokens_native": 2, "constraint": "choice", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "native_finish": "stop", "returned_top2_key_changes": [], "same_input_history_positions": 2}, {"actual_probe_tokens_jittor": 9, "actual_probe_tokens_native": 9, "constraint": "regex", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "native_finish": "stop", "returned_top2_key_changes": [], "same_input_history_positions": 9}, {"actual_probe_tokens_jittor": 30, "actual_probe_tokens_native": 30, "constraint": "json", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "native_finish": "stop", "returned_top2_key_changes": [], "same_input_history_positions": 30}, {"actual_probe_tokens_jittor": 26, "actual_probe_tokens_native": 26, "constraint": "grammar", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "stop", "native_finish": "stop", "returned_top2_key_changes": [], "same_input_history_positions": 26}, {"actual_probe_tokens_jittor": 128, "actual_probe_tokens_native": 128, "constraint": "structural_tag", "first_divergence_1based": null, "full_tokens_equal": true, "jittor_finish": "length", "native_finish": "length", "returned_top2_key_changes": [], "same_input_history_positions": 128}]
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r151-native-structured-offline"></a>

### PyTorch — r151 native structured offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r151-jittor-structured-offline"></a>

### Jittor — r151 jittor structured offline

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Four original prompts/SamplingParams and call order,original max_model_len100,explicit Qwen3-0.6B/FP32/TP1/eager/seed7/TRITON_ATTN constructor kwargs. Compare four full151936-vocab compute_logits outputs atfirst generation positions with matched complete prompt andactualmodeltokens/positions. Later Raw Logits,Processed Logits,Logprobs andKVbytes NOT_COLLECTED. Temperature remains original1.0;selected tokens are subject to structural masking andsampling,not constrained to Raw argmax. Default3B/defaultcompile notexecuted orclaimed.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| all_four_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| choice_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| regex_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| json_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| grammar_first_position_raw_logits (FP32 compute_logits output before grammar mask/sampling;stored FP32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: [{"constraint": "choice", "first_divergence_1based": null, "jittor_finish": "stop", "jittor_tokens": 2, "native_finish": "stop", "native_tokens": 2, "raw_top1_top2": {"jittor": {"gap": 0.2086811065673828, "selected_first_token": 38489, "top1_id": 358, "top2_id": 1084}, "native": {"gap": 0.2086811065673828, "selected_first_token": 38489, "top1_id": 358, "top2_id": 1084}}, "text_equal": true, "tokens_equal": true}, {"constraint": "regex", "first_divergence_1based": null, "jittor_finish": "stop", "jittor_tokens": 11, "native_finish": "stop", "native_tokens": 11, "raw_top1_top2": {"jittor": {"gap": 1.111135482788086, "selected_first_token": 16141, "top1_id": 16141, "top2_id": 32313}, "native": {"gap": 1.111135482788086, "selected_first_token": 16141, "top1_id": 16141, "top2_id": 32313}}, "text_equal": true, "tokens_equal": true}, {"constraint": "json", "first_divergence_1based": null, "jittor_finish": "stop", "jittor_tokens": 28, "native_finish": "stop", "native_tokens": 28, "raw_top1_top2": {"jittor": {"gap": 0.11075210571289062, "selected_first_token": 4257, "top1_id": 624, "top2_id": 382}, "native": {"gap": 0.11075210571289062, "selected_first_token": 4257, "top1_id": 624, "top2_id": 382}}, "text_equal": true, "tokens_equal": true}, {"constraint": "grammar", "first_divergence_1based": null, "jittor_finish": "stop", "jittor_tokens": 22, "native_finish": "stop", "native_tokens": 22, "raw_top1_top2": {"jittor": {"gap": 0.4232501983642578, "selected_first_token": 4858, "top1_id": 7281, "top2_id": 4710}, "native": {"gap": 0.4232501983642578, "selected_first_token": 4858, "top1_id": 7281, "top2_id": 4710}}, "text_equal": true, "tokens_equal": true}]
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r152-native-reasoning-originals-and-numeric"></a>

### PyTorch — r152 native reasoning originals and numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r152-jittor-reasoning-originals"></a>

### Jittor — r152 jittor reasoning originals

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All four byte-identical official clients; all9 original requests per endpoint; uniform public2048 cap, FP16/TP1/eager/Qwen3-8B/qwen3 reasoning/Hermes tools; independent128-token first-question selected/top2 logprob sample. Raw/processed full logits NOT_COLLECTED. No numerical threshold/performance claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| selected_token_logprobs (returned Python-float logprobs; FP16 model; internal tensor dtype NOT_COLLECTED) | 0.01381063461303711 | 0.0007890609930925052 | 0.011961200833320619 | 0.0024717205359570875 | 0.04364723783740036 |
| common_returned_top2_logprobs (returned Python-float logprobs; FP16 model; internal tensor dtype NOT_COLLECTED) | 0.0625 | 0.007297963039004429 | 0.06246118545532226 | 0.014822092063574856 | 0.03876653418944549 |

Discrete: {"Native_actual_HTTP_body": "NOT_COLLECTED; source-derived input semantics explicitly identified", "full_raw_logits": "NOT_COLLECTED", "numeric_first_divergence_1based": null, "numeric_tokens_each": 128, "numeric_tokens_equal": true, "original_accepted_token_comparisons": [{"comparison_kind": "same initial prompt", "complete_tokens_equal": false, "first_divergence_1based": 1132, "jittor_tokens": 1477, "native_tokens": 1367, "same_prompt_ids": true, "source": "openai_chat_completion_with_reasoning.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 1}, {"comparison_kind": "different generated input history; output sequence comparison only, no arithmetic claim", "complete_tokens_equal": false, "first_divergence_1based": 82, "jittor_tokens": 420, "native_tokens": 683, "same_prompt_ids": false, "source": "openai_chat_completion_with_reasoning.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 2}, {"comparison_kind": "same initial prompt", "complete_tokens_equal": false, "first_divergence_1based": 1132, "jittor_tokens": 1477, "native_tokens": 1367, "same_prompt_ids": true, "source": "openai_chat_completion_with_reasoning_streaming.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 1}, {"comparison_kind": "same initial prompt", "complete_tokens_equal": true, "first_divergence_1based": null, "jittor_tokens": 140, "native_tokens": 140, "same_prompt_ids": true, "source": "openai_chat_completion_tool_calls_with_reasoning.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 1}, {"comparison_kind": "same initial prompt", "complete_tokens_equal": true, "first_divergence_1based": null, "jittor_tokens": 140, "native_tokens": 140, "same_prompt_ids": true, "source": "openai_chat_completion_tool_calls_with_reasoning.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 2}, {"comparison_kind": "same initial prompt", "complete_tokens_equal": true, "first_divergence_1based": null, "jittor_tokens": 139, "native_tokens": 139, "same_prompt_ids": true, "source": "openai_chat_completion_tool_calls_with_reasoning.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 3}, {"comparison_kind": "same initial prompt", "complete_tokens_equal": true, "first_divergence_1based": null, "jittor_tokens": 139, "native_tokens": 139, "same_prompt_ids": true, "source": "openai_chat_completion_tool_calls_with_reasoning.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 4}, {"comparison_kind": "same initial prompt", "complete_tokens_equal": false, "first_divergence_1based": 93, "jittor_tokens": 191, "native_tokens": 161, "same_prompt_ids": true, "source": "openai_responses_client.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 1}, {"comparison_kind": "different generated input history; output sequence comparison only, no arithmetic claim", "complete_tokens_equal": false, "first_divergence_1based": 71, "jittor_tokens": 73, "native_tokens": 71, "same_prompt_ids": false, "source": "openai_responses_client.py", "stage": "accepted RequestOutput token_ids; no worker postEOS samples", "turn": 2}], "original_requests_each_backend": 9, "same_input_history_numeric_positions": 128}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r152-jittor-reasoning-numeric-stage"></a>

### Jittor — r152 jittor reasoning numeric stage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r156-native-multimodal-single"></a>

### PyTorch — r156 native multimodal single

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r156-jittor-multimodal-single"></a>

### Jittor — r156 jittor multimodal single

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Full first-prefill vocab only for each identified original request; Actual FP16 return storedfloat32. Online has no paired audit. Actual complete generated Tokens/text/first divergence retained. Later Raw/Processed/Logprobs/internalMRoPE/KV/full vision values NOT_COLLECTED.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| single_0 (torch.float16 compute_logits return; storedfloat32) | 1.109375 | 0.10286457268301501 | 0.353515625 | 0.1313028244554337 | 2.2504590584878525 |

Discrete: {"single": {"first_divergence_1based": 34, "jittor_tokens": 64, "native_tokens": 64, "tokens_equal": false}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r156-native-multimodal-multi"></a>

### PyTorch — r156 native multimodal multi

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r156-jittor-multimodal-multi"></a>

### Jittor — r156 jittor multimodal multi

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Full first-prefill vocab only for each identified original request; Actual FP16 return storedfloat32. Online has no paired audit. Actual complete generated Tokens/text/first divergence retained. Later Raw/Processed/Logprobs/internalMRoPE/KV/full vision values NOT_COLLECTED.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| generate_0 (torch.float16 compute_logits return; storedfloat32) | 2.767578125 | 0.35121835226062825 | 1.2088562011718729 | 0.44758333854386856 | 7.897739124552866 |
| chat_0 (torch.float16 compute_logits return; storedfloat32) | 2.640625 | 0.3822412619256613 | 1.259765625 | 0.4833092539750385 | 8.121442872828258 |

Discrete: {"chat": {"first_divergence_1based": 20, "jittor_tokens": 95, "native_tokens": 147, "tokens_equal": false}, "generate": {"first_divergence_1based": 4, "jittor_tokens": 119, "native_tokens": 127, "tokens_equal": false}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r156-native-multimodal-online-stage"></a>

### PyTorch — r156 native multimodal online stage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r156-jittor-multimodal-online-stage"></a>

### Jittor — r156 jittor multimodal online stage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r136-native-encoder-decoder-multimodal-whisper-tiny"></a>

### PyTorch — r136 native encoder decoder multimodal whisper tiny

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-r136-jittor-encoder-decoder-multimodal-whisper-tiny"></a>

### Jittor — r136 jittor encoder decoder multimodal whisper tiny

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-b-r154-native-kv-official-storage"></a>

### PyTorch — b r154 native kv official storage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 12 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 9 |
| [tests/kernels/attention/test_minimax_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_minimax_m3.py) | 3 |

<a id="execution-b-r154-native-kv-write-attention"></a>

### PyTorch — b r154 native kv write attention

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-b-r154-jittor-kv-official-storage"></a>

### Jittor — b r154 jittor kv official storage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 12 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 9 |
| [tests/kernels/attention/test_minimax_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_minimax_m3.py) | 3 |

<a id="execution-b-r154-jittor-kv-write-attention"></a>

### Jittor — b r154 jittor kv write attention

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Only six deterministic 129Token/H2/D128 two-block CUDA fixtures after the private binding write. Cache and Attention Native/Jittor Max/Mean/P99/RMSE0; both have matching nonzero rounding error versus separately disclosed FP64 analytic reference. No numerical threshold/performance/full model assertion.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| float32_NHD_cache (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_NHD_attention (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_HND_cache (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_HND_attention (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_NHD_cache (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_NHD_attention (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_HND_cache (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_HND_attention (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_NHD_cache (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_NHD_attention (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_HND_cache (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_HND_attention (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"actual_kernel": "unchanged pinned Triton unified_attention", "all_cache_exact_expected": true, "all_original_backing_and_stride_preserved": true, "cases": 6, "official_and_storage_nodes_each": 12, "physical_block_table": [[1, 0]]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-b-r154-jittor-kv-attention-float32"></a>

### Jittor — b r154 jittor kv attention float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r154-jittor-kv-attention-float16"></a>

### Jittor — b r154 jittor kv attention float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r154-jittor-kv-attention-bfloat16"></a>

### Jittor — b r154 jittor kv attention bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r154-native-kv-acceptance-bundle"></a>

### PyTorch — b r154 native kv acceptance bundle

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 18 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 9 |
| [tests/kernels/attention/test_minimax_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_minimax_m3.py) | 3 |

<a id="execution-b-r154-jittor-kv-acceptance-bundle"></a>

### Jittor — b r154 jittor kv acceptance bundle

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 18 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Only six deterministic 129Token/H2/D128 two-block CUDA fixtures after the private binding write. Cache and Attention Native/Jittor Max/Mean/P99/RMSE0; both have matching nonzero rounding error versus separately disclosed FP64 analytic reference. No numerical threshold/performance/full model assertion.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| float32_NHD_cache (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_NHD_attention (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_HND_cache (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_HND_attention (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_NHD_cache (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_NHD_attention (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_HND_cache (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_HND_attention (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_NHD_cache (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_NHD_attention (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_HND_cache (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_HND_attention (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"actual_kernel": "unchanged pinned Triton unified_attention", "all_cache_exact_expected": true, "all_original_backing_and_stride_preserved": true, "cases": 6, "official_and_storage_nodes_each": 12, "physical_block_table": [[1, 0]]}
Nonfinite: {"jittor": 0, "native": 0}

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 9 |
| [tests/kernels/attention/test_minimax_m3.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/attention/test_minimax_m3.py) | 3 |

<a id="execution-r158-native-apc-table"></a>

### PyTorch — r158 native apc table

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r158-jittor-apc-table"></a>

### Jittor — r158 jittor apc table

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Full151936-vocab FP32 compute_logits return at first scheduler step of each original generate call; each actually one request. Exact requestID/promptTokens/logicalpositions/computedcount/logitsindex/row/stage/dtype mapping retained privately. Complete all output TokenIDs/text/cachecounts separately audited. Later Raw/Processed/Logprobs/KVbytes NOT_COLLECTED.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_scheduler_step_0 (torch.float32 compute_logits return; storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_scheduler_step_1 (torch.float32 compute_logits return; storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"actual_sampled_scheduler_rows": [1, 1], "cache": {"actual_shared_blocks": 100, "block_size": 16, "table_cache_tokens": [0, 1600]}, "complete_Token_IDs_and_text": "Retained verbatim in private pair audit/result; no re-encoding", "complete_original_requests": 2, "requests": [{"cache_tokens": 0, "call": 1, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 100, "native_finish": "length", "native_tokens": 100, "row": 0, "stage": "table", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 1600, "call": 2, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 100, "native_finish": "length", "native_tokens": 100, "row": 0, "stage": "table", "text_equal": true, "tokens_equal": true}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r158-native-apc-second"></a>

### PyTorch — r158 native apc second

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r158-jittor-apc-second"></a>

### Jittor — r158 jittor apc second

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Full151936-vocab FP32 compute_logits return at first scheduler step of each original generate call; each actually one request. Exact requestID/promptTokens/logicalpositions/computedcount/logitsindex/row/stage/dtype mapping retained privately. Complete all output TokenIDs/text/cachecounts separately audited. Later Raw/Processed/Logprobs/KVbytes NOT_COLLECTED.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_scheduler_step_0 (torch.float32 compute_logits return; storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_scheduler_step_1 (torch.float32 compute_logits return; storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| first_scheduler_step_2 (torch.float32 compute_logits return; storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"actual_sampled_scheduler_rows": [1, 1, 1], "cache": {"baseline_actual_APC": true, "baseline_cache_tokens": [0, 112, 112, 112], "cached_tokens": [112, 112, 112, 112], "first_cached_scheduler_request_real_shared_blocks": 7, "original_generated_same": true, "other_three_physical_block_IDs": "NOT_COLLECTED", "warmup_cache_tokens": 0}, "complete_Token_IDs_and_text": "Retained verbatim in private pair audit/result; no re-encoding", "complete_original_requests": 9, "requests": [{"cache_tokens": 0, "call": 1, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 0, "stage": "original_default", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 1, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 1, "stage": "original_default", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 1, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 2, "stage": "original_default", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 1, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 3, "stage": "original_default", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 0, "call": 1, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 0, "stage": "explicit_cached", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 2, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 0, "stage": "explicit_cached", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 2, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 1, "stage": "explicit_cached", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 2, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 2, "stage": "explicit_cached", "text_equal": true, "tokens_equal": true}, {"cache_tokens": 112, "call": 2, "first_divergence_1based": null, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "row": 3, "stage": "explicit_cached", "text_equal": true, "tokens_equal": true}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r163-native-multimodal-online-skip-profile"></a>

### PyTorch — r163 native multimodal online skip profile

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r163-jittor-multimodal-online-skip-profile"></a>

### Jittor — r163 jittor multimodal online skip profile

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Two full first-generated-position BF16 Raw returns storedFP32, laterRaw/Processed/Logprobs/KV/visualfloats NOT_COLLECTED

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| first_prefill_0 (BF16 compute_logits before sampler; storedfloat32) | 0.34375 | 0.0573294516064371 | 0.1875 | 0.07262379533368665 | 0.9586705800444029 |
| first_prefill_1 (BF16 compute_logits before sampler; storedfloat32) | 0.34375 | 0.0573294516064371 | 0.1875 | 0.07262379533368665 | 0.9586705800444029 |

Discrete: {"0": {"first_divergence_1based": 22, "jittor_finish_reason": "length", "jittor_text": "Based on the image provided, here is a detailed description of its contents:\n\nThe image captures a serene and expansive natural landscape, dominated by a wooden boardwalk that", "jittor_tokens": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 8794, 1447, 785, 2168, 40155, 264, 94763, 323, 60738, 5810, 18414, 11, 29701, 553, 264, 22360, 4479, 19059, 429], "native_finish_reason": "length", "native_text": "Based on the image provided, here is a detailed description of its contents:\n\nThe image captures a serene and picturesque natural landscape, dominated by a wooden boardwalk that", "native_tokens": [28715, 389, 279, 2168, 3897, 11, 1588, 374, 264, 11682, 4008, 315, 1181, 8794, 1447, 785, 2168, 40155, 264, 94763, 323, 73901, 5810, 18414, 11, 29701, 553, 264, 22360, 4479, 19059, 429], "tokens_equal": false}, "1": {"first_divergence_1based": 14, "jittor_finish_reason": "length", "jittor_text": "This image captures a serene and picturesque natural landscape. Here's a detailed breakdown of what's in the scene:\n\n- **Central Focus**: A wooden boardwalk or", "jittor_tokens": [1986, 2168, 40155, 264, 94763, 323, 73901, 5810, 18414, 13, 5692, 594, 264, 11682, 29985, 315, 1128, 594, 304, 279, 6109, 1447, 12, 3070, 43403, 25806, 95518, 362, 22360, 4479, 19059, 476], "native_finish_reason": "length", "native_text": "This image captures a serene and picturesque natural landscape. Here's a breakdown of what's in the scene:\n\n- **The Wooden Boardwalk**: A wooden boardwalk", "native_tokens": [1986, 2168, 40155, 264, 94763, 323, 73901, 5810, 18414, 13, 5692, 594, 264, 29985, 315, 1128, 594, 304, 279, 6109, 1447, 12, 3070, 785, 62492, 8751, 19059, 95518, 362, 22360, 4479, 19059], "tokens_equal": false}}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-b-r166-native-concat-mla-original-storage"></a>

### PyTorch — b r166 native concat mla original storage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 36 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 4 |
| [tests/kernels/test_concat_mla_q.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_concat_mla_q.py) | 32 |

<a id="execution-b-r166-jittor-concat-mla-original-storage"></a>

### Jittor — b r166 jittor concat mla original storage

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 36 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

Eight complete paired deterministic active-output16bit arrays within four storage regressions, finite Max/Mean/P99/RMSE0 and exact NaN/Inf masks/payload bits. This is copy-operator semantics, not a model bitwise-equality requirement or paired RNG claim for32 official nodes.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| deterministic_copy_0 (torch.float16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_1 (torch.float16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_2 (torch.bfloat16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_3 (torch.bfloat16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_4 (torch.float16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_5 (torch.float16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_6 (torch.bfloat16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| deterministic_copy_7 (torch.bfloat16 copied16bit; finite metrics only) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"backing_strides_offsets_and_padding_preserved": true, "bit_mismatch_count": 0, "intentional_NaN_Inf_and_signedzero_payloads_preserved": true, "sampled_full_bit_arrays": 8}
Nonfinite: {"per_sample_counts": [{"nan": 952, "negative_inf": 191, "positive_inf": 191}, {"nan": 964, "negative_inf": 195, "positive_inf": 191}, {"nan": 572, "negative_inf": 190, "positive_inf": 190}, {"nan": 584, "negative_inf": 190, "positive_inf": 190}, {"nan": 3812, "negative_inf": 763, "positive_inf": 763}, {"nan": 3860, "negative_inf": 779, "positive_inf": 763}, {"nan": 2288, "negative_inf": 762, "positive_inf": 762}, {"nan": 2336, "negative_inf": 762, "positive_inf": 762}], "policy": "Intentional NaN/Inf bitpatterns are test inputs and copied unchanged, not an unexpected numerical failure. Metrics describe finite paired values only; NaN/Inf masks and original16bit payloads match."}

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 4 |
| [tests/kernels/test_concat_mla_q.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/kernels/test_concat_mla_q.py) | 32 |

<a id="execution-b-r166-native-existing-kv-write-attention"></a>

### PyTorch — b r166 native existing kv write attention

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-b-r166-jittor-existing-kv-write-attention"></a>

### Jittor — b r166 jittor existing kv write attention

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Six deterministic129Token/H2/D128/two-block fixtures; paired cache/Attention Max/Mean/P99/RMSE0. Matching nonzero rounding versus separately recorded FP64 reference retained; no performance/full model claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| float32_NHD_cache (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_NHD_attention (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_HND_cache (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float32_HND_attention (torch.float32 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_NHD_cache (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_NHD_attention (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_HND_cache (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| float16_HND_attention (torch.float16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_NHD_cache (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_NHD_attention (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_HND_cache (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bfloat16_HND_attention (torch.bfloat16 storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"all_cache_exact_expected": true, "all_original_backing_and_stride_preserved": true, "cases": 6, "physical_block_table": [[1, 0]]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-b-r166-jittor-existing-kv-attention-float32"></a>

### Jittor — b r166 jittor existing kv attention float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r166-jittor-existing-kv-attention-float16"></a>

### Jittor — b r166 jittor existing kv attention float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r166-jittor-existing-kv-attention-bfloat16"></a>

### Jittor — b r166 jittor existing kv attention bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-r160-native-chatbot-legacy"></a>

### PyTorch — r160 native chatbot legacy

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r160-jittor-chatbot-legacy"></a>

### Jittor — r160 jittor chatbot legacy

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Complete actualacceptedToken/text/finish history and originalUIconditions. 2 request-matched firstprefill151936-vocabFP32 rows; exactrequest/internalID/inputTokens/history/positions/row/stage/scheduling/dtype checkedprivately. LaterRaw/ProcessedLogits/Logprobs/KVbytes NOT_COLLECTED. No universal numerical threshold/bitwise/quality/performance promise.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| legacy_turn1 (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| legacy_turn2 (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"legacy": [{"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["length", "length"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [128, 128], "phase": "legacy_turn1"}, {"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["length", "length"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [128, 128], "phase": "legacy_turn2"}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r160-native-chatbot-openai"></a>

### PyTorch — r160 native chatbot openai

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r160-jittor-chatbot-openai"></a>

### Jittor — r160 jittor chatbot openai

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Complete actualacceptedToken/text/finish history and originalUIconditions. 5 request-matched firstprefill151936-vocabFP32 rows; exactrequest/internalID/inputTokens/history/positions/row/stage/scheduling/dtype checkedprivately. LaterRaw/ProcessedLogits/Logprobs/KVbytes NOT_COLLECTED. No universal numerical threshold/bitwise/quality/performance promise.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| chat_turn1 (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| chat_turn2 (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| streamlit_initial_probe (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| streamlit_turn1 (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| streamlit_turn2 (torch.float32 fullcompute_logits returnedfirstprefill;storedfloat32) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Discrete: {"chat": [{"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["stop", "stop"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [12, 12], "phase": "chat_turn1"}, {"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["stop", "stop"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [3, 3], "phase": "chat_turn2"}], "streamlit": [{"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["stop", "stop"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [10, 10], "phase": "streamlit_initial_probe"}, {"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["stop", "stop"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [8, 8], "phase": "streamlit_turn1"}, {"complete_actual_TokenIDs_and_text": "Preserved in private audit/accepted-output receipts; not re-encoded", "finish_reasons": ["stop", "stop"], "first_divergence_1based": null, "full_text_match": true, "full_token_match": true, "lengths": [3, 3], "phase": "streamlit_turn2"}]}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r160-native-chatbot-legacy-supplemental"></a>

### PyTorch — r160 native chatbot legacy supplemental

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r166-native-e5-v1-official"></a>

### PyTorch — r166 native e5 v1 official

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r166-jittor-e5-v1-initialization-failure"></a>

### Jittor — r166 jittor e5 v1 initialization failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r173-jittor-e5-v1-official"></a>

### Jittor — r173 jittor e5 v1 official

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All original four prompt inputs and all1536 normalized FP32 embedding elements; same checkpoint/tokenizer/inputIDs/config/GPU, exact original source. Descriptive full-vector L2 without threshold; no V2/online/other-model claim.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| full_normalized_embeddings (torch.float32 actual model and output;storedfloat32) | 7.351674139499664e-05 | 1.495262930006902e-05 | 5.4215686395764366e-05 | 1.9313811785376482e-05 | 0.020393038157168922 |

Discrete: {"Raw_logits": "NOT_APPLICABLE: final pooling-vector interface", "all_outputs_finished": true, "all_prompt_TokenIDs_equal": true, "dimension": 384, "generated_TokenIDs": "NOT_APPLICABLE: pooling outputs embeddings, not generated tokens", "original_prompt_count": 4, "output_vector_count": 4}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-b-r172-native-bert-storage-regressions"></a>

### PyTorch — b r172 native bert storage regressions

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 9 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 9 |

<a id="execution-b-r172-jittor-bert-storage-regressions"></a>

### Jittor — b r172 jittor bert storage regressions

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 9 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

| Original test file | Selected nodes |
|---|---|
| [](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/) | 9 |

<a id="execution-b-r172-jittor-existing-kv-attention"></a>

### Jittor — b r172 jittor existing kv attention

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 6 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-b-r172-jittor-existing-kv-attention-float32"></a>

### Jittor — b r172 jittor existing kv attention float32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r172-jittor-existing-kv-attention-float16"></a>

### Jittor — b r172 jittor existing kv attention float16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r172-jittor-existing-kv-attention-bfloat16"></a>

### Jittor — b r172 jittor existing kv attention bfloat16

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM Not recorded, torch API Not recorded.


<a id="execution-b-r176-native-e5-online-base64"></a>

### PyTorch — b r176 native e5 online base64

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-b-r176-jittor-e5-online-base64"></a>

### Jittor — b r176 jittor e5 online base64

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-b-r176-native-e5-online-bytes"></a>

### PyTorch — b r176 native e5 online bytes

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-b-r176-jittor-e5-online-bytes"></a>

### Jittor — b r176 jittor e5 online bytes

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-b-r176-native-e5-online-sdk"></a>

### PyTorch — b r176 native e5 online sdk

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch Not recorded.


<a id="execution-b-r176-jittor-e5-online-sdk"></a>

### Jittor — b r176 jittor e5 online sdk

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.

Descriptive L2 audit (no numerical PASS threshold)

Every element of actual successful returned responses only; failed/not-run configurations have no fabricated vectors. SDK full returned response only, HTTP bytes NC; requests clients full wire independently decoded.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| complete_returned_vectors (FP32 model; original response formats decoded to FP32 final vectors) | 8.498318493366241e-05 | 1.547903794355913e-05 | 6.281718611717231e-05 | 2.0581637562940557e-05 | 0.01546834952293863 |

Discrete: {"Jittor_attempted_requests": 1, "Jittor_returned_requests": 1, "Native_completed_requests": 1, "original_source": "examples/pooling/embed/openai_embedding_client.py", "output_dimension": 384, "per_response_matches": [{"body_bytes": null, "decoded_sha256": "3e7c01681ae3ed2c73660ecc0f980b0ac833792eada38945a5bba18eedf2ee69", "embed_dtype": "float32", "encoding_format": "SDK_default_returned_float_vectors_wire_NOT_COLLECTED", "endianness": "SDK_returned_list_not_wire", "index": 0, "input": ["Hello my name is", "The best thing about vLLM is that it supports many different models"], "jittor_decoded_sha256": "df5a1f88406b28cf227dbd0a4e417c60e714301dfa821ab2128d62559413c8fb", "jittor_wire_sha256": null, "metrics": {"elements": 768, "max_abs": 8.498318493366241e-05, "mean_abs": 1.547903794355913e-05, "nonfinite": {"jittor": 0, "native": 0}, "p99_abs": 6.281718611717231e-05, "relative_error": {"definition": "abs(J-N)/abs(N),Native!=0,no epsilon floor", "max": 0.24315287407588054, "mean": 0.0017482213389124026, "p99": 0.01546834952293863, "zero_reference_count": 0}, "rmse": 2.0581637562940557e-05, "shape": [2, 384]}, "wire_scope": "NOT_COLLECTED; SDK original response and original kwargs captured, transport observer not reached", "wire_sha256": null}], "unexecuted_original_requests": 0}
Nonfinite: {"jittor": 0, "native": 0}


Reproduction commands and acceptance criteria: [testing](testing.en.md). Machine records, file digests and external raw-log locations are for maintainers: [record format](../support/README.en.md).
