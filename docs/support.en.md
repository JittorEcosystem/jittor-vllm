# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Start with executed tests and their scope. Adapter host tests check registration, versions and tooling: run `python tools/run_host_tests.py`; they do not establish CPU inference. Official records below remain bound to their recorded source baseline, not every later installation. Commands, node IDs and baseline commits: [testing](testing.en.md).

| Official test group | Jittor passed / failed / skipped | Native PyTorch passed / failed / skipped | Scope |
|---|---|---|---|
| Parameters and data structures | 71 / 0 / 0 | 71 / 0 / 0 | Host contracts, not model forward |
| Output contracts and comparison count | 14 / 0 / 0 | 14 / 0 / 0 | Mixed CPU structures and RTX 4090 CUDA operations; not every node is a CUDA numerical test |

These are the same selected nodes in two runtimes, not twice as many capabilities. Matching official assertions is not a complete intermediate-tensor comparison. Collected files, skips, xfails and discovery entries are not passes. [Original evidence](../support/results.json) is preserved; no new device execution is claimed here.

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

## Support matrix

Unit tests are one aggregate item; detailed nodes and execution scope are in the linked testing guide. Partial means selected assertions passed, not the full suite. Examples are grouped by task directory; scripts and model/backend variants remain in the linked upstream directory and per-target records.

Example tasks are accepted against representative configurations selected before execution, not every script in the directory. Record the script, model, precision and chip. Unselected or hardware-unavailable configurations remain unverified and do not block acceptance of the selected configuration. Partial describes coverage, not failure of the representative configuration; results do not extend to other models or chips.

| Item | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Unit tests](testing.en.md) | partial | partial | unverified | unverified |
| [examples/applications/api_server](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server) | unverified | unverified | unverified | unverified |
| [examples/applications/chatbot](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot) | unverified | unverified | unverified | unverified |
| [examples/applications/rag](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag) | unverified | unverified | unverified | unverified |
| [examples/basic/offline_inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference) | unverified | unverified | unverified | unverified |
| [examples/basic/online_serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving) | unverified | unverified | unverified | unverified |
| [examples/deployment](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_encoder](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/disaggregated_serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/ec_both_encoder](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/example_connector](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/flexkv_connector](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/kv_load_failure_recovery_offline](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/lmcache](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache) | unverified | unverified | unverified | unverified |
| [examples/disaggregated/mooncake_connector](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector) | unverified | unverified | unverified | unverified |
| [examples/features/automatic_prefix_caching](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching) | unverified | unverified | unverified | unverified |
| [examples/features/batch_invariance](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance) | unverified | unverified | unverified | unverified |
| [examples/features/context_extension](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension) | unverified | unverified | unverified | unverified |
| [examples/features/data_parallel](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel) | unverified | unverified | unverified | unverified |
| [examples/features/kv_events](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events) | unverified | unverified | unverified | unverified |
| [examples/features/logits_processor](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor) | unverified | unverified | unverified | unverified |
| [examples/features/lora](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora) | unverified | unverified | unverified | unverified |
| [examples/features/pause_resume](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume) | unverified | unverified | unverified | unverified |
| [examples/features/profiling](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling) | unverified | unverified | unverified | unverified |
| [examples/features/prompt_embed](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed) | unverified | unverified | unverified | unverified |
| [examples/features/reset_kv](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv) | unverified | unverified | unverified | unverified |
| [examples/features/sharded_state](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state) | unverified | unverified | unverified | unverified |
| [examples/features/speculative_decoding](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding) | unverified | unverified | unverified | unverified |
| [examples/features/structured_outputs](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs) | unverified | unverified | unverified | unverified |
| [examples/features/tensorize_vllm_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | unverified | unverified | unverified | unverified |
| [examples/features/torchrun](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun) | unverified | unverified | unverified | unverified |
| [examples/generate](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate) | unverified | unverified | unverified | unverified |
| [examples/generate/multimodal](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal) | unverified | unverified | unverified | unverified |
| [examples/observability/metrics](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics) | unverified | unverified | unverified | unverified |
| [examples/observability/opentelemetry](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry) | unverified | unverified | unverified | unverified |
| [examples/pooling/classify](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify) | unverified | unverified | unverified | unverified |
| [examples/pooling/embed](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed) | unverified | unverified | unverified | unverified |
| [examples/pooling/plugin](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin) | unverified | unverified | unverified | unverified |
| [examples/pooling/reward](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward) | unverified | unverified | unverified | unverified |
| [examples/pooling/score](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_classify](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify) | unverified | unverified | unverified | unverified |
| [examples/pooling/token_embed](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed) | unverified | unverified | unverified | unverified |
| [examples/ray_serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving) | unverified | unverified | unverified | unverified |
| [examples/ray_serving/elastic_ep](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep) | unverified | unverified | unverified | unverified |
| [examples/reasoning](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning) | unverified | unverified | unverified | unverified |
| [examples/rl](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl) | unverified | unverified | unverified | unverified |
| [examples/scale_out](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out) | unverified | unverified | unverified | unverified |
| [examples/speech_to_text/openai](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai) | unverified | unverified | unverified | unverified |
| [examples/speech_to_text/realtime](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime) | unverified | unverified | unverified | unverified |
| [examples/tool_calling](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling) | unverified | unverified | unverified | unverified |
