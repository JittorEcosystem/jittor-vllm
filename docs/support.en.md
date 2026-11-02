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

## Accepted test scenarios (listed assertions only)

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Sampling parameter validation / 采样参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [RequestOutput forward compatibility / 输出对象前向兼容](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Logprob data structures / logprob 数据结构](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Trace replay parameter validation / trace 参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Request input bounds / 请求输入边界](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Scalar type bounds / 标量类型数值范围](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [Attention backend registry / 注意力后端注册](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | supported<br>Linux x86_64 | unverified | unverified | unverified |
| [CUDA comparison count / CUDA 比较计数](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | unverified | supported<br>NVIDIA GeForce RTX 4090 | unverified | unverified |
| [Output conversion and sampling masks / 输出转换与采样掩码](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py)<br>Limits: Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | unverified | supported<br>NVIDIA GeForce RTX 4090 | unverified | unverified |

## Capabilities pending acceptance

Discovered from upstream docs, examples, interface tests and model registries; discovery does not imply implementation. Entries can overlap.

### Task examples and serving interfaces

These rows identify official examples and interface test areas. They are not whole-service acceptance; protocol variants and worker/device execution need separate cases.

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [automatic prefix caching](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py) | unverified | unverified | unverified | unverified |
| [batch invariance](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance/reproducibility_offline.py) | unverified | unverified | unverified | unverified |
| [context extension](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension/context_extension_offline.py) | unverified | unverified | unverified | unverified |
| [kv events](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events/kv_events_subscriber.py) | unverified | unverified | unverified | unverified |
| [logging configuration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md) | unverified | unverified | unverified | unverified |
| [logits processor](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/README.md) | unverified | unverified | unverified | unverified |
| [lora](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora/lora_with_quantization_offline.py) | unverified | unverified | unverified | unverified |
| [openai batch](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch/README.md) | unverified | unverified | unverified | unverified |
| [pause resume](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume/data_parallel_pause_resume.py) | unverified | unverified | unverified | unverified |
| [profiling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling/run_one_batch_offline.py) | unverified | unverified | unverified | unverified |
| [prompt embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py) | unverified | unverified | unverified | unverified |
| [reset kv](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv/reset_kv_offline.py) | unverified | unverified | unverified | unverified |
| [sharded state](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state/load_sharded_state_offline.py) | unverified | unverified | unverified | unverified |
| [speculative decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/extract_hidden_states_offline.py) | unverified | unverified | unverified | unverified |
| [structured outputs](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs/README.md) | unverified | unverified | unverified | unverified |
| [tensorize vllm model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | unverified | unverified | unverified | unverified |
| [torchrun](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun/torchrun_dp_example_offline.py) | unverified | unverified | unverified | unverified |
| [offline inference/README](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/README.md) | unverified | unverified | unverified | unverified |
| [offline inference/basic](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/basic.py) | unverified | unverified | unverified | unverified |
| [offline inference/classify](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/classify.py) | unverified | unverified | unverified | unverified |
| [offline inference/embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/embed.py) | unverified | unverified | unverified | unverified |
| [offline inference/score](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/score.py) | unverified | unverified | unverified | unverified |
| [anthropic](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/anthropic/test_anthropic_messages_conversion.py) | unverified | unverified | unverified | unverified |
| [cohere](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_api_router.py) | unverified | unverified | unverified | unverified |
| [generate/generative scoring](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/generate/generative_scoring/test_generative_scoring.py) | unverified | unverified | unverified | unverified |
| [launchers](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_cli_args.py) | unverified | unverified | unverified | unverified |
| [launchers/api server](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/api_server/test_api_server_process_manager.py) | unverified | unverified | unverified | unverified |
| [llm](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_accuracy.py) | unverified | unverified | unverified | unverified |
| [llm/offline mode](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/offline_mode/test_offline_mode.py) | unverified | unverified | unverified | unverified |
| [multimodal/llm](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_chat.py) | unverified | unverified | unverified | unverified |
| [multimodal/openai](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_audio.py) | unverified | unverified | unverified | unverified |
| [openai](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_async_tokenization.py) | unverified | unverified | unverified | unverified |
| [openai/chat completion](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_batched_chat_completions.py) | unverified | unverified | unverified | unverified |
| [openai/completion](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_completion.py) | unverified | unverified | unverified | unverified |
| [openai/correctness](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/correctness/test_lmeval.py) | unverified | unverified | unverified | unverified |
| [openai/models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/models/test_models.py) | unverified | unverified | unverified | unverified |
| [openai/parser](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/parser/test_harmony_render_parity.py) | unverified | unverified | unverified | unverified |
| [openai/responses](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_basic.py) | unverified | unverified | unverified | unverified |
| [pooling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/test_factories.py) | unverified | unverified | unverified | unverified |
| [pooling/basic](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/basic/test_encode.py) | unverified | unverified | unverified | unverified |
| [pooling/classify](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/classify/test_offline.py) | unverified | unverified | unverified | unverified |
| [pooling/embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_cohere_online.py) | unverified | unverified | unverified | unverified |
| [pooling/reward](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/reward/test_token_reward_offline.py) | unverified | unverified | unverified | unverified |
| [pooling/scoring](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_bi_encoder_offline.py) | unverified | unverified | unverified | unverified |
| [pooling/token classify](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_classify/test_offline.py) | unverified | unverified | unverified | unverified |
| [pooling/token embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_embed/test_offline.py) | unverified | unverified | unverified | unverified |
| [scale out/derender](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/derender/test_derender.py) | unverified | unverified | unverified | unverified |
| [scale out/render](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/render/test_launch_render.py) | unverified | unverified | unverified | unverified |
| [scale out/token in token out](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_generate_stream.py) | unverified | unverified | unverified | unverified |
| [serve/dev](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/dev/rlhf/state_transitions/test_pause_resume.py) | unverified | unverified | unverified | unverified |
| [serve/exception handling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/exception_handling/test_error_sanitization.py) | unverified | unverified | unverified | unverified |
| [serve/instrumentator](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/instrumentator/test_basic.py) | unverified | unverified | unverified | unverified |
| [serve/lora](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/lora/test_lora_adapters.py) | unverified | unverified | unverified | unverified |
| [serve/middleware](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/middleware/test_authentication_middleware.py) | unverified | unverified | unverified | unverified |
| [serve/sagemaker](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/sagemaker/test_sagemaker_handler_overrides.py) | unverified | unverified | unverified | unverified |
| [serve/tokenize](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/tokenize/test_serving_tokenization.py) | unverified | unverified | unverified | unverified |
| [serve/utils](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/utils/test_api_utils.py) | unverified | unverified | unverified | unverified |
| [speech to text](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/test_speech_to_text_cancellation.py) | unverified | unverified | unverified | unverified |
| [speech to text/correctness](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/correctness/test_transcription_api_correctness.py) | unverified | unverified | unverified | unverified |
| [speech to text/realtime](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/realtime/test_realtime_validation.py) | unverified | unverified | unverified | unverified |
| [speech to text/transcription](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_chunk_timestamp_offset.py) | unverified | unverified | unverified | unverified |
| [speech to text/translation](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/translation/test_translation_validation.py) | unverified | unverified | unverified | unverified |
| [tool parsers](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/tool_parsers/test_granite4_tool_parser.py) | unverified | unverified | unverified | unverified |
| [unit tests](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_chat_utils.py) | unverified | unverified | unverified | unverified |
| [weight transfer](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/weight_transfer/test_weight_transfer_llm.py) | unverified | unverified | unverified | unverified |

### Features, quantization and decoding

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Prefix caching](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/automatic_prefix_caching.md) | unverified | unverified | unverified | unverified |
| [LoRA](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/lora.md) | unverified | unverified | unverified | unverified |
| [Multimodal input](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/multimodal_inputs.md) | unverified | unverified | unverified | unverified |
| [Structured output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/structured_outputs.md) | unverified | unverified | unverified | unverified |
| [Tool calling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/tool_calling.md) | unverified | unverified | unverified | unverified |
| [Reasoning output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/reasoning_outputs.md) | unverified | unverified | unverified | unverified |
| [Context extension](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/context_extension.md) | unverified | unverified | unverified | unverified |
| [KV cache offloading](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/kv_offloading_usage.md) | unverified | unverified | unverified | unverified |
| [Sleep/wake resource lifecycle](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/sleep_mode.md) | unverified | unverified | unverified | unverified |
| [Offline generation / 离线生成](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | unverified | unverified | unverified | unverified |
| [Offline chat / 离线聊天](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | unverified | unverified | unverified | unverified |
| [HTTP chat / 聊天服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | unverified | unverified | unverified | unverified |
| [HTTP completions / 补全服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | unverified | unverified | unverified | unverified |
| [Data parallel / 数据并行](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | unverified | unverified | unverified | unverified |
| [Features](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/README.md) | unverified | unverified | unverified | unverified |
| [Batch Invariance](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/batch_invariance.md) | unverified | unverified | unverified | unverified |
| [Custom Arguments](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_arguments.md) | unverified | unverified | unverified | unverified |
| [Custom Logits Processors](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_logitsprocs.md) | unverified | unverified | unverified | unverified |
| [Disaggregated Encoder](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_encoder.md) | unverified | unverified | unverified | unverified |
| [Disaggregated Prefilling (experimental)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_prefill.md) | unverified | unverified | unverified | unverified |
| [IndexCache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/index_cache.md) | unverified | unverified | unverified | unverified |
| [Interleaved Thinking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/interleaved_thinking.md) | unverified | unverified | unverified | unverified |
| [MooncakeConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_connector_usage.md) | unverified | unverified | unverified | unverified |
| [MooncakeStoreConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_store_connector_usage.md) | unverified | unverified | unverified | unverified |
| [MoRIIOConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/moriio_connector_usage.md) | unverified | unverified | unverified | unverified |
| [NixlConnector Compatibility Matrix](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_compatibility.md) | unverified | unverified | unverified | unverified |
| [NixlConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_usage.md) | unverified | unverified | unverified | unverified |
| [Per-Request Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/per_request_metrics.md) | unverified | unverified | unverified | unverified |
| [Prompt Embedding Inputs](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/prompt_embeds.md) | unverified | unverified | unverified | unverified |
| [Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/README.md) | unverified | unverified | unverified | unverified |
| [AutoAWQ](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/auto_awq.md) | unverified | unverified | unverified | unverified |
| [b12x Linear and MoE Backends](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/b12x.md) | unverified | unverified | unverified | unverified |
| [BitsAndBytes](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/bnb.md) | unverified | unverified | unverified | unverified |
| [FP8 ViT Encoder Attention](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/fp8_vit_attn.md) | unverified | unverified | unverified | unverified |
| [GGUF](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gguf.md) | unverified | unverified | unverified | unverified |
| [GPTQModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gptqmodel.md) | unverified | unverified | unverified | unverified |
| [Intel Quantization Support](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/inc.md) | unverified | unverified | unverified | unverified |
| [LLM Compressor](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/README.md) | unverified | unverified | unverified | unverified |
| [FP8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/fp8.md) | unverified | unverified | unverified | unverified |
| [INT4 W4A16](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int4.md) | unverified | unverified | unverified | unverified |
| [INT8 W4A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w4a8.md) | unverified | unverified | unverified | unverified |
| [INT8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w8a8.md) | unverified | unverified | unverified | unverified |
| [NVIDIA Model Optimizer](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/modelopt.md) | unverified | unverified | unverified | unverified |
| [Online Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/online.md) | unverified | unverified | unverified | unverified |
| [Quantized KV Cache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quantized_kvcache.md) | unverified | unverified | unverified | unverified |
| [AMD Quark](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quark.md) | unverified | unverified | unverified | unverified |
| [TorchAO](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/torchao.md) | unverified | unverified | unverified | unverified |
| [Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/README.md) | unverified | unverified | unverified | unverified |
| [Per-Request Acceptance Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/acceptance_metrics.md) | unverified | unverified | unverified | unverified |
| [Adaptive Verification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/adaptive_verification.md) | unverified | unverified | unverified | unverified |
| [Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/draft_model.md) | unverified | unverified | unverified | unverified |
| [Dynamic Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/dynamic_speculative_decoding.md) | unverified | unverified | unverified | unverified |
| [EAGLE Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/eagle.md) | unverified | unverified | unverified | unverified |
| [Hidden State Extraction](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/extract_hidden_states.md) | unverified | unverified | unverified | unverified |
| [MLP Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mlp.md) | unverified | unverified | unverified | unverified |
| [MTP (Multi-Token Prediction)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mtp.md) | unverified | unverified | unverified | unverified |
| [N-Gram Speculation](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/n_gram.md) | unverified | unverified | unverified | unverified |
| [Parallel Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/parallel_draft_model.md) | unverified | unverified | unverified | unverified |
| [vLLM-Project/Speculators](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/speculators.md) | unverified | unverified | unverified | unverified |
| [Suffix Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/suffix.md) | unverified | unverified | unverified | unverified |

### Model architecture declarations

Static registry declarations are shown by group below. 50 previously-supported declarations are excluded from current candidate rows. Names may overlap across groups; neither declaration counts nor test-file counts are a support rate.

An architecture declaration is not acceptance of any checkpoint, precision, quantization or hardware combination. External-plugin declarations also require the relevant plugin. Expand a group to inspect each pending row and its pinned source.

<details>
<summary>Embedding architectures (33)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L220) | unverified | unverified | unverified | unverified |
| [BertForMaskedLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L221) | unverified | unverified | unverified | unverified |
| [BertSpladeSparseEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L222) | unverified | unverified | unverified | unverified |
| [BgeM3EmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L223) | unverified | unverified | unverified | unverified |
| [DeciLMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L224) | unverified | unverified | unverified | unverified |
| [DeepseekV3BidirectionalModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L225) | unverified | unverified | unverified | unverified |
| [Gemma2Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L226) | unverified | unverified | unverified | unverified |
| [Gemma3TextModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L227) | unverified | unverified | unverified | unverified |
| [GlmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L228) | unverified | unverified | unverified | unverified |
| [GteModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L229) | unverified | unverified | unverified | unverified |
| [GteNewModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L230) | unverified | unverified | unverified | unverified |
| [JinaEmbeddingsV5Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L231) | unverified | unverified | unverified | unverified |
| [LlamaBidirectionalModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L232) | unverified | unverified | unverified | unverified |
| [LlamaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L233) | unverified | unverified | unverified | unverified |
| [MistralModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L240) | unverified | unverified | unverified | unverified |
| [ModernBertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L241) | unverified | unverified | unverified | unverified |
| [NomicBertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L242) | unverified | unverified | unverified | unverified |
| [Phi3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L243) | unverified | unverified | unverified | unverified |
| [Qwen2Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L244) | unverified | unverified | unverified | unverified |
| [Qwen2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L245) | unverified | unverified | unverified | unverified |
| [RobertaForMaskedLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L246) | unverified | unverified | unverified | unverified |
| [RobertaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L247) | unverified | unverified | unverified | unverified |
| [TeleChat2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L248) | unverified | unverified | unverified | unverified |
| [VoyageQwen3BidirectionalEmbedModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L249) | unverified | unverified | unverified | unverified |
| [XLMRobertaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L253) | unverified | unverified | unverified | unverified |
| [CLIPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L255) | unverified | unverified | unverified | unverified |
| [ColPaliForRetrieval](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L256) | unverified | unverified | unverified | unverified |
| [LlamaNemotronVLModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L257) | unverified | unverified | unverified | unverified |
| [LlavaNextForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L258) | unverified | unverified | unverified | unverified |
| [Phi3VForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L262) | unverified | unverified | unverified | unverified |
| [Qwen2VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L263) | unverified | unverified | unverified | unverified |
| [SiglipModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L264) | unverified | unverified | unverified | unverified |
| [Terratorch](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L268) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Late-interaction architectures (11)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [HF_ColBERT](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L273) | unverified | unverified | unverified | unverified |
| [ColBERTModernBertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L274) | unverified | unverified | unverified | unverified |
| [ColBERTJinaRobertaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L275) | unverified | unverified | unverified | unverified |
| [ColBERTLfm2Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L276) | unverified | unverified | unverified | unverified |
| [JinaForRanking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L277) | unverified | unverified | unverified | unverified |
| [ColModernVBertForRetrieval](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L279) | unverified | unverified | unverified | unverified |
| [ColPaliForRetrieval](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L280) | unverified | unverified | unverified | unverified |
| [ColQwen3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L281) | unverified | unverified | unverified | unverified |
| [OpsColQwen3Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L282) | unverified | unverified | unverified | unverified |
| [ColQwen3_5](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L283) | unverified | unverified | unverified | unverified |
| [Qwen3VLNemotronEmbedModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L284) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Multimodal architectures (116)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AriaForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L345) | unverified | unverified | unverified | unverified |
| [AudioFlamingo3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L346) | unverified | unverified | unverified | unverified |
| [BagelForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L350) | unverified | unverified | unverified | unverified |
| [BeeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L351) | unverified | unverified | unverified | unverified |
| [Blip2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L352) | unverified | unverified | unverified | unverified |
| [Cohere2VisionForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L353) | unverified | unverified | unverified | unverified |
| [Cosmos3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L357) | unverified | unverified | unverified | unverified |
| [Cosmos3EdgeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L358) | unverified | unverified | unverified | unverified |
| [DeepseekVLV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L362) | unverified | unverified | unverified | unverified |
| [DeepseekOCRForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L363) | unverified | unverified | unverified | unverified |
| [DeepseekOCR2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L364) | unverified | unverified | unverified | unverified |
| [Dots3NoteForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L365) | unverified | unverified | unverified | unverified |
| [UnlimitedOCRForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L369) | unverified | unverified | unverified | unverified |
| [DotsOCRForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L370) | unverified | unverified | unverified | unverified |
| [Eagle2_5_VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L371) | unverified | unverified | unverified | unverified |
| [Ernie4_5_VLMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L375) | unverified | unverified | unverified | unverified |
| [Exaone4_5_ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L379) | unverified | unverified | unverified | unverified |
| [FireRedASR2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L383) | unverified | unverified | unverified | unverified |
| [FunASRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L387) | unverified | unverified | unverified | unverified |
| [FunAudioChatForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L388) | unverified | unverified | unverified | unverified |
| [Gemma3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L392) | unverified | unverified | unverified | unverified |
| [Gemma3nForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L393) | unverified | unverified | unverified | unverified |
| [DiffusionGemmaForBlockDiffusion](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L397) | unverified | unverified | unverified | unverified |
| [Gemma4ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L401) | unverified | unverified | unverified | unverified |
| [Gemma4UnifiedForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L402) | unverified | unverified | unverified | unverified |
| [GlmAsrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L406) | unverified | unverified | unverified | unverified |
| [GLM4VForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L407) | unverified | unverified | unverified | unverified |
| [Glm4vForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L408) | unverified | unverified | unverified | unverified |
| [Glm4vMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L409) | unverified | unverified | unverified | unverified |
| [GlmOcrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L410) | unverified | unverified | unverified | unverified |
| [GraniteSpeechForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L411) | unverified | unverified | unverified | unverified |
| [GraniteSpeechPlusForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L415) | unverified | unverified | unverified | unverified |
| [Granite4VisionForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L419) | unverified | unverified | unverified | unverified |
| [H2OVLChatModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L423) | unverified | unverified | unverified | unverified |
| [InternVLChatModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L424) | unverified | unverified | unverified | unverified |
| [InternS1ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L425) | unverified | unverified | unverified | unverified |
| [InternVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L429) | unverified | unverified | unverified | unverified |
| [InternS1ProForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L433) | unverified | unverified | unverified | unverified |
| [InternS2MobiusForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L437) | unverified | unverified | unverified | unverified |
| [InternS2PreviewForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L441) | unverified | unverified | unverified | unverified |
| [Idefics3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L445) | unverified | unverified | unverified | unverified |
| [IsaacForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L449) | unverified | unverified | unverified | unverified |
| [KananaVForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L450) | unverified | unverified | unverified | unverified |
| [KeyeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L451) | unverified | unverified | unverified | unverified |
| [KeyeVL1_5ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L452) | unverified | unverified | unverified | unverified |
| [KimiVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L456) | unverified | unverified | unverified | unverified |
| [KimiK25ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L457) | unverified | unverified | unverified | unverified |
| [KimiK3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L458) | unverified | unverified | unverified | unverified |
| [MoonshotKimiaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L462) | unverified | unverified | unverified | unverified |
| [MossTranscribeDiarizeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L463) | unverified | unverified | unverified | unverified |
| [LightOnOCRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L467) | unverified | unverified | unverified | unverified |
| [Lfm2VlForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L471) | unverified | unverified | unverified | unverified |
| [Llama4ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L472) | unverified | unverified | unverified | unverified |
| [Llama_Nemotron_Nano_VL](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L473) | unverified | unverified | unverified | unverified |
| [LlavaForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L474) | unverified | unverified | unverified | unverified |
| [LlavaNextForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L475) | unverified | unverified | unverified | unverified |
| [LlavaNextVideoForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L479) | unverified | unverified | unverified | unverified |
| [LlavaOnevisionForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L483) | unverified | unverified | unverified | unverified |
| [LlavaOnevision2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L487) | unverified | unverified | unverified | unverified |
| [MiDashengLMModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L491) | unverified | unverified | unverified | unverified |
| [MiMoV2OmniForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L492) | unverified | unverified | unverified | unverified |
| [MiniMaxM3SparseForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L493) | unverified | unverified | unverified | unverified |
| [MiniCPMO](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L497) | unverified | unverified | unverified | unverified |
| [MiniCPMV](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L498) | unverified | unverified | unverified | unverified |
| [MiniCPMV4_6ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L499) | unverified | unverified | unverified | unverified |
| [Mistral3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L503) | unverified | unverified | unverified | unverified |
| [MolmoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L507) | unverified | unverified | unverified | unverified |
| [Molmo2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L508) | unverified | unverified | unverified | unverified |
| [Moondream3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L509) | unverified | unverified | unverified | unverified |
| [MossAudioModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L510) | unverified | unverified | unverified | unverified |
| [HfMoondream](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L511) | unverified | unverified | unverified | unverified |
| [NemotronH_Nano_VL_V2](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L512) | unverified | unverified | unverified | unverified |
| [NemotronH_Nano_Omni_Reasoning_V3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L513) | unverified | unverified | unverified | unverified |
| [NemotronH_Super_Omni_Reasoning_V3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L514) | unverified | unverified | unverified | unverified |
| [NemotronH_Omni_Reasoning_V3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L515) | unverified | unverified | unverified | unverified |
| [NVLM_D](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L516) | unverified | unverified | unverified | unverified |
| [MuseGlimmerForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L517) | unverified | unverified | unverified | unverified |
| [OpenCUAForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L518) | unverified | unverified | unverified | unverified |
| [OpenPanguVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L519) | unverified | unverified | unverified | unverified |
| [OpenVLAForActionPrediction](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L523) | unverified | unverified | unverified | unverified |
| [Ovis](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L524) | unverified | unverified | unverified | unverified |
| [Ovis2_5](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L525) | unverified | unverified | unverified | unverified |
| [Ovis2_6ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L526) | unverified | unverified | unverified | unverified |
| [Ovis2_6_MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L527) | unverified | unverified | unverified | unverified |
| [PaddleOCRVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L528) | unverified | unverified | unverified | unverified |
| [PaliGemmaForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L532) | unverified | unverified | unverified | unverified |
| [Phi3VForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L536) | unverified | unverified | unverified | unverified |
| [Phi4ForCausalLMV](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L537) | unverified | unverified | unverified | unverified |
| [Phi4MMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L538) | unverified | unverified | unverified | unverified |
| [PixtralForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L539) | unverified | unverified | unverified | unverified |
| [QianfanOCRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L540) | unverified | unverified | unverified | unverified |
| [Qwen2VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L544) | unverified | unverified | unverified | unverified |
| [Qwen2_5_VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L545) | unverified | unverified | unverified | unverified |
| [Qwen2AudioForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L549) | unverified | unverified | unverified | unverified |
| [Qwen2_5OmniModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L553) | unverified | unverified | unverified | unverified |
| [Qwen2_5OmniForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L557) | unverified | unverified | unverified | unverified |
| [Qwen3OmniMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L561) | unverified | unverified | unverified | unverified |
| [Qwen3ASRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L565) | unverified | unverified | unverified | unverified |
| [Qwen3ASRRealtimeGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L569) | unverified | unverified | unverified | unverified |
| [Qwen3VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L570) | unverified | unverified | unverified | unverified |
| [Qwen3VLMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L571) | unverified | unverified | unverified | unverified |
| [Qwen3_5ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L575) | unverified | unverified | unverified | unverified |
| [Qwen3_5MoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L576) | unverified | unverified | unverified | unverified |
| [Qwen4ExpForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L580) | unverified | unverified | unverified | unverified |
| [RForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L584) | unverified | unverified | unverified | unverified |
| [SkyworkR1VChatModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L585) | unverified | unverified | unverified | unverified |
| [SmolVLMForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L586) | unverified | unverified | unverified | unverified |
| [StepVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L587) | unverified | unverified | unverified | unverified |
| [Step3VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L588) | unverified | unverified | unverified | unverified |
| [Step3p7ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L589) | unverified | unverified | unverified | unverified |
| [UltravoxModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L590) | unverified | unverified | unverified | unverified |
| [VoxtralForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L591) | unverified | unverified | unverified | unverified |
| [VoxtralRealtimeGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L592) | unverified | unverified | unverified | unverified |
| [CohereAsrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L594) | unverified | unverified | unverified | unverified |
| [NemotronParseForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L598) | unverified | unverified | unverified | unverified |
| [WhisperForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L602) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Out-of-tree plugin declarations (4)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BartModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L821) | unverified | unverified | unverified | unverified |
| [BartForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L822) | unverified | unverified | unverified | unverified |
| [Florence2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L823) | unverified | unverified | unverified | unverified |
| [MBartForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L824) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Reward model architectures (3)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [InternLM2ForRewardModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L288) | unverified | unverified | unverified | unverified |
| [Qwen2ForRewardModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L289) | unverified | unverified | unverified | unverified |
| [Qwen2ForProcessRewardModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L290) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Sequence classification architectures (10)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BertForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L315) | unverified | unverified | unverified | unverified |
| [GPT2ForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L316) | unverified | unverified | unverified | unverified |
| [GteNewForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L317) | unverified | unverified | unverified | unverified |
| [JambaForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L321) | unverified | unverified | unverified | unverified |
| [LlamaBidirectionalForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L322) | unverified | unverified | unverified | unverified |
| [ModernBertForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L326) | unverified | unverified | unverified | unverified |
| [RobertaForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L330) | unverified | unverified | unverified | unverified |
| [XLMRobertaForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L331) | unverified | unverified | unverified | unverified |
| [JinaVLForRanking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L336) | unverified | unverified | unverified | unverified |
| [LlamaNemotronVLForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L337) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Speculative decoding architectures (60)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [ExtractHiddenStatesModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L606) | unverified | unverified | unverified | unverified |
| [MiMoMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L607) | unverified | unverified | unverified | unverified |
| [MiMoV2MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L608) | unverified | unverified | unverified | unverified |
| [MiMoV2OmniMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L609) | unverified | unverified | unverified | unverified |
| [EagleCohereForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L610) | unverified | unverified | unverified | unverified |
| [EagleLlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L611) | unverified | unverified | unverified | unverified |
| [EagleLlama4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L612) | unverified | unverified | unverified | unverified |
| [EagleMiniCPMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L613) | unverified | unverified | unverified | unverified |
| [DFlashDraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L614) | unverified | unverified | unverified | unverified |
| [DFlash2DraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L615) | unverified | unverified | unverified | unverified |
| [MuseGlimmerAssistantModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L622) | unverified | unverified | unverified | unverified |
| [DFlashMuseGlimmerAssistantModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L623) | unverified | unverified | unverified | unverified |
| [DSparkDraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L624) | unverified | unverified | unverified | unverified |
| [Qwen3DSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L625) | unverified | unverified | unverified | unverified |
| [Qwen3OmniDSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L626) | unverified | unverified | unverified | unverified |
| [K3DSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L627) | unverified | unverified | unverified | unverified |
| [DFlashLagunaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L631) | unverified | unverified | unverified | unverified |
| [Gemma4DSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L632) | unverified | unverified | unverified | unverified |
| [PEagleDraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L633) | unverified | unverified | unverified | unverified |
| [PeagleLlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L634) | unverified | unverified | unverified | unverified |
| [Eagle3LlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L635) | unverified | unverified | unverified | unverified |
| [Eagle3MiniMaxM2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L636) | unverified | unverified | unverified | unverified |
| [LlamaForCausalLMEagle3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L637) | unverified | unverified | unverified | unverified |
| [Eagle3Qwen2_5vlForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L638) | unverified | unverified | unverified | unverified |
| [Eagle3Qwen3vlForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L639) | unverified | unverified | unverified | unverified |
| [Eagle3Qwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L640) | unverified | unverified | unverified | unverified |
| [PeagleQwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L641) | unverified | unverified | unverified | unverified |
| [EagleMistralForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L642) | unverified | unverified | unverified | unverified |
| [EagleMistralLarge3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L643) | unverified | unverified | unverified | unverified |
| [Eagle3DeepseekV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L647) | unverified | unverified | unverified | unverified |
| [Eagle3DeepseekV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L648) | unverified | unverified | unverified | unverified |
| [EagleDeepSeekMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L649) | unverified | unverified | unverified | unverified |
| [DeepSeekMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L650) | unverified | unverified | unverified | unverified |
| [DeepseekV32MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L651) | unverified | unverified | unverified | unverified |
| [Dots3NoteMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L652) | unverified | unverified | unverified | unverified |
| [DeepSeekV4MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L653) | unverified | unverified | unverified | unverified |
| [BailingMoeV3MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L654) | unverified | unverified | unverified | unverified |
| [MiniMaxM3MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L655) | unverified | unverified | unverified | unverified |
| [BailingMoeV25MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L656) | unverified | unverified | unverified | unverified |
| [InklingMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L657) | unverified | unverified | unverified | unverified |
| [Gemma4MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L658) | unverified | unverified | unverified | unverified |
| [ErnieMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L659) | unverified | unverified | unverified | unverified |
| [ExaoneMoeMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L660) | unverified | unverified | unverified | unverified |
| [Exaone4_5_MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L661) | unverified | unverified | unverified | unverified |
| [NemotronHMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L662) | unverified | unverified | unverified | unverified |
| [LongCatFlashMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L663) | unverified | unverified | unverified | unverified |
| [Glm4MoeMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L664) | unverified | unverified | unverified | unverified |
| [Glm4MoeLiteMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L665) | unverified | unverified | unverified | unverified |
| [GlmOcrMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L666) | unverified | unverified | unverified | unverified |
| [MedusaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L667) | unverified | unverified | unverified | unverified |
| [OpenPanguMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L668) | unverified | unverified | unverified | unverified |
| [Qwen3NextMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L669) | unverified | unverified | unverified | unverified |
| [Qwen4ExpMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L670) | unverified | unverified | unverified | unverified |
| [Step3p5MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L671) | unverified | unverified | unverified | unverified |
| [Qwen3_5MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L672) | unverified | unverified | unverified | unverified |
| [Qwen3_5MoeMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L673) | unverified | unverified | unverified | unverified |
| [InternS2MobiusMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L674) | unverified | unverified | unverified | unverified |
| [HYV3MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L675) | unverified | unverified | unverified | unverified |
| [HYV4MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L676) | unverified | unverified | unverified | unverified |
| [KimiK3MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L677) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Text generation architectures (123)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AfmoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L74) | unverified | unverified | unverified | unverified |
| [ApertusForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L75) | unverified | unverified | unverified | unverified |
| [ArceeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L76) | unverified | unverified | unverified | unverified |
| [AXK1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L77) | unverified | unverified | unverified | unverified |
| [BailingMoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L78) | unverified | unverified | unverified | unverified |
| [BailingMoeV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L79) | unverified | unverified | unverified | unverified |
| [BailingMoeV2_5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L80) | unverified | unverified | unverified | unverified |
| [BailingMoeV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L81) | unverified | unverified | unverified | unverified |
| [BloomForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L82) | unverified | unverified | unverified | unverified |
| [ChatGLMModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L83) | unverified | unverified | unverified | unverified |
| [ChatGLMForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L84) | unverified | unverified | unverified | unverified |
| [CohereForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L85) | unverified | unverified | unverified | unverified |
| [Cohere2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L86) | unverified | unverified | unverified | unverified |
| [Cohere2MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L87) | unverified | unverified | unverified | unverified |
| [CwmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L88) | unverified | unverified | unverified | unverified |
| [DbrxForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L89) | unverified | unverified | unverified | unverified |
| [DeciLMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L90) | unverified | unverified | unverified | unverified |
| [DeepseekForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L91) | unverified | unverified | unverified | unverified |
| [DeepseekV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L92) | unverified | unverified | unverified | unverified |
| [DeepseekV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L93) | unverified | unverified | unverified | unverified |
| [DeepseekV32ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L94) | unverified | unverified | unverified | unverified |
| [DeepseekV4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L98) | unverified | unverified | unverified | unverified |
| [Ernie4_5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L99) | unverified | unverified | unverified | unverified |
| [Ernie4_5_MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L100) | unverified | unverified | unverified | unverified |
| [ExaoneForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L101) | unverified | unverified | unverified | unverified |
| [Exaone4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L102) | unverified | unverified | unverified | unverified |
| [ExaoneMoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L103) | unverified | unverified | unverified | unverified |
| [FalconForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L104) | unverified | unverified | unverified | unverified |
| [FalconMambaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L105) | unverified | unverified | unverified | unverified |
| [FalconH1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L106) | unverified | unverified | unverified | unverified |
| [GemmaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L107) | unverified | unverified | unverified | unverified |
| [Gemma2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L108) | unverified | unverified | unverified | unverified |
| [Gemma3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L109) | unverified | unverified | unverified | unverified |
| [Rnj1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L110) | unverified | unverified | unverified | unverified |
| [Gemma3nForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L111) | unverified | unverified | unverified | unverified |
| [Gemma4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L112) | unverified | unverified | unverified | unverified |
| [Qwen3NextForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L113) | unverified | unverified | unverified | unverified |
| [Qwen4ExpForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L114) | unverified | unverified | unverified | unverified |
| [GlmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L118) | unverified | unverified | unverified | unverified |
| [Glm4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L119) | unverified | unverified | unverified | unverified |
| [Glm4MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L120) | unverified | unverified | unverified | unverified |
| [Glm4MoeLiteForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L121) | unverified | unverified | unverified | unverified |
| [GlmMoeDsaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L122) | unverified | unverified | unverified | unverified |
| [GptOssForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L123) | unverified | unverified | unverified | unverified |
| [GPT2LMHeadModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L124) | unverified | unverified | unverified | unverified |
| [GPTJForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L125) | unverified | unverified | unverified | unverified |
| [GPTNeoXForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L126) | unverified | unverified | unverified | unverified |
| [GraniteForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L127) | unverified | unverified | unverified | unverified |
| [GraniteMoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L128) | unverified | unverified | unverified | unverified |
| [GraniteMoeHybridForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L129) | unverified | unverified | unverified | unverified |
| [GraniteMoeSharedForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L130) | unverified | unverified | unverified | unverified |
| [GraniteMoeSWAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L131) | unverified | unverified | unverified | unverified |
| [GraniteSWAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L132) | unverified | unverified | unverified | unverified |
| [HrmTextForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L133) | unverified | unverified | unverified | unverified |
| [HYV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L134) | unverified | unverified | unverified | unverified |
| [HYV4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L135) | unverified | unverified | unverified | unverified |
| [HCXVisionV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L136) | unverified | unverified | unverified | unverified |
| [HyperCLOVAXForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L137) | unverified | unverified | unverified | unverified |
| [InternLM2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L138) | unverified | unverified | unverified | unverified |
| [InternLM3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L139) | unverified | unverified | unverified | unverified |
| [IQuestCoderForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L140) | unverified | unverified | unverified | unverified |
| [IQuestLoopCoderForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L141) | unverified | unverified | unverified | unverified |
| [Jais2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L142) | unverified | unverified | unverified | unverified |
| [JambaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L143) | unverified | unverified | unverified | unverified |
| [KimiLinearForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L144) | unverified | unverified | unverified | unverified |
| [Lfm2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L148) | unverified | unverified | unverified | unverified |
| [Lfm2MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L149) | unverified | unverified | unverified | unverified |
| [LagunaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L150) | unverified | unverified | unverified | unverified |
| [LlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L151) | unverified | unverified | unverified | unverified |
| [Llama4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L152) | unverified | unverified | unverified | unverified |
| [LLaMAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L154) | unverified | unverified | unverified | unverified |
| [LongcatFlashForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L155) | unverified | unverified | unverified | unverified |
| [LongcatFlashNgramForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L156) | unverified | unverified | unverified | unverified |
| [MambaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L160) | unverified | unverified | unverified | unverified |
| [Mamba2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L161) | unverified | unverified | unverified | unverified |
| [MellumForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L162) | unverified | unverified | unverified | unverified |
| [MiniCPMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L163) | unverified | unverified | unverified | unverified |
| [MiniCPM3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L164) | unverified | unverified | unverified | unverified |
| [MiniMaxM2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L165) | unverified | unverified | unverified | unverified |
| [MiniMaxM3SparseForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L166) | unverified | unverified | unverified | unverified |
| [InklingForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L170) | unverified | unverified | unverified | unverified |
| [InklingForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L171) | unverified | unverified | unverified | unverified |
| [Ministral3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L175) | unverified | unverified | unverified | unverified |
| [MistralForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L176) | unverified | unverified | unverified | unverified |
| [MistralLarge3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L177) | unverified | unverified | unverified | unverified |
| [MixtralForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L178) | unverified | unverified | unverified | unverified |
| [MiMoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L179) | unverified | unverified | unverified | unverified |
| [MiMoV2FlashForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L180) | unverified | unverified | unverified | unverified |
| [MiMoV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L181) | unverified | unverified | unverified | unverified |
| [NemotronForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L182) | unverified | unverified | unverified | unverified |
| [NemotronHForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L183) | unverified | unverified | unverified | unverified |
| [NemotronHPuzzleForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L184) | unverified | unverified | unverified | unverified |
| [MuseGlimmerForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L185) | unverified | unverified | unverified | unverified |
| [OlmoHybridForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L186) | unverified | unverified | unverified | unverified |
| [OlmoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L187) | unverified | unverified | unverified | unverified |
| [OPTForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L188) | unverified | unverified | unverified | unverified |
| [OrionForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L189) | unverified | unverified | unverified | unverified |
| [PanguEmbeddedForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L190) | unverified | unverified | unverified | unverified |
| [PanguProMoEV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L191) | unverified | unverified | unverified | unverified |
| [PanguUltraMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L192) | unverified | unverified | unverified | unverified |
| [Param2MoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L193) | unverified | unverified | unverified | unverified |
| [PhiForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L194) | unverified | unverified | unverified | unverified |
| [Phi3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L195) | unverified | unverified | unverified | unverified |
| [PhiMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L196) | unverified | unverified | unverified | unverified |
| [Plamo3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L197) | unverified | unverified | unverified | unverified |
| [Qwen2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L198) | unverified | unverified | unverified | unverified |
| [Qwen2MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L199) | unverified | unverified | unverified | unverified |
| [Qwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L200) | unverified | unverified | unverified | unverified |
| [Qwen3MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L201) | unverified | unverified | unverified | unverified |
| [Qwen3_5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L202) | unverified | unverified | unverified | unverified |
| [Qwen3_5MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L203) | unverified | unverified | unverified | unverified |
| [SarvamMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L204) | unverified | unverified | unverified | unverified |
| [SarvamMLAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L205) | unverified | unverified | unverified | unverified |
| [SeedOssForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L206) | unverified | unverified | unverified | unverified |
| [Step1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L207) | unverified | unverified | unverified | unverified |
| [Step3TextForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L208) | unverified | unverified | unverified | unverified |
| [Step3p5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L209) | unverified | unverified | unverified | unverified |
| [StableLmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L210) | unverified | unverified | unverified | unverified |
| [SolarForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L211) | unverified | unverified | unverified | unverified |
| [TeleChat2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L212) | unverified | unverified | unverified | unverified |
| [TeleChat3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L213) | unverified | unverified | unverified | unverified |
| [TeleFLMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L214) | unverified | unverified | unverified | unverified |
| [Zamba2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L215) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Token classification architectures (6)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BertForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L294) | unverified | unverified | unverified | unverified |
| [ModernBertForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L295) | unverified | unverified | unverified | unverified |
| [OpenAIPrivacyFilterForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L299) | unverified | unverified | unverified | unverified |
| [Qwen3ASRForcedAlignerForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L303) | unverified | unverified | unverified | unverified |
| [RobertaForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L307) | unverified | unverified | unverified | unverified |
| [XLMRobertaForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L308) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Transformers backend declarations (10)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [TransformersForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L712) | unverified | unverified | unverified | unverified |
| [TransformersMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L713) | unverified | unverified | unverified | unverified |
| [TransformersMultiModalForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L715) | unverified | unverified | unverified | unverified |
| [TransformersMultiModalMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L719) | unverified | unverified | unverified | unverified |
| [TransformersEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L724) | unverified | unverified | unverified | unverified |
| [TransformersMoEEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L725) | unverified | unverified | unverified | unverified |
| [TransformersMultiModalEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L726) | unverified | unverified | unverified | unverified |
| [TransformersForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L731) | unverified | unverified | unverified | unverified |
| [TransformersMoEForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L735) | unverified | unverified | unverified | unverified |
| [TransformersMultiModalForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L739) | unverified | unverified | unverified | unverified |

</details>

<details>
<summary>Transformers integration declarations (13)</summary>

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [FlexOlmoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L685) | unverified | unverified | unverified | unverified |
| [GPTBigCodeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L686) | unverified | unverified | unverified | unverified |
| [HunYuanDenseV1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L687) | unverified | unverified | unverified | unverified |
| [HunYuanMoEV1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L688) | unverified | unverified | unverified | unverified |
| [OlmoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L689) | unverified | unverified | unverified | unverified |
| [Olmo2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L690) | unverified | unverified | unverified | unverified |
| [Olmo3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L691) | unverified | unverified | unverified | unverified |
| [SmolLM3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L692) | unverified | unverified | unverified | unverified |
| [Starcoder2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L693) | unverified | unverified | unverified | unverified |
| [VaultGemmaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L694) | unverified | unverified | unverified | unverified |
| [Emu3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L696) | unverified | unverified | unverified | unverified |
| [HunYuanVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L700) | unverified | unverified | unverified | unverified |
| [VibeVoiceAsrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L704) | unverified | unverified | unverified | unverified |

</details>


## Updating support

Edit support/scope.json using support/case.template.json, attach matching nodes and current results for each hardware backend, then run `python tools/support_matrix.py --update`. Existing evidence cannot be reused for another chip. Maintainers: [development guide](development.en.md).
