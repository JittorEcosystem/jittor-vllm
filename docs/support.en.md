# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Support is scoped by feature, chip, model, precision and version. A CUDA pass never grants ROCm, Ascend or Corex support.

Accepted cells apply only to the hardware named in that cell, never an entire vendor family. Host contracts do not establish CPU model inference.

Passed = only listed assertions on recorded hardware; partial = stated subset; unverified = no acceptance evidence; unsupported = confirmed missing capability. No whole-library percentage is inferred.

See [testing](testing.en.md) for current cases, versions and limitations. Use separate scenarios for model inference, multi-GPU and performance.

## Accepted scenarios

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | Corex |
|---|---|---|---|---|---|
| [Sampling parameter validation / 采样参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [RequestOutput forward compatibility / 输出对象前向兼容](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [Logprob data structures / logprob 数据结构](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [Trace replay parameter validation / trace 参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [Request input bounds / 请求输入边界](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [Scalar type bounds / 标量类型数值范围](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [Attention backend registry / 注意力后端注册](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | supported<br>Linux x86_64 | unverified | unverified | unverified | unverified |
| [CUDA comparison count / CUDA 比较计数](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | unverified | supported<br>NVIDIA GeForce RTX 4090 | unverified | unverified | unverified |
| [Output conversion and sampling masks / 输出转换与采样掩码](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | unverified | supported<br>NVIDIA GeForce RTX 4090 | unverified | unverified | unverified |

## Capabilities pending acceptance

Discovered from upstream docs/examples; discovery does not imply implementation. Pages can overlap.

| Scenario | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | Corex |
|---|---|---|---|---|---|
| [Prefix caching](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/automatic_prefix_caching.md) | unverified | unverified | unverified | unverified | unverified |
| [LoRA](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/lora.md) | unverified | unverified | unverified | unverified | unverified |
| [Multimodal input](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/multimodal_inputs.md) | unverified | unverified | unverified | unverified | unverified |
| [Structured output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/structured_outputs.md) | unverified | unverified | unverified | unverified | unverified |
| [Tool calling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/tool_calling.md) | unverified | unverified | unverified | unverified | unverified |
| [Reasoning output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/reasoning_outputs.md) | unverified | unverified | unverified | unverified | unverified |
| [Context extension](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/context_extension.md) | unverified | unverified | unverified | unverified | unverified |
| [KV cache offloading](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/kv_offloading_usage.md) | unverified | unverified | unverified | unverified | unverified |
| [Sleep/wake resource lifecycle](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/sleep_mode.md) | unverified | unverified | unverified | unverified | unverified |
| [Offline generation / 离线生成](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | unverified | unverified | unverified | unverified | unverified |
| [Offline chat / 离线聊天](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | unverified | unverified | unverified | unverified | unverified |
| [HTTP chat / 聊天服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | unverified | unverified | unverified | unverified | unverified |
| [HTTP completions / 补全服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | unverified | unverified | unverified | unverified | unverified |
| [Data parallel / 数据并行](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | unverified | unverified | unverified | unverified | unverified |
| [Features](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/README.md) | unverified | unverified | unverified | unverified | unverified |
| [Batch Invariance](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/batch_invariance.md) | unverified | unverified | unverified | unverified | unverified |
| [Custom Arguments](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_arguments.md) | unverified | unverified | unverified | unverified | unverified |
| [Custom Logits Processors](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_logitsprocs.md) | unverified | unverified | unverified | unverified | unverified |
| [Disaggregated Encoder](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_encoder.md) | unverified | unverified | unverified | unverified | unverified |
| [Disaggregated Prefilling (experimental)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_prefill.md) | unverified | unverified | unverified | unverified | unverified |
| [IndexCache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/index_cache.md) | unverified | unverified | unverified | unverified | unverified |
| [Interleaved Thinking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/interleaved_thinking.md) | unverified | unverified | unverified | unverified | unverified |
| [MooncakeConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_connector_usage.md) | unverified | unverified | unverified | unverified | unverified |
| [MooncakeStoreConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_store_connector_usage.md) | unverified | unverified | unverified | unverified | unverified |
| [MoRIIOConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/moriio_connector_usage.md) | unverified | unverified | unverified | unverified | unverified |
| [NixlConnector Compatibility Matrix](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_compatibility.md) | unverified | unverified | unverified | unverified | unverified |
| [NixlConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_usage.md) | unverified | unverified | unverified | unverified | unverified |
| [Per-Request Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/per_request_metrics.md) | unverified | unverified | unverified | unverified | unverified |
| [Prompt Embedding Inputs](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/prompt_embeds.md) | unverified | unverified | unverified | unverified | unverified |
| [Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/README.md) | unverified | unverified | unverified | unverified | unverified |
| [AutoAWQ](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/auto_awq.md) | unverified | unverified | unverified | unverified | unverified |
| [b12x Linear and MoE Backends](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/b12x.md) | unverified | unverified | unverified | unverified | unverified |
| [BitsAndBytes](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/bnb.md) | unverified | unverified | unverified | unverified | unverified |
| [FP8 ViT Encoder Attention](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/fp8_vit_attn.md) | unverified | unverified | unverified | unverified | unverified |
| [GGUF](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gguf.md) | unverified | unverified | unverified | unverified | unverified |
| [GPTQModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gptqmodel.md) | unverified | unverified | unverified | unverified | unverified |
| [Intel Quantization Support](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/inc.md) | unverified | unverified | unverified | unverified | unverified |
| [LLM Compressor](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/README.md) | unverified | unverified | unverified | unverified | unverified |
| [FP8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/fp8.md) | unverified | unverified | unverified | unverified | unverified |
| [INT4 W4A16](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int4.md) | unverified | unverified | unverified | unverified | unverified |
| [INT8 W4A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w4a8.md) | unverified | unverified | unverified | unverified | unverified |
| [INT8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w8a8.md) | unverified | unverified | unverified | unverified | unverified |
| [NVIDIA Model Optimizer](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/modelopt.md) | unverified | unverified | unverified | unverified | unverified |
| [Online Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/online.md) | unverified | unverified | unverified | unverified | unverified |
| [Quantized KV Cache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quantized_kvcache.md) | unverified | unverified | unverified | unverified | unverified |
| [AMD Quark](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quark.md) | unverified | unverified | unverified | unverified | unverified |
| [TorchAO](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/torchao.md) | unverified | unverified | unverified | unverified | unverified |
| [Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/README.md) | unverified | unverified | unverified | unverified | unverified |
| [Per-Request Acceptance Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/acceptance_metrics.md) | unverified | unverified | unverified | unverified | unverified |
| [Adaptive Verification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/adaptive_verification.md) | unverified | unverified | unverified | unverified | unverified |
| [Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/draft_model.md) | unverified | unverified | unverified | unverified | unverified |
| [Dynamic Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/dynamic_speculative_decoding.md) | unverified | unverified | unverified | unverified | unverified |
| [EAGLE Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/eagle.md) | unverified | unverified | unverified | unverified | unverified |
| [Hidden State Extraction](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/extract_hidden_states.md) | unverified | unverified | unverified | unverified | unverified |
| [MLP Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mlp.md) | unverified | unverified | unverified | unverified | unverified |
| [MTP (Multi-Token Prediction)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mtp.md) | unverified | unverified | unverified | unverified | unverified |
| [N-Gram Speculation](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/n_gram.md) | unverified | unverified | unverified | unverified | unverified |
| [Parallel Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/parallel_draft_model.md) | unverified | unverified | unverified | unverified | unverified |
| [vLLM-Project/Speculators](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/speculators.md) | unverified | unverified | unverified | unverified | unverified |
| [Suffix Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/suffix.md) | unverified | unverified | unverified | unverified | unverified |

## Updating support

Edit support/scope.json using support/case.template.json, attach matching nodes and current results for each hardware backend, then run `python tools/support_matrix.py --update`. Existing evidence cannot be reused for another chip. Maintainers: [development guide](development.en.md).
