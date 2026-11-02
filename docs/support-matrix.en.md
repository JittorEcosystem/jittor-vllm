# Feature support matrix

[中文](support-matrix.md) · [English](support-matrix.en.md)

Generated from support/scope.json; edit that file, then run `python tools/support_matrix.py --update`.

Rows are review scenarios, not a support percentage. Documents overlap; a model, device or precision needs separate scoped evidence. All unlisted capabilities remain unverified.

Existing bounded runtime results are retained in the [validation record](validation.en.md); this new review table does not expand or invalidate them.

[Policy / 维护规则](support-scope.en.md) · [Template / 模板](../support/case.template.json)

| Scenario / 场景 | Status / 状态 | Upstream / 官方来源 | Evidence / 证据 |
|---|---|---|---|
| Prefix caching | unverified | [automatic_prefix_caching.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/automatic_prefix_caching.md) | — |
| LoRA | unverified | [lora.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/lora.md) | — |
| Multimodal input | unverified | [multimodal_inputs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/multimodal_inputs.md) | — |
| Structured output | unverified | [structured_outputs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/structured_outputs.md) | — |
| Tool calling | unverified | [tool_calling.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/tool_calling.md) | — |
| Reasoning output | unverified | [reasoning_outputs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/reasoning_outputs.md) | — |
| Context extension | unverified | [context_extension.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/context_extension.md) | — |
| KV cache offloading | unverified | [kv_offloading_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/kv_offloading_usage.md) | — |
| Sleep/wake resource lifecycle | unverified | [sleep_mode.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/sleep_mode.md) | — |
| Offline generation / 离线生成 | unverified | [generate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | — |
| Offline chat / 离线聊天 | unverified | [chat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | — |
| HTTP chat / 聊天服务 | unverified | [openai_chat_completion_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | — |
| HTTP completions / 补全服务 | unverified | [openai_completion_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | — |
| Data parallel / 数据并行 | unverified | [data_parallel_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | — |
| docs/features/README.md | unverified | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/README.md) | — |
| docs/features/batch_invariance.md | unverified | [batch_invariance.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/batch_invariance.md) | — |
| docs/features/custom_arguments.md | unverified | [custom_arguments.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_arguments.md) | — |
| docs/features/custom_logitsprocs.md | unverified | [custom_logitsprocs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_logitsprocs.md) | — |
| docs/features/disagg_encoder.md | unverified | [disagg_encoder.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_encoder.md) | — |
| docs/features/disagg_prefill.md | unverified | [disagg_prefill.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_prefill.md) | — |
| docs/features/index_cache.md | unverified | [index_cache.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/index_cache.md) | — |
| docs/features/interleaved_thinking.md | unverified | [interleaved_thinking.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/interleaved_thinking.md) | — |
| docs/features/mooncake_connector_usage.md | unverified | [mooncake_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_connector_usage.md) | — |
| docs/features/mooncake_store_connector_usage.md | unverified | [mooncake_store_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_store_connector_usage.md) | — |
| docs/features/moriio_connector_usage.md | unverified | [moriio_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/moriio_connector_usage.md) | — |
| docs/features/nixl_connector_compatibility.md | unverified | [nixl_connector_compatibility.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_compatibility.md) | — |
| docs/features/nixl_connector_usage.md | unverified | [nixl_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_usage.md) | — |
| docs/features/per_request_metrics.md | unverified | [per_request_metrics.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/per_request_metrics.md) | — |
| docs/features/prompt_embeds.md | unverified | [prompt_embeds.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/prompt_embeds.md) | — |
| docs/features/quantization/README.md | unverified | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/README.md) | — |
| docs/features/quantization/auto_awq.md | unverified | [auto_awq.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/auto_awq.md) | — |
| docs/features/quantization/b12x.md | unverified | [b12x.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/b12x.md) | — |
| docs/features/quantization/bnb.md | unverified | [bnb.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/bnb.md) | — |
| docs/features/quantization/fp8_vit_attn.md | unverified | [fp8_vit_attn.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/fp8_vit_attn.md) | — |
| docs/features/quantization/gguf.md | unverified | [gguf.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gguf.md) | — |
| docs/features/quantization/gptqmodel.md | unverified | [gptqmodel.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gptqmodel.md) | — |
| docs/features/quantization/inc.md | unverified | [inc.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/inc.md) | — |
| docs/features/quantization/llm_compressor/README.md | unverified | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/README.md) | — |
| docs/features/quantization/llm_compressor/fp8.md | unverified | [fp8.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/fp8.md) | — |
| docs/features/quantization/llm_compressor/int4.md | unverified | [int4.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int4.md) | — |
| docs/features/quantization/llm_compressor/int8_w4a8.md | unverified | [int8_w4a8.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w4a8.md) | — |
| docs/features/quantization/llm_compressor/int8_w8a8.md | unverified | [int8_w8a8.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w8a8.md) | — |
| docs/features/quantization/modelopt.md | unverified | [modelopt.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/modelopt.md) | — |
| docs/features/quantization/online.md | unverified | [online.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/online.md) | — |
| docs/features/quantization/quantized_kvcache.md | unverified | [quantized_kvcache.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quantized_kvcache.md) | — |
| docs/features/quantization/quark.md | unverified | [quark.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quark.md) | — |
| docs/features/quantization/torchao.md | unverified | [torchao.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/torchao.md) | — |
| docs/features/speculative_decoding/README.md | unverified | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/README.md) | — |
| docs/features/speculative_decoding/acceptance_metrics.md | unverified | [acceptance_metrics.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/acceptance_metrics.md) | — |
| docs/features/speculative_decoding/adaptive_verification.md | unverified | [adaptive_verification.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/adaptive_verification.md) | — |
| docs/features/speculative_decoding/draft_model.md | unverified | [draft_model.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/draft_model.md) | — |
| docs/features/speculative_decoding/dynamic_speculative_decoding.md | unverified | [dynamic_speculative_decoding.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/dynamic_speculative_decoding.md) | — |
| docs/features/speculative_decoding/eagle.md | unverified | [eagle.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/eagle.md) | — |
| docs/features/speculative_decoding/extract_hidden_states.md | unverified | [extract_hidden_states.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/extract_hidden_states.md) | — |
| docs/features/speculative_decoding/mlp.md | unverified | [mlp.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mlp.md) | — |
| docs/features/speculative_decoding/mtp.md | unverified | [mtp.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mtp.md) | — |
| docs/features/speculative_decoding/n_gram.md | unverified | [n_gram.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/n_gram.md) | — |
| docs/features/speculative_decoding/parallel_draft_model.md | unverified | [parallel_draft_model.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/parallel_draft_model.md) | — |
| docs/features/speculative_decoding/speculators.md | unverified | [speculators.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/speculators.md) | — |
| docs/features/speculative_decoding/suffix.md | unverified | [suffix.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/suffix.md) | — |
| Sampling parameter validation / 采样参数校验 | supported | [test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| RequestOutput forward compatibility / 输出对象前向兼容 | supported | [test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Logprob data structures / logprob 数据结构 | supported | [test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Trace replay parameter validation / trace 参数校验 | supported | [test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Request input bounds / 请求输入边界 | supported | [test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Scalar type bounds / 标量类型数值范围 | supported | [test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Attention backend registry / 注意力后端注册 | supported | [test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| CUDA comparison count / CUDA 比较计数 | supported | [test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_outputs", "docs/official-tests-2026-11-02.json: runs.torch_outputs"] |
| Output conversion and sampling masks / 输出转换与采样掩码 | supported | [test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_outputs", "docs/official-tests-2026-11-02.json: runs.torch_outputs"] |
