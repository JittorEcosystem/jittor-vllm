# 功能支持范围表

[中文](support-matrix.md) · [English](support-matrix.en.md)

由 support/scope.json 生成；修改该文件后运行 `python tools/support_matrix.py --update` 更新本表。

每行是待评审场景，不是支持率分母。文档之间有重叠；模型、设备、精度需要分别限定证据，所有未列出的能力仍是未验证。

已有有限运行结果保留在[验证记录](validation.md)中；本表是新的评审目录，不扩大也不撤销既有结论。

[Policy / 维护规则](support-scope.md) · [Template / 模板](../support/case.template.json)

| Scenario / 场景 | Status / 状态 | Upstream / 官方来源 | Evidence / 证据 |
|---|---|---|---|
| Prefix caching | 未验证 | [automatic_prefix_caching.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/automatic_prefix_caching.md) | — |
| LoRA | 未验证 | [lora.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/lora.md) | — |
| Multimodal input | 未验证 | [multimodal_inputs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/multimodal_inputs.md) | — |
| Structured output | 未验证 | [structured_outputs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/structured_outputs.md) | — |
| Tool calling | 未验证 | [tool_calling.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/tool_calling.md) | — |
| Reasoning output | 未验证 | [reasoning_outputs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/reasoning_outputs.md) | — |
| Context extension | 未验证 | [context_extension.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/context_extension.md) | — |
| KV cache offloading | 未验证 | [kv_offloading_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/kv_offloading_usage.md) | — |
| Sleep/wake resource lifecycle | 未验证 | [sleep_mode.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/sleep_mode.md) | — |
| Offline generation / 离线生成 | 未验证 | [generate.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | — |
| Offline chat / 离线聊天 | 未验证 | [chat.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | — |
| HTTP chat / 聊天服务 | 未验证 | [openai_chat_completion_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | — |
| HTTP completions / 补全服务 | 未验证 | [openai_completion_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | — |
| Data parallel / 数据并行 | 未验证 | [data_parallel_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | — |
| docs/features/README.md | 未验证 | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/README.md) | — |
| docs/features/batch_invariance.md | 未验证 | [batch_invariance.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/batch_invariance.md) | — |
| docs/features/custom_arguments.md | 未验证 | [custom_arguments.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_arguments.md) | — |
| docs/features/custom_logitsprocs.md | 未验证 | [custom_logitsprocs.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_logitsprocs.md) | — |
| docs/features/disagg_encoder.md | 未验证 | [disagg_encoder.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_encoder.md) | — |
| docs/features/disagg_prefill.md | 未验证 | [disagg_prefill.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_prefill.md) | — |
| docs/features/index_cache.md | 未验证 | [index_cache.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/index_cache.md) | — |
| docs/features/interleaved_thinking.md | 未验证 | [interleaved_thinking.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/interleaved_thinking.md) | — |
| docs/features/mooncake_connector_usage.md | 未验证 | [mooncake_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_connector_usage.md) | — |
| docs/features/mooncake_store_connector_usage.md | 未验证 | [mooncake_store_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_store_connector_usage.md) | — |
| docs/features/moriio_connector_usage.md | 未验证 | [moriio_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/moriio_connector_usage.md) | — |
| docs/features/nixl_connector_compatibility.md | 未验证 | [nixl_connector_compatibility.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_compatibility.md) | — |
| docs/features/nixl_connector_usage.md | 未验证 | [nixl_connector_usage.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_usage.md) | — |
| docs/features/per_request_metrics.md | 未验证 | [per_request_metrics.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/per_request_metrics.md) | — |
| docs/features/prompt_embeds.md | 未验证 | [prompt_embeds.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/prompt_embeds.md) | — |
| docs/features/quantization/README.md | 未验证 | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/README.md) | — |
| docs/features/quantization/auto_awq.md | 未验证 | [auto_awq.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/auto_awq.md) | — |
| docs/features/quantization/b12x.md | 未验证 | [b12x.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/b12x.md) | — |
| docs/features/quantization/bnb.md | 未验证 | [bnb.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/bnb.md) | — |
| docs/features/quantization/fp8_vit_attn.md | 未验证 | [fp8_vit_attn.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/fp8_vit_attn.md) | — |
| docs/features/quantization/gguf.md | 未验证 | [gguf.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gguf.md) | — |
| docs/features/quantization/gptqmodel.md | 未验证 | [gptqmodel.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gptqmodel.md) | — |
| docs/features/quantization/inc.md | 未验证 | [inc.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/inc.md) | — |
| docs/features/quantization/llm_compressor/README.md | 未验证 | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/README.md) | — |
| docs/features/quantization/llm_compressor/fp8.md | 未验证 | [fp8.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/fp8.md) | — |
| docs/features/quantization/llm_compressor/int4.md | 未验证 | [int4.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int4.md) | — |
| docs/features/quantization/llm_compressor/int8_w4a8.md | 未验证 | [int8_w4a8.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w4a8.md) | — |
| docs/features/quantization/llm_compressor/int8_w8a8.md | 未验证 | [int8_w8a8.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w8a8.md) | — |
| docs/features/quantization/modelopt.md | 未验证 | [modelopt.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/modelopt.md) | — |
| docs/features/quantization/online.md | 未验证 | [online.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/online.md) | — |
| docs/features/quantization/quantized_kvcache.md | 未验证 | [quantized_kvcache.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quantized_kvcache.md) | — |
| docs/features/quantization/quark.md | 未验证 | [quark.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quark.md) | — |
| docs/features/quantization/torchao.md | 未验证 | [torchao.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/torchao.md) | — |
| docs/features/speculative_decoding/README.md | 未验证 | [README.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/README.md) | — |
| docs/features/speculative_decoding/acceptance_metrics.md | 未验证 | [acceptance_metrics.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/acceptance_metrics.md) | — |
| docs/features/speculative_decoding/adaptive_verification.md | 未验证 | [adaptive_verification.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/adaptive_verification.md) | — |
| docs/features/speculative_decoding/draft_model.md | 未验证 | [draft_model.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/draft_model.md) | — |
| docs/features/speculative_decoding/dynamic_speculative_decoding.md | 未验证 | [dynamic_speculative_decoding.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/dynamic_speculative_decoding.md) | — |
| docs/features/speculative_decoding/eagle.md | 未验证 | [eagle.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/eagle.md) | — |
| docs/features/speculative_decoding/extract_hidden_states.md | 未验证 | [extract_hidden_states.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/extract_hidden_states.md) | — |
| docs/features/speculative_decoding/mlp.md | 未验证 | [mlp.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mlp.md) | — |
| docs/features/speculative_decoding/mtp.md | 未验证 | [mtp.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mtp.md) | — |
| docs/features/speculative_decoding/n_gram.md | 未验证 | [n_gram.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/n_gram.md) | — |
| docs/features/speculative_decoding/parallel_draft_model.md | 未验证 | [parallel_draft_model.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/parallel_draft_model.md) | — |
| docs/features/speculative_decoding/speculators.md | 未验证 | [speculators.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/speculators.md) | — |
| docs/features/speculative_decoding/suffix.md | 未验证 | [suffix.md](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/suffix.md) | — |
| Sampling parameter validation / 采样参数校验 | 限定范围通过 | [test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| RequestOutput forward compatibility / 输出对象前向兼容 | 限定范围通过 | [test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Logprob data structures / logprob 数据结构 | 限定范围通过 | [test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Trace replay parameter validation / trace 参数校验 | 限定范围通过 | [test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Request input bounds / 请求输入边界 | 限定范围通过 | [test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Scalar type bounds / 标量类型数值范围 | 限定范围通过 | [test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| Attention backend registry / 注意力后端注册 | 限定范围通过 | [test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_host", "docs/official-tests-2026-11-02.json: runs.torch_host"] |
| CUDA comparison count / CUDA 比较计数 | 限定范围通过 | [test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_outputs", "docs/official-tests-2026-11-02.json: runs.torch_outputs"] |
| Output conversion and sampling masks / 输出转换与采样掩码 | 限定范围通过 | [test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | ["docs/official-tests-2026-11-02.json: runs.jittor_outputs", "docs/official-tests-2026-11-02.json: runs.torch_outputs"] |
