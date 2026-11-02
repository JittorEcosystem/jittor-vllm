# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

支持范围按功能、芯片、模型、精度与版本共同限定。CUDA 通过不代表 ROCm、Ascend 或 Corex 通过。

通过单元格只适用于其中列出的具体硬件，不代表整个厂商的芯片系列。host 契约通过不代表 CPU 模型推理已支持。

通过＝记录硬件上列出的断言通过；部分＝仅指定子集通过；未验证＝没有验收证据；未支持＝已确认缺少能力。不据此计算整库支持率。

当前用例、版本与限制见[测试说明](testing.md)。模型推理、多卡和性能应各自建立验收场景。

## 已验收场景

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | Corex |
|---|---|---|---|---|---|
| [Sampling parameter validation / 采样参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [RequestOutput forward compatibility / 输出对象前向兼容](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Logprob data structures / logprob 数据结构](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Trace replay parameter validation / trace 参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Request input bounds / 请求输入边界](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Scalar type bounds / 标量类型数值范围](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Attention backend registry / 注意力后端注册](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 | 未验证 |
| [CUDA comparison count / CUDA 比较计数](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 未验证 | 通过<br>NVIDIA GeForce RTX 4090 | 未验证 | 未验证 | 未验证 |
| [Output conversion and sampling masks / 输出转换与采样掩码](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 未验证 | 通过<br>NVIDIA GeForce RTX 4090 | 未验证 | 未验证 | 未验证 |

## 待验收功能

从官方文档和示例发现的候选能力，不表示已经实现；不同文档页可能重叠。

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | Corex |
|---|---|---|---|---|---|
| [Prefix caching](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/automatic_prefix_caching.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [LoRA](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/lora.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Multimodal input](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/multimodal_inputs.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Structured output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/structured_outputs.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Tool calling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/tool_calling.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Reasoning output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/reasoning_outputs.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Context extension](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/context_extension.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [KV cache offloading](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/kv_offloading_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Sleep/wake resource lifecycle](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/sleep_mode.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Offline generation / 离线生成](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Offline chat / 离线聊天](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [HTTP chat / 聊天服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [HTTP completions / 补全服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Data parallel / 数据并行](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Features](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Batch Invariance](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/batch_invariance.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Custom Arguments](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_arguments.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Custom Logits Processors](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_logitsprocs.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Disaggregated Encoder](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_encoder.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Disaggregated Prefilling (experimental)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_prefill.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [IndexCache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/index_cache.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Interleaved Thinking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/interleaved_thinking.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [MooncakeConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [MooncakeStoreConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_store_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [MoRIIOConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/moriio_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [NixlConnector Compatibility Matrix](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_compatibility.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [NixlConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Per-Request Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/per_request_metrics.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Prompt Embedding Inputs](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/prompt_embeds.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [AutoAWQ](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/auto_awq.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [b12x Linear and MoE Backends](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/b12x.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [BitsAndBytes](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/bnb.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [FP8 ViT Encoder Attention](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/fp8_vit_attn.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [GGUF](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gguf.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPTQModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gptqmodel.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Intel Quantization Support](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/inc.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [LLM Compressor](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [FP8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/fp8.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [INT4 W4A16](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int4.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [INT8 W4A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w4a8.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [INT8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w8a8.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [NVIDIA Model Optimizer](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/modelopt.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Online Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/online.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Quantized KV Cache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quantized_kvcache.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [AMD Quark](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quark.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [TorchAO](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/torchao.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Per-Request Acceptance Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/acceptance_metrics.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Adaptive Verification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/adaptive_verification.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/draft_model.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Dynamic Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/dynamic_speculative_decoding.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [EAGLE Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/eagle.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Hidden State Extraction](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/extract_hidden_states.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [MLP Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mlp.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [MTP (Multi-Token Prediction)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mtp.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [N-Gram Speculation](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/n_gram.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Parallel Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/parallel_draft_model.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [vLLM-Project/Speculators](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/speculators.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |
| [Suffix Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/suffix.md) | 未验证 | 未验证 | 未验证 | 未验证 | 未验证 |

## 如何更新

按 support/case.template.json 更新 support/scope.json，为每种硬件分别填写测试节点和当前结果，再运行 `python tools/support_matrix.py --update`。不能把已有证据复制为另一种芯片的支持声明。维护细则见[开发指南](development.md)。
