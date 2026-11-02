# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

先看实际执行的测试及其范围。Adapter host 单测检查注册、版本与工具，可运行 `python tools/run_host_tests.py`；它们不证明 CPU 模型推理。下列官方记录只绑定原记录的源码基线，不代表之后每次安装均已重验。执行命令、节点和基线提交见[测试与验证](testing.md)。

| 官方测试分组 | Jittor 通过 / 失败 / 跳过 | 原生 PyTorch 通过 / 失败 / 跳过 | 验证范围 |
|---|---|---|---|
| 参数与数据结构 | 71 / 0 / 0 | 71 / 0 / 0 | host 契约，不是模型前向 |
| 输出契约与比较计数 | 14 / 0 / 0 | 14 / 0 / 0 | 混合 CPU 结构与 RTX 4090 CUDA 运算；并非每个节点都是 CUDA 数值测试 |

两侧执行的是同一组选定节点，不能相加为两倍能力数。相同官方断言通过，不等于完整中间张量对拍；收集文件数、skip、xfail 和发现条目都不是通过数。[原始证据](../support/results.json)保留，本页调整不新增设备执行结论。

## 什么才算验证通过？

“未验证”表示缺少与功能、版本、模型/输入、dtype、芯片及所需验收深度匹配的证据：可能未运行、仅有 host 测试、数值覆盖不足，或旧证据需要重验。它不等于“未支持”。运行不报错最多证明 L1。

| 深度 | 通过标准 |
|---|---|
| Host 契约 | 工具、注册和受控 fixture 的断言通过，不授予模型或设备支持。 |
| L1：可运行 | 真实官方 API 在实际设备完成指定工作负载，并检查输出、shape、dtype；仅导入或收集不足。 |
| L2：数值一致 | 与独立原生 PyTorch 对拍：相同上游版本、checkpoint、全部参数/buffer、输入、seed、dtype 和设备。比较前向输出/logits/loss；声明可微或训练能力时，还需比较所有相关输入梯度与参数梯度。 |
| L3：可训练 | 在 L2 上增加多步优化，比较 loss、参数和优化器状态轨迹；声称支持保存/恢复时还需检查 checkpoint。仅 loss 下降不够。 |
| L4：性能验收 | 先满足正确性；在真实尺寸、batch 和相同配置下，对指定基线比较同步、预热后的延迟/吞吐及峰值显存，事先声明达标阈值。仅记录耗时不算性能达标。 |

数值“一致”使用事先声明的 dtype/工作负载对应 atol、rtol 和误差统计，同时检查缺失梯度（None 与零梯度）、NaN/Inf 分布及有限值；默认不要求逐位相同。离散输出、mask、shape 等另作精确断言。纯推理或不可微功能可说明原因后将反向标为不适用，不能因此声称反向已支持。vLLM 按场景比较 logits/logprobs、缓存和状态转换；只看生成文本相同不够。

每一级都必须确认真实设备执行、无静默 fallback，不把设备验证放到最后才做。CPU 对原生 CPU；每种加速卡对同一硬件上的原生后端。父进程探针不能证明 worker 或每个测试节点的放置；CUDA、ROCm、Ascend 独立验收，声称多卡时还需注明拓扑。

新增支持前，应明确目标等级、测试节点、模型/输入尺寸、dtype、容差、硬件、版本/源码身份和限制。数值推理通常需 L2，训练需 L3，性能声明另需 L4。这是验收要求，不表示相应 harness 已实现或已执行。

| 页面状态 | 含义 |
|---|---|
| 通过 / supported / bounded_pass | 仅记录的断言在记录硬件上通过。旧行不自动升级为 L2、L3 或完整模型支持，需查看原证据与限制。 |
| 部分 | 仅明确列出的子集通过，需列出剩余缺口。 |
| 未验证 | 缺少所需组合或深度的充分证据。 |
| 未支持 | 已确认缺少能力，需有原因或复现。 |
| 阻塞 / 运行失败 | 单独记录环境前置或失败断言，均不能计为通过。 |
| 不适用 | 该检查不适用于所声明功能，需解释原因；不算通过。 |

## 支持表

单测合并为一项，具体节点和执行范围见链接中的测试说明。“部分”表示已有选定断言通过，尚不代表全套单测通过；example 按脚本逐项列出。

| 项目 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | 部分 | 部分 | 未验证 | 未验证 |
| [Offline generation / 离线生成](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Offline chat / 离线聊天](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HTTP chat / 聊天服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HTTP completions / 补全服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Data parallel / 数据并行](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/api_server/client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server/client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/api_server/server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server/server.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/chatbot/gradio_openai_chatbot_webserver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot/gradio_openai_chatbot_webserver.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/chatbot/gradio_webserver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot/gradio_webserver.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/rag/retrieval_augmented_generation_with_langchain.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag/retrieval_augmented_generation_with_langchain.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/basic/offline_inference/basic.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/basic.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/basic/offline_inference/classify.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/classify.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/basic/offline_inference/embed.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/embed.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/basic/offline_inference/score.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/deployment/async_llm_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/deployment/llm_engine_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_encoder/disagg_1e1pd_example.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder/disagg_1e1pd_example.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_serving/kv_events.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/kv_events.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/ec_both_encoder/ec_both_encoder.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder/ec_both_encoder.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/example_connector/decode_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector/decode_example.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/example_connector/prefill_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector/prefill_example.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/kv_load_failure_recovery_offline/decode_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline/decode_example.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/kv_load_failure_recovery_offline/prefill_example.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline/prefill_example.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache/cpu_offload_lmcache.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache/cpu_offload_lmcache_mp.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache_mp.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_proxy_server.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_proxy_server.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_vllm_launcher.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_vllm_launcher.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/mooncake_connector/run_mooncake_connector.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector/run_mooncake_connector.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/automatic_prefix_caching/prefix_caching_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching/prefix_caching_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/batch_invariance/reproducibility_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance/reproducibility_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/context_extension/context_extension_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension/context_extension_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/data_parallel/multi_instance_data_parallel.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/multi_instance_data_parallel.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/kv_events/kv_events_subscriber.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events/kv_events_subscriber.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/logits_processor/custom.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/custom.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/logits_processor/custom_req.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/custom_req.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/logits_processor/custom_req_init.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/custom_req_init.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/lora/lora_with_quantization_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora/lora_with_quantization_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/lora/multilora_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora/multilora_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/pause_resume/data_parallel_pause_resume.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume/data_parallel_pause_resume.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/pause_resume/pause_resume_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume/pause_resume_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/profiling/run_one_batch_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling/run_one_batch_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/profiling/simple_profiling_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling/simple_profiling_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/prompt_embed/prompt_embed_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed/prompt_embed_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/reset_kv/reset_kv_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv/reset_kv_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/sharded_state/load_sharded_state_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state/load_sharded_state_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/sharded_state/save_sharded_state_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state/save_sharded_state_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/speculative_decoding/mlpspeculator_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/mlpspeculator_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/speculative_decoding/spec_decode_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/spec_decode_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/structured_outputs/structured_outputs_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs/structured_outputs_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/structured_outputs/structured_outputs_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs/structured_outputs_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/tensorize_vllm_model.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/torchrun/torchrun_dp_example_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun/torchrun_dp_example_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/torchrun/torchrun_example_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun/torchrun_example_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/batched_chat_completions_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/audio_language_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/audio_language_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/encoder_decoder_multimodal_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/encoder_decoder_multimodal_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/mistral-small_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/mistral-small_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/qwen2_5_omni/only_thinker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/qwen2_5_omni/only_thinker.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/qwen3_omni/only_thinker.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/qwen3_omni/only_thinker.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/vision_language_multi_image_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/vision_language_multi_image_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/multimodal/vision_language_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal/vision_language_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/qwen_1m_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/qwen_1m_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/generate/trace_replay_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/observability/metrics/offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics/offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/classify/classification_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/classification_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/classify/vision_classification_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/embed_jina_embeddings_v3_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embed_jina_embeddings_v3_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/embed_matryoshka_fy_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embed_matryoshka_fy_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/embedding_requests_base64_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embedding_requests_base64_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/embedding_requests_bytes_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/embedding_requests_bytes_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/openai_embedding_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/openai_embedding_long_text/client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text/client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/openai_embedding_long_text/service.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text/service.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/openai_embedding_matryoshka_fy_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_matryoshka_fy_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/vision_embedding_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/embed/vision_embedding_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/plugin/prithvi_geospatial_mae_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin/prithvi_geospatial_mae_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/plugin/prithvi_geospatial_mae_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin/prithvi_geospatial_mae_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/reward/sequence_reward_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/sequence_reward_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/reward/sequence_reward_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/sequence_reward_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/reward/token_reward_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/reward/token_reward_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/cohere_rerank_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/cohere_rerank_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/colbert_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colbert_rerank_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/colmodernvbert_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colmodernvbert_rerank_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/colqwen3_5_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colqwen3_5_rerank_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/colqwen3_rerank_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/colqwen3_rerank_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/convert_model_to_seq_cls.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/convert_model_to_seq_cls.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/qwen3_reranker_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/qwen3_reranker_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/qwen3_reranker_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/qwen3_reranker_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/rerank_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/rerank_api_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/score_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/score_api_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/using_template_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/using_template_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/using_template_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/using_template_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/vision_rerank_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/vision_rerank_api_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/vision_reranker_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/vision_reranker_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/score/vision_score_api_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score/vision_score_api_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_classify/forced_alignment_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_classify/forced_alignment_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_classify/ner_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/ner_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_classify/ner_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/ner_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed/colqwen3_token_embed_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/colqwen3_token_embed_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed/jina_embeddings_v4_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/jina_embeddings_v4_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed/jina_reranker_v3_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/jina_reranker_v3_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed/jina_reranker_v3_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/jina_reranker_v3_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed/multi_vector_retrieval_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/multi_vector_retrieval_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/pooling/token_embed/multi_vector_retrieval_online.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed/multi_vector_retrieval_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/elastic_ep/bench.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep/bench.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/elastic_ep/scale.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep/scale.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/elastic_ep/serve_deepseek_v2.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep/serve_deepseek_v2.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/ray_serve_deepseek.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/ray_serve_deepseek.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/reasoning/openai_chat_completion_with_reasoning.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_chat_completion_with_reasoning.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/reasoning/openai_chat_completion_with_reasoning_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_chat_completion_with_reasoning_streaming.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/reasoning/openai_responses_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning/openai_responses_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_http_ipc.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_http_ipc.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_http_nccl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_http_nccl.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_ipc_fsdp_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_ipc_fsdp_ep.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_nccl_fsdp_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_nccl_fsdp_ep.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_sharded_rdt_small_ep.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_sharded_rdt_small_ep.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_sparse_nccl.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_sparse_nccl.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/routed_experts_e2e.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/skip_loading_weights_in_engine_init.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scale_out/example_mm_serve.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out/example_mm_serve.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scale_out/token_generation_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out/token_generation_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/speech_to_text/openai/openai_transcription_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai/openai_transcription_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/speech_to_text/openai/openai_translation_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai/openai_translation_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/speech_to_text/realtime/openai_realtime_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime/openai_realtime_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/speech_to_text/realtime/openai_realtime_microphone_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime/openai_realtime_microphone_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/chat_with_tools_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/chat_with_tools_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/openai_chat_completion_client_with_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/openai_chat_completion_client_with_tools_required.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools_required.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/openai_responses_client_with_mcp_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/tool_calling/openai_responses_client_with_tools.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_tools.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/deployment/sagemaker-entrypoint.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/example_connector/run.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector/run.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/disaggregated/kv_load_failure_recovery_offline/run.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline/run.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/features/speculative_decoding/extract_hidden_states_offline.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/extract_hidden_states_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/observability/opentelemetry/dummy_client.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry/dummy_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/batch_llm_inference.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/multi-node-serving.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/multi-node-serving.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/ray_serving/run_cluster.sh](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/run_cluster.sh) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/rl/rlhf_async_new_apis.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/rlhf_async_new_apis.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/applications/chatbot/streamlit_openai_chatbot_webserver.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot/streamlit_openai_chatbot_webserver.py) | 未验证 | 未验证 | 未验证 | 未验证 |
