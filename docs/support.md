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

## 已验收测试场景（仅列出断言）

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Sampling parameter validation / 采样参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [RequestOutput forward compatibility / 输出对象前向兼容](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [Logprob data structures / logprob 数据结构](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [Trace replay parameter validation / trace 参数校验](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [Request input bounds / 请求输入边界](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [Scalar type bounds / 标量类型数值范围](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [Attention backend registry / 注意力后端注册](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 通过<br>Linux x86_64 | 未验证 | 未验证 | 未验证 |
| [CUDA comparison count / CUDA 比较计数](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 未验证 | 通过<br>NVIDIA GeForce RTX 4090 | 未验证 | 未验证 |
| [Output conversion and sampling masks / 输出转换与采样掩码](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py)<br>限制：Only the listed upstream nodes and assertions; not complete model generation, compiler, sampling or attention support. | 未验证 | 通过<br>NVIDIA GeForce RTX 4090 | 未验证 | 未验证 |

## 待验收功能

从官方文档、示例、接口测试和模型注册表发现的候选能力，不表示已经实现；不同条目可能重叠。

### 任务示例与服务接口

这些行标记官方任务示例与接口测试区域，不是整个服务的验收结论；协议变体及 worker/设备执行需单独验收。

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [automatic prefix caching](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [batch invariance](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance/reproducibility_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [context extension](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension/context_extension_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [kv events](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events/kv_events_subscriber.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [logging configuration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [logits processor](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [lora](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora/lora_with_quantization_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai batch](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pause resume](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume/data_parallel_pause_resume.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [profiling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling/run_one_batch_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [prompt embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [reset kv](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv/reset_kv_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sharded state](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state/load_sharded_state_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [speculative decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding/extract_hidden_states_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [structured outputs](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tensorize vllm model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [torchrun](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun/torchrun_dp_example_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [offline inference/README](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [offline inference/basic](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/basic.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [offline inference/classify](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/classify.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [offline inference/embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/embed.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [offline inference/score](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/score.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [anthropic](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/anthropic/test_anthropic_messages_conversion.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [cohere](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/cohere/test_api_router.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [generate/generative scoring](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/generate/generative_scoring/test_generative_scoring.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [launchers](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/test_cli_args.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [launchers/api server](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/launchers/api_server/test_api_server_process_manager.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [llm](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/test_accuracy.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [llm/offline mode](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/llm/offline_mode/test_offline_mode.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [multimodal/llm](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/llm/test_chat.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [multimodal/openai](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/multimodal/openai/chat_completion/test_audio.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/test_async_tokenization.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai/chat completion](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/chat_completion/test_batched_chat_completions.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai/completion](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/completion/test_completion.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai/correctness](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/correctness/test_lmeval.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai/models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/models/test_models.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai/parser](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/parser/test_harmony_render_parity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [openai/responses](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/openai/responses/test_basic.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/test_factories.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/basic](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/basic/test_encode.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/classify](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/classify/test_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/embed/test_cohere_online.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/reward](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/reward/test_token_reward_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/scoring](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/scoring/test_bi_encoder_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/token classify](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_classify/test_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pooling/token embed](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/pooling/token_embed/test_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [scale out/derender](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/derender/test_derender.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [scale out/render](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/render/test_launch_render.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [scale out/token in token out](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/scale_out/token_in_token_out/test_generate_stream.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/dev](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/dev/rlhf/state_transitions/test_pause_resume.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/exception handling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/exception_handling/test_error_sanitization.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/instrumentator](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/instrumentator/test_basic.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/lora](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/lora/test_lora_adapters.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/middleware](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/middleware/test_authentication_middleware.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/sagemaker](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/sagemaker/test_sagemaker_handler_overrides.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/tokenize](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/tokenize/test_serving_tokenization.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [serve/utils](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/serve/utils/test_api_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [speech to text](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/test_speech_to_text_cancellation.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [speech to text/correctness](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/correctness/test_transcription_api_correctness.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [speech to text/realtime](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/realtime/test_realtime_validation.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [speech to text/transcription](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/transcription/test_chunk_timestamp_offset.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [speech to text/translation](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/speech_to_text/translation/test_translation_validation.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tool parsers](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/tool_parsers/test_granite4_tool_parser.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [unit tests](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/unit_tests/test_chat_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [weight transfer](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/entrypoints/weight_transfer/test_weight_transfer_llm.py) | 未验证 | 未验证 | 未验证 | 未验证 |

### 功能、量化与解码

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Prefix caching](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/automatic_prefix_caching.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LoRA](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/lora.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Multimodal input](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/multimodal_inputs.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Structured output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/structured_outputs.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Tool calling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/tool_calling.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Reasoning output](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/reasoning_outputs.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Context extension](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/context_extension.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KV cache offloading](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/kv_offloading_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Sleep/wake resource lifecycle](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/sleep_mode.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Offline generation / 离线生成](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/generate.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Offline chat / 离线聊天](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference/chat.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HTTP chat / 聊天服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_chat_completion_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HTTP completions / 补全服务](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving/openai_completion_client.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Data parallel / 数据并行](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel/data_parallel_offline.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Features](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Batch Invariance](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/batch_invariance.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Custom Arguments](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_arguments.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Custom Logits Processors](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/custom_logitsprocs.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Disaggregated Encoder](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_encoder.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Disaggregated Prefilling (experimental)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/disagg_prefill.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [IndexCache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/index_cache.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Interleaved Thinking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/interleaved_thinking.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MooncakeConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MooncakeStoreConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/mooncake_store_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MoRIIOConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/moriio_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NixlConnector Compatibility Matrix](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_compatibility.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NixlConnector Usage Guide](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/nixl_connector_usage.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Per-Request Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/per_request_metrics.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Prompt Embedding Inputs](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/prompt_embeds.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [AutoAWQ](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/auto_awq.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [b12x Linear and MoE Backends](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/b12x.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BitsAndBytes](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/bnb.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FP8 ViT Encoder Attention](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/fp8_vit_attn.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GGUF](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gguf.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPTQModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/gptqmodel.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Intel Quantization Support](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/inc.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LLM Compressor](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FP8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/fp8.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [INT4 W4A16](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int4.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [INT8 W4A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w4a8.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [INT8 W8A8](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/llm_compressor/int8_w8a8.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NVIDIA Model Optimizer](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/modelopt.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Online Quantization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/online.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Quantized KV Cache](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quantized_kvcache.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [AMD Quark](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/quark.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TorchAO](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/quantization/torchao.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/README.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Per-Request Acceptance Metrics](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/acceptance_metrics.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Adaptive Verification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/adaptive_verification.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/draft_model.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Dynamic Speculative Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/dynamic_speculative_decoding.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EAGLE Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/eagle.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Hidden State Extraction](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/extract_hidden_states.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MLP Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mlp.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MTP (Multi-Token Prediction)](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/mtp.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [N-Gram Speculation](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/n_gram.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Parallel Draft Models](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/parallel_draft_model.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [vLLM-Project/Speculators](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/speculators.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Suffix Decoding](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/docs/features/speculative_decoding/suffix.md) | 未验证 | 未验证 | 未验证 | 未验证 |

### 模型架构声明

下列按组展示静态注册声明；另有 50 条历史曾支持声明，不列作当前候选。跨组可能重名，声明数量和测试文件数都不是支持率。

架构注册不代表任何具体 checkpoint、精度、量化或芯片组合已通过；外部插件声明还需要相应插件。展开分组可查看逐项状态和固定源码。

<details>
<summary>Embedding 架构 (33)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L220) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BertForMaskedLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L221) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BertSpladeSparseEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L222) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BgeM3EmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L223) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeciLMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L224) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekV3BidirectionalModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L225) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma2Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L226) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma3TextModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L227) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GlmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L228) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GteModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L229) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GteNewModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L230) | 未验证 | 未验证 | 未验证 | 未验证 |
| [JinaEmbeddingsV5Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L231) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaBidirectionalModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L232) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L233) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MistralModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L240) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ModernBertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L241) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NomicBertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L242) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Phi3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L243) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L244) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L245) | 未验证 | 未验证 | 未验证 | 未验证 |
| [RobertaForMaskedLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L246) | 未验证 | 未验证 | 未验证 | 未验证 |
| [RobertaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L247) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TeleChat2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L248) | 未验证 | 未验证 | 未验证 | 未验证 |
| [VoyageQwen3BidirectionalEmbedModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L249) | 未验证 | 未验证 | 未验证 | 未验证 |
| [XLMRobertaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L253) | 未验证 | 未验证 | 未验证 | 未验证 |
| [CLIPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L255) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColPaliForRetrieval](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L256) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaNemotronVLModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L257) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlavaNextForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L258) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Phi3VForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L262) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L263) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SiglipModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L264) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Terratorch](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L268) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>Late-interaction 架构 (11)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [HF_ColBERT](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L273) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColBERTModernBertModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L274) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColBERTJinaRobertaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L275) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColBERTLfm2Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L276) | 未验证 | 未验证 | 未验证 | 未验证 |
| [JinaForRanking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L277) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColModernVBertForRetrieval](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L279) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColPaliForRetrieval](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L280) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColQwen3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L281) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OpsColQwen3Model](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L282) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ColQwen3_5](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L283) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3VLNemotronEmbedModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L284) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>多模态架构 (116)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AriaForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L345) | 未验证 | 未验证 | 未验证 | 未验证 |
| [AudioFlamingo3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L346) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BagelForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L350) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BeeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L351) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Blip2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L352) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Cohere2VisionForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L353) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Cosmos3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L357) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Cosmos3EdgeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L358) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekVLV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L362) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekOCRForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L363) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekOCR2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L364) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Dots3NoteForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L365) | 未验证 | 未验证 | 未验证 | 未验证 |
| [UnlimitedOCRForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L369) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DotsOCRForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L370) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle2_5_VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L371) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ernie4_5_VLMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L375) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Exaone4_5_ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L379) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FireRedASR2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L383) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FunASRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L387) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FunAudioChatForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L388) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L392) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma3nForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L393) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DiffusionGemmaForBlockDiffusion](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L397) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma4ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L401) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma4UnifiedForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L402) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GlmAsrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L406) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GLM4VForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L407) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4vForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L408) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4vMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L409) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GlmOcrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L410) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteSpeechForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L411) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteSpeechPlusForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L415) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Granite4VisionForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L419) | 未验证 | 未验证 | 未验证 | 未验证 |
| [H2OVLChatModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L423) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternVLChatModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L424) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternS1ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L425) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L429) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternS1ProForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L433) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternS2MobiusForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L437) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternS2PreviewForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L441) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Idefics3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L445) | 未验证 | 未验证 | 未验证 | 未验证 |
| [IsaacForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L449) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KananaVForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L450) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KeyeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L451) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KeyeVL1_5ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L452) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KimiVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L456) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KimiK25ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L457) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KimiK3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L458) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MoonshotKimiaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L462) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MossTranscribeDiarizeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L463) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LightOnOCRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L467) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Lfm2VlForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L471) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Llama4ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L472) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Llama_Nemotron_Nano_VL](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L473) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlavaForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L474) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlavaNextForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L475) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlavaNextVideoForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L479) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlavaOnevisionForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L483) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlavaOnevision2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L487) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiDashengLMModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L491) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoV2OmniForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L492) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniMaxM3SparseForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L493) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniCPMO](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L497) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniCPMV](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L498) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniCPMV4_6ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L499) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Mistral3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L503) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MolmoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L507) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Molmo2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L508) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Moondream3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L509) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MossAudioModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L510) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HfMoondream](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L511) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronH_Nano_VL_V2](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L512) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronH_Nano_Omni_Reasoning_V3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L513) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronH_Super_Omni_Reasoning_V3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L514) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronH_Omni_Reasoning_V3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L515) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NVLM_D](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L516) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MuseGlimmerForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L517) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OpenCUAForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L518) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OpenPanguVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L519) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OpenVLAForActionPrediction](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L523) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ovis](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L524) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ovis2_5](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L525) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ovis2_6ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L526) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ovis2_6_MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L527) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PaddleOCRVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L528) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PaliGemmaForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L532) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Phi3VForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L536) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Phi4ForCausalLMV](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L537) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Phi4MMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L538) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PixtralForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L539) | 未验证 | 未验证 | 未验证 | 未验证 |
| [QianfanOCRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L540) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L544) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2_5_VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L545) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2AudioForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L549) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2_5OmniModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L553) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2_5OmniForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L557) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3OmniMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L561) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3ASRForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L565) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3ASRRealtimeGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L569) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L570) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3VLMoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L571) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3_5ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L575) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3_5MoeForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L576) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen4ExpForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L580) | 未验证 | 未验证 | 未验证 | 未验证 |
| [RForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L584) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SkyworkR1VChatModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L585) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SmolVLMForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L586) | 未验证 | 未验证 | 未验证 | 未验证 |
| [StepVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L587) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Step3VLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L588) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Step3p7ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L589) | 未验证 | 未验证 | 未验证 | 未验证 |
| [UltravoxModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L590) | 未验证 | 未验证 | 未验证 | 未验证 |
| [VoxtralForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L591) | 未验证 | 未验证 | 未验证 | 未验证 |
| [VoxtralRealtimeGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L592) | 未验证 | 未验证 | 未验证 | 未验证 |
| [CohereAsrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L594) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronParseForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L598) | 未验证 | 未验证 | 未验证 | 未验证 |
| [WhisperForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L602) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>外部插件架构声明 (4)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BartModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L821) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BartForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L822) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Florence2ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L823) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MBartForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L824) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>奖励模型架构 (3)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [InternLM2ForRewardModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L288) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2ForRewardModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L289) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2ForProcessRewardModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L290) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>序列分类架构 (10)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BertForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L315) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPT2ForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L316) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GteNewForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L317) | 未验证 | 未验证 | 未验证 | 未验证 |
| [JambaForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L321) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaBidirectionalForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L322) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ModernBertForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L326) | 未验证 | 未验证 | 未验证 | 未验证 |
| [RobertaForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L330) | 未验证 | 未验证 | 未验证 | 未验证 |
| [XLMRobertaForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L331) | 未验证 | 未验证 | 未验证 | 未验证 |
| [JinaVLForRanking](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L336) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaNemotronVLForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L337) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>推测解码架构 (60)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [ExtractHiddenStatesModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L606) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L607) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoV2MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L608) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoV2OmniMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L609) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleCohereForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L610) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleLlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L611) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleLlama4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L612) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleMiniCPMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L613) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DFlashDraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L614) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DFlash2DraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L615) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MuseGlimmerAssistantModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L622) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DFlashMuseGlimmerAssistantModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L623) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DSparkDraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L624) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3DSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L625) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3OmniDSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L626) | 未验证 | 未验证 | 未验证 | 未验证 |
| [K3DSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L627) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DFlashLagunaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L631) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma4DSparkModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L632) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PEagleDraftModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L633) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PeagleLlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L634) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3LlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L635) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3MiniMaxM2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L636) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaForCausalLMEagle3](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L637) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3Qwen2_5vlForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L638) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3Qwen3vlForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L639) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3Qwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L640) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PeagleQwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L641) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleMistralForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L642) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleMistralLarge3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L643) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3DeepseekV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L647) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Eagle3DeepseekV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L648) | 未验证 | 未验证 | 未验证 | 未验证 |
| [EagleDeepSeekMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L649) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepSeekMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L650) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekV32MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L651) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Dots3NoteMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L652) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepSeekV4MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L653) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BailingMoeV3MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L654) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniMaxM3MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L655) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BailingMoeV25MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L656) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InklingMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L657) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma4MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L658) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ErnieMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L659) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ExaoneMoeMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L660) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Exaone4_5_MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L661) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronHMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L662) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LongCatFlashMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L663) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4MoeMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L664) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4MoeLiteMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L665) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GlmOcrMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L666) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MedusaModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L667) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OpenPanguMTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L668) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3NextMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L669) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen4ExpMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L670) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Step3p5MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L671) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3_5MTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L672) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3_5MoeMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L673) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternS2MobiusMTP](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L674) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HYV3MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L675) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HYV4MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L676) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KimiK3MTPModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L677) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>文本生成架构 (123)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [AfmoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L74) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ApertusForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L75) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ArceeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L76) | 未验证 | 未验证 | 未验证 | 未验证 |
| [AXK1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L77) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BailingMoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L78) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BailingMoeV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L79) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BailingMoeV2_5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L80) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BailingMoeV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L81) | 未验证 | 未验证 | 未验证 | 未验证 |
| [BloomForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L82) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ChatGLMModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L83) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ChatGLMForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L84) | 未验证 | 未验证 | 未验证 | 未验证 |
| [CohereForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L85) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Cohere2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L86) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Cohere2MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L87) | 未验证 | 未验证 | 未验证 | 未验证 |
| [CwmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L88) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DbrxForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L89) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeciLMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L90) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L91) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L92) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L93) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekV32ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L94) | 未验证 | 未验证 | 未验证 | 未验证 |
| [DeepseekV4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L98) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ernie4_5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L99) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ernie4_5_MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L100) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ExaoneForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L101) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Exaone4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L102) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ExaoneMoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L103) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FalconForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L104) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FalconMambaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L105) | 未验证 | 未验证 | 未验证 | 未验证 |
| [FalconH1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L106) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GemmaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L107) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L108) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L109) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Rnj1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L110) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma3nForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L111) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Gemma4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L112) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3NextForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L113) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen4ExpForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L114) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GlmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L118) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L119) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L120) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Glm4MoeLiteForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L121) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GlmMoeDsaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L122) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GptOssForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L123) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPT2LMHeadModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L124) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPTJForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L125) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPTNeoXForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L126) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L127) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteMoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L128) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteMoeHybridForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L129) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteMoeSharedForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L130) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteMoeSWAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L131) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GraniteSWAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L132) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HrmTextForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L133) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HYV3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L134) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HYV4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L135) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HCXVisionV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L136) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HyperCLOVAXForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L137) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternLM2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L138) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InternLM3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L139) | 未验证 | 未验证 | 未验证 | 未验证 |
| [IQuestCoderForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L140) | 未验证 | 未验证 | 未验证 | 未验证 |
| [IQuestLoopCoderForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L141) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Jais2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L142) | 未验证 | 未验证 | 未验证 | 未验证 |
| [JambaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L143) | 未验证 | 未验证 | 未验证 | 未验证 |
| [KimiLinearForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L144) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Lfm2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L148) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Lfm2MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L149) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LagunaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L150) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LlamaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L151) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Llama4ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L152) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LLaMAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L154) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LongcatFlashForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L155) | 未验证 | 未验证 | 未验证 | 未验证 |
| [LongcatFlashNgramForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L156) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MambaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L160) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Mamba2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L161) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MellumForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L162) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniCPMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L163) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniCPM3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L164) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniMaxM2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L165) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiniMaxM3SparseForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L166) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InklingForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L170) | 未验证 | 未验证 | 未验证 | 未验证 |
| [InklingForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L171) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Ministral3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L175) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MistralForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L176) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MistralLarge3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L177) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MixtralForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L178) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L179) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoV2FlashForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L180) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MiMoV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L181) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L182) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronHForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L183) | 未验证 | 未验证 | 未验证 | 未验证 |
| [NemotronHPuzzleForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L184) | 未验证 | 未验证 | 未验证 | 未验证 |
| [MuseGlimmerForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L185) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OlmoHybridForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L186) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OlmoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L187) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OPTForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L188) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OrionForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L189) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PanguEmbeddedForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L190) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PanguProMoEV2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L191) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PanguUltraMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L192) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Param2MoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L193) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PhiForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L194) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Phi3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L195) | 未验证 | 未验证 | 未验证 | 未验证 |
| [PhiMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L196) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Plamo3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L197) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L198) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen2MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L199) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L200) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L201) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3_5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L202) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3_5MoeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L203) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SarvamMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L204) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SarvamMLAForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L205) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SeedOssForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L206) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Step1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L207) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Step3TextForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L208) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Step3p5ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L209) | 未验证 | 未验证 | 未验证 | 未验证 |
| [StableLmForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L210) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SolarForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L211) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TeleChat2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L212) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TeleChat3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L213) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TeleFLMForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L214) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Zamba2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L215) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>Token 分类架构 (6)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [BertForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L294) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ModernBertForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L295) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OpenAIPrivacyFilterForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L299) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Qwen3ASRForcedAlignerForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L303) | 未验证 | 未验证 | 未验证 | 未验证 |
| [RobertaForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L307) | 未验证 | 未验证 | 未验证 | 未验证 |
| [XLMRobertaForTokenClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L308) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>Transformers 后端声明 (10)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [TransformersForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L712) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L713) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMultiModalForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L715) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMultiModalMoEForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L719) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L724) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMoEEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L725) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMultiModalEmbeddingModel](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L726) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L731) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMoEForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L735) | 未验证 | 未验证 | 未验证 | 未验证 |
| [TransformersMultiModalForSequenceClassification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L739) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>

<details>
<summary>Transformers 接入声明 (13)</summary>

| 场景 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [FlexOlmoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L685) | 未验证 | 未验证 | 未验证 | 未验证 |
| [GPTBigCodeForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L686) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HunYuanDenseV1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L687) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HunYuanMoEV1ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L688) | 未验证 | 未验证 | 未验证 | 未验证 |
| [OlmoForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L689) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Olmo2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L690) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Olmo3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L691) | 未验证 | 未验证 | 未验证 | 未验证 |
| [SmolLM3ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L692) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Starcoder2ForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L693) | 未验证 | 未验证 | 未验证 | 未验证 |
| [VaultGemmaForCausalLM](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L694) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Emu3ForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L696) | 未验证 | 未验证 | 未验证 | 未验证 |
| [HunYuanVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L700) | 未验证 | 未验证 | 未验证 | 未验证 |
| [VibeVoiceAsrForConditionalGeneration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/model_executor/models/registry.py#L704) | 未验证 | 未验证 | 未验证 | 未验证 |

</details>


## 如何更新

按 support/case.template.json 更新 support/scope.json，为每种硬件分别填写测试节点和当前结果，再运行 `python tools/support_matrix.py --update`。不能把已有证据复制为另一种芯片的支持声明。维护细则见[开发指南](development.md)。
