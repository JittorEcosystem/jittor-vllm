# 验证记录

[中文](validation.md) · [English](validation.en.md)

按建议实施优先级排列，与支持表顺序一致。

[测试说明](testing.md) · [维护约定](../support/README.md#validation-template)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 71 个节点; Linux x86_64 | 部分验证 | [Jittor：参数与数据结构](#execution-jittor-host) | 其他节点、模型及芯片 |
| NVIDIA / CUDA | 14 个节点; NVIDIA GeForce RTX 4090 | 部分验证 | [Jittor：输出契约与比较计数](#execution-jittor-outputs) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

| 测试场景 | 选定节点数 | 设备记录 |
|---|---|---|
| 采样参数校验 | 11 | CPU |
| 输出对象前向兼容 | 1 | CPU |
| logprob 数据结构 | 7 | CPU |
| trace 参数校验 | 12 | CPU |
| 请求输入边界 | 24 | CPU |
| 标量类型数值范围 | 12 | CPU |
| 注意力后端注册 | 4 | CPU |
| CUDA 比较计数 | 1 | NVIDIA / CUDA |
| 输出转换与采样掩码 | 13 | NVIDIA / CUDA |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

<a id="examples-basic-offline-inference"></a>

## 离线推理

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置;  | 未验证 | — | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 1 个配置;  | 未验证 | — | 其他节点、模型及芯片 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `offline-generation` | {"models": ["Qwen/Qwen3-0.6B"], "parameters": {"current_repository_vllm_version": "0.29.0", "dtype": "CUDA FP16 / Ascend BF16", "historical_vllm_version": "0.24.0", "input": "Historical CUDA InputNorm 96x1024; historical Ascend TP2 4096 prompt tokens -> 1 output token"}} | Independent same-platform Native reference from each frozen vLLM 0.24.0 experiment; not a vLLM 0.29.0 oracle; {"current_repository_acceptance": "NOT_RUN", "historical_comparison": "bit-exact; no added epsilon"} | 98dff2a / 未记录 / 未记录 | ["Historical vLLM 0.24.0 frozen overlays are not the pinned 0.29.0 revision. Source mapping and current-revision device validation remain pending.", "Preserve historical PASS/FAIL. Complete Stock B8, 8B/4B, DP/PP/EP/MoE/Offloading and performance acceptance are not covered."] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `offline-generation` / cuda | — | 阻塞; ["Historical vLLM 0.24.0 frozen overlays are not the pinned 0.29.0 revision. Source mapping and current-revision device validation remain pending.", "Preserve historical PASS/FAIL. Complete Stock B8, 8B/4B, DP/PP/EP/MoE/Offloading and performance acceptance are not covered."]; Historical 0.24.0: isolated Packed/Rounded InputNorm matched all 98,304 Native outputs; Stock Attention/B8 remains open. Initialization-only capture had K=8,183,138,304B, model wait0 and cached Worker exit0; outer wait1 (missing phase1) retained. Earlier -11.07GiB was not reproduced. Zero inference; no current-revision passing run_id. |
| `offline-generation` / ascend | — | 阻塞; ["Historical vLLM 0.24.0 frozen overlays are not the pinned 0.29.0 revision. Source mapping and current-revision device validation remain pending.", "Preserve historical PASS/FAIL. Complete Stock B8, 8B/4B, DP/PP/EP/MoE/Offloading and performance acceptance are not covered."]; Historical 0.24.0: Qwen3-0.6B BF16 TP2 4096->1 matched Native at 67 endpoints and six full Raw/Processed/LP vectors; r6 outer wait1 retained. Control did not export full internal LP. No-watchdog r10 still had typed-install Timeout120, replies0/2, zero inference and Worker natural exit unproved. No current-revision passing run_id. |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

<a id="examples-basic-online-serving"></a>

## 在线推理服务

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-generate-batched-chat-completions-online-py"></a>

## 批量对话接口

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-openai-batch"></a>

## OpenAI Batch 文件推理

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-structured-outputs"></a>

## 结构化输出

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-tool-calling"></a>

## 工具调用

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-reasoning"></a>

## 推理模型输出

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-lora"></a>

## LoRA 适配器推理

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-generate-multimodal"></a>

## 多模态生成

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-embed"></a>

## 文本向量提取

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-score"></a>

## 匹配评分与重排

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-automatic-prefix-caching"></a>

## 自动前缀缓存

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-speculative-decoding"></a>

## 推测解码

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-context-extension"></a>

## 长上下文扩展

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-applications-chatbot"></a>

## 聊天机器人

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-applications-rag"></a>

## 检索增强生成

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-applications-api-server"></a>

## API 服务示例

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-embed-vision-embedding-offline-py"></a>

## 图像与多模态向量提取

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-embed-openai-embedding-long-text"></a>

## 长文本分块向量提取

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-classify"></a>

## 序列分类

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-classify-vision-classification-online-py"></a>

## 图像分类

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-reward"></a>

## 序列奖励评分

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-reward-token-reward-offline-py"></a>

## 逐 Token 奖励评分

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-speech-to-text-openai"></a>

## 语音转写与翻译

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-speech-to-text-realtime"></a>

## 实时语音识别

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-prompt-embed"></a>

## 提示词向量输入

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-logits-processor"></a>

## 自定义 logits 处理

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-pause-resume"></a>

## 暂停与恢复生成

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-reset-kv"></a>

## 重置 KV 缓存

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-sharded-state"></a>

## 分片权重保存与加载

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-tool-calling-openai-responses-client-with-mcp-tools-py"></a>

## MCP 工具调用

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deployment-async-llm-streaming-py"></a>

## 异步流式推理引擎

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deployment-llm-engine-example-py"></a>

## 同步推理引擎接入

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-observability-metrics"></a>

## 推理指标监控

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-logging-configuration-md"></a>

## 推理日志配置

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-observability-prometheus-grafana"></a>

## Prometheus 与 Grafana 监控部署

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/prometheus_grafana)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-observability-dashboards"></a>

## 推理监控面板

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/dashboards)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-data-parallel"></a>

## 数据并行推理

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-torchrun"></a>

## 多进程推理启动

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-ray-serving-batch-llm-inference-py"></a>

## Ray 批量离线推理

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-ray-serving"></a>

## Ray 推理服务

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-scale-out"></a>

## 推理服务横向扩展

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deployment-chart-helm"></a>

## Kubernetes Helm 部署

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/chart-helm)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-rl"></a>

## 训练与推理之间的权重同步

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-disaggregated-serving"></a>

## 预填充与解码分离服务

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-disaggregated-encoder"></a>

## 编码器分离部署

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-lmcache-cpu-offload-lmcache-py"></a>

## LMCache KV 缓存卸载

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-lmcache-kv-cache-sharing-lmcache-v1-py"></a>

## LMCache KV 缓存共享

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-lmcache-disagg-prefill-lmcache-v1"></a>

## LMCache 预填充与解码分离

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-mooncake-connector"></a>

## Mooncake 缓存接入

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-flexkv-connector"></a>

## FlexKV 缓存接入

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-ray-serving-elastic-ep"></a>

## 弹性专家并行服务

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deployment-sagemaker-entrypoint-sh"></a>

## SageMaker 服务部署

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-token-embed"></a>

## Token 与多向量提取

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-token-classify"></a>

## 命名实体识别

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-token-classify-forced-alignment-offline-py"></a>

## 语音文本强制对齐

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-generate-trace-replay-offline-py"></a>

## 解码轨迹回放

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-profiling"></a>

## 推理性能分析

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-batch-invariance"></a>

## 批次变化下的结果一致性

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-kv-events"></a>

## 缓存事件订阅

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-observability-opentelemetry"></a>

## 分布式链路追踪

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-rl-routed-experts-e2e-py"></a>

## MoE 专家路由采集

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-rl-skip-loading-weights-in-engine-init-py"></a>

## 延迟加载推理权重

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-kv-load-failure-recovery-offline"></a>

## 缓存加载失败恢复

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-ec-both-encoder"></a>

## 编码缓存读写复用

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-disaggregated-example-connector"></a>

## 缓存连接器示例

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-features-tensorize-vllm-model-py"></a>

## 模型权重序列化

[官方示例](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-pooling-plugin"></a>

## 池化处理插件

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="execution-results"></a>

## 执行结果

| 环境 | 实测记录 |
|---|---|
| Python | 3.11.16 |
| 操作系统 | Linux x86_64 |
| 显卡 | NVIDIA GeForce RTX 4090 |
| 驱动 | 580.178.04 |
| CUDA 工具链 | 13.0.88 |

- vLLM: [`98dff2a`](https://github.com/vllm-project/vllm/commit/98dff2a81d747d1dba01a47f939f48c3526d4206)
- Jittor 核心与兼容层: [`10eee84`](https://github.com/Jittor/jittor/commit/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e)
- vLLM 集成: [`ee603d7`](https://github.com/JittorEcosystem/jittor-vllm/commit/ee603d7a49a892d9abac2beb2e057236f387d694)
<a id="execution-jittor-host"></a>

### Jittor：参数与数据结构

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 71 | 0 | 0 | 0 |

设备记录：Linux x86_64; cpu.

实测版本：vLLM 0.29.0, torch API 2.0.2.

| 官方测试文件 | 选定节点数 |
|---|---|
| [tests/test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 4 |
| [tests/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 7 |
| [tests/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 1 |
| [tests/test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 24 |
| [tests/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 11 |
| [tests/test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 12 |
| [tests/v1/sample/test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 12 |

<a id="execution-jittor-outputs"></a>

### Jittor：输出契约与比较计数

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.0.2.

范围：CPU 数据结构与 CUDA 运算。

| 官方测试文件 | 选定节点数 |
|---|---|
| [tests/v1/sample/test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 1 |
| [tests/v1/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 13 |

<a id="execution-torch-host"></a>

### PyTorch：参数与数据结构

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 71 | 0 | 0 | 0 |

设备记录：Linux x86_64; cpu.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.

| 官方测试文件 | 选定节点数 |
|---|---|
| [tests/test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 4 |
| [tests/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 7 |
| [tests/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 1 |
| [tests/test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 24 |
| [tests/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 11 |
| [tests/test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 12 |
| [tests/v1/sample/test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 12 |

<a id="execution-torch-outputs"></a>

### PyTorch：输出契约与比较计数

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.

范围：CPU 数据结构与 CUDA 运算。

| 官方测试文件 | 选定节点数 |
|---|---|
| [tests/v1/sample/test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 1 |
| [tests/v1/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 13 |

复现命令与验收要求见[测试说明](testing.md)。机器记录、文件摘要和仓外原始日志位置供维护者核查，见[记录格式](../support/README.md)。
