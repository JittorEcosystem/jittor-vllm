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
| NVIDIA / CUDA | 3 个配置; NVIDIA GeForce RTX 4090 | 部分验证 | [Jittor：r42 offline generate fp32](#execution-r42-offline-generate-fp32)<br>[Jittor：r47 basic default l1 fail](#execution-r47-basic-default-l1-fail)<br>[Jittor：r47 offline chat](#execution-r47-offline-chat) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `offline-generation` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "four official generation prompts, max_tokens=16", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "prior_reference": {"count": 4, "native_run_id": "support-official-l1-b-r41-native-offline_generate", "outputs_exact": 4}, "scope": "representative L1 comparison only; current-main descriptive L2 NOT_EVALUATED"}; {"l2": "descriptive audit pending; no quantitative threshold"} | 98dff2a / 0a23c24 / 30264bd | ["Only this FP32 representative configuration passed L1; other required variants remain unverified", "Current-main task-specific descriptive L2 numerical audit not collected"] |
| `offline-chat` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "One conversation, batch10 default template, batch10 explicit original-model template, 16 tokens each", "max_tokens": 16, "temperature": 0, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_offline_chat"}; {"l2": "descriptive first-next-token full-vocab plus all final outputs; no quantitative threshold"} | 98dff2a / 0a23c24 / d25872b | ["First-next-token Raw/Processed Logits captured for every request; later-position full vectors not claimed. Original official workflow and all 21 complete outputs preserved."] |
| `example:examples/basic/offline_inference/basic.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "tokenizer_identity_artifact": "/home/chk/jittor-lab/_state/support-offline-profiling-b-r47/OPT_MODEL_IDENTITY.json", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"dtype": "float16 default; Jittor failed before model execution", "input": "Four unmodified official prompts; original SamplingParams, default compilation, original OPT-125M", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_basic"}; 未记录 | 98dff2a / 0a23c24 / d25872b | ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `offline-generation` / cuda | reason: Official Qwen3-0.6B FP32 representative fits available RTX4090; target_level: L2; command: python /home/chk/jittor-lab/_state/support-main-integration-b-r42/run_official.py offline_generate main_offline_generate_fp32; reference_command: Independent Native vLLM 0.29.0 Qwen3-0.6B FP32 matched run; see recorded oracle run ID | 部分验证; ["Only this FP32 representative configuration passed L1; other required variants remain unverified", "Current-main task-specific descriptive L2 numerical audit not collected"]; Bounded L1 representative only |
| `offline-chat` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor chat chat_jittor_02; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native chat chat_native_01 | 通过; ["First-next-token Raw/Processed Logits captured for every request; later-position full vectors not claimed. Original official workflow and all 21 complete outputs preserved."]; All required single, batched and explicit-template branches for declared configuration |
| `example:examples/basic/offline_inference/basic.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor basic basic_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native basic basic_native_01 | 运行失败; ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."]; Actual original default-compilation failure, not a remaining download blocker |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

<a id="examples-basic-online-serving"></a>

## 在线推理服务

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 个配置; NVIDIA GeForce RTX 4090 | 通过 | [Jittor：r48 online chat completion](#execution-r48-online-chat-completion)<br>[Jittor：r48 online completion](#execution-r48-online-completion) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `http-chat` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original four-message conversation; stream and nonstream; server max_new_tokens16 temperature0.8", "seed": 7, "server_generation_override": {"max_new_tokens": 16, "temperature": 0.8}, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r48_native_online_chat_completion"}; {"behavior": "valid multi-turn response and complete stream protocol; no model accuracy claim"} | 98dff2a / 0a23c24 / e86157d | ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."] |
| `http-completions` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original prompt, n=2, logprobs=3; stream and nonstream; server max_new_tokens16 temperature0.8", "seed": 7, "server_generation_override": {"max_new_tokens": 16, "temperature": 0.8}, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r48_native_online_completion"}; {"l2": "complete descriptive returned-Logprob audit; no numerical threshold"} | 98dff2a / 0a23c24 / e86157d | ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `http-chat` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Four original clients on Jittor server; exact commands in /home/chk/jittor-lab/_state/support-online-current-main-b-r48/online_jittor_01/receipt.json; reference_command: Matched Native server and original clients in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/online_native_02/receipt.json | 通过; ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."]; Both required original client modes and complete recorded server lifecycle |
| `http-completions` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: Four original clients on Jittor server; exact commands in /home/chk/jittor-lab/_state/support-online-current-main-b-r48/online_jittor_01/receipt.json; reference_command: Matched Native server and original clients in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/online_native_02/receipt.json | 通过; ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."]; Both required original client modes and complete recorded server lifecycle |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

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
| NVIDIA / CUDA | 1 个配置; NVIDIA GeForce RTX 4090 | 通过 | [Jittor：r48 reset api numeric](#execution-r48-reset-api-numeric) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `example:examples/features/reset_kv/reset_kv_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Qwen3-0.6B FP32 TP1 TRITON_ATTN eager seed7; two 451-token repeated prompts max_tokens16; top_k/presence request max_tokens128; n2/top_p/frequency request max_tokens128", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same official source, checkpoint, FP32, TP1, seed, arguments and physical GPU; all returned numeric values audited", "run_id": "r48_native_reset"}; {"l2": "complete descriptive audit for required returned outputs; no atol/rtol or numerical threshold PASS"} | 98dff2a / 0a23c24 / e86157d | ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Four low-probability prompt-token rank differences are recorded; no top-1 candidate-set change, Token divergence or nonfinite value. The official main prints only the final n=2 completion event.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `example:examples/features/reset_kv/reset_kv_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py jittor reset reset_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py native reset reset_native_01 | 通过; ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Four low-probability prompt-token rank differences are recorded; no top-1 candidate-set change, Token divergence or nonfinite value. The official main prints only the final n=2 completion event.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."]; Original full declared workflow completed on current e86157d; previous raw evidence kept under its actual SHA |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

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
| NVIDIA / CUDA | 1 个配置; NVIDIA GeForce RTX 4090 | 通过 | [Jittor：r48 engine api numeric](#execution-r48-engine-api-numeric) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `example:examples/deployment/llm_engine_example.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "compared_positions_1based": [1, 2, 3, 4, 5], "dtype": "float32", "input": "Qwen3-0.6B FP32 TP1 TRITON_ATTN eager seed7; three original prompts, max_tokens=16; original SamplingParams", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same official source, checkpoint, FP32, TP1, seed, arguments and physical GPU; all returned numeric values audited", "run_id": "r48_native_engine"}; {"l2": "complete descriptive audit for required returned outputs; no atol/rtol or numerical threshold PASS"} | 98dff2a / 0a23c24 / e86157d | ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `example:examples/deployment/llm_engine_example.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py jittor engine engine_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py native engine engine_native_01 | 通过; ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."]; Original full declared workflow completed on current e86157d; previous raw evidence kept under its actual SHA |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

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
| NVIDIA / CUDA | 1 个配置; NVIDIA GeForce RTX 4090 | 通过 | [Jittor：jittor logging four modes](#execution-jittor-logging-four-modes) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `example:examples/features/logging_configuration.md` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Hello; max_tokens=3; four official logging modes", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same GPU, model, prompt, dtype and modes; logger state and completion text agree", "run_id": "torch_logging_four_modes"}; {"behavior": "exact documented logger state and access filtering", "numeric_l2": "not_applicable"} | 98dff2a / 0a23c24 / 30264bd | ["Other models, dtypes and multi-GPU configurations not claimed"] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `example:examples/features/logging_configuration.md` / cuda | reason: Qwen3-0.6B fits RTX4090; all four modes documented in the official source; target_level: L1; command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_logging.py logging &lt;run-id> &lt;mode>; reference_command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_logging_native.py logging &lt;run-id> &lt;mode> | 通过; ["Other models, dtypes and multi-GPU configurations not claimed"]; All four official documented modes, Qwen3-0.6B FP32 TP1 on one RTX4090 |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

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
| NVIDIA / CUDA | 1 个配置;  | 未验证 | [Jittor：r43 trace default bf16 failure](#execution-r43-trace-default-bf16-failure) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `example:examples/generate/trace_replay_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "FLASH_ATTN (actual default)", "dtype": "bfloat16", "input": "official default prompt, greedy 8-token generation then replay", "tensor_parallel_size": 1}} | 未记录; 未记录 | 98dff2a / 0a23c24 / 30264bd | ["L1 FAIL during KV-cache warmup: JittorError Data dimension not match (setitem_op.cc:137); no replay assertion executed", "Launcher receipt dtype field says float32, but the command omitted --dtype; the engine log establishes actual torch.bfloat16 and FLASH_ATTN. The receipt is preserved unchanged.", "No task-specific L2 output collected"] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `example:examples/generate/trace_replay_offline.py` / cuda | reason: Official default Trace Replay configuration on local Qwen3-0.6B; target_level: L2; command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_trace.py trace trace_jittor_01; reference_command: Native paired run pending; Jittor L1 failed before generation | 运行失败; ["L1 FAIL during KV-cache warmup: JittorError Data dimension not match (setitem_op.cc:137); no replay assertion executed", "Launcher receipt dtype field says float32, but the command omitted --dtype; the engine log establishes actual torch.bfloat16 and FLASH_ATTN. The receipt is preserved unchanged.", "No task-specific L2 output collected"]; Product first error during model warmup; true exit 1 |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

<a id="examples-features-profiling"></a>

## 推理性能分析

[官方示例](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 5 个配置; NVIDIA GeForce RTX 4090 | 部分验证 | [Jittor：r47 profile both](#execution-r47-profile-both)<br>[Jittor：r47 profile decode](#execution-r47-profile-decode)<br>[Jittor：r47 profile none](#execution-r47-profile-none)<br>[Jittor：r47 profile prefill](#execution-r47-profile-prefill)<br>[Jittor：r47 simple profile default l1 fail](#execution-r47-simple-profile-default-l1-fail) | 其他节点、模型及芯片 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

已选配置：

| 配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制 |
|---|---|---|---|---|
| `example:examples/features/profiling/run_one_batch_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile both", "profile": "both", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_both"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / 30264bd | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |
| `example:examples/features/profiling/simple_profiling_offline.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "tokenizer_identity_artifact": "/home/chk/jittor-lab/_state/support-offline-profiling-b-r47/OPT_MODEL_IDENTITY.json", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"dtype": "float16 default; Jittor failed before model execution", "input": "Four unmodified official prompts; original SamplingParams, default compilation, original OPT-125M", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_simple_profile"}; 未记录 | 98dff2a / 0a23c24 / d25872b | ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."] |
| `profiling-one-batch-none` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile none", "profile": "none", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_none"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |
| `profiling-one-batch-prefill` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile prefill", "profile": "prefill", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_prefill"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |
| `profiling-one-batch-decode` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile decode", "profile": "decode", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_decode"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |

| 配置 / 设备 | 选择依据与命令 | 状态 / 限制 |
|---|---|---|
| `example:examples/features/profiling/run_one_batch_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile both; exact command in /home/chk/jittor-lab/_state/support-complete-tasks-b-r46/profiling_both_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_both_native_01/receipt.json | 通过; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |
| `example:examples/features/profiling/simple_profiling_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor simple_profile simple_profile_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native simple_profile simple_profile_native_01 | 运行失败; ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."]; Actual original default-compilation failure, not a remaining download blocker |
| `profiling-one-batch-none` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile none; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_none_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_none_native_01/receipt.json | 通过; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |
| `profiling-one-batch-prefill` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile prefill; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_prefill_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_prefill_native_01/receipt.json | 通过; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |
| `profiling-one-batch-decode` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile decode; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_decode_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_decode_native_01/receipt.json | 通过; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |

测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。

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
| Python | 3.11.17 |
| 操作系统 | Linux x86_64 |
| 显卡 | NVIDIA GeForce RTX 4090 |
| 驱动 | 580.178.04 |
| CUDA 工具链 | 13.0.88 |

- vLLM: [`98dff2a`](https://github.com/vllm-project/vllm/commit/98dff2a81d747d1dba01a47f939f48c3526d4206)
- Jittor 核心与兼容层: [`0a23c24`](https://github.com/Jittor/jittor/commit/0a23c2410cf3571e15200466b4caf4019f90d8cf)
- vLLM 集成: [`e86157d`](https://github.com/JittorEcosystem/jittor-vllm/commit/e86157d05050d69e5093fcd0a2dd80f4ca489c85)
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

<a id="execution-jittor-logging-four-modes"></a>

### Jittor：jittor logging four modes

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.0.2.


<a id="execution-torch-logging-four-modes"></a>

### PyTorch：torch logging four modes

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r42-llm-engine-fp32"></a>

### Jittor：r42 llm engine fp32

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r42-offline-generate-fp32"></a>

### Jittor：r42 offline generate fp32

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r42-reset-kv-fp32"></a>

### Jittor：r42 reset kv fp32

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r43-trace-default-bf16-failure"></a>

### Jittor：r43 trace default bf16 failure

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r22-native-frozen-fp32"></a>

### PyTorch：r22 native frozen fp32

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r43-llm-engine-fp32-first5-l2"></a>

### Jittor：r43 llm engine fp32 first5 l2

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.

描述性 L2 审计（未设数值 PASS 阈值）

Original first-five same-history FP32 full-vocabulary Raw/Processed Logits audit. Positions 6–16 and full-vocabulary Logprobs NOT_COLLECTED; returned API top-k Logprobs from the saved stdout are audited separately in r46_llm_engine_api_numeric.

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| raw_logits (float32) | 0.024219751358032227 | 0.0029387923799019076 | 0.010730743408203125 | 0.0037912155892054467 | 0.040278861041914624 |
| processed_logits (float32) | 0.024219751358032227 | 0.0029387923799019076 | 0.010730743408203125 | 0.0037912155892054467 | 0.040278861041914624 |

离散输出：{"first_token_divergence_1based": null, "token_equal_count": 16, "token_total": 16, "top1_equal_positions": 5, "top2_equal_positions": 5}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r46-native-llm-engine-api"></a>

### PyTorch：r46 native llm engine api

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r46-llm-engine-api-numeric"></a>

### Jittor：r46 llm engine api numeric

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.

描述性 L2 审计（未设数值 PASS 阈值）

All numeric values printed/returned by the official main: prompt/generation/cumulative Logprobs. Original first-five full Raw/Processed Logits audit remains additional evidence.

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

离散输出：{"all_completions_count": 4, "all_completions_text_equal": 4, "all_completions_tokens_equal": 4, "final_request_outputs": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "first_token_divergence_1based": null, "rank_changes": [], "returned_token_set_changes": [], "total_completion_tokens": 64}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r46-native-reset-kv-api"></a>

### PyTorch：r46 native reset kv api

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r46-reset-kv-api-numeric"></a>

### Jittor：r46 reset kv api numeric

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API NOT_COLLECTED in original receipt; Framework 2.0.2 source pinned.

描述性 L2 审计（未设数值 PASS 阈值）

All public numerical values in four final RequestOutputs printed by unchanged official main. It prints only the final completion event for the n=2 request; unprinted intermediate events and KV bytes are not part of this output contract.

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.00571209192276001 | 5.9884383375427444e-05 | 0.0013562917709350447 | 0.0003579235930881274 | 0.027908609725045705 |
| generated_logprobs (float32 returned as Python float) | 0.0008295774459838867 | 9.67211071838392e-05 | 0.0008288383483886719 | 0.00026143007449147966 | 0.005940410248364964 |
| cumulative_logprob (float32 returned as Python float) | 0.0013912910435465164 | 0.0007668527832720429 | 0.001378802278341027 | 0.0009889319147983293 | 0.0006460598568785667 |

离散输出：{"final_request_outputs": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 2, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 3, "text_equal": true, "tokens_equal": true}], "first_token_divergence_1based": null, "rank_changes": [{"jittor": 1407, "native": 1406, "path": "request/0/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/0/prompt", "position": 9, "token_id": 362}, {"jittor": 1407, "native": 1406, "path": "request/1/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/1/prompt", "position": 9, "token_id": 362}], "returned_token_set_changes": []}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r46-basic-opt125m-missing"></a>

### Jittor：r46 basic opt125m missing

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 未记录.


<a id="execution-r46-profiling-both"></a>

### Jittor：r46 profiling both

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API NOT_COLLECTED in receipt; pinned compat source.


<a id="execution-r47-basic-default-l1-fail"></a>

### Jittor：r47 basic default l1 fail

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-basic"></a>

### PyTorch：r47 native basic

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-simple-profile-default-l1-fail"></a>

### Jittor：r47 simple profile default l1 fail

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-simple-profile"></a>

### PyTorch：r47 native simple profile

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-offline-chat"></a>

### Jittor：r47 offline chat

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.

描述性 L2 审计（未设数值 PASS 阈值）

Predeclared first-next-token full-vocabulary Raw/Processed Logits for every official request, plus complete final Token/text output. No reserved second-token or positions6-16 Raw Logits captured.

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| raw (float32) | 0.022588729858398438 | 0.002781486450671804 | 0.009371757507324219 | 0.003532987078142348 | 0.013509552122459564 |
| processed (float32) | 0.022588729858398438 | 0.002781486450671804 | 0.009371757507324219 | 0.003532987078142348 | 0.013509552122459564 |

离散输出：{"completions": 21, "first_token_divergence_1based": null, "texts_equal": 21, "token_sequences_equal": 21}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r47-native-offline-chat"></a>

### PyTorch：r47 native offline chat

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-both"></a>

### Jittor：r47 profile both

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API NOT_COLLECTED.


<a id="execution-r47-native-profile-both"></a>

### PyTorch：r47 native profile both

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-none"></a>

### Jittor：r47 profile none

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-none"></a>

### PyTorch：r47 native profile none

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-prefill"></a>

### Jittor：r47 profile prefill

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-prefill"></a>

### PyTorch：r47 native profile prefill

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-decode"></a>

### Jittor：r47 profile decode

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-decode"></a>

### PyTorch：r47 native profile decode

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-online-completion"></a>

### Jittor：r47 online completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

描述性 L2 审计（未设数值 PASS 阈值）

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.0025577785747233207 | 0.010168271064758304 | 0.0035471598141271123 | 0.008426176400243061 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.008405029773712158 | 0.0013259218144412444 | 0.007844431996345517 | 0.002209328591783569 | 0.009275365171140111 |

离散输出：{"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r47-native-online-completion"></a>

### PyTorch：r47 native online completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-online-chat-completion"></a>

### Jittor：r47 online chat completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r47-native-online-chat-completion"></a>

### PyTorch：r47 native online chat completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-online-completion"></a>

### Jittor：r48 online completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

描述性 L2 审计（未设数值 PASS 阈值）

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.002248747732403736 | 0.009318656921386724 | 0.003165903864605882 | 0.0063911191610845795 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.006331205368041992 | 0.0010511825373669126 | 0.005239224433898921 | 0.0016204073266380598 | 0.008261817283295236 |

离散输出：{"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r48-native-online-completion"></a>

### PyTorch：r48 native online completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-online-chat-completion"></a>

### Jittor：r48 online chat completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r48-native-online-chat-completion"></a>

### PyTorch：r48 native online chat completion

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-engine-api-numeric"></a>

### Jittor：r48 engine api numeric

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.

描述性 L2 审计（未设数值 PASS 阈值）

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

离散输出：{"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660], "request_finished": true, "request_id": "0", "text": ", but if it does, it might harm the human being. This is the", "token_ids": [11, 714, 421, 432, 1558, 11, 432, 2578, 11428, 279, 3738, 1660, 13, 1096, 374, 279]}, "native": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660], "request_finished": true, "request_id": "0", "text": ", but if it does, it might harm the human being. This is the", "token_ids": [11, 714, 421, 432, 1558, 11, 432, 2578, 11428, 279, 3738, 1660, 13, 1096, 374, 279]}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "1", "text": " or to be? - the question is a classic, but it's also one", "token_ids": [476, 311, 387, 30, 481, 279, 3405, 374, 264, 11416, 11, 714, 432, 594, 1083, 825]}, "native": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "1", "text": " or to be? - the question is a classic, but it's also one", "token_ids": [476, 311, 387, 30, 481, 279, 3405, 374, 264, 11416, 11, 714, 432, 594, 1083, 825]}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "2", "text": " What is the meaning of the future?\nHow do these questions relate to the concept", "token_ids": [3555, 374, 279, 7290, 315, 279, 3853, 5267, 4340, 653, 1493, 4755, 28143, 311, 279, 7286]}, "native": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "2", "text": " What is the meaning of the future?\nHow do these questions relate to the concept", "token_ids": [3555, 374, 279, 7290, 315, 279, 3853, 5267, 4340, 653, 1493, 4755, 28143, 311, 279, 7286]}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "2", "text": " Is it a choice or a process? Is it a story, or is it", "token_ids": [2160, 432, 264, 5754, 476, 264, 1882, 30, 2160, 432, 264, 3364, 11, 476, 374, 432]}, "native": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "2", "text": " Is it a choice or a process? Is it a story, or is it", "token_ids": [2160, 432, 264, 5754, 476, 264, 1882, 30, 2160, 432, 264, 3364, 11, 476, 374, 432]}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r48-native-engine"></a>

### PyTorch：r48 native engine

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-reset-api-numeric"></a>

### Jittor：r48 reset api numeric

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, torch API 2.11.0.

描述性 L2 审计（未设数值 PASS 阈值）

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| 输出 | 最大绝对误差 | 平均绝对误差 | P99 绝对误差 | RMSE | 相对误差 P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.00571209192276001 | 5.9884383375427444e-05 | 0.0013562917709350447 | 0.0003579235930881274 | 0.027908609725045705 |
| generated_logprobs (float32 returned as Python float) | 0.0008295774459838867 | 9.67211071838392e-05 | 0.0008288383483886719 | 0.00026143007449147966 | 0.005940410248364964 |
| cumulative_logprob (float32 returned as Python float) | 0.0013912910435465164 | 0.0007668527832720429 | 0.001378802278341027 | 0.0009889319147983293 | 0.0006460598568785667 |

离散输出：{"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "0", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "native": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "0", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "1", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "native": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "1", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "2", "text": " that is, to be or not to be: this is the classic question that has become a symbol of modernity. This is a classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer is the question that has always been answered. So, what is the meaning of the question, and how can we answer it?\nThe question is a question that has always existed, and the answer is the question that has always been answered. This is the classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer", "token_ids": [429, 374, 11, 311, 387, 476, 537, 311, 387, 25, 419, 374, 279, 11416, 3405, 429, 702, 3635, 264, 7735, 315, 6481, 487, 13, 1096, 374, 264, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 2055, 11, 1128, 374, 279, 7290, 315, 279, 3405, 11, 323, 1246, 646, 582, 4226, 432, 5267, 785, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 1096, 374, 279, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226]}, "native": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "2", "text": " that is, to be or not to be: this is the classic question that has become a symbol of modernity. This is a classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer is the question that has always been answered. So, what is the meaning of the question, and how can we answer it?\nThe question is a question that has always existed, and the answer is the question that has always been answered. This is the classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer", "token_ids": [429, 374, 11, 311, 387, 476, 537, 311, 387, 25, 419, 374, 279, 11416, 3405, 429, 702, 3635, 264, 7735, 315, 6481, 487, 13, 1096, 374, 264, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 2055, 11, 1128, 374, 279, 7290, 315, 279, 3405, 11, 323, 1246, 646, 582, 4226, 432, 5267, 785, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 1096, 374, 279, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226]}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "3", "text": " What is the meaning of the universe? What is the meaning of a man's life? What is the meaning of human existence? How do we know that the universe is real? What does it mean to have a personal identity, and what do we know about the future?\n\nWhat do you think about the topic of \"The Meaning of Life\" and what are the possible outcomes?\n\nOkay, let's start by breaking down each of these questions. The first one is about the meaning of life. I know from my experiences that life has different meanings, but how does that apply to a person's life? Maybe I should consider that meaning can", "token_ids": [3555, 374, 279, 7290, 315, 279, 15494, 30, 3555, 374, 279, 7290, 315, 264, 883, 594, 2272, 30, 3555, 374, 279, 7290, 315, 3738, 13885, 30, 2585, 653, 582, 1414, 429, 279, 15494, 374, 1931, 30, 3555, 1558, 432, 3076, 311, 614, 264, 4345, 9569, 11, 323, 1128, 653, 582, 1414, 911, 279, 3853, 1939, 3838, 653, 498, 1744, 911, 279, 8544, 315, 330, 785, 48103, 315, 9414, 1, 323, 1128, 525, 279, 3204, 19554, 1939, 32313, 11, 1077, 594, 1191, 553, 14719, 1495, 1817, 315, 1493, 4755, 13, 576, 1156, 825, 374, 911, 279, 7290, 315, 2272, 13, 358, 1414, 504, 847, 11449, 429, 2272, 702, 2155, 49700, 11, 714, 1246, 1558, 429, 3796, 311, 264, 1697, 594, 2272, 30, 10696, 358, 1265, 2908, 429, 7290, 646]}, "native": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "3", "text": " What is the meaning of the universe? What is the meaning of a man's life? What is the meaning of human existence? How do we know that the universe is real? What does it mean to have a personal identity, and what do we know about the future?\n\nWhat do you think about the topic of \"The Meaning of Life\" and what are the possible outcomes?\n\nOkay, let's start by breaking down each of these questions. The first one is about the meaning of life. I know from my experiences that life has different meanings, but how does that apply to a person's life? Maybe I should consider that meaning can", "token_ids": [3555, 374, 279, 7290, 315, 279, 15494, 30, 3555, 374, 279, 7290, 315, 264, 883, 594, 2272, 30, 3555, 374, 279, 7290, 315, 3738, 13885, 30, 2585, 653, 582, 1414, 429, 279, 15494, 374, 1931, 30, 3555, 1558, 432, 3076, 311, 614, 264, 4345, 9569, 11, 323, 1128, 653, 582, 1414, 911, 279, 3853, 1939, 3838, 653, 498, 1744, 911, 279, 8544, 315, 330, 785, 48103, 315, 9414, 1, 323, 1128, 525, 279, 3204, 19554, 1939, 32313, 11, 1077, 594, 1191, 553, 14719, 1495, 1817, 315, 1493, 4755, 13, 576, 1156, 825, 374, 911, 279, 7290, 315, 2272, 13, 358, 1414, 504, 847, 11449, 429, 2272, 702, 2155, 49700, 11, 714, 1246, 1558, 429, 3796, 311, 264, 1697, 594, 2272, 30, 10696, 358, 1265, 2908, 429, 7290, 646]}, "request_id": "3", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "3", "text": " Is it a matter of the intelligence of the person or the value of the environment?\n\nThe question is a complex one that requires careful consideration. It's a philosophical inquiry into the nature of existence, but it also touches on the ethics and values that should guide our choices. Let's explore this question in depth:\n\nFirst, let's address whether life's meaning is determined by one's own intelligence or the environment. Intelligence can be considered as a resource that can be used to create value. However, it's not the only factor. The environment plays an important role in shaping human life. What we do, what we build, what we create", "token_ids": [2160, 432, 264, 4925, 315, 279, 11229, 315, 279, 1697, 476, 279, 897, 315, 279, 4573, 1939, 785, 3405, 374, 264, 6351, 825, 429, 7460, 16585, 17879, 13, 1084, 594, 264, 40803, 25893, 1119, 279, 6993, 315, 13885, 11, 714, 432, 1083, 28627, 389, 279, 30908, 323, 2750, 429, 1265, 8474, 1039, 11454, 13, 6771, 594, 13186, 419, 3405, 304, 7990, 1447, 5338, 11, 1077, 594, 2621, 3425, 2272, 594, 7290, 374, 10838, 553, 825, 594, 1828, 11229, 476, 279, 4573, 13, 21392, 646, 387, 6509, 438, 264, 5101, 429, 646, 387, 1483, 311, 1855, 897, 13, 4354, 11, 432, 594, 537, 279, 1172, 8168, 13, 576, 4573, 11088, 458, 2989, 3476, 304, 45520, 3738, 2272, 13, 3555, 582, 653, 11, 1128, 582, 1936, 11, 1128, 582, 1855]}, "native": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "3", "text": " Is it a matter of the intelligence of the person or the value of the environment?\n\nThe question is a complex one that requires careful consideration. It's a philosophical inquiry into the nature of existence, but it also touches on the ethics and values that should guide our choices. Let's explore this question in depth:\n\nFirst, let's address whether life's meaning is determined by one's own intelligence or the environment. Intelligence can be considered as a resource that can be used to create value. However, it's not the only factor. The environment plays an important role in shaping human life. What we do, what we build, what we create", "token_ids": [2160, 432, 264, 4925, 315, 279, 11229, 315, 279, 1697, 476, 279, 897, 315, 279, 4573, 1939, 785, 3405, 374, 264, 6351, 825, 429, 7460, 16585, 17879, 13, 1084, 594, 264, 40803, 25893, 1119, 279, 6993, 315, 13885, 11, 714, 432, 1083, 28627, 389, 279, 30908, 323, 2750, 429, 1265, 8474, 1039, 11454, 13, 6771, 594, 13186, 419, 3405, 304, 7990, 1447, 5338, 11, 1077, 594, 2621, 3425, 2272, 594, 7290, 374, 10838, 553, 825, 594, 1828, 11229, 476, 279, 4573, 13, 21392, 646, 387, 6509, 438, 264, 5101, 429, 646, 387, 1483, 311, 1855, 897, 13, 4354, 11, 432, 594, 537, 279, 1172, 8168, 13, 576, 4573, 11088, 458, 2989, 3476, 304, 45520, 3738, 2272, 13, 3555, 582, 653, 11, 1128, 582, 1936, 11, 1128, 582, 1855]}, "request_id": "3", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 2, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 3, "text_equal": true, "tokens_equal": true}], "rank_changes": [{"jittor": 1407, "native": 1406, "path": "request/0/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/0/prompt", "position": 9, "token_id": 362}, {"jittor": 1407, "native": 1406, "path": "request/1/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/1/prompt", "position": 9, "token_id": 362}], "returned_token_set_changes": []}
非有限值：{"jittor": 0, "native": 0}


<a id="execution-r48-native-reset"></a>

### PyTorch：r48 native reset

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

设备记录：NVIDIA GeForce RTX 4090; cuda.

实测版本：vLLM 0.29.0, PyTorch 2.13.0+cu130.


复现命令与验收要求见[测试说明](testing.md)。机器记录、文件摘要和仓外原始日志位置供维护者核查，见[记录格式](../support/README.md)。
