# Validation records

[中文](validation.md) · [English](validation.en.md)

Ordered by recommended implementation priority, matching the support matrix.

[Testing](testing.en.md) · [Maintenance](../support/README.en.md#validation-template)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 71 nodes; Linux x86_64 | Partially verified | [Jittor — Parameters and data structures](#execution-jittor-host) | Other nodes, models and devices |
| NVIDIA / CUDA | 14 nodes; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — Output contracts and comparison count](#execution-jittor-outputs) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

| Test scope | Selected nodes | Device record |
|---|---|---|
| Sampling parameter validation | 11 | CPU |
| RequestOutput forward compatibility | 1 | CPU |
| Logprob data structures | 7 | CPU |
| Trace replay parameter validation | 12 | CPU |
| Request input bounds | 24 | CPU |
| Scalar type bounds | 12 | CPU |
| Attention backend registry | 4 | CPU |
| CUDA comparison count | 1 | NVIDIA / CUDA |
| Output conversion and sampling masks | 13 | NVIDIA / CUDA |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-basic-offline-inference"></a>

## Offline inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 3 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — r42 offline generate fp32](#execution-r42-offline-generate-fp32)<br>[Jittor — r47 basic default l1 fail](#execution-r47-basic-default-l1-fail)<br>[Jittor — r47 offline chat](#execution-r47-offline-chat) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `offline-generation` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "four official generation prompts, max_tokens=16", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "prior_reference": {"count": 4, "native_run_id": "support-official-l1-b-r41-native-offline_generate", "outputs_exact": 4}, "scope": "representative L1 comparison only; current-main descriptive L2 NOT_EVALUATED"}; {"l2": "descriptive audit pending; no quantitative threshold"} | 98dff2a / 0a23c24 / 30264bd | ["Only this FP32 representative configuration passed L1; other required variants remain unverified", "Current-main task-specific descriptive L2 numerical audit not collected"] |
| `offline-chat` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "One conversation, batch10 default template, batch10 explicit original-model template, 16 tokens each", "max_tokens": 16, "temperature": 0, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_offline_chat"}; {"l2": "descriptive first-next-token full-vocab plus all final outputs; no quantitative threshold"} | 98dff2a / 0a23c24 / d25872b | ["First-next-token Raw/Processed Logits captured for every request; later-position full vectors not claimed. Original official workflow and all 21 complete outputs preserved."] |
| `example:examples/basic/offline_inference/basic.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "tokenizer_identity_artifact": "/home/chk/jittor-lab/_state/support-offline-profiling-b-r47/OPT_MODEL_IDENTITY.json", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"dtype": "float16 default; Jittor failed before model execution", "input": "Four unmodified official prompts; original SamplingParams, default compilation, original OPT-125M", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_basic"}; Not recorded | 98dff2a / 0a23c24 / d25872b | ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `offline-generation` / cuda | reason: Official Qwen3-0.6B FP32 representative fits available RTX4090; target_level: L2; command: python /home/chk/jittor-lab/_state/support-main-integration-b-r42/run_official.py offline_generate main_offline_generate_fp32; reference_command: Independent Native vLLM 0.29.0 Qwen3-0.6B FP32 matched run; see recorded oracle run ID | Partially verified; ["Only this FP32 representative configuration passed L1; other required variants remain unverified", "Current-main task-specific descriptive L2 numerical audit not collected"]; Bounded L1 representative only |
| `offline-chat` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor chat chat_jittor_02; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native chat chat_native_01 | Verified; ["First-next-token Raw/Processed Logits captured for every request; later-position full vectors not claimed. Original official workflow and all 21 complete outputs preserved."]; All required single, batched and explicit-template branches for declared configuration |
| `example:examples/basic/offline_inference/basic.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor basic basic_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native basic basic_native_01 | Failed run; ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."]; Actual original default-compilation failure, not a remaining download blocker |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-basic-online-serving"></a>

## Online serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r48 online chat completion](#execution-r48-online-chat-completion)<br>[Jittor — r48 online completion](#execution-r48-online-completion) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `http-chat` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original four-message conversation; stream and nonstream; server max_new_tokens16 temperature0.8", "seed": 7, "server_generation_override": {"max_new_tokens": 16, "temperature": 0.8}, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r48_native_online_chat_completion"}; {"behavior": "valid multi-turn response and complete stream protocol; no model accuracy claim"} | 98dff2a / 0a23c24 / e86157d | ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."] |
| `http-completions` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Original prompt, n=2, logprobs=3; stream and nonstream; server max_new_tokens16 temperature0.8", "seed": 7, "server_generation_override": {"max_new_tokens": 16, "temperature": 0.8}, "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r48_native_online_completion"}; {"l2": "complete descriptive returned-Logprob audit; no numerical threshold"} | 98dff2a / 0a23c24 / e86157d | ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `http-chat` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Four original clients on Jittor server; exact commands in /home/chk/jittor-lab/_state/support-online-current-main-b-r48/online_jittor_01/receipt.json; reference_command: Matched Native server and original clients in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/online_native_02/receipt.json | Verified; ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."]; Both required original client modes and complete recorded server lifecycle |
| `http-completions` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: Four original clients on Jittor server; exact commands in /home/chk/jittor-lab/_state/support-online-current-main-b-r48/online_jittor_01/receipt.json; reference_command: Matched Native server and original clients in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/online_native_02/receipt.json | Verified; ["Other models, devices and server configurations not claimed. Original API clients return token strings, not Token IDs; IDs are NOT_COLLECTED.", "New actual main e86157d regression is separate from frozen d25872b evidence. Native reference is the unchanged original R47 run on the same physical GPU, not a relabeled execution."]; Both required original client modes and complete recorded server lifecycle |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-generate-batched-chat-completions-online-py"></a>

## Batched chat API

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-openai-batch"></a>

## OpenAI Batch file inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-structured-outputs"></a>

## Structured outputs

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-tool-calling"></a>

## Tool calling

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-reasoning"></a>

## Reasoning outputs

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-lora"></a>

## LoRA inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-generate-multimodal"></a>

## Multimodal generation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-embed"></a>

## Text embeddings

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-score"></a>

## Scoring and reranking

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-automatic-prefix-caching"></a>

## Automatic prefix caching

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-speculative-decoding"></a>

## Speculative decoding

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-context-extension"></a>

## Context extension

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-applications-chatbot"></a>

## Chatbots

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-applications-rag"></a>

## Retrieval-augmented generation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-applications-api-server"></a>

## API server

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-embed-vision-embedding-offline-py"></a>

## Image and multimodal embeddings

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-embed-openai-embedding-long-text"></a>

## Chunked long-text embeddings

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-classify"></a>

## Sequence classification

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-classify-vision-classification-online-py"></a>

## Image classification

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-reward"></a>

## Sequence reward scoring

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-reward-token-reward-offline-py"></a>

## Token-level reward scoring

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-speech-to-text-openai"></a>

## Speech transcription and translation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-speech-to-text-realtime"></a>

## Realtime speech recognition

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-prompt-embed"></a>

## Prompt embedding inputs

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-logits-processor"></a>

## Custom logits processing

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-pause-resume"></a>

## Pause and resume

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-reset-kv"></a>

## KV cache reset

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r48 reset api numeric](#execution-r48-reset-api-numeric) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/reset_kv/reset_kv_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Qwen3-0.6B FP32 TP1 TRITON_ATTN eager seed7; two 451-token repeated prompts max_tokens16; top_k/presence request max_tokens128; n2/top_p/frequency request max_tokens128", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same official source, checkpoint, FP32, TP1, seed, arguments and physical GPU; all returned numeric values audited", "run_id": "r48_native_reset"}; {"l2": "complete descriptive audit for required returned outputs; no atol/rtol or numerical threshold PASS"} | 98dff2a / 0a23c24 / e86157d | ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Four low-probability prompt-token rank differences are recorded; no top-1 candidate-set change, Token divergence or nonfinite value. The official main prints only the final n=2 completion event.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/reset_kv/reset_kv_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py jittor reset reset_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py native reset reset_native_01 | Verified; ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Four low-probability prompt-token rank differences are recorded; no top-1 candidate-set change, Token divergence or nonfinite value. The official main prints only the final n=2 completion event.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."]; Original full declared workflow completed on current e86157d; previous raw evidence kept under its actual SHA |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-sharded-state"></a>

## Sharded state loading and saving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-tool-calling-openai-responses-client-with-mcp-tools-py"></a>

## MCP tool calling

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deployment-async-llm-streaming-py"></a>

## Asynchronous streaming engine

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deployment-llm-engine-example-py"></a>

## Synchronous engine integration

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — r48 engine api numeric](#execution-r48-engine-api-numeric) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/deployment/llm_engine_example.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "compared_positions_1based": [1, 2, 3, 4, 5], "dtype": "float32", "input": "Qwen3-0.6B FP32 TP1 TRITON_ATTN eager seed7; three original prompts, max_tokens=16; original SamplingParams", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same official source, checkpoint, FP32, TP1, seed, arguments and physical GPU; all returned numeric values audited", "run_id": "r48_native_engine"}; {"l2": "complete descriptive audit for required returned outputs; no atol/rtol or numerical threshold PASS"} | 98dff2a / 0a23c24 / e86157d | ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/deployment/llm_engine_example.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L2; command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py jittor engine engine_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-online-current-main-b-r48/run_engine.py native engine engine_native_01 | Verified; ["Other models, dtypes, devices and internal full-vocabulary/KV-byte equality are not claimed; all required public-output conditions for the declared configuration are complete.", "Latest-main affected-path regression records public outputs only; internal Logits and independent holdout not collected. All original conditions retained. Prompt-token rank changes are recorded separately from selected Token equality."]; Original full declared workflow completed on current e86157d; previous raw evidence kept under its actual SHA |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-observability-metrics"></a>

## Inference metrics

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-logging-configuration-md"></a>

## Inference logging configuration

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — jittor logging four modes](#execution-jittor-logging-four-modes) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/logging_configuration.md` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "Hello; max_tokens=3; four official logging modes", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "same GPU, model, prompt, dtype and modes; logger state and completion text agree", "run_id": "torch_logging_four_modes"}; {"behavior": "exact documented logger state and access filtering", "numeric_l2": "not_applicable"} | 98dff2a / 0a23c24 / 30264bd | ["Other models, dtypes and multi-GPU configurations not claimed"] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/logging_configuration.md` / cuda | reason: Qwen3-0.6B fits RTX4090; all four modes documented in the official source; target_level: L1; command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_logging.py logging &lt;run-id> &lt;mode>; reference_command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_logging_native.py logging &lt;run-id> &lt;mode> | Verified; ["Other models, dtypes and multi-GPU configurations not claimed"]; All four official documented modes, Qwen3-0.6B FP32 TP1 on one RTX4090 |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-observability-prometheus-grafana"></a>

## Prometheus and Grafana monitoring deployment

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/prometheus_grafana)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-observability-dashboards"></a>

## Inference monitoring dashboards

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/dashboards)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-data-parallel"></a>

## Data-parallel inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-torchrun"></a>

## Torchrun inference

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-serving-batch-llm-inference-py"></a>

## Ray offline batch inference

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-serving"></a>

## Ray serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-scale-out"></a>

## Serving scale-out

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deployment-chart-helm"></a>

## Kubernetes Helm deployment

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/chart-helm)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-rl"></a>

## Training-to-inference weight synchronization

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-disaggregated-serving"></a>

## Disaggregated serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-disaggregated-encoder"></a>

## Disaggregated encoder

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-lmcache-cpu-offload-lmcache-py"></a>

## LMCache KV cache offload

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-lmcache-kv-cache-sharing-lmcache-v1-py"></a>

## LMCache KV cache sharing

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-lmcache-disagg-prefill-lmcache-v1"></a>

## LMCache prefill/decode disaggregation

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-mooncake-connector"></a>

## Mooncake integration

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-flexkv-connector"></a>

## FlexKV integration

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-ray-serving-elastic-ep"></a>

## Elastic expert-parallel serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-deployment-sagemaker-entrypoint-sh"></a>

## SageMaker deployment

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-token-embed"></a>

## Token and multi-vector embeddings

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-token-classify"></a>

## Named entity recognition

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-token-classify-forced-alignment-offline-py"></a>

## Forced speech-text alignment

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-generate-trace-replay-offline-py"></a>

## Decode trace replay

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations;  | Unverified | [Jittor — r43 trace default bf16 failure](#execution-r43-trace-default-bf16-failure) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/generate/trace_replay_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "FLASH_ATTN (actual default)", "dtype": "bfloat16", "input": "official default prompt, greedy 8-token generation then replay", "tensor_parallel_size": 1}} | Not recorded; Not recorded | 98dff2a / 0a23c24 / 30264bd | ["L1 FAIL during KV-cache warmup: JittorError Data dimension not match (setitem_op.cc:137); no replay assertion executed", "Launcher receipt dtype field says float32, but the command omitted --dtype; the engine log establishes actual torch.bfloat16 and FLASH_ATTN. The receipt is preserved unchanged.", "No task-specific L2 output collected"] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/generate/trace_replay_offline.py` / cuda | reason: Official default Trace Replay configuration on local Qwen3-0.6B; target_level: L2; command: python /home/chk/jittor-lab/_state/support-official-main-b-r43/run_trace.py trace trace_jittor_01; reference_command: Native paired run pending; Jittor L1 failed before generation | Failed run; ["L1 FAIL during KV-cache warmup: JittorError Data dimension not match (setitem_op.cc:137); no replay assertion executed", "Launcher receipt dtype field says float32, but the command omitted --dtype; the engine log establishes actual torch.bfloat16 and FLASH_ATTN. The receipt is preserved unchanged.", "No task-specific L2 output collected"]; Product first error during model warmup; true exit 1 |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-profiling"></a>

## Inference profiling

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 5 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — r47 profile both](#execution-r47-profile-both)<br>[Jittor — r47 profile decode](#execution-r47-profile-decode)<br>[Jittor — r47 profile none](#execution-r47-profile-none)<br>[Jittor — r47 profile prefill](#execution-r47-profile-prefill)<br>[Jittor — r47 simple profile default l1 fail](#execution-r47-simple-profile-default-l1-fail) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `example:examples/features/profiling/run_one_batch_offline.py` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile both", "profile": "both", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_both"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / 30264bd | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |
| `example:examples/features/profiling/simple_profiling_offline.py` | {"models": [{"checkpoint": "facebook/opt-125m", "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6", "tokenizer_identity_artifact": "/home/chk/jittor-lab/_state/support-offline-profiling-b-r47/OPT_MODEL_IDENTITY.json", "weight_sha256": "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"}], "parameters": {"dtype": "float16 default; Jittor failed before model execution", "input": "Four unmodified official prompts; original SamplingParams, default compilation, original OPT-125M", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "run_id": "r47_native_simple_profile"}; Not recorded | 98dff2a / 0a23c24 / d25872b | ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."] |
| `profiling-one-batch-none` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile none", "profile": "none", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_none"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |
| `profiling-one-batch-prefill` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile prefill", "profile": "prefill", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_prefill"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |
| `profiling-one-batch-decode` | {"models": [{"checkpoint": "Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "weight_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"}], "parameters": {"attention_backend": "TRITON_ATTN", "dtype": "float32", "input": "batch1 prompt_size128, forced16 output tokens; --profile decode", "profile": "decode", "tensor_parallel_size": 1}} | {"backend": "independent Native PyTorch-vLLM", "comparison": "Actual profiler control/export behavior; no timing-equivalence threshold", "run_id": "r47_native_profile_decode"}; {"behavior": "real nonempty CUDA duration events when enabled; no exported trace in none mode"} | 98dff2a / 0a23c24 / d25872b | ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `example:examples/features/profiling/run_one_batch_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile both; exact command in /home/chk/jittor-lab/_state/support-complete-tasks-b-r46/profiling_both_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_both_native_01/receipt.json | Verified; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |
| `example:examples/features/profiling/simple_profiling_offline.py` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py jittor simple_profile simple_profile_jittor_01; reference_command: python /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/run_official.py native simple_profile simple_profile_native_01 | Failed run; ["Official OPT checkpoint is now available and its weight/Tokenizer identities verified; previous missing-model evidence is retained.", "Native original workflow succeeds. Jittor original default compilation fails during OPTModel construction: ModuleNotFoundError torch.fx._lazy_graph_module. CUDA frontend probe succeeded, model execution did not begin; no numerical agreement inferred."]; Actual original default-compilation failure, not a remaining download blocker |
| `profiling-one-batch-none` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile none; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_none_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_none_native_01/receipt.json | Verified; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |
| `profiling-one-batch-prefill` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile prefill; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_prefill_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_prefill_native_01/receipt.json | Verified; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |
| `profiling-one-batch-decode` / cuda | reason: Complete required original workflow on the recorded public runtime and hardware; target_level: L1; command: Official run_one_batch_offline.py --profile decode; exact command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_decode_jittor_01/receipt.json; reference_command: Official Native command in /home/chk/jittor-lab/_state/support-offline-profiling-b-r47/profile_decode_native_01/receipt.json | Verified; ["Only the declared model/device configuration; performance equality or model numerical accuracy not claimed."]; Complete recorded profiling mode; other modes have separate real records |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-features-batch-invariance"></a>

## Batch invariance

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-kv-events"></a>

## KV cache events

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-observability-opentelemetry"></a>

## Distributed tracing

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-rl-routed-experts-e2e-py"></a>

## MoE expert routing capture

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-rl-skip-loading-weights-in-engine-init-py"></a>

## Deferred inference weight loading

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-kv-load-failure-recovery-offline"></a>

## KV load failure recovery

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-ec-both-encoder"></a>

## Encoder cache reuse

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-disaggregated-example-connector"></a>

## KV connector example

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-tensorize-vllm-model-py"></a>

## Model weight tensorization

[Official examples](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-pooling-plugin"></a>

## Pooling plugins

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution results

| Environment | Recorded value |
|---|---|
| Python | 3.11.17 |
| OS | Linux x86_64 |
| GPU | NVIDIA GeForce RTX 4090 |
| Driver | 580.178.04 |
| CUDA toolkit | 13.0.88 |

- vLLM: [`98dff2a`](https://github.com/vllm-project/vllm/commit/98dff2a81d747d1dba01a47f939f48c3526d4206)
- Jittor core and compat: [`0a23c24`](https://github.com/Jittor/jittor/commit/0a23c2410cf3571e15200466b4caf4019f90d8cf)
- vLLM integration: [`e86157d`](https://github.com/JittorEcosystem/jittor-vllm/commit/e86157d05050d69e5093fcd0a2dd80f4ca489c85)
<a id="execution-jittor-host"></a>

### Jittor — Parameters and data structures

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 71 | 0 | 0 | 0 |

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

| Original test file | Selected nodes |
|---|---|
| [tests/test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 4 |
| [tests/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 7 |
| [tests/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 1 |
| [tests/test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 24 |
| [tests/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 11 |
| [tests/test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 12 |
| [tests/v1/sample/test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 12 |

<a id="execution-jittor-outputs"></a>

### Jittor — Output contracts and comparison count

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.

Scope: CPU data structures and CUDA operations.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 1 |
| [tests/v1/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 13 |

<a id="execution-torch-host"></a>

### PyTorch — Parameters and data structures

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 71 | 0 | 0 | 0 |

Device record: Linux x86_64; cpu.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

| Original test file | Selected nodes |
|---|---|
| [tests/test_attention_backend_registry.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_attention_backend_registry.py) | 4 |
| [tests/test_logprobs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_logprobs.py) | 7 |
| [tests/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_outputs.py) | 1 |
| [tests/test_request_input_bounds.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_request_input_bounds.py) | 24 |
| [tests/test_sampling_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_sampling_params.py) | 11 |
| [tests/test_scalartype.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/test_scalartype.py) | 12 |
| [tests/v1/sample/test_trace_replay_params.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_trace_replay_params.py) | 12 |

<a id="execution-torch-outputs"></a>

### PyTorch — Output contracts and comparison count

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 14 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.

Scope: CPU data structures and CUDA operations.

| Original test file | Selected nodes |
|---|---|
| [tests/v1/sample/test_batched_count_greater_than.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/sample/test_batched_count_greater_than.py) | 1 |
| [tests/v1/test_outputs.py](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/tests/v1/test_outputs.py) | 13 |

<a id="execution-jittor-logging-four-modes"></a>

### Jittor — jittor logging four modes

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-torch-logging-four-modes"></a>

### PyTorch — torch logging four modes

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 4 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r42-llm-engine-fp32"></a>

### Jittor — r42 llm engine fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r42-offline-generate-fp32"></a>

### Jittor — r42 offline generate fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r42-reset-kv-fp32"></a>

### Jittor — r42 reset kv fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r43-trace-default-bf16-failure"></a>

### Jittor — r43 trace default bf16 failure

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.0.2.


<a id="execution-r22-native-frozen-fp32"></a>

### PyTorch — r22 native frozen fp32

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r43-llm-engine-fp32-first5-l2"></a>

### Jittor — r43 llm engine fp32 first5 l2

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Original first-five same-history FP32 full-vocabulary Raw/Processed Logits audit. Positions 6–16 and full-vocabulary Logprobs NOT_COLLECTED; returned API top-k Logprobs from the saved stdout are audited separately in r46_llm_engine_api_numeric.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw_logits (float32) | 0.024219751358032227 | 0.0029387923799019076 | 0.010730743408203125 | 0.0037912155892054467 | 0.040278861041914624 |
| processed_logits (float32) | 0.024219751358032227 | 0.0029387923799019076 | 0.010730743408203125 | 0.0037912155892054467 | 0.040278861041914624 |

Discrete: {"first_token_divergence_1based": null, "token_equal_count": 16, "token_total": 16, "top1_equal_positions": 5, "top2_equal_positions": 5}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r46-native-llm-engine-api"></a>

### PyTorch — r46 native llm engine api

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r46-llm-engine-api-numeric"></a>

### Jittor — r46 llm engine api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values printed/returned by the official main: prompt/generation/cumulative Logprobs. Original first-five full Raw/Processed Logits audit remains additional evidence.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions_count": 4, "all_completions_text_equal": 4, "all_completions_tokens_equal": 4, "final_request_outputs": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "first_token_divergence_1based": null, "rank_changes": [], "returned_token_set_changes": [], "total_completion_tokens": 64}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r46-native-reset-kv-api"></a>

### PyTorch — r46 native reset kv api

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r46-reset-kv-api-numeric"></a>

### Jittor — r46 reset kv api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED in original receipt; Framework 2.0.2 source pinned.

Descriptive L2 audit (no numerical PASS threshold)

All public numerical values in four final RequestOutputs printed by unchanged official main. It prints only the final completion event for the n=2 request; unprinted intermediate events and KV bytes are not part of this output contract.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.00571209192276001 | 5.9884383375427444e-05 | 0.0013562917709350447 | 0.0003579235930881274 | 0.027908609725045705 |
| generated_logprobs (float32 returned as Python float) | 0.0008295774459838867 | 9.67211071838392e-05 | 0.0008288383483886719 | 0.00026143007449147966 | 0.005940410248364964 |
| cumulative_logprob (float32 returned as Python float) | 0.0013912910435465164 | 0.0007668527832720429 | 0.001378802278341027 | 0.0009889319147983293 | 0.0006460598568785667 |

Discrete: {"final_request_outputs": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 2, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 3, "text_equal": true, "tokens_equal": true}], "first_token_divergence_1based": null, "rank_changes": [{"jittor": 1407, "native": 1406, "path": "request/0/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/0/prompt", "position": 9, "token_id": 362}, {"jittor": 1407, "native": 1406, "path": "request/1/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/1/prompt", "position": 9, "token_id": 362}], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r46-basic-opt125m-missing"></a>

### Jittor — r46 basic opt125m missing

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 0 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API Not recorded.


<a id="execution-r46-profiling-both"></a>

### Jittor — r46 profiling both

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED in receipt; pinned compat source.


<a id="execution-r47-basic-default-l1-fail"></a>

### Jittor — r47 basic default l1 fail

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-basic"></a>

### PyTorch — r47 native basic

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-simple-profile-default-l1-fail"></a>

### Jittor — r47 simple profile default l1 fail

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 0 | 1 | 0 | 1 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-simple-profile"></a>

### PyTorch — r47 native simple profile

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-offline-chat"></a>

### Jittor — r47 offline chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

Predeclared first-next-token full-vocabulary Raw/Processed Logits for every official request, plus complete final Token/text output. No reserved second-token or positions6-16 Raw Logits captured.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| raw (float32) | 0.022588729858398438 | 0.002781486450671804 | 0.009371757507324219 | 0.003532987078142348 | 0.013509552122459564 |
| processed (float32) | 0.022588729858398438 | 0.002781486450671804 | 0.009371757507324219 | 0.003532987078142348 | 0.013509552122459564 |

Discrete: {"completions": 21, "first_token_divergence_1based": null, "texts_equal": 21, "token_sequences_equal": 21}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r47-native-offline-chat"></a>

### PyTorch — r47 native offline chat

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-both"></a>

### Jittor — r47 profile both

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API NOT_COLLECTED.


<a id="execution-r47-native-profile-both"></a>

### PyTorch — r47 native profile both

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-none"></a>

### Jittor — r47 profile none

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-none"></a>

### PyTorch — r47 native profile none

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-prefill"></a>

### Jittor — r47 profile prefill

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-prefill"></a>

### PyTorch — r47 native profile prefill

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-profile-decode"></a>

### Jittor — r47 profile decode

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.


<a id="execution-r47-native-profile-decode"></a>

### PyTorch — r47 native profile decode

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-online-completion"></a>

### Jittor — r47 online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.0025577785747233207 | 0.010168271064758304 | 0.0035471598141271123 | 0.008426176400243061 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.008405029773712158 | 0.0013259218144412444 | 0.007844431996345517 | 0.002209328591783569 | 0.009275365171140111 |

Discrete: {"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r47-native-online-completion"></a>

### PyTorch — r47 native online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r47-online-chat-completion"></a>

### Jittor — r47 online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r47-native-online-chat-completion"></a>

### PyTorch — r47 native online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-online-completion"></a>

### Jittor — r48 online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.

Descriptive L2 audit (no numerical PASS threshold)

All returned Completion Logprobs in both modes, matching histories; no censored positions or missing top-logprob keys.

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| top_logprobs (float32 API Logprobs returned as JSON floats) | 0.011377811431884766 | 0.002248747732403736 | 0.009318656921386724 | 0.003165903864605882 | 0.0063911191610845795 |
| selected_token_logprobs (float32 API Logprobs returned as JSON floats) | 0.006331205368041992 | 0.0010511825373669126 | 0.005239224433898921 | 0.0016204073266380598 | 0.008261817283295236 |

Discrete: {"choices": [{"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}, {"first_returned_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "native_finish": "length", "returned_tokens_equal": true, "text_equal": true}], "first_token_divergence_1based": null, "returned_token_string_sequences_equal": 4, "token_ids": "NOT_COLLECTED: original clients do not request them"}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-native-online-completion"></a>

### PyTorch — r48 native online completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-online-chat-completion"></a>

### Jittor — r48 online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0 compatibility API; Framework 2.0.2.


<a id="execution-r48-native-online-chat-completion"></a>

### PyTorch — r48 native online chat completion

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 2 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-engine-api-numeric"></a>

### Jittor — r48 engine api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.0014224052429199219 | 0.0004149993362191778 | 0.001369833946228027 | 0.0005738545082426974 | 0.0024728614018133927 |
| generated_logprobs (float32 returned as Python float) | 0.006331205368041992 | 0.0014031678438186646 | 0.006188780069351196 | 0.0022928826349787328 | 0.006977346866446278 |
| cumulative_logprob (float32 returned as Python float) | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.016128897666931152 | 0.0018974366719037346 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660], "request_finished": true, "request_id": "0", "text": ", but if it does, it might harm the human being. This is the", "token_ids": [11, 714, 421, 432, 1558, 11, 432, 2578, 11428, 279, 3738, 1660, 13, 1096, 374, 279]}, "native": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660], "request_finished": true, "request_id": "0", "text": ", but if it does, it might harm the human being. This is the", "token_ids": [11, 714, 421, 432, 1558, 11, 432, 2578, 11428, 279, 3738, 1660, 13, 1096, 374, 279]}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "1", "text": " or to be? - the question is a classic, but it's also one", "token_ids": [476, 311, 387, 30, 481, 279, 3405, 374, 264, 11416, 11, 714, 432, 594, 1083, 825]}, "native": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "1", "text": " or to be? - the question is a classic, but it's also one", "token_ids": [476, 311, 387, 30, 481, 279, 3405, 374, 264, 11416, 11, 714, 432, 594, 1083, 825]}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "2", "text": " What is the meaning of the future?\nHow do these questions relate to the concept", "token_ids": [3555, 374, 279, 7290, 315, 279, 3853, 5267, 4340, 653, 1493, 4755, 28143, 311, 279, 7286]}, "native": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "2", "text": " What is the meaning of the future?\nHow do these questions relate to the concept", "token_ids": [3555, 374, 279, 7290, 315, 279, 3853, 5267, 4340, 653, 1493, 4755, 28143, 311, 279, 7286]}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "2", "text": " Is it a choice or a process? Is it a story, or is it", "token_ids": [2160, 432, 264, 5754, 476, 264, 1882, 30, 2160, 432, 264, 3364, 11, 476, 374, 432]}, "native": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "2", "text": " Is it a choice or a process? Is it a story, or is it", "token_ids": [2160, 432, 264, 5754, 476, 264, 1882, 30, 2160, 432, 264, 3364, 11, 476, 374, 432]}, "request_id": "2", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 2, "text_equal": true, "tokens_equal": true}], "rank_changes": [], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-native-engine"></a>

### PyTorch — r48 native engine

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


<a id="execution-r48-reset-api-numeric"></a>

### Jittor — r48 reset api numeric

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, torch API 2.11.0.

Descriptive L2 audit (no numerical PASS threshold)

All numeric values returned by the unchanged official script, not full internal logits/KV bytes

| Output | Max Abs | Mean Abs | P99 Abs | RMSE | Relative P99 |
|---|---:|---:|---:|---:|---:|
| prompt_logprobs (float32 returned as Python float) | 0.00571209192276001 | 5.9884383375427444e-05 | 0.0013562917709350447 | 0.0003579235930881274 | 0.027908609725045705 |
| generated_logprobs (float32 returned as Python float) | 0.0008295774459838867 | 9.67211071838392e-05 | 0.0008288383483886719 | 0.00026143007449147966 | 0.005940410248364964 |
| cumulative_logprob (float32 returned as Python float) | 0.0013912910435465164 | 0.0007668527832720429 | 0.001378802278341027 | 0.0009889319147983293 | 0.0006460598568785667 |

Discrete: {"all_completions": [{"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "0", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "native": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "0", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "request_id": "0", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "1", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "native": {"finish_reason": "length", "index": 0, "prompt": "A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being A robot may not injure a human being ", "prompt_token_ids": [32, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 220], "request_finished": true, "request_id": "1", "text": " A robot may not injure a human being A robot may not injure a", "token_ids": [362, 12305, 1231, 537, 5811, 552, 264, 3738, 1660, 362, 12305, 1231, 537, 5811, 552, 264]}, "request_id": "1", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "2", "text": " that is, to be or not to be: this is the classic question that has become a symbol of modernity. This is a classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer is the question that has always been answered. So, what is the meaning of the question, and how can we answer it?\nThe question is a question that has always existed, and the answer is the question that has always been answered. This is the classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer", "token_ids": [429, 374, 11, 311, 387, 476, 537, 311, 387, 25, 419, 374, 279, 11416, 3405, 429, 702, 3635, 264, 7735, 315, 6481, 487, 13, 1096, 374, 264, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 2055, 11, 1128, 374, 279, 7290, 315, 279, 3405, 11, 323, 1246, 646, 582, 4226, 432, 5267, 785, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 1096, 374, 279, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226]}, "native": {"finish_reason": "length", "index": 0, "prompt": "To be or not to be,", "prompt_token_ids": [1249, 387, 476, 537, 311, 387, 11], "request_finished": true, "request_id": "2", "text": " that is, to be or not to be: this is the classic question that has become a symbol of modernity. This is a classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer is the question that has always been answered. So, what is the meaning of the question, and how can we answer it?\nThe question is a question that has always existed, and the answer is the question that has always been answered. This is the classic statement from the Chinese philosopher and thinker Zhuangzi. The question is a question that has always existed, and the answer", "token_ids": [429, 374, 11, 311, 387, 476, 537, 311, 387, 25, 419, 374, 279, 11416, 3405, 429, 702, 3635, 264, 7735, 315, 6481, 487, 13, 1096, 374, 264, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 2055, 11, 1128, 374, 279, 7290, 315, 279, 3405, 11, 323, 1246, 646, 582, 4226, 432, 5267, 785, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226, 374, 279, 3405, 429, 702, 2677, 1012, 18577, 13, 1096, 374, 279, 11416, 5114, 504, 279, 8453, 54375, 323, 97536, 67744, 524, 8345, 13, 576, 3405, 374, 264, 3405, 429, 702, 2677, 24295, 11, 323, 279, 4226]}, "request_id": "2", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "3", "text": " What is the meaning of the universe? What is the meaning of a man's life? What is the meaning of human existence? How do we know that the universe is real? What does it mean to have a personal identity, and what do we know about the future?\n\nWhat do you think about the topic of \"The Meaning of Life\" and what are the possible outcomes?\n\nOkay, let's start by breaking down each of these questions. The first one is about the meaning of life. I know from my experiences that life has different meanings, but how does that apply to a person's life? Maybe I should consider that meaning can", "token_ids": [3555, 374, 279, 7290, 315, 279, 15494, 30, 3555, 374, 279, 7290, 315, 264, 883, 594, 2272, 30, 3555, 374, 279, 7290, 315, 3738, 13885, 30, 2585, 653, 582, 1414, 429, 279, 15494, 374, 1931, 30, 3555, 1558, 432, 3076, 311, 614, 264, 4345, 9569, 11, 323, 1128, 653, 582, 1414, 911, 279, 3853, 1939, 3838, 653, 498, 1744, 911, 279, 8544, 315, 330, 785, 48103, 315, 9414, 1, 323, 1128, 525, 279, 3204, 19554, 1939, 32313, 11, 1077, 594, 1191, 553, 14719, 1495, 1817, 315, 1493, 4755, 13, 576, 1156, 825, 374, 911, 279, 7290, 315, 2272, 13, 358, 1414, 504, 847, 11449, 429, 2272, 702, 2155, 49700, 11, 714, 1246, 1558, 429, 3796, 311, 264, 1697, 594, 2272, 30, 10696, 358, 1265, 2908, 429, 7290, 646]}, "native": {"finish_reason": "length", "index": 0, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": false, "request_id": "3", "text": " What is the meaning of the universe? What is the meaning of a man's life? What is the meaning of human existence? How do we know that the universe is real? What does it mean to have a personal identity, and what do we know about the future?\n\nWhat do you think about the topic of \"The Meaning of Life\" and what are the possible outcomes?\n\nOkay, let's start by breaking down each of these questions. The first one is about the meaning of life. I know from my experiences that life has different meanings, but how does that apply to a person's life? Maybe I should consider that meaning can", "token_ids": [3555, 374, 279, 7290, 315, 279, 15494, 30, 3555, 374, 279, 7290, 315, 264, 883, 594, 2272, 30, 3555, 374, 279, 7290, 315, 3738, 13885, 30, 2585, 653, 582, 1414, 429, 279, 15494, 374, 1931, 30, 3555, 1558, 432, 3076, 311, 614, 264, 4345, 9569, 11, 323, 1128, 653, 582, 1414, 911, 279, 3853, 1939, 3838, 653, 498, 1744, 911, 279, 8544, 315, 330, 785, 48103, 315, 9414, 1, 323, 1128, 525, 279, 3204, 19554, 1939, 32313, 11, 1077, 594, 1191, 553, 14719, 1495, 1817, 315, 1493, 4755, 13, 576, 1156, 825, 374, 911, 279, 7290, 315, 2272, 13, 358, 1414, 504, 847, 11449, 429, 2272, 702, 2155, 49700, 11, 714, 1246, 1558, 429, 3796, 311, 264, 1697, 594, 2272, 30, 10696, 358, 1265, 2908, 429, 7290, 646]}, "request_id": "3", "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "3", "text": " Is it a matter of the intelligence of the person or the value of the environment?\n\nThe question is a complex one that requires careful consideration. It's a philosophical inquiry into the nature of existence, but it also touches on the ethics and values that should guide our choices. Let's explore this question in depth:\n\nFirst, let's address whether life's meaning is determined by one's own intelligence or the environment. Intelligence can be considered as a resource that can be used to create value. However, it's not the only factor. The environment plays an important role in shaping human life. What we do, what we build, what we create", "token_ids": [2160, 432, 264, 4925, 315, 279, 11229, 315, 279, 1697, 476, 279, 897, 315, 279, 4573, 1939, 785, 3405, 374, 264, 6351, 825, 429, 7460, 16585, 17879, 13, 1084, 594, 264, 40803, 25893, 1119, 279, 6993, 315, 13885, 11, 714, 432, 1083, 28627, 389, 279, 30908, 323, 2750, 429, 1265, 8474, 1039, 11454, 13, 6771, 594, 13186, 419, 3405, 304, 7990, 1447, 5338, 11, 1077, 594, 2621, 3425, 2272, 594, 7290, 374, 10838, 553, 825, 594, 1828, 11229, 476, 279, 4573, 13, 21392, 646, 387, 6509, 438, 264, 5101, 429, 646, 387, 1483, 311, 1855, 897, 13, 4354, 11, 432, 594, 537, 279, 1172, 8168, 13, 576, 4573, 11088, 458, 2989, 3476, 304, 45520, 3738, 2272, 13, 3555, 582, 653, 11, 1128, 582, 1936, 11, 1128, 582, 1855]}, "native": {"finish_reason": "length", "index": 1, "prompt": "What is the meaning of life?", "prompt_token_ids": [3838, 374, 279, 7290, 315, 2272, 30], "request_finished": true, "request_id": "3", "text": " Is it a matter of the intelligence of the person or the value of the environment?\n\nThe question is a complex one that requires careful consideration. It's a philosophical inquiry into the nature of existence, but it also touches on the ethics and values that should guide our choices. Let's explore this question in depth:\n\nFirst, let's address whether life's meaning is determined by one's own intelligence or the environment. Intelligence can be considered as a resource that can be used to create value. However, it's not the only factor. The environment plays an important role in shaping human life. What we do, what we build, what we create", "token_ids": [2160, 432, 264, 4925, 315, 279, 11229, 315, 279, 1697, 476, 279, 897, 315, 279, 4573, 1939, 785, 3405, 374, 264, 6351, 825, 429, 7460, 16585, 17879, 13, 1084, 594, 264, 40803, 25893, 1119, 279, 6993, 315, 13885, 11, 714, 432, 1083, 28627, 389, 279, 30908, 323, 2750, 429, 1265, 8474, 1039, 11454, 13, 6771, 594, 13186, 419, 3405, 304, 7990, 1447, 5338, 11, 1077, 594, 2621, 3425, 2272, 594, 7290, 374, 10838, 553, 825, 594, 1828, 11229, 476, 279, 4573, 13, 21392, 646, 387, 6509, 438, 264, 5101, 429, 646, 387, 1483, 311, 1855, 897, 13, 4354, 11, 432, 594, 537, 279, 1172, 8168, 13, 576, 4573, 11088, 458, 2989, 3476, 304, 45520, 3738, 2272, 13, 3555, 582, 653, 11, 1128, 582, 1936, 11, 1128, 582, 1855]}, "request_id": "3", "text_equal": true, "tokens_equal": true}], "printed": [{"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 0, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 16, "native_finish": "length", "native_tokens": 16, "request_id": 1, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 0, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 2, "text_equal": true, "tokens_equal": true}, {"first_token_divergence_1based": null, "index": 1, "jittor_finish": "length", "jittor_tokens": 128, "native_finish": "length", "native_tokens": 128, "request_id": 3, "text_equal": true, "tokens_equal": true}], "rank_changes": [{"jittor": 1407, "native": 1406, "path": "request/0/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/0/prompt", "position": 9, "token_id": 362}, {"jittor": 1407, "native": 1406, "path": "request/1/prompt", "position": 4, "token_id": 5811}, {"jittor": 478, "native": 480, "path": "request/1/prompt", "position": 9, "token_id": 362}], "returned_token_set_changes": []}
Nonfinite: {"jittor": 0, "native": 0}


<a id="execution-r48-native-reset"></a>

### PyTorch — r48 native reset

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 1 | 0 | 0 | 0 |

Device record: NVIDIA GeForce RTX 4090; cuda.

Recorded versions: vLLM 0.29.0, PyTorch 2.13.0+cu130.


Reproduction commands and acceptance criteria: [testing](testing.en.md). Machine records, file digests and external raw-log locations are for maintainers: [record format](../support/README.en.md).
