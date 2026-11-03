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
| NVIDIA / CUDA | 1 configurations;  | Unverified | — | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Unverified | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `offline-generation` | {"models": ["Qwen/Qwen3-0.6B"], "parameters": {"current_repository_vllm_version": "0.29.0", "dtype": "CUDA FP16 / Ascend BF16", "historical_vllm_version": "0.24.0", "input": "Historical CUDA InputNorm 96x1024; historical Ascend TP2 4096 prompt tokens -> 1 output token"}} | Independent same-platform Native reference from each frozen vLLM 0.24.0 experiment; not a vLLM 0.29.0 oracle; {"current_repository_acceptance": "NOT_RUN", "historical_comparison": "bit-exact; no added epsilon"} | 98dff2a / Not rec / Not rec | ["Historical vLLM 0.24.0 frozen overlays are not the pinned 0.29.0 revision. Source mapping and current-revision device validation remain pending.", "Preserve historical PASS/FAIL. Complete Stock B8, 8B/4B, DP/PP/EP/MoE/Offloading and performance acceptance are not covered."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `offline-generation` / cuda | — | Blocked; ["Historical vLLM 0.24.0 frozen overlays are not the pinned 0.29.0 revision. Source mapping and current-revision device validation remain pending.", "Preserve historical PASS/FAIL. Complete Stock B8, 8B/4B, DP/PP/EP/MoE/Offloading and performance acceptance are not covered."]; Historical 0.24.0: isolated Packed/Rounded InputNorm matched all 98,304 Native outputs; Stock Attention/B8 remains open. Initialization-only capture had K=8,183,138,304B, model wait0 and cached Worker exit0; outer wait1 (missing phase1) retained. Earlier -11.07GiB was not reproduced. Zero inference; no current-revision passing run_id. |
| `offline-generation` / ascend | — | Blocked; ["Historical vLLM 0.24.0 frozen overlays are not the pinned 0.29.0 revision. Source mapping and current-revision device validation remain pending.", "Preserve historical PASS/FAIL. Complete Stock B8, 8B/4B, DP/PP/EP/MoE/Offloading and performance acceptance are not covered."]; Historical 0.24.0: Qwen3-0.6B BF16 TP2 4096->1 matched Native at 67 endpoints and six full Raw/Processed/LP vectors; r6 outer wait1 retained. Control did not export full internal LP. No-watchdog r10 still had typed-install Timeout120, replies0/2, zero inference and Worker natural exit unproved. No current-revision passing run_id. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="examples-basic-online-serving"></a>

## Online serving

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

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
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="examples-features-profiling"></a>

## Inference profiling

[Official examples](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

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
| Python | 3.11.16 |
| OS | Linux x86_64 |
| GPU | NVIDIA GeForce RTX 4090 |
| Driver | 580.178.04 |
| CUDA toolkit | 13.0.88 |

- vLLM: [`98dff2a`](https://github.com/vllm-project/vllm/commit/98dff2a81d747d1dba01a47f939f48c3526d4206)
- Jittor core and compat: [`10eee84`](https://github.com/Jittor/jittor/commit/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e)
- vLLM integration: [`ee603d7`](https://github.com/JittorEcosystem/jittor-vllm/commit/ee603d7a49a892d9abac2beb2e057236f387d694)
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

Reproduction commands and acceptance criteria: [testing](testing.en.md). Machine records, file digests and external raw-log locations are for maintainers: [record format](../support/README.en.md).
