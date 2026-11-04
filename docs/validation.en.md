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
| `offline-generation` | {"models": ["Qwen/Qwen3-0.6B"], "parameters": {"current_repository_vllm_version": "0.29.0", "dtype": "CUDA FP16 / Ascend BF16", "historical_vllm_version": "0.24.0", "input": "Historical CUDA FP16 InputNorm 96x1024 from Qwen3-0.6B; CUDA init/model TP1 eager, utilization=0.4, max_model_len=256, max_num_seqs=8, max_num_batched_tokens=256; Ascend BF16 TP2 4096 prompt tokens -> 1 output token. These are 0.24.0 configurations, not a current 0.29.0 run."}} | Independent same-platform frozen Native references for historical vLLM 0.24.0 only. CUDA fixed InputNorm is not a model oracle; Ascend r6 has 67 observed endpoints and six full vectors. No current-source model oracle or performance acceptance.; {"current_repository_acceptance": "NOT_RUN", "historical_comparison": "bit-exact; no added epsilon"} | 98dff2a / Not rec / Not rec | ["Recorded 0.29.0 unit PASS belongs to framework10eee84 / adapteree603d7 and the installation in results.json. Current dependency pin0a23c24 is a different source identity; no new current-product device PASS or model acceptance is added here.", "Historical PASS and isolated candidate PASS are separate from current product PASS. Historical 0.24.0 overlays have no verified migration to pinned upstream 98dff2a / framework 0a23c24. Historical product commit is UNKNOWN where only a dirty snapshot or source manifest exists.", "Historical CUDA model FAIL remains: M2 ran31 requests/1984 outputs with124 literal-token differences; r1 install failed before generate. Subsequent r2 selected model InputNorm PASS is limited to case3/layer1/T96 on the historical Packed/Rounded route. Formal Qwen3-32B TP4 has saved metadata/header and NCCL preparation only; the scoped evidence has no TP4 model execution or acceptance. Default Stock Attention/B8, complete model numerical regression, 8B/4B, Graph and performance remain open or NOT_RUN under their original contracts.", "Historical Ascend selected-counterexample PASS: Qwen3-0.6B BF16 TP2, 4096->1, 67 endpoints and six complete 151936-element F32 Raw/Processed/LP vectors match Native bit-for-bit. r6 outer wait1 and missing control internal LP remain; no whole-product or general TP2 acceptance.", "Current 0.29.0 model acceptance is NOT_RUN on CUDA and Ascend. DP, PP>1, EP, vLLM MoE and weight/KV Offloading device acceptance are NOT_RUN; CPU/source checks and core/HCCL preparation do not count as those results.", "Raw logs, checkpoint metadata, server identities, caches and lifecycle records remain outside this checkout. Public summaries use only evidence basenames and SHA256; no raw server evidence is published."] |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `offline-generation` / cuda | — | Blocked; ["Recorded 0.29.0 unit PASS belongs to framework10eee84 / adapteree603d7 and the installation in results.json. Current dependency pin0a23c24 is a different source identity; no new current-product device PASS or model acceptance is added here.", "Historical PASS and isolated candidate PASS are separate from current product PASS. Historical 0.24.0 overlays have no verified migration to pinned upstream 98dff2a / framework 0a23c24. Historical product commit is UNKNOWN where only a dirty snapshot or source manifest exists.", "Historical CUDA model FAIL remains: M2 ran31 requests/1984 outputs with124 literal-token differences; r1 install failed before generate. Subsequent r2 selected model InputNorm PASS is limited to case3/layer1/T96 on the historical Packed/Rounded route. Formal Qwen3-32B TP4 has saved metadata/header and NCCL preparation only; the scoped evidence has no TP4 model execution or acceptance. Default Stock Attention/B8, complete model numerical regression, 8B/4B, Graph and performance remain open or NOT_RUN under their original contracts.", "Historical Ascend selected-counterexample PASS: Qwen3-0.6B BF16 TP2, 4096->1, 67 endpoints and six complete 151936-element F32 Raw/Processed/LP vectors match Native bit-for-bit. r6 outer wait1 and missing control internal LP remain; no whole-product or general TP2 acceptance.", "Current 0.29.0 model acceptance is NOT_RUN on CUDA and Ascend. DP, PP>1, EP, vLLM MoE and weight/KV Offloading device acceptance are NOT_RUN; CPU/source checks and core/HCCL preparation do not count as those results.", "Raw logs, checkpoint metadata, server identities, caches and lifecycle records remain outside this checkout. Public summaries use only evidence basenames and SHA256; no raw server evidence is published."]; ISOLATED CANDIDATE PASS / historical 0.24.0: RTX4090 FP16 T96x1024, one actual InputNorm kernel, zero models; Hidden and Residual each 98304 elements match frozen Native bits (max_abs=0, max_ulp=0); generated TU SHA256 de9cf2a305b03e641a2b2346b24218f745169bcd53562cc0725711fc6d03b6f8. Evidence aa71a3cb8425840670d48a049391b3f969bc87606012df4b3519fc79252d07c0; audit 3f673ddbaf7f8f1199fefb03581d0858e126aced60b8ac9c352511f8bc197baa. INIT-ONLY PASS, not numerical acceptance: same Qwen3-0.6B TP1 eager limits above, utilization0.4, K=8183138304B; core/model/flow actual wait0, zero requests/candidate calls. Source-set SHA256 ece5b84324927c233c3625f3a390c04503616f8c29f228aafb556df56491b1a2; r2 collector 1f1a028849d02148fa4bb51d7bab186e21d564a2c3a77b63bbc9f1956b05f4dd. Earlier missing-phase1 wait1 and unexplained -11.07GiB remain historical failures. HISTORICAL MODEL r1 FAIL: initialization succeeded, then PRIVATE_PACK_KERNEL_SOURCE_PIN rejected installation; zero completed cases, generate not reached, NO_SESSION_INSTALLED; core/model/flow wait0/1/1. The reported 8 requests / 8 outputs were budget, not executed; producer_begin postguard error is secondary. Model freeze 6786ab7458378801ef51c2f66f7093dc4f10bc6c7ed3dc19ad35717f68e32bac; collector 8bd34ed34f57cc2559e877a4d9c50f29a527d34d8cc1fdeb94509b9bf07bbc79. SUBSEQUENT ISOLATED MODEL-CANDIDATE r2 PASS / historical 0.24.0 Qwen3-0.6B FP16 TP1 eager, same len256/seqs8/batched256/utilization0.4: case3, layer1, T96x1024 InputNorm only; one model/generate, 8 actual requests and 8 outputs, candidate install/attempt/completion and jt.code call/return each1, original ABI restored. Actual H/R/W inputs match frozen Native bytes; Hidden/Residual each98304 elements have zero different16 bits, max_abs0, previous nine Hidden differences eliminated with no new differences. Actual TU9055B/DSO66200B and same-process mappings verified; core/model/flow wait0, nine resource gates and both postguards passed. Collector 917b6ba87f2e48e3d2cab391f7b6d0f8634171c2769b4da7e9a646afdbbd4170; numeric audit 82af4e92bb32338db1a06bbef0c3106b0c8c31b736b3f981551a326ca9d26ca1; independent audit 21999330565bc290a8594afc346d64efe2e65cc104b725ae6f3983df28e0ccef; candidate freeze 6af5863f4c27adfa7f72ce76d7d3090296a5b7db948fdfdc0e64260430d2bab3. This closes only the selected Packed/Rounded InputNorm model call, not full model logits/logprobs, default Stock Attention/B8, TP4, Graph, performance or current0.29 support. CURRENT PRODUCT MODEL PASS: none; current-source migration and model numerical regression NOT_RUN. |
| `offline-generation` / ascend | — | Blocked; ["Recorded 0.29.0 unit PASS belongs to framework10eee84 / adapteree603d7 and the installation in results.json. Current dependency pin0a23c24 is a different source identity; no new current-product device PASS or model acceptance is added here.", "Historical PASS and isolated candidate PASS are separate from current product PASS. Historical 0.24.0 overlays have no verified migration to pinned upstream 98dff2a / framework 0a23c24. Historical product commit is UNKNOWN where only a dirty snapshot or source manifest exists.", "Historical CUDA model FAIL remains: M2 ran31 requests/1984 outputs with124 literal-token differences; r1 install failed before generate. Subsequent r2 selected model InputNorm PASS is limited to case3/layer1/T96 on the historical Packed/Rounded route. Formal Qwen3-32B TP4 has saved metadata/header and NCCL preparation only; the scoped evidence has no TP4 model execution or acceptance. Default Stock Attention/B8, complete model numerical regression, 8B/4B, Graph and performance remain open or NOT_RUN under their original contracts.", "Historical Ascend selected-counterexample PASS: Qwen3-0.6B BF16 TP2, 4096->1, 67 endpoints and six complete 151936-element F32 Raw/Processed/LP vectors match Native bit-for-bit. r6 outer wait1 and missing control internal LP remain; no whole-product or general TP2 acceptance.", "Current 0.29.0 model acceptance is NOT_RUN on CUDA and Ascend. DP, PP>1, EP, vLLM MoE and weight/KV Offloading device acceptance are NOT_RUN; CPU/source checks and core/HCCL preparation do not count as those results.", "Raw logs, checkpoint metadata, server identities, caches and lifecycle records remain outside this checkout. Public summaries use only evidence basenames and SHA256; no raw server evidence is published."]; HISTORICAL SELECTED NUMERICAL PASS / 0.24.0 Qwen3-0.6B BF16 TP2/PP1 mp/eager, FLASH_ATTN, KV536870912B, len4608/batched4608/seqs4, chunk/prefix/async disabled, 4096->1 only: 67 observed endpoints and six complete Raw/Processed/LP vectors match Native bits; checkpoint metadata/header identity SHA256 9180c8bc4d3e9bf9c05c4c384505a47c61ee6efd554818473ac040b473e5335a (not a full weight-content checksum); source manifest SHA256 126cd1dc43ad3fff562fa0163e5ee909b82726ac4354656fd59ba4d952826651; collector fbff5d43372f358f9a499143ef695d0feac3395f99c7db356c24c55ea91f51ff; numeric audit a5c67f5c3b14a3d5071dc082b83df65cf19dba72ec14ae54f7611bbc22d1e9ed. r6 outer wait1 and incomplete control LP capture prohibit product PASS. LATEST INSTALL FAIL: r11 same historical model/source, one initialization and typed-install RPC, zero inference; Timeout120.121520s with 0/2 replies, both ranks last bound_device_plan_enter, no observed install_return. The concrete blocked callee is UNKNOWN; cached worker None does not prove natural exit. Collector 7b3036ca003c41cd8261a008beab037b77b860e388df9c7360e051854abd0ccb. FORMAL-ROUTE CANDIDATE CPU PASS ONLY: 11 source/fixture groups, source freeze c52b777b71938475d79150fd072d223420e2e30e9667aefef5413033fe9779df, CPU log d1cd680a8ab33ff7adb2171b6053e124dd8ce7f69afbca39d418d3ffbdf0097c. Fresh Core/SDK preparation remains pending; current-product model numerical validation NOT_RUN; no new Ascend device PASS. |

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
