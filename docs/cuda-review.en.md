# CUDA review · RC1 · vLLM 0.29.0

[中文](cuda-review.md) · [English](cuda-review.en.md) · [Published baseline](support.en.md)

As of 2027-01-01, **17/69 groups** met the agreed scope, including 14 tested directly and 3 inherited after review. Another 16 have partial coverage.

RC1 used separate framework, adapter and Core builds. This review does not qualify the main installation. History covers earlier passes. A dash means no qualifying pass in this snapshot, including pending, untested and failed cases.

The historical 36 groups use their original scope. The review covers 55 direct and 13 inherited entry configurations after deduplication. Some entries serve multiple groups. An eager run disables compilation and establishes no default graph or performance claim.

**Development coverage.** One build completed 68/76 historical entries, covering all historical scripts in 31/36 groups. Shared scripts count once in the 63/71 distinct scripts. This measures reviewed functionality only. RC1, default compilation, broader model coverage and performance are evaluated separately.

| No. | Official task | Historical passes | RC1 | RC1 configurations | Dev historical entries |
|---:|---|---|---|---:|---:|
| 1 | Unit tests | Selected nodes | Partial inheritance | — | — |
| 2 | [Offline inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/offline_inference) | Original scope passed | Partial (see below) | 6 | 5/5 |
| 3 | [Online serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/basic/online_serving) | Original scope passed | Direct pass | 2 | 2/2 |
| 4 | [Batched chat API](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/batched_chat_completions_online.py) | Original scope passed | Partial with failure | 1 | 1/1 |
| 5 | [OpenAI Batch file inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/openai_batch) | Original scope passed | Direct pass | 1 | 1/1 |
| 6 | [Structured outputs](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/structured_outputs) | Original scope passed | Partial | 1 | 2/2 |
| 7 | [Tool calling](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling) | Selected entries | Partial with failure | 3 | — |
| 8 | [Reasoning outputs](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/reasoning) | Original scope passed | Direct pass | 4 | 4/4 |
| 9 | [LoRA inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/lora) | — | — | — | — |
| 10 | [Multimodal generation](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/multimodal) | — | — | — | — |
| 11 | [Text embeddings](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed) | Original scope passed | Partial (see below) | 10 | 9/10 |
| 12 | [Scoring and reranking](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/score) | — | Partial | 4 | — |
| 13 | [Automatic prefix caching](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/automatic_prefix_caching) | Original scope passed | Failure recorded | — | 2/2 |
| 14 | [Speculative decoding](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/speculative_decoding) | Selected entries | Partial | 1 | — |
| 15 | [Context extension](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/context_extension) | — | — | — | — |
| 16 | [Chatbots](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/chatbot) | Original scope passed | Direct pass | 3 | 3/3 |
| 17 | [Retrieval-augmented generation](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/rag) | Original scope passed | Direct pass | 2 | 0/2 |
| 18 | [API server](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/applications/api_server) | — | — | — | — |
| 19 | [Image and multimodal embeddings](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/vision_embedding_offline.py) | Original scope passed | Partial | 1 | 1/1 |
| 20 | [Chunked long-text embeddings](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/embed/openai_embedding_long_text) | Original scope passed | Inherited pass | 2 | 2/2 |
| 21 | [Sequence classification](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify) | Original scope passed | Partial | 1 | 1/1 |
| 22 | [Image classification](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/classify/vision_classification_online.py) | — | — | — | — |
| 23 | [Sequence reward scoring](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward) | Original scope passed | Partial with failure | 2 | 4/4 |
| 24 | [Token-level reward scoring](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/reward/token_reward_offline.py) | Original scope passed | Failure recorded | — | 1/1 |
| 25 | [Speech transcription and translation](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/openai) | Original scope passed | Direct pass | 2 | 0/2 |
| 26 | [Realtime speech recognition](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/speech_to_text/realtime) | Original scope passed | — | — | 0/2 |
| 27 | [Prompt embedding inputs](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/prompt_embed) | Original scope passed | Partial | 2 | 2/2 |
| 28 | [Custom logits processing](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logits_processor) | Original scope passed | Failure recorded | — | 3/3 |
| 29 | [Pause and resume](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/pause_resume) | Original scope passed | — | — | 2/2 |
| 30 | [KV cache reset](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/reset_kv) | Original scope passed | Partial | 1 | 1/1 |
| 31 | [Sharded state loading and saving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/sharded_state) | — | — | — | — |
| 32 | [MCP tool calling](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/tool_calling/openai_responses_client_with_mcp_tools.py) | — | — | — | — |
| 33 | [Asynchronous streaming engine](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/async_llm_streaming.py) | Original scope passed | Direct pass | 1 | 1/1 |
| 34 | [Synchronous engine integration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/llm_engine_example.py) | Original scope passed | Partial (see below) | 1 | 1/1 |
| 35 | [Inference metrics](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/metrics) | Original scope passed | Partial (see below) | 1 | 1/1 |
| 36 | [Inference logging configuration](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/logging_configuration.md) | Original scope passed | Inherited pass | 2 | 1/1 |
| 37 | [Prometheus and Grafana monitoring deployment](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/prometheus_grafana) | Original scope passed | Direct pass | 2 | 1/1 |
| 38 | [Inference monitoring dashboards](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/dashboards) | Original scope passed | Direct pass | 4 | 3/3 |
| 39 | [Data-parallel inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/data_parallel) | — | — | — | — |
| 40 | [Torchrun inference](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/torchrun) | — | — | — | — |
| 41 | [Ray offline batch inference](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/batch_llm_inference.py) | — | — | — | — |
| 42 | [Ray serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving) | — | — | — | — |
| 43 | [Serving scale-out](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/scale_out) | Original scope passed | Direct pass (see below) | 2 | 2/2 |
| 44 | [Kubernetes Helm deployment](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/chart-helm) | — | — | — | — |
| 45 | [Training-to-inference weight synchronization](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl) | — | — | — | — |
| 46 | [Disaggregated serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_serving) | — | — | — | — |
| 47 | [Disaggregated encoder](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/disaggregated_encoder) | — | — | — | — |
| 48 | [LMCache KV cache offload](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/cpu_offload_lmcache.py) | — | — | — | — |
| 49 | [LMCache KV cache sharing](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py) | — | — | — | — |
| 50 | [LMCache prefill/decode disaggregation](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/lmcache/disagg_prefill_lmcache_v1) | — | — | — | — |
| 51 | [Mooncake integration](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/mooncake_connector) | — | — | — | — |
| 52 | [FlexKV integration](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/flexkv_connector) | — | — | — | — |
| 53 | [Elastic expert-parallel serving](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/ray_serving/elastic_ep) | — | — | — | — |
| 54 | [SageMaker deployment](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/deployment/sagemaker-entrypoint.sh) | Original scope passed | Direct pass | 1 | 1/1 |
| 55 | [Token and multi-vector embeddings](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_embed) | — | — | — | — |
| 56 | [Named entity recognition](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify) | Original scope passed | Inherited pass | 4 | 4/4 |
| 57 | [Forced speech-text alignment](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/token_classify/forced_alignment_offline.py) | Original scope passed | Direct pass | 1 | 1/1 |
| 58 | [Decode trace replay](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/generate/trace_replay_offline.py) | Original scope passed | Partial with failure | 1 | 1/1 |
| 59 | [Inference profiling](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/profiling) | — | — | — | — |
| 60 | [Batch invariance](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/batch_invariance) | — | Partial | 1 | — |
| 61 | [KV cache events](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/kv_events) | Original scope passed | Direct pass | 1 | 1/1 |
| 62 | [Distributed tracing](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/observability/opentelemetry) | Original scope passed | Direct pass | 1 | 1/1 |
| 63 | [MoE expert routing capture](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/routed_experts_e2e.py) | — | — | — | — |
| 64 | [Deferred inference weight loading](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/rl/skip_loading_weights_in_engine_init.py) | — | — | — | — |
| 65 | [KV load failure recovery](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/kv_load_failure_recovery_offline) | — | — | — | — |
| 66 | [Encoder cache reuse](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/ec_both_encoder) | Original scope passed | — | — | 0/1 |
| 67 | [KV connector example](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/disaggregated/example_connector) | Original scope passed | — | — | 3/3 |
| 68 | [Model weight tensorization](https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/features/tensorize_vllm_model.py) | — | — | — | — |
| 69 | [Pooling plugins](https://github.com/vllm-project/vllm/tree/98dff2a81d747d1dba01a47f939f48c3526d4206/examples/pooling/plugin) | — | — | — | — |

## Historical passes pending full RC1 review

| No. | Gap and targeted checks |
|---:|---|
| 2 | RC1 passed six eager configurations. Embedding still needs a development fix. With the historical replay flags, the development build matched 464 tokens across 29 generation, chat and OPT requests. One new set of development packages passed both V1 and V2 eager checks for E5-small-v2. For the same four inputs, the 384-dimensional embeddings had maximum absolute differences of 0.000087 and 0.000090 respectively (rounded). |
| 4 | The development build matched 9/9 choices with 525 replays per backend. |
| 6 | The development build passed all four constraints on Qwen3-0.6B with 180 replays per backend. The original 3B weights remain unverified. |
| 11 | A development build passed paired Jina eager checks for regular embeddings, reduced embeddings and the online API. Default compilation failed on tensor size access in the original package. With compiler and embedding changes, regular embeddings replayed graphs. Reduced embeddings still need replay evidence. The visual entry is shared with #19. |
| 13 | Both RC1 examples failed a shared-storage check during compilation. Cache hits and outputs remain to be checked. A separate Qwen3-0.6B FP32 development run verified cache hits and matched all 344 tokens across 11 requests. Each side replayed 243 full and 29 piecewise graphs with no recorded fallback. The original example weights remain unverified. |
| 19 | Both the development build and Native completed three requests and registered 58 graphs each. All requests exceeded the default capture limit, so neither side replayed a graph. |
| 21 | Text classification passed. Video classification needs a verified model and input pair. |
| 23 | Token scores matched offline and online on the development build only. |
| 24 | Shares the offline token score run with #23. |
| 26 | Both real-time speech clients depend on changed tensor layout handling. The Native baseline is retained. |
| 27 | The development build matched Native outputs under default compilation. Each backend replayed 30 times offline and 10 times online. These configurations remain open on RC1. |
| 28 | Compilation failed for all three examples on RC1. The development build matched 12 Native outputs and replayed graphs in all three scripts. |
| 29 | Offline and four-way parallel runs are separate. The latter required distributed patches and previously hit the RC1 memory guard. |
| 30 | The development build replayed 268 times per backend. Four of five sequences matched and one sampled sequence differed. |
| 34 | Engine API on the development build matched 4/4 outputs with 44 replays per backend. |
| 35 | The development metrics example matched 4/4 outputs with 44 replays per backend. |
| 58 | Default capture failed on RC1. The development build matched token IDs for both requests with 14 replays per backend. Log probabilities and ranks differed. |
| 66 | Encoder-cache measurements required separate rotary and kernel patches. |
| 67 | RC1 recorded cache hits and loads. The first generated token differed from Native for all four requests. A separate development build matched text and tokens for eight outputs. Each side logged four external cache hits, of which only two added tokens after accounting for shared prefixes. Cache file bytes still differed between backends. |

## Scope and limitations

- Historical runs across builds and backends passed at least 35,860 unique unit nodes, including 23,313 with CUDA evidence. RC1 inherited 170 reviewed nodes only.
- #4 matched five HTTP requests, nine outputs and four integer fields in eager mode. RC1 failed during default full-graph capture. #7 passed selected clients. Another tool-call run exceeded the memory limit and the Jittor engine failed to exit cleanly.
- #11 returned a 32-dimensional Jina v3 vector online. #30 matched two greedy sequences and differed on three sampled sequences. #60 matched text and tokens in 12 Qwen3 comparisons. These results cover selected eager runs only.
- #23 sequence scores do not cover token scores. The token paths associated with #23/#24 failed exact comparison. Maximum absolute differences were approximately 0.000060 offline and 0.000131 online. A separate development fix matched Native on all 26 offline and 20 online rows. It is outside RC1.
- The development runs below share the same attention implementation with separately built Core binaries. #4, #6, #30, #34 and #35 retained default compilation under selected model and resource settings. #23/#24 exercised eager mode. Entry results exclude performance, numerical equivalence and RC1 qualification.
- Full-model runs on other candidates used PIECEWISE by default for E5, Jina and BGE, and FULL_AND_PIECEWISE for Qwen3. Explicit eager disabled compilation and graphs. Full-model coverage is unconfirmed for STOCK_TORCH_COMPILE, DYNAMO_TRACE_ONCE, standalone FULL and FULL_DECODE_ONLY.
- The same development packages as the #2 embedding rerun also passed the #11 long-text server and client comparison. E5-small-v2 ran nine requests in V1 eager mode with 94 chunks and up to 14,002 input tokens. The 17 vectors had a maximum absolute difference of about 0.000090 with no recorded fallback. This scope excludes the larger default checkpoint and default compilation.
- For #39, a separate development build completed 400 requests in the offline data-parallel script with Granite 3.1 1B-A400M, FP16, two GPUs, eager execution and expert parallelism. Inputs matched. With stochastic sampling, 372 text and token outputs matched exactly. The other 28 reached the requested length on both sides. No fallback was recorded. This does not verify the default model, the multi-instance script or overall quality equivalence.
- For #11, a development environment with compiler and embedding fixes ran the six original Jina v3 inputs under default compilation. Regular outputs were 6×1024 with a maximum absolute difference of about 0.000027. Native and Jittor each used VLLM_COMPILE and PIECEWISE with four registered sizes and 25 replays. No compute fallback was recorded.
- For #11, reduced Jina v3 outputs were 6×32 with a maximum absolute difference of about 0.000072. Both sides registered four PIECEWISE sizes. Native recorded 25 replays and Jittor recorded zero in this run. The numerical comparison passed. Jittor replay remains unverified. Both development results remain outside RC1.
- On December 30 one development build completed paired checks for six #2 eager entries including classification. The four 384-dimensional E5 embeddings had a maximum absolute difference of about 0.00009. The #11 E5 online client and two transport entries also passed, with 45 requests across the latter two. Stale version checks were reconciled against the installed build. This covers FP32 eager only and leaves default compilation and image inputs open.
- On the same build #67 met the original ten checks for Qwen3-0.6B with FP32 eager and Triton Attention. Both backends reported four external cache hits and loaded all 56 cache files. Only two of four requests on each side required new loads under a separate stricter check.
- The development build covers 9/10 historical #11 entries. The offline image script shared with #19 used Qwen3-VL-2B-Instruct converted to embeddings in BF16 eager. Both sides returned three finite 2048-dimensional vectors. The online image entry passed only with a separate fix and is excluded. The default path for the dedicated embedding model remains open.
- Three #16 chatbot scripts passed local UI callbacks against live services on the development build with Qwen3-0.6B in FP32 eager. Six of seven first-step score rows matched exactly. The second legacy Gradio turn had a maximum absolute difference of about 0.00536. Browser rendering and public sharing were outside the check.
- On this development build all four FP32 eager reward scripts for #23 matched Native token and sequence scores offline and online. All four #36 logging configurations met their original conditions and service liveness checks.
- On the development build #61 matched cache event fields and the text and token IDs for all seven requests. #62 met all ten tracing protocol checks. Both used FP32 eager. Default compilation and performance remain outside these checks.
- The development build ran the official local SageMaker entrypoint for #54 with Qwen3-0.6B in FP32 eager. Streaming and non-streaming completions and chat matched Native across 52 token IDs and all returned text. Log probabilities differed. All processes exited cleanly. Cloud deployment was outside the test.
- For #3 the development build ran streaming and non-streaming completion and chat clients in eager mode. All six texts and token sequences matched. The Native service and workers exited cleanly. A separate idle-device check failed due to another process. This covers the original client functionality only.
- For #56 the development build ran offline and online named entity recognition in FP32 eager mode. All 14 labels matched. The maximum absolute difference across 518 scores was about 0.000026. Audio alignment is separate.
- For #29 single-GPU OPT-125M in FP16 eager mode paused and resumed on both sides, producing 30 tokens each. Token sequences differed. The inter-token gap spanning the pause was 3.041 s on Native and 26.306 s on Jittor. No performance parity or multi-GPU claim.
- A separate candidate completed eight FP16 eager image requests for #66. Both servers reloaded their own disk caches twice after restart. All eight original texts differed across backends. One of two token sequences matched after restart. This verifies the selected cache workflow only. Model quality and full coverage remain open.
- Development #8 completed four reasoning scripts. Output IDs matched on six of nine requests. A separate 128-token comparison measured a maximum absolute log-probability difference of 0.01203. Output differences remain open.
- For #12 the development build ran Qwen3 offline reranking on CUDA with FP32 eager. The maximum absolute difference across two scores was below 0.000002. The separate CPU conversion check does not establish GPU scoring or coverage of other entries.
- Development #15 configured a 131072-token limit and used 37 input tokens. Both runs returned the same 12 output IDs. Full-length input remains untested. For #31 the 16 saved shards matched in payload checks and reloading produced 16 identical output IDs. Both results cover functional checks only.
- #17 used a separate build with an additional matrix multiplication fix. Retrieval results and answer IDs matched across six requests in LangChain text mode and LlamaIndex. This result is tracked separately from the unmodified development package.
- Development #56 covered the online and offline scripts for named entities and forced alignment. For five seconds of silence and two words, both backends agreed on timestamps and all 73 argmax positions. The maximum absolute difference across 365000 scores per entry was below 0.000277. Real speech accuracy remains untested.
- A separate integrated wheel set repeated #66 with eight image requests and two disk cache reloads. All eight initial texts differed and one of two token sequences matched after restart. This verifies the cache workflow only. Output quality remains open.
- Development #37 met the 11 original conditions in standalone Prometheus and Grafana. All 27 panel queries returned data. Text and token IDs matched for four requests, as did 151936 scores at the first step. Docker deployment remains untested.
- Development #29 also completed the four-GPU pause and resume check. Text matched across 43 stream events. The next text arrived about 0.009 s after the resume response on Native and 22.535 s on Jittor. The client did not record token IDs. Only scheduling was verified.
- #56 and #57 share the same offline alignment script and execution record. On each backend, the 365000 scores matched between the online and offline paths.
- Development #12 added two BGE reranking clients. Rankings matched on three requests. Maximum absolute differences were below 0.000001 across nine scores and about 0.0010934 on raw model output.
- Development #5 passed four batch workflows in FP32 eager mode. Compared with the retained Native run on the same GPU, all eight texts and 32 generated tokens matched. Maximum absolute log probability differences were about 0.005468 for selected tokens and 0.016814 for the top two.
- Development #43 verified the single-GPU text HTTP client in FP32 eager mode. The 16 generated tokens and 151936 first-step scores matched exactly. This result excludes multimodal serving and multi-node tests.
- Development #12 tested online E5 scoring in FP32 eager mode. The maximum absolute difference was below 0.000014 across five scores from three requests and below 0.000089 across nine 384-dimensional embeddings.
- Development #38 used FP32 eager. Text and token IDs matched for all four responses. All 70 Grafana and 86 Perses queries passed. Perses rejected direct file submission with HTTP 400 and accepted the required API envelopes. The Grafana check reused the captured data after correcting the plugin path.
- Development #12 added online ColBERT reranking and scoring. In FP32 eager mode, six scores matched in rank with maximum absolute difference below 0.000064. Coverage reached seven of 15 entries, including a separate CPU model conversion check.
- Development #55 verified the offline and online E5 retrieval scripts, two of six entries. With FP32 eager, the maximum absolute difference between the 30 × 384 embedding matrices was below 0.000142. MaxSim ranks matched for both entry points, with maximum absolute score difference below 0.000208. Jina is outside this result.
- Two offline Whisper-tiny entry points for #10 ran with a separate zero-dropout fix in FP16 eager with a 256 MiB cache. Two of three transcripts matched exactly in text and token IDs. The third diverged at token 31. Maximum absolute difference over 51,865 first-step scores was 0.0078125. Both sides exited cleanly with no Jittor fallback. Evidence covers only this patched configuration.
- Development #55 added both Jina v3 entry points, reaching four of six with E5. With FP32 eager and an explicit 512 MiB cache, all 12 offline and four online scores preserved rank. Maximum absolute differences were below 6e-8 and 1.5e-8 respectively. Defaults remain unverified.
- Development #60 reran Qwen3-0.6B in FP16 eager. All 12 requests matched across engines in token IDs, text and stop reason. Four fixed-seed inputs matched in batches and individually. The maximum absolute difference over 151,936 first-step scores was 0.017822265625. The short build recheck had no peak-memory sample. Both inference runs recorded GPU memory separately. This run excluded default OPT.
- The multimodal HTTP example for #43 passed on a separate integrated build with Qwen3-VL-2B in BF16 eager. Both output tokens matched. Maximum absolute difference across 151,936 first-step scores was 0.486328125. Map key order differed, while the decoded input tensors and metadata matched. The text client used another version, leaving the group open.
- Another integrated build ran the single-image offline example for #10 with Qwen3-VL-2B in FP16 eager. The Native reference from the same GPU was reused. Each engine generated 64 tokens, diverging at token 34. The maximum absolute difference across 151,936 first-step scores was 1.0625. This establishes completion for that configuration only. Quality equivalence remains open.
- An isolated fix for #26 still failed the live interface check. Final text delivered over the protocol matched Native for file and microphone input. After the stop acknowledgement Jittor emitted 27 late results, the last about 3.48 seconds later. Native emitted no late results.
- The same development build now covers the multimodal HTTP client for #43. Both output tokens matched for Qwen3-VL-2B in BF16 eager mode. The maximum absolute first-step score difference was 0.40625. This covers local clients on one GPU. Multi-node deployment remains unverified.
- One development build covered the historical scripts for 31 of 36 groups. After reviewing execution modes and current entry points, 28 groups covered the original acceptance scope. Default paths remain open for #2 and #19, as does online image classification for #21. For #67 all ten original checks passed. A separate check for new cache loads reached 2/4 on each backend. RC1 acceptance is unchanged.
- On a new development build, both #13 prefix caching examples produced matching Native and Jittor outputs and cached lengths for 11 requests. The scope was Qwen3-0.6B, FP32, one GPU, explicit Triton attention, synchronous scheduling and adjusted length and cache budgets. With compilation options omitted, both used O2, VLLM_COMPILE and FULL_AND_PIECEWISE with observed FULL replays and zero Jittor compute fallbacks. The first report expected nine requests for a two-request example. Archived outputs were rechecked against the two and nine requests in the respective examples.
- On the same new build, #10 used Qwen3-VL-2B and selected image inputs. In FP16 eager mode, all 64, 127 and 147 generated tokens and text matched Native for single image, multi-image generation and multi-image chat respectively. Both BF16 eager online image requests completed, but sampling diverged at tokens 22 and 12. This does not certify the whole multimodal group.
- The newer development package ran #34 with Qwen3-0.6B FP32. Native and Jittor each recorded 44 successful replays under VLLM_COMPILE and FULL_AND_PIECEWISE. All four completions from three requests matched in text and token IDs. Both engines exited cleanly.
- On the same newer package, #17 covered four modes across two scripts using E5-small and Qwen3-0.6B in FP32 eager mode. Retrieval and answers matched for all six queries. The minimum cosine similarity exceeded 0.999999 across 242 vectors per backend.
- On the same newer package, #33 used explicit eager as in the example. Qwen3-0.6B FP32 matched Native on text and token IDs for all three streaming requests. All 455,808 values sampled at first prefill matched exactly.
- The newer package ran the #35 metrics example on Qwen3-0.6B FP32 with default VLLM_COMPILE and FULL_AND_PIECEWISE. Both backends recorded 44 replays each. All four completions matched in text and token IDs.
- On the newer package, #24 ran the offline example with InternLM2-1.8B FP32 eager. All 26 public and corresponding raw scores matched Native.
- The newer package ran all three #28 examples on OPT-125M FP32 with default vLLM compilation and graph settings. All 12 requests matched. Only vLLM managed graphs. Additional automatic replay and standalone decode replay were disabled.
- With Whisper tiny FP32 eager, #25 completed both synchronous and streaming transcription and translation on the newer package. Three of four token sequences matched. Synchronous translation lengths were 95 and 92.
- The first cold start timed out on the newer package in #66. After compilation warmup, disk cache writes and loads worked. Both reloaded outputs matched, but all eight warm texts differed. Full quality remains unverified.
- The newer package met all ten original conditions across three #67 entry points, with eight matching outputs. Each side recorded two net-new loads out of four and cache files differed in bytes. The supplementary check remains partial.
- Dev8 ran all four reward scoring examples in explicit eager mode. Offline sequence scores matched with the same batching on both sides. Native scores varied with batching, so cross-batch stability remains open.
- Dev8 reran completion and chat clients on the same device with and without streaming. All six outputs matched in text and token IDs. Both engines exited normally and released the device.
- Dev8 verified both local text and multimodal clients against Native using one package set. Cluster deployment and multi-replica performance remain unverified.
- Dev8 repeated the single-device and four-device eager pause/resume checks. All 30 tokens matched on one device. The four-device check covered scheduling only. After resume returned, output resumed in about 0.009 s for Native and 4.378 s for Jittor. Both coordinators received SIGTERM. Individual worker exit codes were unavailable. No performance parity claim.
- Dev8 repeated the FP32 eager cache subscriber workflow, including live events, replay, eviction and reset. All 12 conditions held. Event fields matched, as did text and token IDs across seven requests.
- Dev8 repeated the FP32 eager OTLP gRPC workflow. All ten conditions held and all three beam outputs matched. The first prefill had a maximum absolute difference of about 0.000845 over 50,272 logits. This is descriptive. No dashboard UI was tested.
- Dev8 checked the long-text service with E5-small-v2, FP32, V1 and explicit eager execution. Both runtimes exited normally. Across 17 embeddings the maximum absolute difference was about 0.000092 and the minimum cosine similarity exceeded 0.9999998. Only the selected serving alias was checked.
- The archived Dev8 KV reset run was reviewed after checking the launcher’s additional private mount isolation. All 416 tokens matched across four requests and five sequences. Both runtimes recorded 268 FULL graph replays. The numerical audit retained four ranking differences.
- Dev8 Jina v3 offline checks used default compilation. Both runtimes replayed PIECEWISE 25 times for the 6×1024 output. For the 6×32 output, the maximum absolute difference was about 0.000096. Native replayed 25 times and no Jittor replay was observed in that run. Replay remains open.
- Dev8 checked sharded save and load with Qwen3-0.6B FP32 eager. All 339 logical states matched at each of eight checks. Shared storage for tied weights was verified.
- Dev8 verified the local SageMaker entry point with Qwen3-0.6B FP32 eager. Both runtimes completed streaming and non-streaming completion and chat requests. No cloud deployment was tested.
- Dev8 checked offline and online entity recognition for #56. The 518 offline scores differed by at most 0.000026. The shared offline alignment script produced matching timestamps and identical argmax indices at 73 positions for five seconds of silence. This input does not establish accuracy on speech.
- Dev8 tested five batched chat requests with Qwen3-0.6B in FP32 using default compilation. All nine returned choices and usage counts agreed across 813 generated tokens. Maximum absolute error over 1,367,424 first-step logits was 0.018905.
- Dev8 exercised nine workflows in four reasoning clients with Qwen3-8B FP16, V2 and eager execution. Six token sequences matched exactly. Differences in the other three are retained. Default compilation remains unverified.
- Dev8 exercised offline and online vision embeddings with Qwen3-VL-2B-Instruct converted for embedding, BF16, V1 and eager execution. Text, image and combined requests each returned 2,048 values. Minimum cross-runtime cosine similarity was 0.99975379. Original default weights remain unverified. Evidence collection failures for the SDK, serialization and another online entry are retained.
- Dev8 online forced alignment used five seconds of silence and Hello world in FP32 eager mode. Maximum absolute error was 0.000277 over 365,000 scores. All 73 winning labels and the final timestamps agreed.
- Dev8 normal execution and trace replay with Qwen3-0.6B BF16 under default compilation matched across 16 tokens. The public log-probability audit retained one candidate-set difference and six ranking changes.
- Dev8 reran the online embedding, SDK and serialization requests after the earlier collection failures. Native and Jittor exited normally with no recorded compute fallback. Maximum absolute output differences were 0.00004788 for the online entry and 0.00006080 for the SDK. The maximum across 45 serialization comparisons was 0.0078125. For bytes_only without request IDs, pairs use synchronous order. Coverage is limited to the tested configurations. Offline Matryoshka passed functionally with a replay gap (25 Native replays and zero Jittor replays).
- Dev8 passed the selected embedding functionality across ten historical entries. The two Jittor offline Matryoshka batches had 25 and 26 tokens, both above the recorded graph limit of eight. In the trace example, each runtime replayed a full device graph 14 times under default compilation. On Dev9, Jittor failed during graph capture for batch chat, offline Matryoshka and trace replay. Structured output failed when a child loaded an older adapter. These development results do not count toward RC1.

## Reviewed entries

Numbers identify groups sharing each configuration. Modes are declared settings. Missing settings do not imply defaults. The last column shows the first 12 characters of the review SHA-256. See the [redacted index](../support/cuda-review.json) for full digests.

| No. | Entry | Model | Precision | Mode | Origin | Digest |
|---|---|---|---|---|---|---|
| 2 | `classify.py` | local checkpoint | float32 | eager | Direct pass | `de477cd0bcf9` |
| 2 | `generate.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `dd172677c625` |
| 2 | `chat.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `3140b83e802b` |
| 2 | `basic.py` | facebook/opt-125m | float32 | eager | Direct pass | `912f67738183` |
| 2 | `generate.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `e8f71056a1ad` |
| 2 | `score.py` | intfloat/e5-small-v2 | float32 | eager | Direct pass | `49a67219f913` |
| 3 | `openai_chat_completion_client.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `af381a1f6b21` |
| 3 | `openai_completion_client.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `af381a1f6b21` |
| 4 | `batched_chat_completions_online.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `00bec024495d` |
| 5 | `openai_batch/README.md` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `79e3d437b22a` |
| 6 | `structured_outputs_client.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `addd809402ca` |
| 7 | `openai_chat_completion_client_with_tools.py` | Qwen3-0.6B | float16 | eager | Direct pass | `a6ee40229e67` |
| 7 | `openai_chat_completion_client_with_tools_required.py` | Qwen3-0.6B | float16 | eager | Direct pass | `a6ee40229e67` |
| 7 | `openai_responses_client_with_tools.py` | Qwen3-0.6B | float16 | eager | Direct pass | `a6ee40229e67` |
| 8 | `openai_chat_completion_tool_calls_with_reasoning.py` | Qwen/Qwen3-8B | float16 | eager | Direct pass | `327612da0865` |
| 8 | `openai_chat_completion_with_reasoning.py` | Qwen/Qwen3-8B | float16 | eager | Direct pass | `327612da0865` |
| 8 | `openai_chat_completion_with_reasoning_streaming.py` | Qwen/Qwen3-8B | float16 | eager | Direct pass | `327612da0865` |
| 8 | `openai_responses_client.py` | Qwen/Qwen3-8B | float16 | eager | Direct pass | `327612da0865` |
| 11 | `embed_jina_embeddings_v3_offline.py` | jinaai/jina-embeddings-v3 | float32 | eager | Direct pass | `229b84c69c82` |
| 11 | `embed_matryoshka_fy_offline.py` | jinaai/jina-embeddings-v3 | float32 | eager | Direct pass | `6f5f503cb280` |
| 11 | `embedding_requests_base64_online.py` | intfloat/e5-small-v2 | float32 | eager | Inherited pass | `4caaa2a2071f` |
| 11 | `embedding_requests_bytes_online.py` | intfloat/e5-small-v2 | float32 | eager | Inherited pass | `4caaa2a2071f` |
| 11 | `openai_embedding_client.py` | intfloat/e5-small-v2 | float32 | eager | Inherited pass | `4caaa2a2071f` |
| 11 | `openai_embedding_matryoshka_fy_client.py` | jinaai/jina-embeddings-v3 | float32 | eager | Direct pass | `d82dbbdfae59` |
| 11, 19 | `vision_embedding_offline.py` | Qwen/Qwen3-VL-2B-Instruct | bfloat16 | eager | Direct pass | `fe46207a25cc` |
| 11 | `vision_embedding_online.py` | Qwen/Qwen3-VL-2B-Instruct | bfloat16 | eager | Direct pass | `c663f683cc07` |
| 11, 20 | `client.py` | intfloat/e5-small-v2 | float32 | eager | Inherited pass | `09a13011da1a` |
| 11, 20 | `service.sh` | intfloat/e5-small-v2 | float32 | eager | Inherited pass | `09a13011da1a` |
| 12 | `cohere_rerank_client.py` | BAAI/bge-reranker-base | float32 | eager | Direct pass | `94fa854ed86f` |
| 12 | `qwen3_reranker_online.py` | Qwen/Qwen3-Reranker-0.6B | float32 | eager | Direct pass | `c663f683cc07` |
| 12 | `rerank_api_online.py` | BAAI/bge-reranker-base | float32 | eager | Direct pass | `94fa854ed86f` |
| 12 | `score_api_online.py` | intfloat/e5-small-v2 | float32 | eager | Direct pass | `c663f683cc07` |
| 14 | `ngram (selected scope)` | UNKNOWN | UNKNOWN | — | Direct pass | `17152a04fe97` |
| 16 | `gradio_openai_chatbot_webserver.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `e4d9775c3f61` |
| 16 | `gradio_webserver.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `e4d9775c3f61` |
| 16 | `streamlit_openai_chatbot_webserver.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `e4d9775c3f61` |
| 17 | `retrieval_augmented_generation_with_langchain.py` | UNKNOWN | float32 | eager | Direct pass | `4f66ad798478` |
| 17 | `retrieval_augmented_generation_with_llamaindex.py` | UNKNOWN | float32 | eager | Direct pass | `4f66ad798478` |
| 21 | `classification_online.py` | philschmid/tiny-bert-sst2-distilled | float32 | eager | Direct pass | `de477cd0bcf9` |
| 23 | `sequence_reward_offline.py` | Skywork/Skywork-Reward-V2-Qwen3-0.6B | float32 | eager | Direct pass | `2815989cc580` |
| 23 | `sequence_reward_online.py` | Skywork/Skywork-Reward-V2-Qwen3-0.6B | float32 | eager | Direct pass | `2815989cc580` |
| 25 | `openai_transcription_client.py` | openai/whisper-tiny | float32 | eager | Direct pass | `ea9fb0709676` |
| 25 | `openai_translation_client.py` | openai/whisper-tiny | float32 | eager | Direct pass | `ea9fb0709676` |
| 27 | `prompt_embed_inference_with_openai_client.py` | Qwen/Qwen3-0.6B | float16 | eager | Direct pass | `f94625257146` |
| 27 | `prompt_embed_offline.py` | Qwen/Qwen3-0.6B | float16 | eager | Direct pass | `f94625257146` |
| 30 | `reset_kv_offline.py` | Qwen3-0.6B | float32 | eager | Direct pass | `9c90efad35f9` |
| 33 | `async_llm_streaming.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `b2fbe9bb98b1` |
| 34 | `llm_engine_example.py` | Qwen3-0.6B | float32 | eager | Inherited pass | `b9cd6f944c06` |
| 35 | `offline.py` | Qwen3-0.6B | float32 | eager | Inherited pass | `8f2932ceda16` |
| 36 | `logging_configuration.md` | UNKNOWN | UNKNOWN | — | Inherited pass | `f871be6e42e9` |
| 36 | `logging_configuration.md` | Qwen/Qwen3-0.6B | float32 | eager | Inherited pass | `4ea0d2b9837a` |
| 37 | `prometheus_grafana/README.md` | Qwen3-0.6B | float32 | eager | Direct pass | `bc9fdf9fe503` |
| 37 | `prometheus_grafana/README.md` | UNKNOWN | UNKNOWN | — | Inherited pass | `ebe89c332ebf` |
| 38 | `dashboards/README.md` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `9d3f69806d42` |
| 38 | `grafana/README.md` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `9d3f69806d42` |
| 38 | `perses/README.md` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `9d3f69806d42` |
| 38 | `perses/README.md` | UNKNOWN | UNKNOWN | — | Inherited pass | `cdf66d7838ec` |
| 43 | `example_mm_serve.py` | Qwen/Qwen3-VL-2B-Instruct | bfloat16 | eager | Direct pass | `f8b841dfbabe` |
| 43 | `token_generation_client.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `f8b841dfbabe` |
| 54 | `sagemaker-entrypoint.sh` | Qwen3-0.6B | float32 | eager | Direct pass | `1d08319a18a4` |
| 56, 57 | `forced_alignment_offline.py` | Qwen/Qwen3-ForcedAligner-0.6B | float32 | eager | Direct pass | `24d4e66e7a62` |
| 56 | `forced_alignment_online.py` | Qwen/Qwen3-ForcedAligner-0.6B | float32 | eager | Direct pass | `24d4e66e7a62` |
| 56 | `ner_offline.py` | boltuix/NeuroBERT-NER | float32 | eager | Inherited pass | `49af46ae7b0a` |
| 56 | `ner_online.py` | boltuix/NeuroBERT-NER | float32 | eager | Inherited pass | `49af46ae7b0a` |
| 58 | `trace_replay_offline.py` | Qwen/Qwen3-0.6B | bfloat16 | eager | Direct pass | `bf237ece3106` |
| 60 | `reproducibility_offline.py` | Qwen/Qwen3-0.6B | float16 | eager | Direct pass | `486256eacfe5` |
| 61 | `kv_events_subscriber.py` | Qwen/Qwen3-0.6B | float32 | eager | Direct pass | `fe84e145b85f` |
| 62 | `dummy_client.py` | facebook/opt-125m | float32 | eager | Direct pass | `0ddf1290c610` |
