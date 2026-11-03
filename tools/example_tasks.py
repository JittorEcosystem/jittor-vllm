"""Reviewed semantic ownership of every runnable pinned official example.

Each source belongs to one scenario. Model, device and launch variants stay
with that scenario. New sources require review instead of inheriting a broad
parent directory. Display names and priority live in support/tasks.json.
"""

TASK_SOURCES = {
    'examples/basic/offline_inference': (
        'examples/basic/offline_inference/basic.py',
        'examples/basic/offline_inference/chat.py',
        'examples/basic/offline_inference/generate.py',
    ),
    'examples/basic/online_serving': (
        'examples/basic/online_serving/openai_chat_completion_client.py',
        'examples/basic/online_serving/openai_completion_client.py',
    ),
    'examples/generate/batched_chat_completions_online.py': (
        'examples/generate/batched_chat_completions_online.py',
    ),
    'examples/features/structured_outputs': (
        'examples/features/structured_outputs/structured_outputs_client.py',
        'examples/features/structured_outputs/structured_outputs_offline.py',
    ),
    'examples/tool_calling': (
        'examples/tool_calling/chat_with_tools_offline.py',
        'examples/tool_calling/openai_chat_completion_client_with_tools.py',
        'examples/tool_calling/openai_chat_completion_client_with_tools_required.py',
        'examples/tool_calling/openai_chat_completion_client_with_tools_xlam.py',
        'examples/tool_calling/openai_chat_completion_client_with_tools_xlam_streaming.py',
        'examples/tool_calling/openai_responses_client_with_tools.py',
    ),
    'examples/reasoning': (
        'examples/reasoning/openai_chat_completion_tool_calls_with_reasoning.py',
        'examples/reasoning/openai_chat_completion_with_reasoning.py',
        'examples/reasoning/openai_chat_completion_with_reasoning_streaming.py',
        'examples/reasoning/openai_responses_client.py',
    ),
    'examples/features/lora': (
        'examples/features/lora/lora_with_quantization_offline.py',
        'examples/features/lora/multilora_offline.py',
    ),
    'examples/generate/multimodal': (
        'examples/generate/multimodal/audio_language_offline.py',
        'examples/generate/multimodal/encoder_decoder_multimodal_offline.py',
        'examples/generate/multimodal/mistral-small_offline.py',
        'examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py',
        'examples/generate/multimodal/qwen2_5_omni/only_thinker.py',
        'examples/generate/multimodal/qwen3_omni/only_thinker.py',
        'examples/generate/multimodal/vision_language_multi_image_offline.py',
        'examples/generate/multimodal/vision_language_offline.py',
    ),
    'examples/pooling/embed': (
        'examples/basic/offline_inference/embed.py',
        'examples/pooling/embed/embed_jina_embeddings_v3_offline.py',
        'examples/pooling/embed/embed_matryoshka_fy_offline.py',
        'examples/pooling/embed/embedding_requests_base64_online.py',
        'examples/pooling/embed/embedding_requests_bytes_online.py',
        'examples/pooling/embed/openai_embedding_client.py',
        'examples/pooling/embed/openai_embedding_matryoshka_fy_client.py',
    ),
    'examples/pooling/score': (
        'examples/basic/offline_inference/score.py',
        'examples/pooling/score/cohere_rerank_client.py',
        'examples/pooling/score/colbert_rerank_online.py',
        'examples/pooling/score/colmodernvbert_rerank_online.py',
        'examples/pooling/score/colqwen3_5_rerank_online.py',
        'examples/pooling/score/colqwen3_rerank_online.py',
        'examples/pooling/score/convert_model_to_seq_cls.py',
        'examples/pooling/score/qwen3_reranker_offline.py',
        'examples/pooling/score/qwen3_reranker_online.py',
        'examples/pooling/score/rerank_api_online.py',
        'examples/pooling/score/score_api_online.py',
        'examples/pooling/score/using_template_offline.py',
        'examples/pooling/score/using_template_online.py',
        'examples/pooling/score/vision_rerank_api_online.py',
        'examples/pooling/score/vision_reranker_offline.py',
        'examples/pooling/score/vision_score_api_online.py',
    ),
    'examples/features/automatic_prefix_caching': (
        'examples/features/automatic_prefix_caching/automatic_prefix_caching_offline.py',
        'examples/features/automatic_prefix_caching/prefix_caching_offline.py',
    ),
    'examples/features/speculative_decoding': (
        'examples/features/speculative_decoding/extract_hidden_states_offline.py',
        'examples/features/speculative_decoding/mlpspeculator_offline.py',
        'examples/features/speculative_decoding/spec_decode_offline.py',
    ),
    'examples/features/context_extension': (
        'examples/features/context_extension/context_extension_offline.py',
        'examples/generate/qwen_1m_offline.py',
    ),
    'examples/applications/chatbot': (
        'examples/applications/chatbot/gradio_openai_chatbot_webserver.py',
        'examples/applications/chatbot/gradio_webserver.py',
        'examples/applications/chatbot/streamlit_openai_chatbot_webserver.py',
    ),
    'examples/applications/rag': (
        'examples/applications/rag/retrieval_augmented_generation_with_langchain.py',
        'examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py',
    ),
    'examples/applications/api_server': (
        'examples/applications/api_server/client.py',
        'examples/applications/api_server/server.py',
    ),
    'examples/pooling/embed/vision_embedding_offline.py': (
        'examples/pooling/embed/vision_embedding_offline.py',
        'examples/pooling/embed/vision_embedding_online.py',
    ),
    'examples/pooling/embed/openai_embedding_long_text': (
        'examples/pooling/embed/openai_embedding_long_text/client.py',
        'examples/pooling/embed/openai_embedding_long_text/service.sh',
    ),
    'examples/pooling/classify': (
        'examples/basic/offline_inference/classify.py',
        'examples/pooling/classify/classification_online.py',
    ),
    'examples/pooling/classify/vision_classification_online.py': (
        'examples/pooling/classify/vision_classification_online.py',
    ),
    'examples/pooling/reward': (
        'examples/pooling/reward/sequence_reward_offline.py',
        'examples/pooling/reward/sequence_reward_online.py',
    ),
    'examples/pooling/reward/token_reward_offline.py': (
        'examples/pooling/reward/token_reward_offline.py',
        'examples/pooling/reward/token_reward_online.py',
    ),
    'examples/speech_to_text/openai': (
        'examples/speech_to_text/openai/openai_transcription_client.py',
        'examples/speech_to_text/openai/openai_translation_client.py',
    ),
    'examples/speech_to_text/realtime': (
        'examples/speech_to_text/realtime/openai_realtime_client.py',
        'examples/speech_to_text/realtime/openai_realtime_microphone_client.py',
    ),
    'examples/features/prompt_embed': (
        'examples/features/prompt_embed/prompt_embed_inference_with_openai_client.py',
        'examples/features/prompt_embed/prompt_embed_offline.py',
    ),
    'examples/features/logits_processor': (
        'examples/features/logits_processor/custom.py',
        'examples/features/logits_processor/custom_req.py',
        'examples/features/logits_processor/custom_req_init.py',
    ),
    'examples/features/pause_resume': (
        'examples/features/pause_resume/data_parallel_pause_resume.py',
        'examples/features/pause_resume/pause_resume_offline.py',
    ),
    'examples/features/reset_kv': (
        'examples/features/reset_kv/reset_kv_offline.py',
    ),
    'examples/features/sharded_state': (
        'examples/features/sharded_state/load_sharded_state_offline.py',
        'examples/features/sharded_state/save_sharded_state_offline.py',
    ),
    'examples/tool_calling/openai_responses_client_with_mcp_tools.py': (
        'examples/tool_calling/openai_responses_client_with_mcp_tools.py',
    ),
    'examples/deployment/async_llm_streaming.py': (
        'examples/deployment/async_llm_streaming.py',
    ),
    'examples/deployment/llm_engine_example.py': (
        'examples/deployment/llm_engine_example.py',
    ),
    'examples/observability/metrics': (
        'examples/observability/metrics/offline.py',
    ),
    'examples/features/data_parallel': (
        'examples/features/data_parallel/data_parallel_offline.py',
        'examples/features/data_parallel/multi_instance_data_parallel.py',
    ),
    'examples/features/torchrun': (
        'examples/features/torchrun/torchrun_dp_example_offline.py',
        'examples/features/torchrun/torchrun_example_offline.py',
    ),
    'examples/ray_serving/batch_llm_inference.py': (
        'examples/ray_serving/batch_llm_inference.py',
    ),
    'examples/ray_serving': (
        'examples/ray_serving/multi-node-serving.sh',
        'examples/ray_serving/ray_serve_deepseek.py',
        'examples/ray_serving/run_cluster.sh',
    ),
    'examples/scale_out': (
        'examples/scale_out/example_mm_serve.py',
        'examples/scale_out/token_generation_client.py',
    ),
    'examples/rl': (
        'examples/rl/rlhf_async_new_apis.py',
        'examples/rl/rlhf_http_ipc.py',
        'examples/rl/rlhf_http_nccl.py',
        'examples/rl/rlhf_ipc_fsdp_ep.py',
        'examples/rl/rlhf_nccl_fsdp_ep.py',
        'examples/rl/rlhf_sharded_rdt_small_ep.py',
        'examples/rl/rlhf_sparse_nccl.py',
    ),
    'examples/disaggregated/disaggregated_serving': (
        'examples/disaggregated/disaggregated_serving/disagg_proxy_demo.py',
        'examples/disaggregated/disaggregated_serving/disagg_proxy_multiturn.py',
        'examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py',
        'examples/disaggregated/disaggregated_serving/kv_events.sh',
        'examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py',
    ),
    'examples/disaggregated/disaggregated_encoder': (
        'examples/disaggregated/disaggregated_encoder/disagg_1e1p1d_example.sh',
        'examples/disaggregated/disaggregated_encoder/disagg_1e1pd_example.sh',
        'examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py',
    ),
    'examples/disaggregated/lmcache/cpu_offload_lmcache.py': (
        'examples/disaggregated/lmcache/cpu_offload_lmcache.py',
        'examples/disaggregated/lmcache/cpu_offload_lmcache_mp.sh',
    ),
    'examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py': (
        'examples/disaggregated/lmcache/kv_cache_sharing_lmcache_v1.py',
    ),
    'examples/disaggregated/lmcache/disagg_prefill_lmcache_v1': (
        'examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh',
        'examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_proxy_server.py',
        'examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_vllm_launcher.sh',
    ),
    'examples/disaggregated/mooncake_connector': (
        'examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py',
        'examples/disaggregated/mooncake_connector/run_mooncake_connector.sh',
    ),
    'examples/disaggregated/flexkv_connector': (
        'examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py',
    ),
    'examples/ray_serving/elastic_ep': (
        'examples/ray_serving/elastic_ep/bench.sh',
        'examples/ray_serving/elastic_ep/scale.py',
        'examples/ray_serving/elastic_ep/serve_deepseek_v2.sh',
    ),
    'examples/deployment/sagemaker-entrypoint.sh': (
        'examples/deployment/sagemaker-entrypoint.sh',
    ),
    'examples/pooling/token_embed': (
        'examples/pooling/token_embed/colqwen3_token_embed_online.py',
        'examples/pooling/token_embed/jina_embeddings_v4_offline.py',
        'examples/pooling/token_embed/jina_reranker_v3_offline.py',
        'examples/pooling/token_embed/jina_reranker_v3_online.py',
        'examples/pooling/token_embed/multi_vector_retrieval_offline.py',
        'examples/pooling/token_embed/multi_vector_retrieval_online.py',
    ),
    'examples/pooling/token_classify': (
        'examples/pooling/token_classify/ner_offline.py',
        'examples/pooling/token_classify/ner_online.py',
    ),
    'examples/pooling/token_classify/forced_alignment_offline.py': (
        'examples/pooling/token_classify/forced_alignment_offline.py',
        'examples/pooling/token_classify/forced_alignment_online.py',
    ),
    'examples/generate/trace_replay_offline.py': (
        'examples/generate/trace_replay_offline.py',
    ),
    'examples/features/profiling': (
        'examples/features/profiling/run_one_batch_offline.py',
        'examples/features/profiling/simple_profiling_offline.py',
    ),
    'examples/features/batch_invariance': (
        'examples/features/batch_invariance/reproducibility_offline.py',
    ),
    'examples/features/kv_events': (
        'examples/features/kv_events/kv_events_subscriber.py',
    ),
    'examples/observability/opentelemetry': (
        'examples/observability/opentelemetry/dummy_client.py',
    ),
    'examples/rl/routed_experts_e2e.py': (
        'examples/rl/routed_experts_e2e.py',
    ),
    'examples/rl/skip_loading_weights_in_engine_init.py': (
        'examples/rl/skip_loading_weights_in_engine_init.py',
    ),
    'examples/disaggregated/kv_load_failure_recovery_offline': (
        'examples/disaggregated/kv_load_failure_recovery_offline/decode_example.py',
        'examples/disaggregated/kv_load_failure_recovery_offline/prefill_example.py',
        'examples/disaggregated/kv_load_failure_recovery_offline/run.sh',
    ),
    'examples/disaggregated/ec_both_encoder': (
        'examples/disaggregated/ec_both_encoder/ec_both_encoder.sh',
    ),
    'examples/disaggregated/example_connector': (
        'examples/disaggregated/example_connector/decode_example.py',
        'examples/disaggregated/example_connector/prefill_example.py',
        'examples/disaggregated/example_connector/run.sh',
    ),
    'examples/features/tensorize_vllm_model.py': (
        'examples/features/tensorize_vllm_model.py',
    ),
    'examples/pooling/plugin': (
        'examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py',
        'examples/pooling/plugin/prithvi_geospatial_mae_offline.py',
        'examples/pooling/plugin/prithvi_geospatial_mae_online.py',
    ),
}

# Official workflows supplied as instructions/configuration rather than scripts.
DOCUMENTED_TASKS = {'examples/features/openai_batch': ('examples/features/openai_batch/README.md',),
 'examples/deployment/chart-helm': ('examples/deployment/chart-helm/README.md',),
 'examples/features/logging_configuration.md': ('examples/features/logging_configuration.md',),
 'examples/observability/dashboards': ('examples/observability/dashboards/README.md',
                                       'examples/observability/dashboards/grafana/README.md',
                                       'examples/observability/dashboards/perses/README.md'),
 'examples/observability/prometheus_grafana': ('examples/observability/prometheus_grafana/README.md',)}
TASK_SOURCES.update(DOCUMENTED_TASKS)
DOCUMENTED_SOURCES = {source for sources in DOCUMENTED_TASKS.values() for source in sources}


def source_tasks():
    owners = {}
    for task, sources in TASK_SOURCES.items():
        for source in sources:
            if source in owners:
                raise ValueError("Official example has multiple task owners: " + source)
            owners[source] = task
    return owners
