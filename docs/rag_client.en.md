# Explicit text input for the LangChain RAG example

[中文](rag_client.md)

The pinned vLLM 0.29 LangChain RAG example accepts an embedding model but does not expose LangChain's `check_embedding_ctx_length` option. By default LangChain pre-tokenizes with an OpenAI tokenizer; those integer IDs are not E5 vocabulary IDs.

This repository provides an **explicit compatibility launcher**. It verifies the official filename and full SHA256, configures `OpenAIEmbeddings(check_embedding_ctx_length=False)` only in the newly loaded official module, and calls its unchanged `main()`. Original texts reach the existing embedding endpoint's model tokenizer. The model, endpoint, chunking, Milvus, retrieval, and QA workflow remain unchanged. The dependency class and other clients are untouched. The default `original` mode retains the official configuration; `text` requires explicit selection.

```bash
python -m jittor_vllm.rag_client \
  --official-script upstream/vllm/examples/applications/rag/retrieval_augmented_generation_with_langchain.py \
  --embedding-input-mode text -- \
  --embedding-model intfloat/e5-small-v2 \
  --vllm-embedding-endpoint http://localhost:8000/v1 \
  --vllm-chat-endpoint http://localhost:8001/v1
```

Native and Jittor services must use the same client configuration. This does not guess or reinterpret integer tokens on the server, edit the official file, or claim that the bare official CLI is repaired. With client-side context checking disabled, the embedding service enforces its original input-length rules; overly long input must still fail without silent truncation. The launcher alone does not establish model, retrieval, CUDA, numerical, or whole-task Support acceptance.
