# LangChain RAG 的显式文本输入配置

[English](rag_client.en.md)

固定 vLLM 0.29 的官方 LangChain RAG 原件允许指定 Embedding 模型，但没有暴露 LangChain 的 `check_embedding_ctx_length` 参数。LangChain 默认按 OpenAI 分词器预先生成整数 ID；这些 ID 不能直接作为 E5 的模型词表 ID。

本仓提供一个**显式兼容启动入口**。它校验固定官方文件名及完整 SHA256，只在该次加载的官方模块内配置 `OpenAIEmbeddings(check_embedding_ctx_length=False)`，随后调用未修改的 `main()`。原始文本交给已有 Embedding endpoint 的模型分词器；模型、endpoint、分块、Milvus、检索和问答流程不变。第三方类与其他客户端不被修改。默认 `original` 模式保留官方配置；必须显式选择 `text`。

```bash
python -m jittor_vllm.rag_client \
  --official-script upstream/vllm/examples/applications/rag/retrieval_augmented_generation_with_langchain.py \
  --embedding-input-mode text -- \
  --embedding-model intfloat/e5-small-v2 \
  --vllm-embedding-endpoint http://localhost:8000/v1 \
  --vllm-chat-endpoint http://localhost:8001/v1
```

Native 与 Jittor 服务必须使用相同客户端配置。该入口不是服务端对整数 Token 的猜测或重新解释，不修改官方文件，也不意味着不带该配置的裸官方 CLI 已修复。关闭客户端长度检查后，长度限制由 Embedding 服务按其原有规则执行；过长输入仍应报错，不得静默裁剪。此兼容入口本身不证明模型、检索、CUDA、数值或整组 Support 通过。
