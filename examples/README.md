# 可运行示例

[English](README.en.md) · [完整安装步骤](../docs/quickstart.md)

- 离线：`jittor-vllm generate --experimental --model "$MODEL_DIR" --prompt "The capital of France is" --max-tokens 12 --max-model-len 128 --kv-cache-memory-bytes 134217728`。
- 服务：`jittor-vllm serve --experimental --model "$MODEL_DIR" --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 --max-model-len 128 --kv-cache-memory-bytes 134217728`。
- [chat_client.py](chat_client.py)：官方OpenAI SDK，支持普通和流式聊天，Qwen3示例关闭thinking。
- [HTTP基准](../tools/benchmark_http.py)：真实SSE、usage和失败记录。

这些入口已按单卡CUDA/float32/Qwen3-0.6B配方验证；依赖配套核心补丁。没有把未测的模型、
多卡或量化模式列成可用demo。小型合成checkpoint的token-ID模式用于引擎数值回归，
不代表预训练语言能力。
