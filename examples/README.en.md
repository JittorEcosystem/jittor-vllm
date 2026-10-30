# Runnable examples

[中文](README.md) · [Setup](../docs/quickstart.en.md)

- Offline: `jittor-vllm generate --experimental --model "$MODEL_DIR" --prompt "The capital of France is" --max-tokens 12 --max-model-len 128 --kv-cache-memory-bytes 134217728`.
- Server: `jittor-vllm serve --experimental --model "$MODEL_DIR" --served-model-name qwen3-jittor --host 127.0.0.1 --port 8000 --max-model-len 128 --kv-cache-memory-bytes 134217728`.
- [chat_client.py](chat_client.py): official SDK, regular/streaming chat, thinking disabled for the Qwen3 example.
- [HTTP benchmark](../tools/benchmark_http.py): actual SSE/usage/failure records.

These entries were validated for the single-CUDA/float32/Qwen3-0.6B recipe with companion core
fixes. Other models, multidevice and quantization are not advertised as accepted demos. Synthetic
checkpoint token inputs serve engine regression, not pretrained-language capability claims.
