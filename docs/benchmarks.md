# 常用任务测速

[English](benchmarks.en.md) · [文档首页](index.md)

先启动要测的模型服务。以下三个场景复用现有 HTTP 测速工具，无需理解或编辑 JSON 配置。

| 场景 | 命令参数 | 默认负载 |
|---|---|---|
| 短回答 | `--scenario short-answer` | 10 请求，单并发，最多输出 64 token |
| 长文本摘要 | `--scenario summarization` | 固定重复测试材料，10 请求，单并发，最多输出 256 token |
| 并发请求 | `--scenario concurrent` | 32 请求，8 并发，最多输出 128 token |

这些是可复现的服务微基准，不是语言质量评估或真实流量代表。摘要输入长度由 tokenizer 决定；服务需支持对应上下文与输出长度，原有 128 上下文的演示配置不适用于摘要场景。

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario short-answer --output "$STATE/short-answer.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario summarization --output "$STATE/summarization.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario concurrent --output "$STATE/concurrent.json"
```

可用 `--requests`、`--concurrency`、`--max-tokens` 覆盖场景默认值；`--prompt` 可替换输入。默认预热一次，预热不计入测速。

输出记录首段非空文本延迟（TTFT）、完成延迟 p50/p95、输出 token/s 和失败请求。token 数来自服务 usage，不能用 SSE 分块数代替。任何实测请求失败，整组主要性能指标即无效。结果 JSON 是一次运行的原始产物，放仓外，不提交成日期报告。

比较 Jittor 与 PyTorch 时，固定模型及 revision、精度、硬件、并发、输入、输出上限和服务参数。记录显存、冷启动/编译成本和软件版本；当前 HTTP 工具不自动测量显存或冷启动，也不替代后端身份验证。ROCm/Ascend/Corex 可在对应服务完成真实验收后使用相同客户端，但本仓尚无这些平台的测速结论。
