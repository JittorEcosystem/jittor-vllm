# 常用任务测速

[English](benchmarks.en.md) · [文档首页](index.md)

先启动要测的模型服务。以下三个场景复用现有 HTTP 测速工具，无需理解或编辑 JSON 配置。

| 场景 | 命令参数 | 默认负载 |
|---|---|---|
| 短回答 | `--scenario short-answer` | 10 请求，单并发，最多输出 64 token |
| 长文本摘要 | `--scenario summarization` | 固定重复测试材料，10 请求，单并发，最多输出 256 token |
| 并发请求 | `--scenario concurrent` | 32 请求，8 并发，最多输出 128 token |

这三个场景测量固定负载下的服务延迟与吞吐。摘要输入长度由 tokenizer 决定；服务需支持对应上下文与输出长度，原有 128 上下文的演示配置不适用于摘要场景。

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario short-answer --output "$STATE/short-answer.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario summarization --output "$STATE/summarization.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario concurrent --output "$STATE/concurrent.json"
```

可用 `--requests`、`--concurrency`、`--max-tokens` 覆盖场景默认值；`--prompt` 可替换输入。默认预热一次，预热不计入测速。

输出记录首段非空文本延迟（TTFT）、完成延迟 p50/p95、输出 token/s 和失败请求。token 数来自服务 usage。任何实测请求失败，整组主要性能指标即无效。结果 JSON 保存在仓外运行目录。

比较 Jittor 与 PyTorch 时，固定模型及 revision、精度、硬件、并发、输入、输出上限和服务参数。记录显存、冷启动/编译成本和软件版本；显存、冷启动和后端身份需要单独采集。ROCm/Ascend 可在对应服务完成真实验收后使用相同客户端，但本仓尚无这些平台的测速结论。

## 图模式的 prefill 和 decode

`tools/benchmark_graph_workloads.py` 通过官方 `vllm.LLM.generate` 比较两套独立 CUDA 环境。工具记录输入 token 摘要、完整输出、首 token 延迟、调度到首 token 的时间、后续每 token 时间和吞吐。预热与计时分开，混合长度场景允许请求先后完成。

| 工作负载 | 每请求输入 token | 每请求输出 token |
|---|---:|---:|
| `chat` 日常对话 | 128 × 4 | 64 × 4 |
| `agent` 工具结果和历史上下文 | 2048 × 2 | 32 × 2 |
| `long-answer` 长回答 | 128 × 4 | 256 × 4 |
| `mixed` 混合输入与输出长度 | 128 / 256 / 384 / 512 | 16 / 32 / 64 / 128 |

两侧使用同一 Qwen3 权重目录和 KV 容量。在独立原生环境运行 `--backend torch-graph`，在已启用显式解码捕获的 Jittor 环境运行 `--backend jittor-graph`。使用同一 GPU 依次运行两侧，再交换顺序。可用 `--dtype bfloat16` 或 `--dtype float32`，测试时固定模型、精度与形状。

```bash
python tools/benchmark_graph_workloads.py --backend torch-graph \
  --model "$MODEL_DIR" --dtype bfloat16 --workload agent --kv-mib 896 \
  --output "$STATE/agent-native.json"
```

数值排查时，可用 `--measure-logits --trace "$STATE/agent-native.json"` 让两侧使用同一生成历史，并另存全词表 logits。eager 对照使用 `torch-eager` 和 `jittor-eager`。观察 logits 的运行只用于数值检查。集成开关及设备范围见[开发说明](development.md)和[功能与芯片支持](support.md)。

观察 eager 和图重放时输入同一份生成历史。对比工具按请求和序列长度对齐快照。用 `--require-exact` 检查 Jittor eager 与重放是否逐元素一致。与独立原生参考对比时可省略该参数，保留实际误差统计。日志及快照保存在仓外。

```bash
python tools/compare_graph_workloads.py "$STATE/jittor-eager.json" "$STATE/jittor-graph.json" \
  --require-exact --output "$STATE/workload-comparison.json"
```
