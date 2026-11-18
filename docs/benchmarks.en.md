# Common benchmark workloads

[中文](benchmarks.md) · [Documentation](index.en.md)

Start the target model server first. Three named scenarios reuse the HTTP benchmark tool without requiring a JSON configuration.

| Scenario | Option | Default load |
|---|---|---|
| Short answer | `--scenario short-answer` | 10 requests, concurrency 1, up to 64 output tokens |
| Text summary | `--scenario summarization` | Fixed repeated test material, 10 requests, concurrency 1, up to 256 output tokens |
| Concurrent requests | `--scenario concurrent` | 32 requests, concurrency 8, up to 128 output tokens |

These scenarios measure service latency and throughput under fixed workloads. Tokenizer-dependent summary input length requires adequate context/output limits; the old 128-context demonstration configuration is unsuitable for summarization.

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario short-answer --output "$STATE/short-answer.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario summarization --output "$STATE/summarization.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario concurrent --output "$STATE/concurrent.json"
```

Override defaults with `--requests`, `--concurrency`, `--max-tokens` or `--prompt`. One warmup request is excluded from measurement by default.

Results include first nonempty-text latency (TTFT), completion latency p50/p95, output tokens/s and failures. Token counts come from server usage. Any measured request failure invalidates headline metrics. Save output JSON in an external run directory.

For Jittor/PyTorch comparisons, fix model/revision, precision, hardware, concurrency, input, output limits and server settings. Record memory, cold-start/compilation costs and software versions separately: this HTTP client does not measure memory/cold start or verify the serving backend. The same client can measure validated ROCm/Ascend services, but this repository has no performance conclusions for them.

## Prefill and decode in graph mode

`tools/benchmark_graph_workloads.py` compares independent CUDA environments through the official `vllm.LLM.generate` API. It records an input token digest, complete outputs, time to first token, time from scheduling to first token, time per subsequent token, and throughput. Measurements exclude warmup. The mixed workload lets requests finish at different steps.

| Workload | Input tokens per request | Output tokens per request |
|---|---:|---:|
| `chat` everyday conversation | 128 × 4 | 64 × 4 |
| `agent` tool results and prior context | 2048 × 2 | 32 × 2 |
| `long-answer` extended response | 128 × 4 | 256 × 4 |
| `mixed` variable inputs and outputs | 128 / 256 / 384 / 512 | 16 / 32 / 64 / 128 |

Use the same Qwen3 checkpoint directory and KV capacity in both arms. Run `--backend torch-graph` in the independent native environment and `--backend jittor-graph` in the Jittor environment with explicit decode capture enabled. Use one GPU, run the arms sequentially, and reverse their order for the next pair. Select `--dtype bfloat16` or `--dtype float32` and hold the model, precision, and shapes constant within each pair.

```bash
python tools/benchmark_graph_workloads.py --backend torch-graph \
  --model "$MODEL_DIR" --dtype bfloat16 --workload agent --kv-mib 896 \
  --output "$STATE/agent-native.json"
```

For numerical diagnosis, `--measure-logits --trace "$STATE/agent-native.json"` feeds both arms the same generated history and saves full-vocabulary logits. Use `torch-eager` and `jittor-eager` for eager controls. Runs that observe logits are for numerical comparisons. See [development](development.en.md) and [feature and hardware support](support.en.md) for integration flags and device scope.

Use the same measured token history for the observed eager and graph runs. The comparison aligns each snapshot by request and sequence length. Use `--require-exact` for the Jittor eager/replay regression. Omit it to report numerical differences against the independent native reference. Logs and snapshot archives stay outside the repository.

```bash
python tools/compare_graph_workloads.py "$STATE/jittor-eager.json" "$STATE/jittor-graph.json" \
  --require-exact --output "$STATE/workload-comparison.json"
```
