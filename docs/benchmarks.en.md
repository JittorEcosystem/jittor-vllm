# Common benchmark workloads

[中文](benchmarks.md) · [Documentation](index.en.md)

Start the target model server first. Three named scenarios reuse the HTTP benchmark tool without requiring a JSON configuration.

| Scenario | Option | Default load |
|---|---|---|
| Short answer | `--scenario short-answer` | 10 requests, concurrency 1, up to 64 output tokens |
| Text summary | `--scenario summarization` | Fixed repeated test material, 10 requests, concurrency 1, up to 256 output tokens |
| Concurrent requests | `--scenario concurrent` | 32 requests, concurrency 8, up to 128 output tokens |

These are reproducible service microbenchmarks, not quality evaluations or representative production traffic. Tokenizer-dependent summary input length requires adequate context/output limits; the old 128-context demonstration configuration is unsuitable for summarization.

```bash
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario short-answer --output "$STATE/short-answer.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario summarization --output "$STATE/summarization.json"
python tools/benchmark_http.py --base-url http://127.0.0.1:8000 \
  --model "$SERVED_MODEL" --scenario concurrent --output "$STATE/concurrent.json"
```

Override defaults with `--requests`, `--concurrency`, `--max-tokens` or `--prompt`. One warmup request is excluded from measurement by default.

Results include first nonempty-text latency (TTFT), completion latency p50/p95, output tokens/s and failures. Token counts come from server usage, not SSE chunks. Any measured request failure invalidates headline metrics. Output JSON is a raw run artifact kept outside Git, not a dated repository report.

For Jittor/PyTorch comparisons, fix model/revision, precision, hardware, concurrency, input, output limits and server settings. Record memory, cold-start/compilation costs and software versions separately: this HTTP client does not measure memory/cold start or verify the serving backend. The same client can measure validated ROCm/Ascend/Corex services, but this repository has no performance conclusions for them.
