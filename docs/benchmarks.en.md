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

## Single-GPU offline generation with Qwen3.5-4B

This experiment depends on [Jittor #18559](https://github.com/Jittor/jittor/pull/18559), which was unmerged at validation time. Build the core and compatibility packages from the [tested revision](https://github.com/Mo-ZheHan/jittor/commit/ef3f6e59ce561c605345289d2e4e298b7c3baa6a) to reproduce these measurements. The default installation leaves this path disabled.

Run the two environments serially on one NVIDIA GPU. Set `MODEL_DIR` to a complete local snapshot of [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). The runner verifies both weight shards, the index, model configuration, tokenizer files and chat template. This experiment covers text-only, unquantized BF16, TP1 and vLLM 0.29.0 V2 offline generation in one process. Formal support coverage stays unchanged.

This path needs a Jittor source tree with the kernel APIs in the [development guide](development.en.md). The default dependency still pins an earlier revision. Set `JITTOR_SRC` to the matching source root and build both the core and compat from it. Follow the [setup guide](quickstart.en.md) for Linux, Python 3.11, a CUDA 13 SDK and an empty external `STATE` directory. Run from this checkout, starting in a shell free of Jittor shim settings and source overlays.

### Measured RTX 4090 comparison

The experimental companion build ran against native PyTorch 2.13.0 on the same card. Each request used 128 input tokens and 64 greedy output tokens with EOS ignored. For each configuration, two processes each ran five warmups and seven timed batches in reversed order between passes. Throughput is output tokens per batch divided by the median synchronized generation time over all 14 batches. It includes prefill and decode, excluding initialization, compilation and warmups.

| Concurrent requests | Jittor | PyTorch | Jittor tokens/s | PyTorch tokens/s | Change | Identical sequences |
|---:|---|---|---:|---:|---:|---:|
| 4 | Graph replay | Compiled + Triton | 459.58 | 351.91 | +30.59% | 42/56 |
| 4 | Graph replay | Decode graph + Triton | 459.58 | 317.83 | +44.60% | 56/56 |
| 4 | Eager | Eager | 437.65 | 136.28 | +221.13% | 56/56 |
| 1 | Graph replay | Compiled + Triton | 120.71 | 99.58 | +21.22% | 14/14 |
| 1 | Graph replay | Decode graph + Triton | 120.71 | 89.47 | +34.91% | 14/14 |
| 1 | Eager | Eager | 108.77 | 36.21 | +200.38% | 14/14 |

Compilation with Triton was the fastest of four native configurations, including automatic attention selection. Its four-request comparison uses equal output lengths. Native compilation can change the generated tokens relative to eager. Ratios use unrounded throughputs. The separate one- and four-request audits matched all 79,462,400 vocabulary scores against native eager, with zero device fallbacks. The sampled process peaks for Jittor graph replay and compiled PyTorch with Triton were 16,158 and 9,866 MiB for four requests, and 14,364 and 9,782 MiB for one. See [the measurement record](../support/results.json) under `maintenance_regressions.qwen35_text_generation` for the exact builds and evidence hashes.

The separate `--workload natural` run used four Chinese prompts of 25, 48, 68 and 100 tokens without padding. Each request generated 64 tokens. Across five timed batches after five warmups, Jittor graph replay reached 468.78 tokens/s and compiled PyTorch with Triton reached 352.15 tokens/s, the fastest of the three native configurations tested for this workload. All 1,280 output tokens matched, with a 33.12% throughput gain. Independent checks across six workloads compared 250,306,560 full-vocabulary scores at 1,008 generation positions with native eager or decode graphs. All scores matched exactly.

### Reproduction

On an RTX 4090, the companion build selects a full layout (about 5.89 GiB), a partial layout (about 4.36 GiB) or no extra storage based on the concurrency limit and free memory. Disable it to compare memory and speed with otherwise identical settings. Verify the active path from `worker.plan.projection_layout`, `projection_bytes`, `vector_reduction` and the graph replay counts in each result.

```bash
: "${JITTOR_SRC:?}" "${STATE:?}" "${MODEL_DIR:?}" "${CUDA_HOME:?}"
mkdir -p "$STATE/wheels" "$STATE/tmp" "$STATE/jit"
python3.11 -m venv "$STATE/native"
python3.11 -m venv "$STATE/candidate"
PT="$STATE/native/bin/python"
JT="$STATE/candidate/bin/python"
C=requirements/engine-0.29.0.constraints.txt
"$PT" -m pip install -c "$C" vllm==0.29.0
"$JT" -m pip wheel --no-deps -w "$STATE/wheels" "$JITTOR_SRC" "$JITTOR_SRC/compat" .
"$JT" -m pip install -c "$C" vllm==0.29.0 "$STATE"/wheels/jittor-*.whl "$STATE"/wheels/jittor_compat-*.whl
"$JT" -m pip install --no-deps "$STATE"/wheels/jittor_vllm-*.whl
"$JT" -m pip check
"$JT" -m jittor.compat.shim.deploy --target "$STATE/shim"
export PATH="$CUDA_HOME/bin:$PATH" TMPDIR="$STATE/tmp" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1
native_qwen35() (
  export PATH="$STATE/native/bin:$PATH"
  "$PT" tools/benchmark_qwen35.py --model "$MODEL_DIR" --backend native "$@"
)
jittor_qwen35() (
  export PATH="$STATE/candidate/bin:$PATH" PYTHONPATH="$STATE/shim"
  export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" JITTOR_CUDA_WHEEL_DISABLE=1
  export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
  export JT_USE_CUDA=1 JT_BACKEND=cuda JITTOR_HOME="$STATE/jit"
  export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
  "$JT" tools/benchmark_qwen35.py --model "$MODEL_DIR" --backend jittor "$@"
)
native_qwen35 --mode graph --repetitions 7 --output "$STATE/pt-graph"
jittor_qwen35 --mode graph --repetitions 7 --output "$STATE/jt-graph"
"$PT" tools/compare_qwen35.py "$STATE/pt-graph" "$STATE/jt-graph"
JITTOR_VLLM_QWEN35_PACKED=0 jittor_qwen35 --mode graph --repetitions 7 --output "$STATE/jt-dense"
"$PT" tools/compare_qwen35.py "$STATE/pt-graph" "$STATE/jt-dense"
native_qwen35 --mode eager --audit --repetitions 1 --output "$STATE/pt-audit"
jittor_qwen35 --mode graph --audit --repetitions 1 --output "$STATE/jt-audit"
"$PT" tools/compare_qwen35.py "$STATE/pt-audit" "$STATE/jt-audit"
native_qwen35 --mode auto --repetitions 7 --output "$STATE/pt-compile"
native_qwen35 --mode auto --attention auto --repetitions 7 --output "$STATE/pt-auto"
```

The default batch contains four 128-token prompts with 64 greedy output tokens per request. Prefix caching is off. Chunked prefill and asynchronous scheduling are on. After five warmups, time complete `LLM.generate` calls between GPU synchronizations. Divide the actual output tokens per batch by the median batch duration. Repeat in reverse order with new output directories and retain every duration and token. Use `--mode eager` on both sides to disable replay, `--workload refresh` to rotate questions, or `--workload long-answer` for 256 output tokens. Set the same `--batch` of 1 or 2 on both sides to test other batch sizes.

With `graph`, PyTorch uses decode CUDA Graphs and Jittor uses explicit capture. Both select Triton attention. Native `auto` leaves compilation to vLLM. Adding `--attention auto` also enables automatic attention selection. Compilation and attention implementations can change floating-point reduction order. By default the comparator rejects different GPUs, prompts, generated histories and finish reasons. For compiled runs the optional `--throughput-only` mode allows different output IDs at identical lengths and reports the number of matching answers. It rejects logit audits.

`--audit` saves full-vocabulary logits at every step in a separate run and suppresses speed reporting. The comparator checks request IDs, prefix lengths, every token and byte-identical logits. A standard audit uses about 243 MiB per environment. Keep artifacts outside the checkout.

### Variable input and output lengths

| Workload | Requests | Input tokens | Greedy output tokens per request |
|---|---:|---|---|
| `natural` | 4 | Four unpadded Chinese questions using the original template, 25 / 48 / 68 / 100 tokens | 64 |
| `mixed` | 4 | 128 / 256 / 384 / 512 | 16 / 32 / 64 / 128 |
| `agent` | 2 | 2048 tokens of tool context each | 32 |

These workloads set their own batch size. The long context uses a 2 GiB KV budget per engine. Other workloads use 1 GiB. For shrinking batches the comparator checks only the active requests at each step, restoring the original order before comparing logits. The `agent` case measures generation from tool context without invoking external tools.

```bash
"$PT" tools/compare_qwen35.py "$STATE/pt-auto" "$STATE/jt-graph" --throughput-only
native_qwen35 --mode graph --workload mixed --output "$STATE/pt-mixed"
jittor_qwen35 --mode graph --workload mixed --output "$STATE/jt-mixed"
"$PT" tools/compare_qwen35.py "$STATE/pt-mixed" "$STATE/jt-mixed"
```

To check single-row and shrinking batches, run `--batch 1` and `--workload mixed` separately on both sides. Add `--audit --repetitions 1` for full-vocabulary checks. Use fresh output directories for each run and omit the audit flag for timings.

```bash
native_qwen35 --batch 1 --mode graph --repetitions 7 --output "$STATE/pt-one"
jittor_qwen35 --batch 1 --mode graph --repetitions 7 --output "$STATE/jt-one"
"$PT" tools/compare_qwen35.py "$STATE/pt-one" "$STATE/jt-one"
native_qwen35 --batch 1 --mode auto --repetitions 7 --output "$STATE/pt-one-compile"
"$PT" tools/compare_qwen35.py "$STATE/pt-one-compile" "$STATE/jt-one" --throughput-only
```
