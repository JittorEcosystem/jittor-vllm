# Minimal integration examples

[中文](README.md) · [Installation](../docs/quickstart.en.md)

- [offline_inference.py](offline_inference.py): official `LLM` / `SamplingParams` Python APIs.
- [chat_client.py](chat_client.py): OpenAI-compatible chat and streaming client.
- Server: use official `vllm serve`; see the installation guide for the full recipe.

## Mooncake local-model launcher candidate

From a source checkout, run `python tools/prepare_mooncake_launcher.py prepare --output-dir /absolute/path/to/a-new-run-directory`. This creates an explicitly identified Adapter launcher copy and file digests without changing the pinned upstream originals. Only the authentication prerequisite function changes: an existing local model directory must contain a readable JSON `config.json`, does not read a token, and enables Hub/Transformers offline mode for child processes. Remote models still require `HF_TOKEN` through a secure process environment, followed by actual Hub identity and model-access checks. Never put tokens in command arguments, logs or PRs.

The preparation tool starts no services. The candidate retains the original Prefill, Decode, KV configuration, proxy and 200-request workload, including the original global `pkill`/process-group cleanup. Run `MODEL=/absolute/local/model bash /run-directory/run_mooncake_connector.sh` only after confining cleanup to the test and admitting GPU/transport resources. This candidate is not an original-official-script PASS; Host authentication checks do not prove model execution, KV transfer or whole-task Support.

Use [pinned official tutorials](../docs/upstream-guide.en.md) for feature usage. Consult the [support table](../docs/support.en.md) for supported configurations. Benchmark with [named workloads](../docs/benchmarks.en.md).
