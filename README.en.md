# Jittor vLLM

[中文](README.md) · [Documentation](docs/index.en.md)

Run a pinned **vLLM** release through **Jittor + jittor.compat**. After installing and activating the Jittor frontend, continue using official Python APIs, `vllm serve` and client code.

## Versions and status

| Component | Compatible version |
|---|---|
| vLLM | 0.29.0 |
| Jittor / jittor-compat | 2.0.2 |
| Adapter | 2.0.0.dev6 (development release) |

The current graph regression covers **Qwen3-0.6B FP32 on a single NVIDIA RTX 4090**, including prefill/decode replay, changed inputs with the same shape, mixed lengths and changing batches. It compares complete generated tokens and full-vocabulary logits at selected steps against independent native PyTorch. Other models, precisions, devices and serving concurrency require separate acceptance; see [feature and hardware support](docs/support.en.md).

This development release pins core source containing fixes pending upstream integration; installation fetches the matching commit automatically. The existing 85 official tests and other older results retain their original identities and do not automatically certify the upgraded core. See [validation records](docs/validation.en.md).

## Getting started

1. Follow [installation and usage](docs/quickstart.en.md) to install dependencies and activate the frontend. Core fixes arrive through dependencies without manual patches.
2. Follow the [pinned official tutorials](docs/upstream-guide.en.md), retaining upstream APIs and commands.
3. Measure common workloads with the [benchmark guide](docs/benchmarks.en.md).

## Documentation

| Task | Guide |
|---|---|
| Install and try the adapter | [Installation and usage](docs/quickstart.en.md) |
| Check a feature or chip | [Feature and hardware support](docs/support.en.md) |
| Run tests and inspect current acceptance | [Testing](docs/testing.en.md) |
| Inspect selected configurations and evidence | [Validation records](docs/validation.en.md) |
| Compare latency and throughput | [Benchmarks](docs/benchmarks.en.md) |
| Maintain this adapter or start another | [Development](docs/development.en.md) |

## Repository layout

```text
jittor_vllm/  vLLM-specific integration
upstream/            Pinned official tests, examples and source checks
tests/               Adapter-owned tests
examples/            Minimal integration examples
support/             Support claims, current evidence and scenario template
tools/               Test, benchmark and maintenance tools
docs/                User and maintainer documentation
```

Maintain one repository per downstream project. General computation belongs in Jittor; public Torch semantics belong in compat. Other adapters can reuse this layout and maintenance approach, but must earn their own support claims through testing.

[License](LICENSE.txt) · [Official vLLM](https://github.com/vllm-project/vllm)
