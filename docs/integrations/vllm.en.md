# vLLM maintainer entry

[中文](vllm.md) · [Repository design](../repository-design.en.md)

| Task | Owner |
|---|---|
| Implementation | [jittor_adapters/vllm](../../jittor_adapters/vllm) |
| Companion tests | [tests/vllm](../../tests/vllm) |
| Versions and evidence | [Matrix](../../compatibility.json), `vllm-integration` and `vllm-029-primitives` |
| Pinned scenario | [0.29.0 primitives profile](../../profiles/vllm/decoder-primitives-0.29.0.json) |
| Examples and acceptance | [examples/vllm](../../examples/vllm/README.en.md) |

There is no uniform runtime vLLM version allowlist. Version 0.29.0 identifies bounded historical
component evidence, not acceptance of every adapter interface. Editing a profile cannot add
runtime support.

```bash
python tools/run_host_tests.py -- tests/vllm -q
python tools/check_compatibility.py --profile profiles/vllm/decoder-primitives-0.29.0.json
```

Use Python 3.11 with the matching installed frontend or explicit `JITTOR_COMPAT_SOURCE`.
The host command checks import/rollback/buffer protocols and explicitly excludes tensor cases.
Numerical cases need real framework/downstream environments and the separate runtime suite.
Missing packages/devices are not passing evidence.

For an upstream upgrade, pin its commit, review private interfaces, update implementation and
version/source guards, run host negative cases, then independent CPU parity and target-device
validation. Only then proceed from primitives to model generation, KV cache, scheduling,
sampling, loading and serving acceptance. Record model/data locks, outputs, performance and
zero fallback. Each new profile references its own evidence without rewriting old measurements.
