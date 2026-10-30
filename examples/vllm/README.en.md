# vLLM example entry

[中文](README.md) · [Maintainer entry](../../docs/integrations/vllm.en.md)

This unit provides version/provenance checks and existing test commands. **No complete vLLM
inference or serving demo has been accepted in this independent repository.**

```bash
python tools/check_compatibility.py --profile profiles/vllm/decoder-primitives-0.29.0.json
python tools/run_host_tests.py -- tests/vllm -q
```

Run from the repository root. The first command checks consistency without installing packages
or downloading models, explicitly reporting `ready_to_run=false`. The second runs host contracts,
not model or device computation. Historical parity covers SiluAndMul, RMSNorm and RotaryEmbedding
at pinned vLLM 0.29.0; see the [profile](../../profiles/vllm/decoder-primitives-0.29.0.json)
and [matrix](../../docs/versioning.en.md). Keep [MiniMax-H3/vLLM-Omni](../minimax-h3/README.en.md)
evidence separate.

Future offline-generation or HTTP-serving examples must include an official pinned entry point,
complete candidate/oracle locks, model/tokenizer revisions, commands, actual device/output,
positive/negative checks and acceptance records. Do not add an apparently working LLM.generate
script before obtaining full-engine evidence.
