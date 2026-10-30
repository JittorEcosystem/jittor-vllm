# vLLM examples

[中文](README.md) · [Version scope](../docs/versioning.en.md)

From the repository root:

```bash
python tools/check_compatibility.py --profile profiles/decoder-primitives-0.29.0.json
python tools/run_host_tests.py
```

The profile explicitly reports `ready_to_run=false`. No complete generation/HTTP-serving demo is
accepted here; host contracts do not execute models. Future scenario units should include pinned
official entries, candidate/oracle locks, model revisions, commands and actual acceptance.
VERL GRPO, general FlashAttention and MiniMax-H3/Omni guides belong to their respective projects.
