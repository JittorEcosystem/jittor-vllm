# Examples and tutorials

English | [中文](index.md)

Each example is a movable unit containing instructions, official provenance, dependency inputs,
checks, and validation status. Passing adapter unit tests does not establish a working model or training pipeline.

| Tutorial | Official entry point | Validation in this repository |
| --- | --- | --- |
| [VERL GRPO: Qwen3-4B + GSM8K](verl/grpo/README.en.md) | Official FSDP/vLLM script at a fixed VERL 0.9.1 commit | Source verified; full Jittor GRPO **not validated** |

The tutorial's `check.py --metadata-only` checks local provenance records only. Its default invocation
and `--require-training` return a nonzero status while full training acceptance is missing.
Accepted tutorials must include real run evidence and a reproducible environment in their unit;
changing a status field alone cannot grant acceptance.

| Historical example | Standalone status |
| --- | --- |
| [FlashAttention](flash-attention/README.en.md) | Source guide preserved; complete locks and revalidation pending |
| [MiniMax-H3 / vLLM-Omni](minimax-h3/README.en.md) | Source guide preserved; complete locks and revalidation pending |

- [vLLM profiles and examples](vllm/README.en.md): runnable host contracts; engine/serving unverified.
