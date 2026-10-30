# vLLM versions and acceptance

[中文](versioning.md) · [Matrix](../compatibility.json)

Candidate distribution: `jittor-vllm-adapters==2.0.0.dev1`, depending on `jittor-torch==2.0.0`.
Import namespace: `jittor_vllm_adapters`; the discovery name `jittor_vllm` remains unchanged.

There is no uniform runtime version allowlist. Profile version `0.29.0` at commit
`98dff2a81d747d1dba01a47f939f48c3526d4206` identifies historical component parity, not complete
adapter/LLM.generate/HTTP support. Profile checking is not a runtime version guard.
Historical CPU/CUDA L2 covers SiluAndMul, RMSNorm, RotaryEmbedding and four input gradients:
CustomOps 3/40, model families 0/376. Measured framework commit:
`c9978992512024a4951a139e4c3d221aaa2584b1`.
[Original report](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-vllm-component-scorecards.md).
Extraction/namespace changes are not new numerical evidence.

No _C kernel, full engine, serving or performance acceptance is granted; engine dependency
closure remains incomplete. Unlisted versions/devices are unverified. Upgrade by pinning sources,
reviewing private interfaces, testing host negatives and independent CPU parity, then real target
devices and full scenarios. Record releases, source hashes, environment locks, model/data revisions
and actual fallback/output/performance. Editing JSON alone cannot add support.
