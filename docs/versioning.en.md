# Versions and capability boundaries

[中文](versioning.md) · [Matrix](../compatibility.json)

Candidate release: `jittor-vllm-adapters==2.0.0.dev2`. Adapter activation requires vLLM0.29.0, tested at
`98dff2a81d747d1dba01a47f939f48c3526d4206`. Two private import adaptations also check exact
source digests. Unknown versions/source changes are rejected.

Distribution dependencies also require exactly `vllm==0.29.0`, rather than merely recommending
a pin in examples or constraints. Normal installation enforces the dependency; the runtime gate
still checks installations using `--no-deps` and later environment changes.

`jittor-torch==2.0.0` must include the [framework fixes](framework-prerequisites.en.md).
Record framework release/commit, adapter release, upstream library, model snapshot and device
separately. Python3.11 is validated; the package lower bound is Python3.10.

Use the [validation record](validation.en.md), [Qwen3 recipe](../profiles/qwen3-0.6b-cuda-eager.json),
[historical primitive profile](../profiles/decoder-primitives-0.29.0.json) and observed Linux/Python3.11
constraints. The checker validates consistency, not fresh hardware execution.
The adapter checks installed vLLM metadata before publishing extension replacements, including
when discovered through the frontend for upstream CLI/Python use. Missing metadata or any version
other than 0.29.0 is rejected; source checkouts must install matching distribution metadata. Sampler/AsyncOutput ABIs
are handled separately; unknown signatures are not forced into optimizations. The legacy
FlashAttention5-D cache assumption is incompatible with0.29's4-D layout so the admitted recipe explicitly uses TRITON_ATTN.

Upstream dependencies and the independent oracle use PyTorch2.13; this does not claim a complete
PyTorch2.13 implementation in Jittor. Keep downstream versions equal and use a genuine binary
oracle. Framework/library/model upgrades require host negatives, runtime contracts, generation,
independent parity and real HTTP revalidation. Editing metadata cannot grant new acceptance.

Applications retain upstream `vllm serve` and `LLM.generate()`. Version 0.29.0 has no
`vllm generate`; `run-batch` is not validated here. Historical custom commands remain maintainer
verification tools. Entry-point changes need fresh validation, not inherited wrapper results.
