# vLLM split validation

[中文](validation.md)

2026-10-30; source Jittor `2772b88f5a40cf0130e89d8256556ed2893d4d68` and extraction candidate
`59f853b756a6ea5362b3c02027f02315b5da8250`. Python 3.11 tooling; final counts are recorded below.
Changes affect ownership/imports/test selection, not adapter mathematics. Host tests consume
installed frontend mechanisms without monorepo PYTHONPATH or JIT; runtime cases are explicitly
excluded. Version/profile consistency, artifact boundaries and preservation of original vLLM tests
are checked. Full engine, CUDA/NPU numerical/performance acceptance is not renewed by this work.

Result: **101 host passed, 18 deselected**; 13 runtime files excluded before import. All 134 original vLLM test functions remain; all 11 runtime Python files are byte-identical to the previous layout. Other projects are out of this repository scope; do not compare this total directly with the former aggregate 442.

Packaging: the wheel contains exactly 11 vLLM Python sources, no other adapter namespaces or tests/conftest. Isolated installation verifies a single jittor_vllm entry point and no native bootstrap on import. Relocated sdist host validation also passes 101 cases with 18 deselected.
