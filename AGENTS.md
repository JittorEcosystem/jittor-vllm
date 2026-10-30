# vLLM adapter repository rules

- This repository owns vLLM-specific integration only. Other downstream libraries have separate repositories and disjoint Python namespaces.
- General tensor/device/math fixes belong in Jittor; general Torch semantics and public plugin mechanisms belong in jittor-torch.
- Read compatibility.json and docs/versioning.md before editing. Version guard acceptance, historical evidence and current device validation are distinct.
- Preserve negative source/version and transaction/ownership tests. Use public framework interfaces and avoid mutations of framework namespaces.
- Run host contracts and metadata/artifact checks for relevant edits. Numerical/device validation is separate and requires real execution on the claimed device.
- Wheels contain only jittor_vllm_adapters implementation; sdist retains tests/profiles/examples/docs. Raw logs, caches and models stay outside the checkout.
- Keep Chinese and English user docs paired. Preserve provenance and original licenses. Stage only task files and use concise English commits.
- Do not publish or push unless requested. Never store credentials in source, logs or remote URLs.
