# vLLM adapter repository rules

- This repository owns vLLM-specific integration only. Other downstream libraries have separate repositories and disjoint Python namespaces.
- General tensor/device/math fixes belong in Jittor; general Torch semantics and public plugin mechanisms belong in jittor-compat.
- Read compatibility.json and docs/development.md before editing. Version guard acceptance, test collection and current device validation are distinct.
- Preserve negative source/version and transaction/ownership tests. Use public framework interfaces and avoid mutations of framework namespaces.
- Run host contracts and metadata/artifact checks for relevant edits. Numerical/device validation is separate and requires real execution on the claimed device.
- Wheels contain only jittor_vllm implementation; sdist retains tests/support/examples/docs. Raw logs, caches and models stay outside the checkout.
- Keep Chinese and English user docs paired. Preserve source identities and original licenses. Stage only task files and use concise English commits.
- Do not publish or push unless requested. Never store credentials in source, logs or remote URLs.

- Support/validation template: read `support/README.md#validation-template`. `docs/support*.md` and `docs/validation*.md` are generated together by `tools/support_matrix.py`; do not hand-edit or append narratives. Task names belong only in `support/tasks.json`, evidence in existing scope/results. Preserve stable task anchors; no dated reports or invented coverage. Run the generator check and its host regression tests after changes.

- `support/tasks.json` key order is the reviewed implementation priority. Keep unit tests first; generate both support and validation pages in that order. Place new tasks explicitly, never alphabetize names or sort by current support status. Preserve task identities, source coverage and evidence when reordering.

- This accelerator-first integration exposes CUDA, ROCm and Ascend in the support matrix. Retain CPU tests, runner support, evidence validation and existing CPU records. Public display devices are separate from evidence devices. Target-accelerator acceptance does not require CPU acceptance of every example; same-device independent comparison and zero-fallback requirements remain.
- Omit empty CPU placeholders in task validation tables; render CPU configurations and results whenever recorded, and validate all CPU evidence even though the public matrix omits CPU.

- Audit every runnable pinned example by semantic workflow, including nested directories and root scripts. `tools/example_tasks.py` owns exact source membership; new sources require classification. Group model/device/launcher variants of one task; split independent algorithms or workflows. Use real directory links, or a real representative file when upstream is flat. Preserve per-source evidence; reject cases spanning different tasks.
