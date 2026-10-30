# Adapter repository rules

- Keep downstream private integrations here; general tensor/device/math belongs in Jittor and general Torch semantics in jittor-torch.
- Read compatibility.json and the relevant version policy/example before editing. Package version, accepted library version, source fingerprint and device evidence are distinct.
- Reproduce before fixing. Preserve negative version/source tests and transaction ownership. Do not mutate framework namespaces or import private framework implementations.
- Host contracts use installed frontend mechanism files without initializing the native runtime. Tensor/device and full-training acceptance are separate suites; excluded or missing prerequisites are never reported as passed.
- Keep tests with their maintained integration unit or tests/; exclude all tests/conftest from wheels. Source archives retain tests and examples.
- Each example records upstream commit, dependency profile, model/data identity, hardware, commands and actual acceptance. Cite pinned official recipes; do not claim a prepared guide has run.
- Chinese and English user docs are paired. Preserve original source licenses/provenance. Store raw logs, caches, models and build artifacts outside this checkout.
- Run the host suite and artifact audit for relevant changes. First JIT compilation is serial; numerical runs use isolated caches and an independent oracle on the claimed device.
- Stage only task files. Use concise English commits. Do not publish or push unless requested.
