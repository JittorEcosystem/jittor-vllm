# Jittor vLLM Adapters

[中文](README.md) · [Repository design](docs/repository-design.en.md)

**One downstream project per repository.** This private repository contains only vLLM adapter
implementation, companion tests, profiles and examples. VERL, Transformers and other integrations
belong to their own repositories and are not distributed here.

- Repository: <https://github.com/uyzhang/jittor-vllm-adapters>
- Distribution: `jittor-vllm-adapters==2.0.0.dev1`, unreleased.
- Import: `jittor_vllm_adapters`, disjoint from other adapter packages.
- Plugin: `jittor_vllm` → `jittor_vllm_adapters:register` in `jittor.module_patches`.
- Dependency: `jittor-torch==2.0.0`; general framework/Torch semantics remain upstream.

before-import discovery and after-import patches use public transaction/ownership mechanisms.
Importing the package does not activate vLLM. Numerical implementations are unchanged; see
[provenance](provenance/extraction.json).

```text
jittor_vllm_adapters/   vLLM implementation
tests/                host/runtime contracts, fixtures, standalone helpers
profiles/             pinned version/SHA and scenario evidence
examples/             usage and acceptance boundaries
docs/                 design, versions, validation and migration
tools/                test, metadata and artifact checks
requirements/         development tooling
.github/workflows/     independent CI
```

Prepare matching Jittor/frontend artifacts in an isolated environment, then `python -m pip install .`.
Base installation does not install vLLM or real PyTorch. Pin downstream dependencies per scenario.
[Version policy](docs/versioning.en.md) and the [matrix](compatibility.json) distinguish guards,
historical evidence and standalone acceptance. vLLM 0.29.0 has historical CPU/CUDA L2 evidence
for three primitives only; this repository has not accepted a complete engine or serving setup.

```bash
# Python 3.11 tooling and host contracts.
python -m pip install -r requirements/host-test.txt -r requirements/build.txt
python tools/run_host_tests.py
python tools/check_compatibility.py --profile profiles/decoder-primitives-0.29.0.json
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Keep artifacts outside the checkout. Host tests locate installed frontend mechanism files without
JIT; explicit `JITTOR_COMPAT_SOURCE` is supported, with no guessed sibling checkout. Runtime/device
cases remain separate. Wheels contain implementation only; source archives retain tests/profiles/docs.

[Examples](examples/README.en.md) · [Validation](docs/validation.en.md) · [Migration](docs/migration.en.md)

[Apache-2.0](LICENSE.txt). Private GitHub hosting is separate from a PyPI release.
