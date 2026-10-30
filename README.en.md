# Jittor Torch Adapters

English | [中文](README.md)

[Repository design (vLLM example)](docs/repository-design.en.md) · [Private GitHub repository](https://github.com/uyzhang/jittor-torch-adapters)
Independently maintained, version-specific downstream adapters, companion tests and examples.
The package connects to installed `jittor-torch` through `jittor.module_patches` entry points;
it does not require an adjacent Jittor checkout.

**Status: independent extraction candidate `2.0.0.dev1`, unpublished.** The implementation was extracted
from Jittor commit `2772b88f5a40cf0130e89d8256556ed2893d4d68`. The
[extraction manifest](provenance/extraction.json) records every original path and digest.
The source monorepo has not yet removed its copies; see the [migration boundary](docs/migration.en.md).

## Ownership

This repository owns library-specific Transformers, TorchMetrics, TensorDict, VERL, vLLM and
DeepSpeed integration, companion tests, examples, version matrices and acceptance records.
Jittor owns tensor/operator/autograd/device/compiler/executor capabilities. `jittor.compat.torch`
owns general Torch semantics and public extension mechanisms. Upstream libraries own their
models, algorithms and trainers; examples should pin and use upstream entry points.

Activation has before-import discovery and after-import module patches. Both use public
transaction and runtime ownership mechanisms; cleanup preserves foreign replacements and
reports ownership conflicts.

## Versions and installation

Adapter release, Jittor/frontend release, downstream version, source SHA and device acceptance
are separate fields. Passing a version guard does not establish whole-library support;
component parity does not establish end-to-end training.

- [Version policy and matrix](docs/versioning.en.md)
- [Machine-readable matrix](compatibility.json)
- [Examples](examples/index.en.md), including pinned [VERL GRPO](examples/verl/grpo/README.en.md)

Prepare matching `jittor==2.0.0` and `jittor-torch==2.0.0` artifacts in an isolated environment:

```bash
python -m pip install .
```

Downstream dependencies belong to individual integration/example environments. Do not install
all libraries into one environment or let a dependency resolver replace the independent oracle.
The inherited package runtime declaration remains Python >=3.7; extraction tooling and host
contracts are checked on Python 3.11, with no new Python or device support claim.

## Tests and distribution

Host contracts, real-library/device numerical integration and complete training examples are
separate validation levels. Host success is not CUDA/NPU or GRPO acceptance.
Host tests locate public mechanism sources from installed `jittor-torch` distribution metadata,
without importing the Jittor core. Developers may explicitly set `JITTOR_COMPAT_SOURCE`; tests
must not guess a sibling checkout. See `tools/run_host_tests.py --help` for the selected scope.

```bash
python -m pip install -r requirements/host-test.txt
python tools/run_host_tests.py
python tools/check_compatibility.py
python -m pip install -r requirements/build.txt
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Set `ARTIFACT_DIR` outside the checkout. Wheels contain adapter implementation only. Source
archives retain tests, fixtures, examples and provenance. Transitional build/host CI builds the
frontend dependency from an exact Jittor commit; this is not published-release integration proof.

Jittor end-to-end VERL GRPO remains unverified. Its guide distinguishes the official PyTorch
recipe from the candidate adapter route. Historical component tests do not validate Ray,
rollout, FSDP or full GRPO training.

## Maintenance

Adapters must target downstream private details, use public extension interfaces, and reject
unknown versions or changed source guards. Examples record upstream version/SHA, model/data
sources, environment, devices, commands and acceptance boundaries. General framework defects
belong upstream in Jittor. [Validation](docs/validation.en.md) records actual extraction checks
and untested scope. Logs, models and caches stay outside the repository.
See [LICENSE.txt](LICENSE.txt); original copyright and extraction provenance are retained.
