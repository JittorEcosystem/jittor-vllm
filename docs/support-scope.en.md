# Support scope and continuing acceptance

[中文](support-scope.md) · [Official index](upstream-guide.en.md)

The upstream snapshot and discovery inventory do not automatically grant support. [85 official cases have now been accepted](official-tests-2026-11-02.en.md); the full upstream suite has not run. Existing bounded CUDA inference/service evidence retains the original baseline in the [validation record](validation.en.md).

## Ownership

- `upstream/vllm/`: complete pinned tests including fixtures, requirements, examples, feature/getting-started docs, original pytest configuration, license and model registry source. Assertions, Apache-2.0 license and original copyright notices are preserved. This is not a complete installable vLLM checkout; install the matching runtime separately.
- `upstream/lock.json`: version, commit, downloaded archive hash and per-file SHA256. The archive comes from official codeload; its recorded hash supports later verification, not independent signature authentication.
- `upstream/catalog.json`: generated feature documents, examples, test files and static model declarations. Files are not parametrized pytest nodes. Model dictionaries overlap and do not enumerate dynamic plugins.
- `support/scope.json`: manually maintained acceptance scenarios. All official feature documents and selected basic usage scenarios remain unverified discovery entries. Accepted bounded test scenarios are recorded separately; unlisted catalog entries remain unverified.
- `support/case.template.json`: copy to add a scenario. One feature can have multiple device/model/precision scenarios; a single boolean is insufficient.

## Discovering capabilities

Start with the [official feature index](upstream-guide.en.md), then inspect examples, tests, model registries, CLI/API parameters and release notes. Count the four inventory axes separately, never as one support percentage. Parameters, environment variables, dynamic registrations and feature interactions still require review; the tool does not claim exhaustive feature enumeration.

Prioritize installation, offline generation, serving, streaming/concurrency, sampling, KV cache, common precisions, long context, multiple devices, quantization, LoRA, MoE, multimodal inputs and recovery. Split actual boundaries: TP/PP/DP are separate scenarios, as are individual quantization formats and kernels.

## Completing the template

Record a stable ID, catalog references, framework/adapter/upstream commits, environment (Python, dependencies, hardware, driver), model revision, parameters, executable test nodes, independent oracle, tolerances, device execution evidence, performance and limitations. Link reports and hashes of external artifacts; do not commit raw logs or models.

States: `unverified`, `supported` (within stated conditions), `partial`, `unsupported` (confirmed), `blocked` (environment), and `not_applicable` (explained). Supported/partial entries require tests, environment and evidence. JSON validation only verifies record structure; evidence still requires review and actual execution. Old evidence never automatically applies to new versions.

Unverified is not unsupported, and skip is not pass. Reports should distinguish collection errors, passes, failures, skips, xfails and deselected cases with reasons, retaining parametrized node inventories. New discovery entries default to unverified.

## Execution and updates

```bash
python tools/upstream_inventory.py
# In an isolated environment with matching vLLM and test dependencies:
python tools/run_upstream_tests.py --backend jittor --device cuda -- tests/<path>/test_<name>.py --collect-only -q
python tools/run_upstream_tests.py --backend jittor --device cuda -- tests/<path>/test_<name>.py -q
```

Replace placeholders with actual test paths. The runner uses upstream configuration/conftest and returns the original pytest status. It does not install dependencies, activate a backend or award support. Collection imports real dependencies; failures must remain visible. This is not a complete dual-environment oracle or device certification system. Prepare native PyTorch and Jittor environments separately and activate the shim per our installation guide. Audit reference models in upstream tests so the shim cannot replace both sides; split reference execution into another process when necessary.

Do not blindly install all upstream requirements into the candidate environment: they may override frontend dependencies. Some tests need tools/resources from a full upstream checkout; run those from an external checkout at the pinned commit and record the dependency/execution boundary. Do not remove assertions or count blocked tests as passes.

Before upgrades, synchronize the remote while preserving local work. On a separate branch, review version guards and changes, explicitly replace the old snapshot, and run `tools/upstream_inventory.py --archive <archive.tar.gz>` on the new official commit archive. The importer refuses to overwrite a snapshot. Regenerate discovery while retaining manual scope, review stale references/evidence, and rerun affected tests. The snapshot, templates and all fixtures ship in the sdist, never the wheel. CI checks original bytes, inventory consistency and scope records, not GPU acceptance.

Link official tutorials at the pinned commit and retain their business code. Use our installation instructions. Record model substitutions, precision restrictions, disabled functionality and default parameter changes as scenario differences. Only actually executed original examples may be marked passed.

## Refresh the visible matrix

Run `python tools/support_matrix.py --update` after editing support records or changing the catalog. It adds missing feature-document candidates without overwriting existing evidence or removing old cases. Review stale references explicitly. Run without `--update` to check consistency in CI. See the [matrix](support-matrix.en.md).

The runner requires `--backend jittor|torch` and `--device cpu|cuda`, verifies Tensor ownership and executes a device probe in the pytest process. Jittor mode forbids backend fallback and checks counter changes. `--evidence <new-external-file.json>` records collected nodes, phase outcomes and collection errors; existing files are rejected. Same-process references are not automatically independent PyTorch oracles.
