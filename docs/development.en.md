# Development and maintenance

[中文](development.md) · [Documentation](index.en.md)

## Code ownership

Each downstream library has an independently released adapter. General operators, storage and devices belong in Jittor; public Torch APIs and semantics belong in compat. This repository owns vLLM-specific integration.

`jittor.module_patches` supplies before-import / after-import registration through public ownership/rollback transactions. `vllm.general_plugins` supplies worker runtime checks. Do not mutate framework namespaces to simulate support.

## Using this repository as a template

Reuse directory responsibilities, test layers, support schemas and checks, not this repository's support claims, model results or source hashes. Replace package names, entry points and pinned upstream versions, then earn support through independent tests. One-off extraction records, historical profiles and dated report trees are unnecessary; use Git, issues and PRs for history.

| Content | Maintained location |
|---|---|
| Installation versions and source constraints | `pyproject.toml`, `compatibility.json` (checked by CI) |
| Original upstream files and identity | `upstream/vllm/`, `upstream/lock.json` |
| Discovered capabilities | `upstream/catalog.json` |
| Feature × hardware claims | `support/scope.json` |
| Current accepted nodes and versions | `support/results.json` |
| Readable support table | Generated `docs/support.md` / `support.en.md` |
| Logs, caches, models and benchmark output | External run directories |

JSON is tool input, not a user tutorial. See the [support guide](../support/README.en.md). docs contains documentation only.

## Updating

1. Synchronize the remote while preserving local work and record the baseline.
2. Pin the upstream version/commit. Preserve original assertions, fixtures and licenses when refreshing the snapshot; verify per-file hashes.
3. Reproduce minimally and fix the responsible repository. Separate caches across backends and serialize initial JIT compilation.
4. Run real tests on the target chip with an independent native reference. Missing hardware means unverified; CPU fallback cannot grant accelerator support.
5. Update current results and matching backend claims with hardware, versions and nodes. Never extend old evidence to other devices.
6. Run the checks below and commit; Git retains historical results.

```bash
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/check_compatibility.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Wheels contain runtime implementation only; sdists retain tests, documentation and support configuration. Adding a backend requires evidence schemas, tables, execution probes and negative tests, not just a support label.

The support table summarizes official unit tests as one item alongside individual runnable examples; module and node details remain in test records. Documentation, configuration files and model registry declarations remain reference material, not support rows. Static entry detection is not execution evidence; host tooling tests stay in the acceptance summary. The catalog can retain maintenance metadata without publishing it as capabilities.
