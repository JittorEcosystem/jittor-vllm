# Standalone repository migration boundary

[中文](migration.md) · [Version matrix](versioning.en.md)

This is a local candidate exported from a [fixed Jittor snapshot](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/adapters). The corresponding monorepo files have not been removed. This page defines ownership and removal conditions; it claims neither publication, switched CI nor new hardware acceptance. Extraction provenance is in `provenance/`; historical results retain their measured identity as described in [versioning](versioning.en.md).

## Ownership

| Remains in Jittor core / jittor-torch | Belongs to the independent adapters repository |
|---|---|
| Var/Op, autograd, dtype, storage/alias, placement, native operators, optimizers and communication capabilities | Library-private probes/helpers, import order, source transformations and exact version/hash contracts |
| Generic Torch APIs, independent shim and public module-patch/transaction/runtime-hook mechanisms | `jittor_adapters/` and six `jittor.module_patches` entry points |
| Public nested-tensor, pytree, checkpoint, FSDP and gradient-task APIs with regressions | Adapter host contracts, real downstream cases, library-specific oracles/collectors, demos and tutorials |
| Core CPU/CUDA/ACL/ROCm/Corex operator/device and generic Torch semantic tests | Pinned downstream sources, candidate/oracle environments, installation proof and library nightlies |

Missing framework capability is fixed in core; spelling/signature translation belongs to compat; only library-private details belong to adapters. The new repository must not clone tensor/sharding/optimizer mathematics or mutate `jittor`/`torch` globals to force success. Consume public mechanisms from installed `jittor-torch==2.0.0`. [Original ownership principles](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/compatibility/principles.en.md)

## Layout and import contract

- `jittor_adapters/`: installable implementation. Existing nested `tests/` are original self-contained units; moving them to top-level tests requires fixture-path updates without changing test meaning.
- `tests/`: installation/entrypoint/rollback and library contracts. Monorepo-only helpers must be extracted, locally replaced or made explicit independent development dependencies; never silently import from the old checkout.
- `examples/`: library-specific minimal demos/tutorial entries, excluding downloaded checkpoints, downstream checkouts, JIT caches and raw numerical artifacts. Generic `import torch` tutorials remain with jittor-torch.
- `tools/`: maintained installation proof, numerical comparison, collectors and runners. Library-specific scripts may converge here; execution must not depend on the original `agent/skills/...` tree.
- `docs/` and `compatibility.json`: version, evidence and usage boundaries. Link historical reports at fixed commits instead of copying their history.

Import names and the entry-point group stay unchanged. Compat discovers installed plugins; absent libraries must not appear applied. Actual version/hash mismatches fail explicitly. `JITTOR_COMPAT_SOURCE` in host tests may point to separately installed compat sources; it is not a requirement for a user to possess the monorepo. Real training uses the actual core/frontend, never a host-test stub.

## Monorepo removal and rewiring checklist

This is a handover list. **No monorepo deletion has been performed in this extraction.** Remove an owner only after the standalone equivalent exists, consumers are rewired and relevant validation passes.

| Monorepo location | Action |
|---|---|
| `adapters/` | Remove after this repository owns the complete package, tests and documentation; the monorepo stops distributing adapter source. |
| `compat/tests/torch/test_ecosystem_*.py` and `_ecosystem_*` | Move library builders, harnesses, runners and multistage training. Split by actual dependency; preserve necessary generic process-mode, device-selection and result-parsing coverage. Never delete by glob alone. |
| `compat/tests/torch/test_torchmetrics_compat.py`, `test_tensordict_compat.py` | Move real third-party integration; keep independent generic nested/storage regressions in compat. |
| `compat/tests/torch/test_deepspeed_public_dependencies.py` | Public Torch semantics remain in compat; DeepSpeed installation/version/Engine paths move. A filename is not a deletion criterion. |
| Existing `tools/run_{accelerate,diffusers,metric_td,openmmlab,peft,transformers}_gate.py`, `tools/provision_ecosystem_nightly.py` | Move library entry points and profiles with their gates; preserve installation closure/source identity instead of replacing with bare pytest. |
| `agent/skills/torch-compat-repo-runbook/scripts/` and FlashAttention/TRELLIS/Omni collectors | Move maintained library-gate dependencies to standalone tools; link or retire old library skills. Generic core-verification skills remain. |
| Downstream/scorecard/registry/installed-source/nightly tests within `tests/tools/test_*` | Move with their owners and fix static-load paths. Other core build/release/tool tests remain. |
| `noxfile.py` `ecosystem*` sessions, `.github/workflows/ecosystem.yml` | Recreate library nightlies here; remove monorepo-local adapter installs/matrices. Necessary plugin-protocol smoke uses an independent distribution or fixtures. |
| `examples/notebooks/torch_ecosystem.md` and library-specific demo sections | Move library examples; keep generic `torch_compat.md` / `torch_compat_migration.md` tutorials and link across repositories. |
| Monorepo `pyproject.toml`, MANIFEST, layout gates, test selectors and documentation indexes | Update assumptions about `adapters/` and migrated paths; regenerate source manifests and verify wheel/sdist boundaries. Do not remove structural checks to hide missing implementations. |

A shared harness can serve libraries both with and without adapters. Moving downstream integration does not require inventing an adapter for every library; cases using ordinary Torch APIs, such as Diffusers/PEFT, should continue without extra patches.

## Completion criteria

1. Build wheel and sdist in a clean directory without the Jittor monorepo; inspect members and exclude tests/fixtures/raw artifacts from the runtime wheel.
2. With independently installed core/frontend, validate entry-point discovery, missing/unknown-version/hash rejection, import timing and rollback. Fixture passes remain host evidence only.
3. Bind real library gates to standalone commit/wheel and core/frontend identities. Run an independent CPU oracle, then each claimed accelerator; preserve complete gradients, budgets, multistep trajectories and zero-fallback evidence.
4. Demos state dependency pins, resource needs and model downloads. Tutorials never relabel a tiny component as full training or serving.
5. Core/compat gates remain valid after adapter-source removal; standalone library nightlies finish completely. Record each repository's measured revision without relabeling old results.
6. Finalize remote location/release version before changing public install instructions, publishing or removing monorepo source. Local extraction is not publication.
