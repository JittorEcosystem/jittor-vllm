# Support records for maintenance tools

[中文](README.md) · [Readable support table](../docs/support.en.md)

Users need not edit JSON. This directory stores current state; Git retains previous versions.

| File | Purpose | Updating |
|---|---|---|
| `scope.json` | Which assertions passed for each scenario/chip? | Record status, hardware and run_id per backend |
| `results.json` | Which actual execution supports the claim? | Update versions, nodes, outcomes and external artifact hashes after testing |
| `case.template.json` | Which fields does a new scenario require? | Copy into scope and add conditions/evidence |
| `upstream-suites.json` | Which official nodes do common commands select? | Update selections without automatically granting support |

`catalog_refs` links upstream discovery entries; `test_nodes` lists exact pytest nodes. `backends` separates CPU, CUDA, ROCm and Ascend. Accepted claims require concrete hardware and a matching result run_id. Versions, nodes and hardware must agree; CI rejects copying evidence across platforms.

`results.json` stores executed groups in `runs`, and installation versions/source commits/hashes in `installation`. `raw_artifact`/`raw_sha256` identify external raw evidence. It is not a benchmark configuration and does not execute tests.

After edits, run `python tools/support_matrix.py --update` and `python tools/upstream_inventory.py`. Split scenarios by chip/model/precision as needed; unlisted combinations remain unverified.

`installation.component_versions` records tested versions by component role: `core`, `compat`, and `integration`. These keys are roles, not pip distribution names. `component_sources` records source provenance; `versions` records third-party dependency versions. Claims remain tied to measured commits rather than automatically following current installation versions.

The support table summarizes official unit tests as one item alongside example task directories; module and node details remain in test records. Documentation, configuration files and model registry declarations remain reference material, not support rows. Static entry detection is not execution evidence; host tooling tests stay in the acceptance summary. The catalog can retain maintenance metadata without publishing it as capabilities.

<a id="validation-template"></a>

## Validation template contract

`tasks.json` contains only concise Chinese/English task names (80 characters maximum); keys must exactly match discovered task groups. Statuses never belong here.

The existing `scope.json` and `results.json` are the single source for both generated support and validation pages. A task has one stable anchor, one device summary table, and configuration details only when execution evidence exists. Unverified tasks have no invented selections or results.

| Record | Required content |
|---|---|
| Selected scope | `official_examples` / `test_nodes`; only the representative configurations actually chosen |
| Configuration | `models`, `parameters`: checkpoint identity, dtype, input size and relevant options |
| Comparison | `oracle`, `tolerances`, `device_execution`: independent reference, expected acceptance level, error bounds and actual placement |
| Evidence | Matching backend `run_id`, hardware and source commits; original result and external artifact digest |
| Remaining scope | `limitations`: only concrete uncovered configurations or observed restrictions, no repeated generic disclaimers |

A proposed selection is not a pass. Promote a chip cell only after its evidence passes the existing source/device/node checks. Partial verification means measured coverage of selected configurations, not every script or a higher acceptance level. Do not invent a full-task status from one model.

Run `python tools/support_matrix.py --update` to update **both** bilingual documents, then run it without `--update` to check consistency. CI also checks task-name coverage, stable links and evidence boundaries. Do not hand-edit generated pages, add ad hoc columns, dates, diary sections or separate reports. To reuse this template in another repository, replace its task discovery/names and real evidence; never copy vLLM's claims.

To register a planned representative configuration, fill `backends.<device>.selection` with exactly `reason`, `target_level` (Host or L1–L4), `command` and `reference_command`; leave its status unverified until execution. Keep script/test selection in `official_examples` / `test_nodes`, model/checkpoint in `models`, and dtype/input in `parameters.dtype` / `parameters.input`. Planned and blocked records appear without granting passes. New example pass records require these fields and matching execution evidence. Use `limitations` for actual failures or uncovered variants, including a reason for not-applicable records. Mixed negative/unverified variants do not make a whole task unsupported.

Reader-facing evidence links must target the generated execution summaries in `docs/validation.en.md`, not JSON files. Keep machine-record and raw-artifact references in this maintenance guide. Summaries must read counts, versions and source identities from the same recorded execution data.

Keep the support page as a concise index: one short status explanation, links to validation/testing, and the matrix. Execution statistics belong in validation; acceptance criteria and reproduction belong in testing. Do not reintroduce those sections above the matrix.
