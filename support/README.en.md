# Support records for maintenance tools

[中文](README.md) · [Readable support table](../docs/support.en.md)

Users need not edit JSON. This directory stores current state; Git retains previous versions.

| File | Purpose | Updating |
|---|---|---|
| `scope.json` | Which assertions passed for each scenario/chip? | Record status, hardware and run_id per backend |
| `results.json` | Which actual execution supports the claim? | Update versions, nodes, outcomes and external artifact hashes after testing |
| `case.template.json` | Which fields does a new scenario require? | Copy into scope and add conditions/evidence |
| `upstream-suites.json` | Which official nodes do common commands select? | Update selected nodes |

`catalog_refs` links upstream discovery entries; `test_nodes` lists exact pytest nodes, while `official_examples` lists actually executed official scripts or documented workflows. Validate each against original-source evidence; never invent pytest nodes. `backends` separates CPU, CUDA, ROCm and Ascend. Accepted claims require concrete hardware and a matching result run_id. CI checks that versions, nodes and hardware match the results.

`results.json` stores executed groups in `runs`, and installation versions/source commits/hashes in `installation`. `raw_artifact`/`raw_sha256` identify external raw evidence.

After upgrading the core or adapter installation constraints, do not carry an old PASS into the new version. Reset affected backends to `unverified`, preserve the original claim in `previous_baseline`, and keep original runs, source identities and certificates unchanged. Reruns receive new records. `baseline_transition.historical_run_ids` marks historical executions: documentation retains their original counts without granting current support.

Integration-repository tests explicitly record `test_repository`, `source_adapter_commit` and `test_source_sha256`. Tools verify the actual test bytes and link to the integration repository. These runs cannot masquerade as original upstream tests or example execution. The current graph check uses an independent native process and frozen elementwise tolerances; descriptive error metrics supplement that gate. Source certificates still bind runtime code and installation constraints; no relaxed validation transfers old acceptance.

For descriptive L2, `backends.<device>.l2_audit.status` is `not_evaluated`, `not_applicable` with a reason, or `descriptive_complete`. The last state applies only to the stated outputs, positions, and configuration. Its `results.runs[run_id].l2_audit` must include an independent Native run ID, matching configuration identity, raw-artifact hash, Max/Mean/P99/RMSE and relative error per output, discrete and nonfinite results, fallback, and exit code. Preserve uncollected outputs and positions in `scope`/`limitations`; a partial L2 audit cannot certify the whole task.

After edits, run `python tools/support_matrix.py --update` and `python tools/upstream_inventory.py`. Split scenarios by chip/model/precision as needed; unlisted combinations remain unverified.

`installation.component_versions` records tested versions by component role: `core`, `compat`, and `integration`.  `component_sources` records source provenance; `versions` records third-party dependency versions. Claims remain tied to measured commits.

The support table groups unit tests and example tasks. Configuration details and device evidence are in the validation records.

<a id="validation-template"></a>

Source-equivalent reuse preserves every run's actual commit. `source_equivalence` retains historical equality proofs; `adapter_source_validation` records complete implementation, dependency and upstream-lock content manifests for each version and rechecks the current source. Different certificates are never called tree-equivalent. Reusing evidence across changed source requires an explicit per-case exact delta, impact rationale, bounded scope and real current-version regression run IDs. `cuda-fp32` accepts only FP32 CUDA regressions. `cuda-recorded-dtype` must explicitly name `float16` or `bfloat16`, with exactly the same dtype in the recorded case and the real current-source regression. Both require CUDA, TP1, TRITON_ATTN, zero fallback, successful exit and the exact reviewed source delta; cross-dtype extrapolation is rejected. Unchanged API contracts remain separately reviewed. Unknown commits, unreviewed cases, wrong dtype, failed regressions, changed manifests and run/case source mismatches are rejected. Historical runs are never relabeled as new executions. An old successful configuration whose affected path has not been regressed may retain its original evidence with `historical-only`; it must remain `partial` with `coverage_complete=false`, cannot contribute a current-version whole-task PASS, and still requires valid source manifests and current-regression identities.

## Validation template contract

`tasks.json` contains only concise Chinese/English task names (80 characters maximum); keys must exactly match discovered task groups. Maintain statuses in scope.

The existing `scope.json` and `results.json` are the single source for both generated support and validation pages. A task has one stable anchor, one device summary table, and configuration details only when execution evidence exists.

| Record | Required content |
|---|---|
| Selected scope | `official_examples` / `test_nodes`; only the representative configurations actually chosen |
| Configuration | `models`, `parameters`: checkpoint identity, dtype, input size and relevant options |
| Comparison | `oracle`, `tolerances`, `device_execution`: independent reference, expected acceptance level, descriptive error statistics (quantitative tolerances require maintainer approval) and actual placement |
| Evidence | Matching backend `run_id`, hardware and source commits; original result and external artifact digest |
| Remaining scope | `limitations`: only concrete uncovered configurations or observed restrictions, no repeated generic disclaimers |

Update chip statuses after execution evidence passes source, device and node checks. Partial verification identifies measured coverage of selected configurations; their records specify the scope and acceptance level.

Run `python tools/support_matrix.py --update` to update **both** bilingual documents, then run it without `--update` to check consistency. CI also checks task-name coverage, stable links and evidence boundaries. Do not hand-edit generated pages, add ad hoc columns, dates, diary sections or separate reports. To reuse this template in another repository, replace its task discovery/names and real evidence; never copy vLLM's claims.

To register a planned representative configuration, fill `backends.<device>.selection` with exactly `reason`, `target_level` (Host or L1–L4), `command` and `reference_command`; leave its status unverified until execution. Keep script/test selection in `official_examples` / `test_nodes`, model/checkpoint in `models`, and dtype/input in `parameters.dtype` / `parameters.input`. New example pass records require these fields and matching execution evidence. Use `limitations` for actual failures or uncovered variants, including a reason for not-applicable records.

Reader-facing evidence links must target the generated execution summaries in `docs/validation.en.md`. Keep machine-record and raw-artifact references in this maintenance guide. Summaries must read counts, versions and source identities from the same recorded execution data.

Keep the support page as a concise index: one short status explanation, links to validation/testing, and the matrix. Execution statistics belong in validation; acceptance criteria and reproduction belong in testing.

Task order follows the key order in `tasks.json`: unit tests always come first, then core offline generation and serving, common capabilities, scaling and specialized integrations. Both languages and both generated pages use this order. New tasks require an explicit priority position; do not alphabetize the mapping or sort by validation status. Priority is a maintenance recommendation and can be reviewed as user needs change.

The public matrix uses three accelerator columns (CUDA, ROCm, Ascend). Keep CPU in the evidence schema, validation ledger and internal regression tools. `SUPPORT_DEVICES` controls presentation independently of the full evidence device set. Accelerator example acceptance does not require prior CPU acceptance of every example.

Task boundaries follow actual workflows: separate independent algorithms, purposes and sub-scenarios; group model, device and online/offline variants of one task. Link the real scenario directory when available, or a real representative file for flat upstream layouts. `tools/example_tasks.py` assigns each runnable example to one task; new scripts require classification rather than inheriting a parent directory. Internal checks and helpers do not become standalone user tasks.

Discovery covers both scripts and workflows supplied only as instructions/configuration, such as Batch files, Helm and monitoring deployment. Documented workflows are explicitly marked without inventing a Python entry point; their statuses still follow actual acceptance evidence.
