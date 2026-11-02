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

The support table summarizes official unit tests as one item alongside individual runnable examples; module and node details remain in test records. Documentation, configuration files and model registry declarations remain reference material, not support rows. Static entry detection is not execution evidence; host tooling tests stay in the acceptance summary. The catalog can retain maintenance metadata without publishing it as capabilities.
