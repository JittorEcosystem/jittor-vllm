# NPU Agent B executors and handoff

[中文](README.md) · [Handoff](HANDOFF.en.md) · [Manual](MANUAL_RUN.en.md)

This directory preserves the actual server-side B1/B2 sources. It does not modify Adapter product code, Framework dependencies, or public support records. The repository base is remote main `711d73060e2bfe02f853f871fea2cb3dc3aba63f`. **The product code on this branch is not the historical NPU candidate and must not replace frozen installations.**

`snapshots/` contains byte-identical source copies of the fixed-121 B1 runtime and helper tools, Native v6 and its unapproved v7 grammar receiver, an unapproved refill draft, the Group55 build stage, the executed Group4 build stage, and its pending zero-build continuation. `CODE_SOURCE_MANIFEST.json` records original paths, SHA256 and validation scope. A separate manual `basic_batch.py` change was uncommitted and remains unaccepted.

Original configurations, SQLite databases, logs, models, Core binaries, stamps, distributions and authorization receipts remain on the server. No reusable execution grant is included. Snapshots retain absolute paths and strict identities; **this is not a portable ready-to-run installation**. Do not bypass the original entry points or rewrite stamps to relocate artifacts.

Host verification, with no archived module imports or device operations:

```bash
python3 tools/npu_agent_b_handoff/verify_archive.py
# Compare original files only on the original server:
python3 tools/npu_agent_b_handoff/verify_archive.py --check-server-sources
```

`SERVER_ARTIFACTS.json` indexes evidence; `STATUS_SNAPSHOT.json` records handoff status. `B1_CONFIG_STRUCTURE.json` is deliberately not an executable configuration.

Actual results: one B1 controller completed five automatic batches, 121 SCREENING results including 119 new selectors, zero new formal PASS. Group4 has a qualified new Core but no HTTP execution. Group55 has an incomplete Core build. Formal Support remains 11/69; official NPU results remain 456 selectors, 433 PASS and 23 FAIL. No cross-IDE persistent service is installed.
