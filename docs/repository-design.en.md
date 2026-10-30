# Independent adapter repository design: vLLM

[中文](repository-design.md) · [vLLM maintainer entry](integrations/vllm.en.md)

Use one `jittor-torch-adapters` repository, with one maintenance unit per downstream library.
Share public patch/version mechanisms, host tooling and CI; keep per-library profiles, tests
and examples. Initially use one distribution rather than duplicating common infrastructure
across many adapter packages.

```text
jittor-torch-adapters/
├── README.md / README.en.md
├── pyproject.toml                 release/dependency/entrypoint metadata
├── compatibility.json            compatibility and historical evidence index
├── jittor_adapters/
│   ├── _common.py
│   └── vllm/                      installed implementation
├── tests/
│   ├── _support/                  standalone helpers
│   └── vllm/                      host and runtime contracts
├── profiles/vllm/                 pinned scenario metadata
├── examples/
│   ├── vllm/
│   ├── verl/grpo/
│   ├── flash-attention/
│   └── minimax-h3/
├── docs/
│   ├── integrations/vllm.en.md
│   ├── versioning.en.md
│   ├── validation.en.md
│   └── migration.en.md
├── tools/
├── requirements/
├── provenance/
└── .github/workflows/ci.yml
```

Library guides connect standard code/test/document paths. Keeping a maintenance unit in one
repository does not require putting tutorials or fixtures into the installed Python package.
Other adapters retain their inherited nested tests for now, excluded from wheels; later moves
must preserve collection, fixtures, process modes and deterministic inputs.

## vLLM implementation owners

`registration.py` owns plugin registration; `bootstrap.py` owns before-import discovery and
rollback; `backend.py` and `runner_policy.py` select execution policy; `custom_ops.py` and
`aten_ops.py` map private interfaces to public framework capabilities; `layers.py` and
`flash_attn.py` adapt layers/attention; `buffers.py` owns buffer, transfer and sampling lifetimes;
`model_loader.py` connects weights; `__init__.py` is a thin, non-activating export.
General tensor, attention mathematics, device/stream and autograd defects belong in Jittor.
General Torch semantics belong in jittor-torch. Do not duplicate those fixes per library.

## Five independent version coordinates

Record adapter release (`2.0.0.dev1` here), core/frontend release and source baseline,
downstream version/full commit, per-scenario candidate/oracle dependencies and hardware stack,
and model/data/tokenizer revisions and digests. Do not install all libraries into one environment.
Empty locks are missing preparation, not permission to select latest versions.

The compatibility matrix indexes facts; executable guards stay in source. Profiles reference
evidence IDs and state their purpose. Validation rejects profile version/SHA drift from the
matrix. Each integration needs a usage entry, pins, host ownership/error tests, real numerical
and device tests, pinned upstream examples and source-bound results.

vLLM 0.29.0 currently has historical L2 evidence for three primitives only. Full `LLM.generate`,
HTTP serving and performance have not been accepted in this independent repository.

## CI and release

PR CI checks host contracts, version/profile consistency and wheel/sdist boundaries. Actual
CPU/CUDA/NPU integration and end-to-end examples require separate environments and hardware
jobs; hardware runners are not configured by this candidate. Public framework API changes
trigger cross-repository revalidation; downstream version updates belong here.
Wheels carry implementation only; source archives include tests, profiles, examples and docs.
Creating a private GitHub repository does not publish to PyPI or grant stable support status.
