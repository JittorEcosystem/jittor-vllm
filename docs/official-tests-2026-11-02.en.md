# Official vLLM tests: first bounded acceptance

[中文](official-tests-2026-11-02.md) · [Per-node evidence](official-tests-2026-11-02.json) · [Support matrix](support-matrix.en.md)

- Status: bounded pass, not whole-library support.
- Date: 2026-11-02; owner: Jittor maintainers.
- vLLM: 0.29.0 at `98dff2a81d747d1dba01a47f939f48c3526d4206`.
- Core/frontend: 2.0.2, installed source `10eee84f7f7ab6af26f0e96415297dc40ed3ab9e`.
- Adapter: 2.0.0.dev4; runtime/runner baseline `ee603d7`. Full commit, source and artifact hashes are in the machine record.
- Review when framework, frontend, adapter, upstream, dependencies, hardware, tests or evidence collection changes.

## Executed scope

| Official tests | Cases | Accepted scope |
|---|---:|---|
| `tests/test_sampling_params.py` | 11 | Parameter validation, not complete generation |
| `tests/test_outputs.py` | 1 | Forward-compatible output fields |
| `tests/test_logprobs.py` | 7 | Logprob data structures |
| `tests/v1/sample/test_trace_replay_params.py` | 12 | Trace parameters, cloning and invalid inputs |
| `tests/test_request_input_bounds.py` | 24 | Request input bounds |
| `tests/test_scalartype.py` | 12 | Scalar min/max metadata |
| `tests/test_attention_backend_registry.py` | 4 | Registration, not attention execution |
| `tests/v1/test_outputs.py` | 13 | Output conversion, logprob slicing and sampling masks |
| `test_batched_count_greater_than_correctness` | 1 | Real CUDA comparison counts, expected `[2, 2]` |

Jittor and an independent native PyTorch environment each passed **85/85 selected nodes, zero skips and zero failures**. The first seven files form the 71-case host group. The final two rows form the 14-case output group, mixing explicit CUDA computation and CPU data structures; they are not 14 GPU kernels.

This covers eight complete files and one explicit node from a ninth file, out of 1,468 test files in the snapshot. Unselected cases remain unverified. The adjacent Dynamo no-recompilation test was not selected; comparison-count correctness does not establish compiler support.

Both environments execute the same original assertions independently. Literal expected values provide external expectations for some cases; other cases check internal consistency. No comprehensive cross-process intermediate tensor comparison was performed, and no full numerical grade is awarded. There are no new model-generation, HTTP, training, quantization, multi-GPU, long-context or performance claims. Historical Qwen/HTTP records keep their original 2.0.1 baseline.

## Repairs and installation

[Main PR #18060](https://github.com/Jittor/jittor/pull/18060) resolves the shared upstream conftest import of `torch._inductor.utils.fresh_cache`. Jittor has no Inductor implementation: importing the helper works, while calling it explicitly raises `NotImplementedError`, never a successful fake cache context.

Normal pip installation showed that changing only a direct source URL while retaining version 2.0.1 kept the old installation. [Main PR #18061](https://github.com/Jittor/jittor/pull/18061) advances both distributions to 2.0.2; adapter dev4 pins that source. The isolated upgrade fixture started with read-only visible core/frontend 2.0.1 and adapter dev3. Ordinary pip installed all three new versions without `--no-deps`, forced reinstalls or manual source patches.

The final 85 Jittor cases use installed packages with the development-source overlay removed. PEP 610 metadata identifies the pinned official commit; key core/frontend files and all 16 adapter runtime files match the intended sources. Both groups verify Jittor Tensor ownership, a device probe and unchanged zero parent fallback counters. This does not replace placement evidence for each test or worker.

Failed attempts are retained: missing tblib, missing fresh_cache import, a same-version upgrade that retained old packages, and reference-environment cross-dependency contamination. The contaminated reference attempt was rejected before test execution. After removing that dependency, native PyTorch independently completed all 85 cases again.

## Reproduction and maintenance

Environment: Linux x86_64, Python 3.11.16, RTX 4090, driver 580.178.04, CUDA toolkit 13.0.88, Triton 3.7.1, NumPy 2.3.5; native reference PyTorch 2.13.0+cu130. Candidate and reference use independent interpreters/caches. The reference neither inherits shim paths nor references mutable candidate site-packages.

Configure the candidate per [installation instructions](quickstart.en.md), additionally install `requirements/upstream-smoke.txt`, and save evidence to new external paths:

```bash
python tools/run_upstream_tests.py --backend jittor --device cpu \
  --suite host-contracts --evidence "$STATE/host.json" -- -q
python tools/run_upstream_tests.py --backend jittor --device cuda \
  --suite output-contracts --evidence "$STATE/outputs.json" -- -q
```

In the native environment, use the same commands with backend `torch`. Selections live in `support/upstream-suites.json`. Preserve upstream conftest/assertions and never use the shim as the reference. The runner records collected nodes, phase outcomes and failures; existing evidence files cannot be overwritten.

Maintainer gates: adapter host 325 passed; original main fix core tier 327 passed / 45 skipped / 1 xfailed; compiler regressions plus structure 1605 passed / 4 skipped; after the version bump, compiler fidelity plus structure 1582 passed / 4 skipped. Layout passed. Broad smoke was not repeated this round.

Raw logs, caches and complete execution JSON are unversioned under `$JITTOR_LAB_ROOT/_state/vllm-official-tests/20261102/`. This page and the machine record retain scope, nodes, provenance and hashes. The support matrix adds nine narrowly scoped assertion scenarios; the existing 60 discovery candidates remain pending acceptance. No remote GPU nightly was configured or claimed to have run.
