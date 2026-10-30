# Independent extraction validation

[中文](validation.md) · [Version matrix](versioning.en.md)

- Date: 2026-10-30.
- Status: local extraction and host contracts verified; unpublished, monorepo cutover incomplete.
- Source: `2772b88f5a40cf0130e89d8256556ed2893d4d68`.
- Environment: Python 3.11.16, pytest 7.4.4, NumPy 1.26.4; tooling in requirements/.
- Owner: adapter repository maintainers.
- Review when: adapter code, version/source guards, public compat mechanisms, test policy or packaging changes.

## Executed scope

`python tools/run_host_tests.py`: **439 passed, 53 deselected**, no failures.
The deselected items comprise 39 runtime cases and 14 external VERL oracle cases. Another 14
runtime-only test files are excluded before import. Every test file must be explicitly classified;
new or missing files fail collection. All original test files and 396 test function names remain;
seven standalone support regressions were added. These counts are not numerical/device coverage.

`JITTOR_COMPAT_SOURCE` was unset, with no monorepo PYTHONPATH. A frontend wheel was built from
the exact source commit in an external compat snapshot and installed using `--no-deps` into the
host tooling environment. Tests located public mechanism files through distribution metadata.
This deliberately avoids native core initialization: **it is not a complete numerical dependency
closure or a pip-check/training claim**. Real pure-Python transaction/tensor-state mechanisms
are exercised with explicit non-numerical host doubles.

Selecting the oracle suite without `JITTOR_VERL_ORACLE_BOOTSTRAP` exits with code 4, rather than
turning a missing external script into a successful skip. The source tree did not supply that
bootstrap either; no substitute provenance was invented.

## Versions, provenance and distribution

- `python tools/check_compatibility.py`: eight scopes and 17 source modules match declared version/hash guards, package metadata, dependencies and entry points.
- `python examples/verl/grpo/check.py --metadata-only`: local metadata structure passes.
- `python examples/verl/grpo/check.py --require-training`: expected exit 2; full GRPO is unverified.
- `python -m build --no-isolation --outdir "$ARTIFACT_DIR"`: independent sdist and a wheel built from that sdist.
- `python tools/check_artifacts.py "$ARTIFACT_DIR"`: exact 33-file runtime Python wheel inventory, no tests/conftest; sdist retains tests, fixtures, tutorials, matrix and provenance.

Artifacts and raw logs remain outside the repository and are not versioned. The pinned upstream
GRPO entry and 14 source files were verified online with recorded SHA256 digests. No upstream
training script, model download or dataset download was executed. The default training check
explicitly refuses a full-training acceptance claim.

## Outstanding

CUDA, Ascend, multirank and real downstream numerical/performance revalidation; complete VERL
GRPO worker identity, rollout, updated-weight transfer, reward and checkpoint continuation;
remaining library-specific ecosystem harness/collector/nightly migration and cross-repository
CI cutover (see [migration](migration.en.md)); package release and removal of monorepo copies. The private GitHub repository has been
created; pushed refs and default branch are checked against the remote. Historical reports retain their original source/device identities and are not
relabeled as standalone results.

Additional check: host contracts from a separately extracted sdist, with source overrides unset, again produced 439 passed and 53 deselected. Isolated import of the installed adapter wheel confirmed six entry points and no tests/conftest. All 33 runtime Python sources match the extraction baseline byte-for-byte; negative package-version and source-guard changes were rejected by the matrix checker.

## vLLM repository design checks

The same-day profile/design update passes 442 host cases, with 53 deselected. Three added cases cover the historical profile, source-SHA drift and an unearned engine claim. Matrix/profile consistency passes; no new device or full-engine acceptance is granted. The GitHub API confirms private visibility.
