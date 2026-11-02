# Framework prerequisites

[中文](framework-prerequisites.md) · [Setup](quickstart.en.md)

Normal pip installation of adapter `2.0.0.dev4` automatically installs Jittor core and Torch
frontend `2.0.2`. Users need no manual patches or companion wheel files. General fixes belong
to the main repository; this adapter owns vLLM-specific integration.

The integration revision is `10eee84f7f7ab6af26f0e96415297dc40ed3ab9e`.
[PR #18059](https://github.com/Jittor/jittor/pull/18059) is merged into `2.0-refactor`.
Merge commit: `7a778fc9812406247781e247df146cc37b6faad0`. The immutable dependency commit is an ancestor of the main branch; installed model/server acceptance is recorded in [validation](validation.en.md).

Both dependencies pin the same immutable official repository archive:

```text
jittor @ https://codeload.github.com/Jittor/jittor/tar.gz/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e
jittor-torch @ https://codeload.github.com/Jittor/jittor/tar.gz/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e#subdirectory=compat
```

`pyproject.toml` declares both dependencies; `framework_source` in `compatibility.json` records
the repository, commit and version. Pip builds and installs them automatically. Version `2.0.2`
ensures old `2.0.0` wheels no longer satisfy the dependency identity. See [setup](quickstart.en.md)
for network/build prerequisites, the CUDA SDK and shim configuration. This does not mean core
`2.0.2` has been published to PyPI.

Integrated fixes cover cuFFT12 error enums/CUB3 maximum compilation compatibility,
`accelerator.get_memory_info`, strided dtype views with storage identity/writeback,
and Triton None specialization, full constexpr signatures and cache/ABI consistency.
Historical device evidence remains bound to core `40d4414f45b89b7cb7f5efdc06ca622b674d772a`;
changing dependency metadata does not replace [existing validation](validation.en.md).

After installation, run `jittor-vllm doctor --device cuda` to check versions and
`jittor-vllm doctor --runtime --device cuda` to execute CUDA contracts. Doctor rejects mismatched
core/frontend versions; passing metadata checks does not establish full model/server acceptance.

General as_strided layouts, split Python write ownership and Storage façade pointers retain
separate limitations. The verified KV path uses real Tensor pointers and its required layouts only.

PR [#18060](https://github.com/Jittor/jittor/pull/18060) adds the guarded import required by original upstream tests. Inductor cache isolation remains explicitly unsupported on use. Historical model/service records retain their original framework revision; see the new [official test results](official-tests-2026-11-02.en.md).

PR [#18061](https://github.com/Jittor/jittor/pull/18061) bumps both distributions to 2.0.2: changing only the source URL did not replace already installed 2.0.1 packages in the normal pip upgrade experiment.
