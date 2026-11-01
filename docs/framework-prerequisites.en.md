# Framework prerequisites

[中文](framework-prerequisites.md) · [Setup](quickstart.en.md)

Normal pip installation of adapter `2.0.0.dev3` automatically installs Jittor core and Torch
frontend `2.0.1`. Users need no manual patches or companion wheel files. General fixes belong
to the main repository; this adapter owns vLLM-specific integration.

The integration revision is `ee116312ed3448a51c77ab1c9e2abeb45677f7f7`.
[PR #18059](https://github.com/Jittor/jittor/pull/18059) is merged into `2.0-refactor`.
Merge commit: `7a778fc9812406247781e247df146cc37b6faad0`. The immutable dependency commit is an ancestor of the main branch; installed model/server acceptance is recorded in [validation](validation.en.md).

Both dependencies pin the same immutable official repository archive:

```text
jittor @ https://codeload.github.com/Jittor/jittor/tar.gz/ee116312ed3448a51c77ab1c9e2abeb45677f7f7
jittor-torch @ https://codeload.github.com/Jittor/jittor/tar.gz/ee116312ed3448a51c77ab1c9e2abeb45677f7f7#subdirectory=compat
```

`pyproject.toml` declares both dependencies; `framework_source` in `compatibility.json` records
the repository, commit and version. Pip builds and installs them automatically. Version `2.0.1`
ensures old `2.0.0` wheels no longer satisfy the dependency identity. See [setup](quickstart.en.md)
for network/build prerequisites, the CUDA SDK and shim configuration. This does not mean core
`2.0.1` has been published to PyPI.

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
