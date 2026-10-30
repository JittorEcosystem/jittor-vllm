# vLLM repository cutover

[中文](migration.md)

This repository narrows aggregate candidate `59f853b756a6ea5362b3c02027f02315b5da8250` to vLLM.
The original local aggregate checkout preserves other projects. Their code/tests/guides are absent
from the current tree here; existing Git history is retained without force pushes. Jittor's main
checkout is unchanged.

The namespace changes from `jittor_adapters.vllm` to `jittor_vllm_adapters`, and the distribution
to `jittor-vllm-adapters`. Plugin discovery still uses `jittor.module_patches` / `jittor_vllm`.
Direct old-path imports must be updated. Do not co-install the old aggregate distribution and
this package: they would expose duplicate vLLM entry points. Other independent integrations
should have disjoint package and entry-point names.

All original vLLM test functions remain, with files moved from tests/vllm to tests and fixtures
moved alongside them. Standalone common helpers retain provenance. Other libraries' tests and
external-oracle configuration are removed.

Final monorepo cutover still needs removing its vLLM implementation/tests/config references,
migrating real library numerical harnesses, consuming this distribution and validating public
interfaces/devices/installations. Other adapters are outside this cutover scope.
