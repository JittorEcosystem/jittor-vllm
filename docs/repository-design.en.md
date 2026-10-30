# One adapter repository per project

[中文](repository-design.md) · [Home](../README.en.md)

Name repositories `jittor-<downstream>-adapters`: this one is `jittor-vllm-adapters`.
Future VERL/Transformers integrations will have separate repositories; this operation does not
create those additional remotes.

Each repository owns code, tests, pins, examples, CI, issues and release cadence. Distinct Python
import namespaces allow simultaneous installation without overwriting shared package files.
Public plugin protocols stay in jittor-torch; general operators/autograd/devices stay in Jittor.

| Content | Location | Responsibility |
|---|---|---|
| Implementation | `jittor_vllm_adapters/` | Private vLLM integration, no copied framework mathematics |
| Tests | `tests/` | Preserve original vLLM cases; separate host/runtime scope |
| Versions/scenarios | `compatibility.json`, `profiles/` | Distinct release, upstream SHA, device and evidence identities |
| Examples | `examples/` | Pinned entry, model/data identity, command and acceptance |
| Documentation | `docs/` | Design, upgrades, cutover and validation |
| Tooling/CI | `tools/`, `.github/workflows/` | Independently executable checks |

`registration` owns entry points; `bootstrap` owns import/rollback; `backend` and `runner_policy`
own policy; `custom_ops`/`aten_ops` map interfaces; `layers`/`flash_attn` adapt layers;
`buffers` manages transfers/lifetimes; `model_loader` connects weights.

Keep one distribution per library rather than copying the whole implementation per upstream
version. New profiles/guards require their own evidence. Complete generation/HTTP examples need
source, environment, model, device and end-to-end acceptance before being marked runnable.
