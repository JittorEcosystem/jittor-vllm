# ACL Tensorizer entry points

This opt-in candidate binds Framework and compat to `79781f2bec39a87d3a133c9166ef98d79a829870`, vLLM to 0.29, and Tensorizer to 2.10.1. Install the formal `tensorizer` extra normally. The original example and `vllm serve` CLI retain model loading, warmup, sampling and output.

Finish installation and Host preflight before building the matching private ACL Core at that installation path. Moving or reinstalling Framework after the build invalidates its source/path provenance. The HTTP changes are Python-only; the Framework Meta implementation requires its matching native Core. A CPU Core cannot substitute for ACL. API and model processes each load the same ACL binary.

The scheduler supplies device admission and locks. Select the explicit ACL basic/Tensorizer profile and old Runner. The launcher activates the public Jittor frontend and forwards original arguments. Example mode keeps the existing single-process execution; service mode uses original AsyncMP/spawn. `--host-check-only` authenticates installed sources, dependencies and local assets without importing a Core or device runtime.

The serialized directory must contain real `model.tensors` and config/tokenizer files identical to the pinned OPT offline snapshot. The original Tensorizer loader validates its format and tensor hashes. Directory names alone are insufficient. An owned, reversible module hook checks the real model Worker's runtime receipt before the original service context yields; original exception propagation and shutdown remain intact.

```bash
jittor-vllm-acl --host-check-only example /path/to/original/tensorize_vllm_model.py -- --model facebook/opt-125m serialize --serialized-directory /new/output --suffix official-opt
jittor-vllm-acl example /path/to/original/tensorize_vllm_model.py -- --model facebook/opt-125m serialize --serialized-directory /new/output --suffix official-opt
jittor-vllm-acl example /path/to/original/tensorize_vllm_model.py -- --model facebook/opt-125m deserialize --path-to-tensors /actual/model.tensors
jittor-vllm-acl serve /actual/serialized/checkpoint --load-format tensorizer --dtype bfloat16 --max-model-len 128 --port 8000
```

`libnacl` needs a real compatible libsodium shared library. The qualified environment uses the library shipped in its normally installed pyzmq wheel, with local links for both `libsodium.so` and its actual ELF SONAME. Preserve CANN library paths when adding this directory; no third-party package is rewritten.

Host fixture tests cover real CPU Meta construction, Tensorizer loading, requests and cleanup. They do not establish complete OPT/vLLM AsyncMP/ACL inference, Token generation or Support acceptance. FakeTensor, dynamic AOT and distributed models are outside this profile. Other models, remote assets and LoRA need separate acceptance.
