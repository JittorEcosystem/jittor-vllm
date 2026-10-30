# Framework prerequisites

[中文](framework-prerequisites.md) · [Setup](quickstart.en.md)

Execution needs these core/frontend fixes, not merely a wheel labeled 2.0.0:

| Commit | Capability |
|---|---|
| `7b40c8c86fd13f549d4ff87624154f057e578dd8` | cuFFT12/CUB3 compilation compatibility |
| `cde9a28304e8cc62f9556bec13329e6149393e17` | accelerator.get_memory_info |
| `f60f007d09b91a7191538024baa333367b1ba54e` | Strided dtype views with storage identity/writeback |
| `40d4414f45b89b7cb7f5efdc06ca622b674d772a` | Triton None specialization, full constexpr signatures and cache/ABI consistency |

Base: `f995bd1f47b7bacd546950828da120e501f2a4db`. These commits are currently on local branch
`codex/vllm-runtime-enablement`, **not pushed/merged upstream**. This delivery includes a separate
patchset and built wheels; another environment must obtain those fixes before building. Core
source is not copied into this adapter repository.

```bash
python -m build --wheel --outdir "$FRAMEWORK_WHEELS" "$JITTOR_SOURCE"
python -m build --wheel --outdir "$FRAMEWORK_WHEELS" "$JITTOR_SOURCE/compat"
```

After installation, run `jittor-vllm doctor --runtime --device cuda`. It checks required contracts
and fails explicitly when missing; it is not complete model/server acceptance. General as_strided,
split Python write ownership and Storage façade pointers retain separate limitations. The verified
KV path uses real Tensor pointers and its required layouts only.
