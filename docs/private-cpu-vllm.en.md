# Opting in to the vLLM CPU wheel

[中文](private-cpu-vllm.md)

Set both `JT_BACKEND=cpu` and `JITTOR_VLLM_CPU_WHEEL=1` on a single NUMA
node with an unquantized CPU configuration. Install vLLM 0.29.0+cpu from the
pinned archive with normal dependency resolution. The adapter checks the
distribution version, PEP 610 archive digest, import origin and all Python
sources. The module version remains 0.29.0. Private API checks still apply.
AVX extensions that depend on native PyTorch cannot load on this path.

The CPU path groups query heads, retains existing prefixes and writes paged
cache entries through the Jittor frontend. Quantized caches, sliding windows,
extra attention bias and cross-node binding are outside this scope. Wheel
admission covers package identity only. Device, model and numerical results
require independent validation on that installation. Published evidence keeps
its original framework version.

## Installing in an isolated environment

The private CPU wheel recipe remains pinned to the commit named by
`private_cpu_wheel.framework_commit` in `compatibility.json` rather than the
default public Core archive.
In a fresh Python 3.11 environment, set `CORE_REPO` to an authorized Git
repository containing that commit, `CPU_WHEEL` to the original wheel and `PROFILE` to
a new directory outside this checkout.

```bash
python tools/materialize_cpu_recipe.py --core "$CORE_REPO" --vllm-wheel "$CPU_WHEEL" --output "$PROFILE"
python -m pip install "$PROFILE"
python -m pip check
```

The generator verifies the commit, wheel SHA-256 and adapter sources. It pins
Core and compat to the same commit. The local `+cpu` build contains local file
URLs. Keep it private and out of version control. Leave the CPU option disabled
if these inputs are unavailable. A version string alone cannot establish origin.
