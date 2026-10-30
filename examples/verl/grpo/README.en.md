# VERL GRPO: from the official example to Jittor acceptance

English | [中文](README.md) | [Examples](../../index.en.md)

**Status: official sources verified; full Jittor GRPO not validated.** This unit provides the official training entry point, verifiable provenance, and acceptance steps. It contains no accepted Jittor training launcher. Sources were checked on 2026-10-30; no training environment, model, or dataset was installed/downloaded, and no training was launched.

## Fixed official entry point

The official VERL commit is `1876b06d0a3e4e71e06230be10af14492ca8a75b`, with source version `0.9.1`. It matches this repository's VERL adapter version and TensorDict helper file fingerprint.

- [Official Qwen3-4B FSDP GRPO script](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer/run_qwen3_4b_fsdp.sh)
- [Official GSM8K preprocessing](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/data_preprocess/gsm8k.py)
- [Pinned installation instructions](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/start/install.rst)
- [Pinned GRPO documentation](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/algo/grpo.md)

The 4B script uses GSM8K alone and accepts local `TRAIN_FILE`, `TEST_FILE`, and `MODEL_PATH` inputs. Its default GPU configuration uses eight GPUs, rollout tensor parallelism two, and five responses per prompt. These are upstream defaults, not measured minimum requirements. Its NPU branch forces sixteen devices and device-specific settings, so this tutorial makes **no NPU launch claim**.

[upstream.json](upstream.json) records the source, SHA256 hashes of fourteen files, license, and acceptance gaps. Upstream is Apache-2.0. This unit links to, rather than copies, its training scripts. Model and dataset licensing/terms must be recorded separately; VERL's code license does not cover them.

## Keep the evidence streams separate

| Material | Upstream identity | Established scope |
| --- | --- | --- |
| This adapter | `0.9.1` / `1876b06d…` | Source and adaptation contracts for selected private interfaces; host tests are not full training |
| Historical component comparisons | `0.10.0.dev` (wheel `0.10.0.dev0`) / `e5a627cf…` | Gradients and three SGD steps for tiny GAE+vanilla PPO and packed k3 distillation; no adapter used |
| Full GRPO in this tutorial | `0.9.1` / `1876b06d…` | **Not accepted**: Ray, rollout, actor/reference, weight transfer, checkpointing, and rewards |

The [historical component report](https://github.com/Jittor/jittor/blob/2772b88f5a40cf0130e89d8256556ed2893d4d68/docs/results/2026-10-15-verl-registered-component-oracles.en.md) cannot establish this tutorial's training result. Installing `0.10.0.dev0` into the source-pinned `0.9.1` adapter environment does not transfer its passing result.

## 1. Verify provenance without training

The checker uses only the Python standard library and Git. It imports neither Jittor nor Torch and starts no JIT compilation.

```bash
# Run from this examples/verl/grpo directory.
python check.py --metadata-only

# These commands fetch official sources. VERL_CHECKOUT is a new external directory.
git clone --no-checkout https://github.com/verl-project/verl.git "$VERL_CHECKOUT"
git -C "$VERL_CHECKOUT" checkout --detach 1876b06d0a3e4e71e06230be10af14492ca8a75b
python check.py --checkout "$VERL_CHECKOUT"
```

`--checkout` requires the exact HEAD, official origin, a clean working tree, and all listed file hashes. Exit zero establishes source identity only. A missing directory, wrong source, or changed digest returns one. Default `python check.py` and `--require-training` return two because accepted full Jittor training evidence is missing.

## 2. Prepare a separate official PyTorch reference environment

The following is the **upstream PyTorch reference procedure**, not executed during this preparation. The pinned `pyproject.toml` declares Python `>=3.10,<3.13`; its maintained CUDA uv path targets Linux/Python 3.12 and cu130 components. The `vllm` + `fsdp` extras pin Torch 2.11.0, vLLM 0.24.0, and Transformers 5.9.0. Use that commit's `uv.lock` and installation instructions; do not mix in the fallback extras from `setup.py`.

Use a separate environment and external cache/output directories to avoid replacing the candidate's Torch shim. Review the upstream lock, CUDA base environment, and allocated devices first. In the reference environment:

```bash
cd "$VERL_CHECKOUT"
# REFERENCE_ENV is an external dedicated environment, managed only for PyTorch.
export UV_PROJECT_ENVIRONMENT="$REFERENCE_ENV"
uv run --frozen --all-packages --extra vllm --extra fsdp python3 -c \
  'import torch; assert hasattr(torch, "_C"); assert not hasattr(torch, "_torch_compat_install_context"); print(torch.__version__)'

# RAW_GSM8K is a previously acquired local datasets source at a fixed revision.
mkdir -p "$GSM8K_DIR"
uv run --frozen --all-packages --extra vllm --extra fsdp python3 \
  examples/data_preprocess/gsm8k.py \
  --local_dataset_path "$RAW_GSM8K" --local_save_dir "$GSM8K_DIR"

# Use a complete local model snapshot and explicitly allocated GPUs.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
DEVICE=gpu INFER_BACKEND=vllm MODEL_PATH="$MODEL_SNAPSHOT" \
TRAIN_FILE="$GSM8K_DIR/train.parquet" TEST_FILE="$GSM8K_DIR/test.parquet" \
NGPUS_PER_NODE="$ALLOCATED_GPU_COUNT" PROJECT_NAME=verl_grpo_gsm8k \
EXPERIMENT_NAME=qwen3_4b_reference \
bash examples/grpo_trainer/run_qwen3_4b_fsdp.sh \
  trainer.logger='["console"]' trainer.default_local_dir="$REFERENCE_OUTPUT"
```

Set all variables to actual resources first. Upstream defaults are `Qwen/Qwen3-4B` and the `main` configuration of `openai/gsm8k`. This unit has not selected immutable revisions for either, so it has no complete reproducible model/data lock. Record revisions/hashes of raw data, Parquet, tokenizer, model configuration, and every weight file before claiming reproducibility. Changing device count, batch sizes, or model creates a new configuration requiring acceptance.

[requirements.in](requirements.in) pins only the VERL source input, not a complete dependency lock. If installing it into an already prepared environment, use `pip install --no-deps -r requirements.in`; prefer the frozen upstream uv lock for the official reference. This input cannot configure a Jittor training environment.

## 3. Complete the Jittor candidate separately

**Do not run the official default script directly in a candidate environment.** Its default `uv run` installs real PyTorch and selects that interpreter for Ray workers. Successful training would therefore not establish Jittor execution. `VERL_USE_UV=0` only selects the ambient interpreter; it does not provide compatibility, propagate the shim, or prove worker identity.

The candidate needs independently installed Jittor, `jittor-torch`, and this adapter, with exact source/distribution checks. Verify every Ray worker's interpreter, Torch frontend owner, package origins, and physical device. Experimental switches such as `JITTOR_VERL_HF_ASYNC_ROLLOUT=1` are not a complete GRPO recipe. This official configuration selects vLLM; replacing it with HF rollout is a different configuration requiring separate acceptance. No accepted vLLM 0.24.0/Jittor environment lock is currently provided.

Route missing framework capabilities to core, Torch spelling/signature gaps to compat, and only VERL private control flow to the adapter. Do not copy training algorithms or mutate framework globals inside the tutorial to bypass failures.

## 4. Completion criteria

1. Pin both VERL installations, model/data, dependencies, drivers, and toolchains, retaining installed payload and source hashes. Establish CPU component parity first, then compare against an independent PyTorch oracle on the same real device type.
2. Run actual Ray driver/workers, grouped rollout with more than one response per prompt, GSM8K rewards, reference log-probabilities, and actor loss/backward/update. Retain before/after parameters and all requested gradients; demonstrate several steps actually update weights.
3. Verify rollout consumes updated weights, record end-to-end rewards/evaluation, save a checkpoint, and resume training in a new process. Decreasing loss alone does not prove these stages.
4. Every claimed device needs real execution and zero CPU-fallback evidence. Record overall/phase latency, peak memory, tolerances, randomness boundaries, and failures.
5. Add the successful commands, complete configuration, and acceptance results to this unit. Keep model weights, caches, and raw logs outside the repository with hashes. Update the checker and negative tests for wrong sources/missing evidence; changing a JSON status alone cannot grant acceptance.

Until these conditions are met, this is a **tutorial preparation with fixed official provenance**, not a published claim of Jittor GRPO support.
