#!/usr/bin/env python3
"""Collect Qwen3 FP32 CUDA logits in a fresh, explicitly selected runtime.

This is a numerical regression, not a speed measurement. Run the independent
native Torch reference and Jittor candidate in separate processes/caches.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def checkpoint_identity(model):
    names = ["config.json", "tokenizer.json", *sorted(p.name for p in model.glob("*.safetensors"))]
    assert len(names) > 2, "Supply an unquantized local safetensors checkpoint"
    result = {}
    for name in names:
        digest = hashlib.sha256()
        with (model / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "jittor"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = args.model.expanduser().resolve()
    assert json.loads((model / "config.json").read_text())["model_type"] == "qwen3"
    assert os.environ.get("TRITON_F32_DEFAULT") == "ieee", "Use the independent FP32 attention oracle"
    identity = checkpoint_identity(model)
    os.environ["VLLM_ASYNC_SCHED"] = "1"

    import torch
    if args.backend == "jittor":
        import jittor as jt
        assert not str(getattr(torch._C, "__file__", "")).endswith(".so")
        jt.flags.auto_graph_replay = 0
        # Public configuration; does not replace any computation or namespace.
        jt.flags.use_cuda_host_allocator = 0
        assert jt.core.backend_fallback_count() == 0
    else:
        assert "jittor" not in sys.modules, "The native oracle must not load Jittor"
        assert str(torch._C.__file__).endswith(".so"), torch._C.__file__

    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    config = dict(dtype="float32", tensor_parallel_size=1, max_model_len=256,
                  max_num_seqs=8, max_num_batched_tokens=256,
                  kv_cache_memory_bytes=268435456, enable_chunked_prefill=False,
                  enable_prefix_caching=False, async_scheduling=True,
                  disable_custom_all_reduce=True, attention_config={"backend": "TRITON_ATTN"}, seed=7)
    compilation = {"mode": 0}
    if args.backend == "torch":
        compilation.update(cudagraph_mode="FULL", cudagraph_capture_sizes=[8, 40])
    llm = LLM(model=str(model), enforce_eager=args.backend == "jittor",
              compilation_config=compilation, **config)
    original_logits = Qwen3ForCausalLM.compute_logits
    original_sample = GPUModelRunner.sample
    current = {"case": None, "step": 0}
    snapshots, contexts = {}, {}
    selected = {0, 1, 7, 15, 31, 47, 63}

    def observe_logits(self, *values, **kwargs):
        result = original_logits(self, *values, **kwargs)
        case, step = current["case"], current["step"]
        current["step"] += 1
        if case is not None and step in selected:
            assert result.device.type == "cuda" and result.dtype == torch.float32
            if args.backend == "jittor":
                result.sync(True, False)
                assert result.location() == "device"
            array = result.detach().float().cpu().numpy().copy()
            assert np.isfinite(array).all(), (case, step)
            snapshots[f"{case}_{step}"] = array
        return result

    def observe_sample(self, hidden_states, input_batch, *values, **kwargs):
        case, step = current["case"], current["step"]
        if case is not None and step in selected:
            contexts[f"{case}_{step}"] = {
                "request_ids": list(input_batch.req_ids),
                "seq_lens": input_batch.seq_lens.detach().clone().cpu().numpy().tolist(),
            }
        return original_sample(self, hidden_states, input_batch, *values, **kwargs)

    texts = ["The capital of France is", "Write a short explanation of gravity.",
             "Count from one to ten.", "The largest ocean is"]
    cases = [("same_a", [texts[0]] * 8),
             ("same_geometry_germany", ["The capital of Germany is"] * 8),
             ("same_geometry_italy", ["The capital of Italy is"] * 8),
             ("different", [texts[i % 4] for i in range(8)]),
             ("same_b", [texts[0]] * 8), ("smaller", [texts[1]] * 4),
             ("single", [texts[3]]), ("same_c", [texts[0]] * 8)]
    params = SamplingParams(temperature=0, max_tokens=64, seed=7, ignore_eos=True)
    records = []
    Qwen3ForCausalLM.compute_logits = observe_logits
    GPUModelRunner.sample = observe_sample
    try:
        for _ in range(5):
            llm.generate([texts[0]] * 8, params, use_tqdm=False)
        for name, prompts in cases:
            current.update(case=name, step=0)
            outputs = llm.generate(prompts, params, use_tqdm=False)
            ids = [list(output.outputs[0].token_ids) for output in outputs]
            assert len(ids) == len(prompts) and all(len(row) == 64 for row in ids)
            records.append(dict(case=name, prompts=prompts, token_ids=ids,
                                text=[output.outputs[0].text for output in outputs]))
    finally:
        Qwen3ForCausalLM.compute_logits = original_logits
        GPUModelRunner.sample = original_sample

    graph_proof = None
    if args.backend == "jittor":
        def graph_evidence(model):
            return {"prefill": {str(key): dict(value.stats) for key, value in
                                vars(model).get("_prefill_steps", {}).items()},
                    "decode": {str(key): dict(value.stats) for key, value in
                               vars(model).get("_replays", {}).items()}}
        graph_proof = llm.apply_model(graph_evidence)
        for phase in ("prefill", "decode"):
            assert any(stats.get("graph", 0) > 0 for item in graph_proof
                       for stats in item[phase].values()), (phase, graph_proof)
        assert jt.core.backend_fallback_count() == 0
    else:
        assert "jittor" not in sys.modules
    assert len(snapshots) == 56 and set(snapshots) == set(contexts)
    result = dict(backend=args.backend, config=config, model_identity=identity,
                  numerical_attention="ieee", torch_file=torch.__file__,
                  torch_version=torch.__version__, python=sys.executable,
                  warmup_requests=40, records=records, contexts=contexts,
                  snapshot_keys=list(snapshots), graph_proof=graph_proof,
                  fallback_count=0 if args.backend == "jittor" else None,
                  collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.backend == "jittor":
        result["source_commits"] = {
            name: subprocess.check_output(["git", "rev-parse", "HEAD"],
                cwd=os.environ[key], text=True).strip()
            for name, key in (("framework", "JITTOR_SOURCE_ROOT"),
                              ("adapter", "JITTOR_VLLM_ADAPTER_ROOT"))}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    np.savez(str(args.output) + ".npz", **snapshots)
    print(f"GRAPH_VALIDATION_COMPLETE {args.backend}: 8 cases, 56 full-logit snapshots", flush=True)


if __name__ == "__main__":
    main()
