"""Matched vLLM generation workloads for graph correctness and throughput."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

SPECS = {
    "chat": ((128, 128, 128, 128), (64, 64, 64, 64)),
    "agent": ((2048, 2048), (32, 32)),
    "long-answer": ((128, 128, 128, 128), (256, 256, 256, 256)),
    "mixed": ((128, 256, 384, 512), (16, 32, 64, 128)),
}
SYSTEM = "You are an assistant. Answer the final user request using the supplied context."
AGENT = """Tool manifest: search(query) finds documents; inspect(path) reads a source file;
tests(target) returns test status. Calls return structured records. Read each result before choosing the next action.
History:
User requested a plan for moving the team calendar to a shared service.
Assistant called search with 'calendar migration'.
Tool returned the migration notes, the roles policy, and documentation on recurring events.
Assistant called inspect with 'migration/roles.md'.
Tool returned: project owners can invite members. Existing event attendees retain access.
"""
QUESTIONS = {
    "chat": ["How do I plan a relaxed weekend?", "What makes good bread?", "How can I learn a language?", "How do I keep a journal?"],
    "agent": ["Which tool call checks the remaining recurring event constraints?", "Which document should I inspect to confirm user access?"],
    "long-answer": ["Write a detailed guide to planning a garden.", "Explain tide cycles with concrete examples.", "Write a short story about an observatory.", "Describe how public libraries organize books."],
    "mixed": ["Summarize the notes.", "Compare two options.", "List the tradeoffs.", "Describe a rollout plan."],
}


def prompts(tokenizer, workload, lengths):
    prefix = tokenizer.encode("<|im_start|>system\n" + SYSTEM + "\n<|im_end|>\n<|im_start|>user\n",
                              add_special_tokens=False)
    result = []
    for i, length in enumerate(lengths):
        answer_marker = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        suffix = tokenizer.encode("\n" + QUESTIONS[workload][i] + answer_marker, add_special_tokens=False)
        if workload == "agent":
            context = AGENT + ("\nTool result record: " + [
                "Check all operations against the existing roles and permissions.",
                "Keep the existing event identifiers and log the migration.",
            ][i]) * length
        else:
            context = ("\nContext note: " + [
                "The answer is intended for an interested beginner.",
                "The user wants practical advice and clear explanations.",
                "Make reasonable assumptions about the resources available.",
                "Include examples that can be adapted to daily life.",
            ][i]) * length
        body = tokenizer.encode(context, add_special_tokens=False)
        assert length > len(prefix) + len(suffix)
        tokens = prefix + body[:length - len(prefix) - len(suffix)] + suffix
        result.append({"prompt_token_ids": tokens})
    return result


def run(args):
    # Timing counters and logit hooks apply to the in-process engine in both arms.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ASYNC_SCHED"] = "1"
    import torch
    if args.backend.startswith("jittor"):
        import jittor as jt
        assert not str(getattr(torch._C, "__file__", "")).endswith(".so")
        jt.flags.auto_graph_replay = 0
        jt.flags.use_cuda_host_allocator = 0
        if args.backend == "jittor-eager":
            os.environ["JITTOR_VLLM_DECODE_REPLAY"] = "0"
            os.environ["JITTOR_VLLM_PREFILL_REPLAY"] = "0"
        else:
            assert os.environ.get("JITTOR_VLLM_DECODE_REPLAY", "1") != "0", "Enable Jittor decode capture"
    else:
        assert "jittor" not in sys.modules
        assert str(torch._C.__file__).endswith(".so")
    from vllm import LLM, SamplingParams
    import vllm

    lengths, budgets = SPECS[args.workload]
    if args.trace:
        trace = json.loads(args.trace.read_text())
        assert trace["workload"] == args.workload
        assert trace["identity"]["budgets"] == list(budgets)
        traces = trace["records"][0]["token_ids"]
        assert [len(tokens) for tokens in traces] == list(budgets)
    else:
        traces = [None] * len(budgets)
    configs = dict(dtype=args.dtype, tensor_parallel_size=1,
                   max_model_len=max(x+y for x, y in zip(lengths, budgets)),
                   max_num_seqs=len(lengths), max_num_batched_tokens=sum(lengths),
                   kv_cache_memory_bytes=args.kv_mib * 1024**2,
                   enable_chunked_prefill=False, enable_prefix_caching=False,
                   async_scheduling=True, disable_custom_all_reduce=True,
                   attention_config={"backend": args.attention_backend},
                   seed=7, disable_log_stats=False, enable_trace_replay=bool(args.trace))
    eager = args.backend != "torch-graph"
    compilation = {"mode": 0}
    if not eager:
        compilation.update(cudagraph_mode="FULL", cudagraph_capture_sizes=sorted(
            set(range(1, len(lengths)+1)) | {sum(lengths)}))
    started = time.perf_counter()
    llm = LLM(model=args.model, compilation_config=compilation, enforce_eager=eager, **configs)
    load_seconds = time.perf_counter() - started
    inputs = prompts(llm.get_tokenizer(), args.workload, lengths)
    prompt_hash = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    if args.trace:
        assert trace["identity"]["prompt_sha256"] == prompt_hash, "Trace prompts must be identical"
        assert trace["identity"]["config"]["dtype"] == args.dtype, "Trace dtype must match"
    params = [SamplingParams(temperature=0, max_tokens=n, seed=7, ignore_eos=True,
                             trace_decode_token_ids=tokens)
              for n, tokens in zip(budgets, traces)]

    def parameter_info(model):
        param = next(iter(model.parameters()))
        return dict(dtype=str(param.dtype), device=str(param.device))

    placement = llm.apply_model(parameter_info)
    assert all(item["device"].startswith("cuda") and args.dtype in item["dtype"] for item in placement), placement
    snapshots = {}
    contexts = {}
    sample_step = 0
    context = {}
    active = False
    if args.measure_logits:
        from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        original_logits = Qwen3ForCausalLM.compute_logits
        original_sample = GPUModelRunner.sample

        def sample(self, hidden_states, input_batch, *values, **kwargs):
            nonlocal context
            if active and sample_step in {0, 1, 7, 15, 31, 63, 127, 255}:
                context = dict(request_ids=list(input_batch.req_ids),
                               seq_lens=input_batch.seq_lens.detach().clone().cpu().numpy().tolist())
            return original_sample(self, hidden_states, input_batch, *values, **kwargs)

        def logits(self, *values, **kwargs):
            nonlocal sample_step
            out = original_logits(self, *values, **kwargs)
            if active:
                if sample_step in {0, 1, 7, 15, 31, 63, 127, 255}:
                    assert out.device.type == "cuda"
                    if args.backend.startswith("jittor"):
                        out.sync(True, False)
                        assert out.location() == "device"
                    snapshots[str(sample_step)] = out.detach().float().cpu().numpy().copy()
                    assert np.isfinite(snapshots[str(sample_step)]).all()
                    contexts[str(sample_step)] = context
                sample_step += 1
            return out

        GPUModelRunner.sample = sample
        Qwen3ForCausalLM.compute_logits = logits

    for _ in range(args.warmup):
        llm.generate(inputs, params, use_tqdm=False)
    records = []
    for index in range(args.reps):
        active = args.measure_logits and index == args.reps - 1
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = llm.generate(inputs, params, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ids = [list(req.outputs[0].token_ids) for req in output]
        assert [len(result) for result in ids] == list(budgets)
        if args.trace:
            assert ids == traces, "Engine did not execute the fixed decode history"
        metrics = []
        for req, budget in zip(output, budgets):
            stats = req.metrics
            assert stats.scheduled_ts and stats.first_token_ts and stats.last_token_ts
            metrics.append(dict(
                ttft_ms=stats.first_token_latency * 1000,
                scheduled_to_first_ms=(stats.first_token_ts - stats.scheduled_ts) * 1000,
                tpot_ms=(stats.last_token_ts - stats.first_token_ts) * 1000 / (budget-1)))
        records.append(dict(seconds=elapsed, token_ids=ids, request_metrics=metrics,
                            request_ids=[req.request_id for req in output]))

    proof = {}
    if args.backend.startswith("jittor"):
        def graph_counts(model):
            return {phase: [dict(step.stats) for step in vars(model).get(attr, {}).values()]
                    for phase, attr in (("prefill", "_prefill_steps"), ("decode", "_replays"))}
        proof.update(graphs=llm.apply_model(graph_counts), fallback_count=jt.core.backend_fallback_count(),
                     source_commits={name: subprocess.check_output(["git", "rev-parse", "HEAD"],
                                      cwd=os.environ[key], text=True).strip()
                                      for name, key in (("core", "JITTOR_SOURCE_ROOT"),
                                                        ("adapter", "JITTOR_VLLM_ADAPTER_ROOT"))})
        assert proof["fallback_count"] == 0
    else:
        assert "jittor" not in sys.modules
    request_metrics = [m for r in records for m in r["request_metrics"]]
    identity = dict(model=Path(args.model).name, gpu=torch.cuda.get_device_name(),
                    versions=dict(torch=torch.__version__, vllm=vllm.__version__),
                    prompt_lengths=lengths, budgets=budgets, config=configs,
                    prompt_sha256=prompt_hash)
    report = dict(backend=args.backend, workload=args.workload, identity=identity,
                  job=os.environ.get("SLURM_JOB_ID"), placement=placement, load_seconds=load_seconds,
                  capture=compilation, warmup=args.warmup, observations=args.measure_logits,
                  trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest() if args.trace else None,
                  collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  output_tokens_per_s=(None if args.measure_logits else
                                       sum(budgets)/statistics.median(r["seconds"] for r in records)),
                  medians={key: statistics.median(m[key] for m in request_metrics)
                           for key in request_metrics[0]}, records=records, proof=proof, contexts=contexts)
    if args.measure_logits:
        np.savez(str(args.output)+".npz", **snapshots)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.backend, args.workload, report["output_tokens_per_s"], report["medians"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor-graph", "jittor-eager", "torch-graph", "torch-eager"), required=True)
    parser.add_argument("--workload", choices=SPECS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--attention-backend", default="TRITON_ATTN")
    parser.add_argument("--kv-mib", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--measure-logits", action="store_true")
    parser.add_argument("--trace", type=Path, help="Replay a measured generation's token history for numerical comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trace and not args.measure_logits:
        parser.error("--trace requires --measure-logits")
    if args.warmup < 1 or args.reps < 1 or args.kv_mib < 1:
        parser.error("Warmup, repetitions and KV memory must be positive")
    if args.output.exists():
        parser.error("Choose a fresh output path to preserve previous results")
    run(args)
