"""Matched single-GPU offline generation for Qwen/Qwen3.5-4B on vLLM 0.29.

Launch in two independent environments. The raw-logit observer is opt-in and
suppresses performance reporting. Run one arm at a time on the same GPU.
"""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SHARDS = {
    "model.safetensors-00001-of-00002.safetensors":
        "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors":
        "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
# Match the English workloads in JittorEcosystem/jittor-vllm#97 (c42d0f1).
# The rotating questions and unpadded Chinese requests test live inputs.
SYSTEM = "You are an assistant. Answer the final user request using the supplied context."
CONTEXT = (
    "The answer is intended for an interested beginner.",
    "The user wants practical advice and clear explanations.",
    "Make reasonable assumptions about the resources available.",
    "Include examples that can be adapted to daily life.",
)
QUESTIONS = (
    ("How do I plan a relaxed weekend?", "What makes good bread?",
     "How can I learn a language?", "How do I keep a journal?"),
    ("What makes an island volcanic?", "Explain how compost helps soil.",
     "Describe a good reading habit.", "Why do people make bread?"),
    ("How do tides work?", "Explain a binary tree.",
     "What is moonlight?", "How can I keep a journal?"),
    ("How do we plan the first week?", "What are the four seasons?",
     "How should I learn to swim?", "What is the function of roots?"),
)
LONG = ("Write a detailed guide to planning a garden.", "Explain tide cycles with concrete examples.",
        "Write a short story about an observatory.", "Describe how public libraries organize books.")


AGENT = """Tool manifest: search(query) finds documents; inspect(path) reads a source file;
tests(target) returns test status. Calls return structured records. Read each result before choosing the next action.
History:
User requested a plan for moving the team calendar to a shared service.
Assistant called search with 'calendar migration'.
Tool returned the migration notes, the roles policy, and documentation on recurring events.
Assistant called inspect with 'migration/roles.md'.
Tool returned: project owners can invite members. Existing event attendees retain access.
"""
AGENT_QUESTIONS = ("Which tool call checks the remaining recurring event constraints?",
                   "Which document should I inspect to confirm user access?")
AGENT_CONTEXT = ("Check all operations against the existing roles and permissions.",
                 "Keep the existing event identifiers and log the migration.")
MIXED = ("Summarize the notes.", "Compare two options.", "List the tradeoffs.", "Describe a rollout plan.")
NATURAL = (
    '为什么白天也能看到月亮？请用小学生能听懂的方式解释。',
    '给出一个 Python 函数，接收整数列表，找出最长的连续严格递增片段。要求返回片段本身，时间复杂度为 O(n)。请说明思路并给出测试例子。',
    ('请把这段晨会纪要整理成待办清单，写明谁负责、截止时间和依赖关系。'
     '周二小李要完成数据清洗，周三小陈用清洗后的数据画图，周四下午两人一起检查图表，'
     '周五上午由小陈汇报。缺失的信息请明确标注。'),
    ('一座城市准备给社区图书馆增加一间阅读室。现有方案一是改造旧仓库，造价低但采光一般，'
     '步行到公交站约三分钟。方案二是新建一栋玻璃小楼，采光很好，但造价是前一个方案的三倍，'
     '步行到公交站要十五分钟。预算只能覆盖方案一或方案二的一半。面向希望尽快开放、'
     '主要服务老年人的社区，请写一段建议，并提出一个改进选择的具体办法。'),
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompts(tokenizer, questions, lengths=None, *, agent=False):
    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False)

    prefix = encode("<|im_start|>system\n" + SYSTEM + "\n<|im_end|>\n<|im_start|>user\n")
    result = []
    lengths = [128] * len(questions) if lengths is None else lengths
    if len(questions) != len(lengths):
        raise ValueError("Expected one input length per question")
    for i, (question, size) in enumerate(zip(questions, lengths)):
        suffix = encode("\n" + question + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        if agent:
            body = encode(AGENT + ("\nTool result record: " + AGENT_CONTEXT[i]) * size)
        else:
            body = encode(("\nContext note: " + CONTEXT[i]) * size)
        length = size - len(prefix) - len(suffix)
        if not 0 < length <= len(body):
            raise ValueError("Tokenizer cannot construct the requested prompt length")
        result.append({"prompt_token_ids": prefix + body[:length] + suffix})
    return result


def workload(tokenizer, name, batch=None):
    if name == "agent":
        return [prompts(tokenizer, AGENT_QUESTIONS, [2048, 2048], agent=True)], [32, 32]
    if name == "mixed":
        return [prompts(tokenizer, MIXED, [128, 256, 384, 512])], [16, 32, 64, 128]
    if name == "natural":
        examples = []
        for text in NATURAL:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], add_generation_prompt=True,
                tokenize=True, enable_thinking=False, return_dict=False)
            examples.append(dict(prompt_token_ids=list(ids)))
        return [examples], [64] * len(examples)
    n = batch or 4
    questions = (LONG,) if name == "long-answer" else QUESTIONS
    if name != "refresh":
        questions = questions[:1]
    budget = 256 if name == "long-answer" else 64
    return [prompts(tokenizer, group[:n]) for group in questions], [budget] * n


def worker_info(worker):
    model = worker.get_model()
    parameters = list(model.parameters())
    if len(parameters) != 330 or any(p.device.type != "cuda" for p in parameters):
        raise RuntimeError("Expected real CUDA model parameters")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits",
    ], text=True)
    uuids = [uuid.strip() for pid, uuid in (line.split(",") for line in processes.splitlines())
             if pid.strip() == str(os.getpid())]
    if len(uuids) != 1:
        raise RuntimeError("Cannot identify the worker's single NVIDIA device")
    result = dict(model=type(model).__name__, runner=type(worker.model_runner).__module__,
                  parameters=len(parameters), device=str(parameters[0].device), gpu_uuid=uuids[0])
    if "jittor" in sys.modules:
        import jittor as jt
        if not all(isinstance(p, jt.Var) for p in parameters):
            raise RuntimeError("A parameter is outside the Jittor runtime")
        result["fallback"] = int(jt.core.backend_fallback_count())
        result["core"] = jt.__file__
        result["plan"] = model._jittor_qwen35_decoder.statistics()
        if result["fallback"] or jt.runtime.backend_fallback != "error":
            raise RuntimeError("The Jittor device gate failed")
    else:
        import torch
        result["native_binary"] = str(torch._C.__file__)
        if not result["native_binary"].endswith(".so"):
            raise RuntimeError("Expected independent binary PyTorch")
    return result


def observe(worker, directory):
    """Record unmodified CUDA logits and their request order in a separate run."""
    import numpy as np
    model = worker.get_model()
    runner = worker.model_runner
    sample, logits = runner.sample, model.compute_logits
    state = {"step": 0}

    def read_batch(hidden_states, input_batch, *args, **kwargs):
        state["requests"] = list(input_batch.req_ids)
        state["lengths"] = input_batch.seq_lens.detach().clone().cpu().numpy().tolist()
        return sample(hidden_states, input_batch, *args, **kwargs)

    def record(*args, **kwargs):
        output = logits(*args, **kwargs)
        if "jittor" in sys.modules:
            output.sync(True, False)
            if output.location() != "device":
                raise RuntimeError("Jittor logits are not resident on the GPU")
        if output.device.type != "cuda":
            raise RuntimeError("Logits left the requested device")
        values = output.detach().float().cpu().numpy().copy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite logits")
        dest = Path(directory) / f"{state['step']:05d}"
        np.save(dest.with_suffix(".npy"), values, allow_pickle=False)
        meta = dict(state, dtype=str(output.dtype), shape=list(values.shape),
                    argmax=values.argmax(axis=-1).tolist(),
                    sha256=hashlib.sha256(values.tobytes()).hexdigest())
        dest.with_suffix(".json").write_text(json.dumps(meta) + "\n")
        state["step"] += 1
        return output

    runner.sample = read_batch
    model.compute_logits = record


def run(args):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_FLASHINFER_SAMPLER="0",
                      VLLM_NO_USAGE_STATS="1", HUMMING_DISABLE_PARALLEL_BUILD="1",
                      TOKENIZERS_PARALLELISM="false")
    candidate = args.backend == "jittor"
    if candidate:
        os.environ.update(JITTOR_VLLM_QWEN35_MODE=args.mode, JT_AUTO_GRAPH_REPLAY="0",
                          JITTOR_VLLM_EXPERIMENTAL_ENGINE="1", VLLM_PLUGINS="jittor_vllm_runtime_guard")
    else:
        os.environ["VLLM_PLUGINS"] = ""
    for file, expected in SHARDS.items():
        if digest(args.model / file) != expected:
            raise ValueError(f"Unexpected {file} for Qwen/Qwen3.5-4B at {REVISION}")
    started = time.perf_counter()
    import torch
    if candidate != ("jittor" in sys.modules) or torch.cuda.device_count() != 1:
        raise RuntimeError("Check the selected runtime and single visible GPU")
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__ != "0.29.0":
        raise ValueError("Expected vLLM 0.29.0")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    batches, limits = workload(tokenizer, args.workload, args.batch)
    batch = len(limits)
    lengths = [len(item["prompt_token_ids"]) for item in batches[0]]
    model_len = max(n + k for n, k in zip(lengths, limits))
    config = dict(dtype="bfloat16", tensor_parallel_size=1, language_model_only=True,
                  max_model_len=model_len, max_num_seqs=batch,
                  max_num_batched_tokens=max(sum(lengths), model_len),
                  kv_cache_memory_bytes=(2 if args.workload == "agent" else 1) * 1024**3,
                  enable_prefix_caching=False,
                  enable_chunked_prefill=True, async_scheduling=True, seed=7,
                  disable_log_stats=False, disable_custom_all_reduce=True)
    if args.attention == "triton":
        config["attention_config"] = {"backend": "TRITON_ATTN"}
    if args.mode != "auto":
        config["compilation_config"] = {"mode": 0}
        config["enforce_eager"] = candidate or args.mode == "eager"
        if not config["enforce_eager"]:
            config["compilation_config"].update(
                cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(range(1, batch + 1)))
    engine = LLM(model=str(args.model), **config)
    loaded = time.perf_counter() - started
    sampling = [SamplingParams(temperature=0, seed=7, ignore_eos=True, max_tokens=budget)
                for budget in limits]
    records = []
    for index in range(-args.warmup, args.repetitions):
        if args.audit and index == 0:
            logs = args.output / "logits"
            logs.mkdir()
            engine.collective_rpc(observe, args=(str(logs),))
        inputs = batches[index % len(batches)]
        torch.cuda.synchronize()
        begin = time.perf_counter()
        outputs = engine.generate(inputs, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        ids = [list(req.outputs[0].token_ids) for req in outputs]
        if [len(seq) for seq in ids] != limits:
            raise RuntimeError("Wrong number of generated tokens")
        if any(list(req.prompt_token_ids) != item["prompt_token_ids"]
               for req, item in zip(outputs, inputs)):
            raise RuntimeError("The engine changed prompt IDs or request order")
        metrics = [dict(request_id=req.request_id, finish=req.outputs[0].finish_reason,
                        stop=req.outputs[0].stop_reason,
                        ttft_ms=req.metrics.first_token_latency * 1000,
                        tpot_ms=(req.metrics.last_token_ts - req.metrics.first_token_ts)
                        * 1000 / (budget - 1)) for req, budget in zip(outputs, limits)]
        if any(m["finish"] != "length" or m["stop"] is not None for m in metrics):
            raise RuntimeError("Unexpected completion reason")
        records.append(dict(index=index, seconds=seconds, request_metrics=metrics,
                            inputs=inputs, token_ids=ids))
    worker, = engine.collective_rpc(worker_info)
    if candidate != ("core" in worker):
        raise RuntimeError("The worker did not use the requested backend")
    if candidate:
        plan = worker["plan"]
        if (plan["decode"] < len(records) * (max(limits) - 1)
                or plan["prefill"] < len(records)):
            raise RuntimeError("The requested hybrid inference plan did not run")
        if args.mode == "graph" and not any(stage["graph"] for stage in plan["captures"]):
            raise RuntimeError("No device replay recorded")
    if args.audit and len(list(logs.glob("*.npy"))) != max(limits):
        raise RuntimeError("Incomplete output logit trace")
    timings = [r["seconds"] for r in records if r["index"] >= 0]
    packages = ["vllm", "transformers", "triton"] + (
        ["jittor", "jittor-compat", "jittor-vllm"] if candidate else ["torch"])
    result = dict(backend=args.backend, mode=args.mode, revision=REVISION, vllm=vllm.__version__,
                  versions={name: metadata.version(name) for name in packages}, shards=SHARDS,
                  audit=args.audit, attention=args.attention, sampling=dict(
                      temperature=0, seed=7, max_tokens=limits, ignore_eos=True),
                  job=os.environ.get("SLURM_JOB_ID"), model=str(args.model), config=config,
                  worker=worker, warmup=args.warmup, workload=args.workload, records=records,
                  startup_seconds=loaded, tool_sha256=digest(Path(__file__)),
                  output_tokens_per_second=None if args.audit else sum(limits) / statistics.median(timings))
    engine.llm_engine.engine_core.shutdown()
    (args.output / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(args.backend, args.mode, result["output_tokens_per_second"], worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("graph", "eager", "auto"), default="graph")
    parser.add_argument("--attention", choices=("triton", "auto"), default="triton")
    parser.add_argument("--workload", default="chat",
                        choices=("chat", "long-answer", "refresh", "mixed", "agent", "natural"))
    parser.add_argument("--batch", type=int, choices=(1, 2, 4))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--audit", action="store_true")
    options = parser.parse_args()
    if options.batch is not None and options.workload in ("mixed", "natural", "agent"):
        parser.error("This workload defines fixed per-request lengths")
    if options.backend == "jittor" and (options.mode == "auto" or options.attention == "auto"):
        parser.error("Use explicit Triton attention and either eager or graph with Jittor")
    if options.warmup < 1 or options.repetitions < 1:
        parser.error("Warmup and repetitions must be positive")
    if options.audit and options.repetitions != 1:
        parser.error("Use --repetitions 1 for a logit audit")
    options.output.mkdir(parents=True, exist_ok=False)
    run(options)
