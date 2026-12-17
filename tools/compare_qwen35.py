"""Compare two independent benchmark_qwen35 outputs, rejecting unmatched inputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def check(condition, label):
    if not condition:
        raise ValueError(label)


def _timed(run):
    sample = run["records"][run["warmup"]:]
    check(len(sample) > 0 and run["warmup"] > 0, "missing warmup or measured rounds")
    for expected, record in enumerate(run["records"], -run["warmup"]):
        check(record["index"] == expected, "incomplete or reordered rounds")
        check(math.isfinite(record["seconds"]) and record["seconds"] > 0, "invalid duration")
    return sample


def _limits(run):
    budget = run["sampling"]["max_tokens"]
    batch = run["config"]["max_num_seqs"]
    values = [budget] * batch if isinstance(budget, int) else budget
    check(isinstance(values, list) and len(values) == batch and batch > 0
          and all(type(n) is int and n > 0 for n in values), "invalid budgets")
    return values


def _logits(directory, run, record, step):
    import numpy as np

    prefix = directory / "logits" / f"{step:05d}"
    meta = json.loads(prefix.with_suffix(".json").read_text())
    values = np.load(prefix.with_suffix(".npy"), allow_pickle=False)
    active = [i for i, n in enumerate(_limits(run)) if step < n]
    check(values.shape == (len(active), 248320) and list(values.shape) == meta["shape"],
          "unexpected vocabulary or number of rows")
    check(values.dtype == np.float32 and np.isfinite(values).all(), "invalid logits")
    check(hashlib.sha256(values.tobytes()).hexdigest() == meta["sha256"], "logit hash mismatch")
    check(values.argmax(axis=-1).tolist() == meta["argmax"], "altered argmax")
    # vLLM appends a random suffix to the external request ID inside the runner.
    external = {m["request_id"]: i for i, m in enumerate(record["request_metrics"])}
    rows = [external[re.sub(r"-[a-f0-9]{8}$", "", key)] for key in meta["requests"]]
    check(sorted(rows) == active, "ambiguous request order")
    check(meta["lengths"] == [len(record["inputs"][i]["prompt_token_ids"]) + step for i in rows],
          "history length differs")
    check(meta["argmax"] == [record["token_ids"][i][step] for i in rows],
          "greedy tokens differ from recorded logits")
    return values[np.argsort(rows)]


def compare(native, jittor, *, throughput_only=False):
    """Require identical histories by default and for every numerical audit."""
    left, right = [json.loads((d / "result.json").read_text()) for d in (native, jittor)]
    check((left["backend"], right["backend"]) == ("native", "jittor"), "invalid backend pair")
    ref, test = left["worker"], right["worker"]
    check(ref["native_binary"].endswith(".so") and test["core"] and test["fallback"] == 0,
          "backend provenance or fallback mismatch")
    for key in ("gpu_uuid", "runner", "model", "parameters"):
        check(ref[key] == test[key], f"worker mismatch: {key}")
    for key in ("tool_sha256", "vllm", "revision", "shards", "sampling", "workload", "warmup", "audit"):
        check(left[key] == right[key], f"benchmark mismatch: {key}")
    for key in ("transformers", "triton"):
        check(left["versions"][key] == right["versions"][key], f"version mismatch: {key}")
    modes = {"attention_config", "compilation_config", "enforce_eager"}
    configs = [{k: v for k, v in run["config"].items() if k not in modes} for run in (left, right)]
    check(configs[0] == configs[1], "incompatible engine settings")
    a, b = _timed(left), _timed(right)
    check(len(a) == len(b), "unequal number of rounds")
    batch, limits = configs[0]["max_num_seqs"], _limits(left)
    check(not (throughput_only and left["audit"]), "audit requires strict token equality")
    exact = 0
    for x, y in zip(left["records"], right["records"]):
        check(x["inputs"] == y["inputs"] and len(x["inputs"]) == batch, "prompt mismatch")
        for record in (x, y):
            check(len(record["token_ids"]) == len(record["request_metrics"]) == batch,
                  "missing requests")
            check([len(t) for t in record["token_ids"]] == limits, "short completion")
            check(all(m["finish"] == "length" and m["stop"] is None
                      for m in record["request_metrics"]), "unexpected stop")
        if not throughput_only:
            check(x["token_ids"] == y["token_ids"], f"token mismatch in round {x['index']}")
        if x["index"] >= 0:
            exact += sum(u == v for u, v in zip(x["token_ids"], y["token_ids"]))
    result = dict(native_mode=left["mode"], jittor_mode=right["mode"], rounds=len(a),
                  comparison_scope="throughput_only" if throughput_only else "identical_tokens",
                  exact_sequences=exact, total_sequences=len(a) * batch, gpu_uuid=ref["gpu_uuid"])
    if not throughput_only:
        result["exact_tokens"] = len(a) * sum(limits)
    if left["audit"]:
        check(len(a) == 1, "one round required for logit audit")
        for directory in (native, jittor):
            check(len(list((directory / "logits").glob("*.npy"))) == max(limits), "incomplete audit")
        for step in range(max(limits)):
            lhs = _logits(native, left, a[0], step)
            rhs = _logits(jittor, right, b[0], step)
            check(lhs.tobytes() == rhs.tobytes(), f"logit mismatch at step {step}")
        result.update(identical_logit_values=sum(limits) * 248320)
    else:
        speeds = [sum(limits) / statistics.median(x["seconds"] for x in arm) for arm in (a, b)]
        result.update(output_tokens_per_second={"native": speeds[0], "jittor": speeds[1]},
                      speedup=speeds[1] / speeds[0])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("jittor", type=Path)
    parser.add_argument("--throughput-only", action="store_true",
                        help="Allow differing output IDs at identical lengths and report the match count. "
                             "Never valid for a logit audit.")
    args = parser.parse_args()
    result = compare(args.native, args.jittor, throughput_only=args.throughput_only)
    print(json.dumps(result, indent=2))
