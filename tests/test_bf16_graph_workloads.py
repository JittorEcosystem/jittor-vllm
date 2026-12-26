"""Run the fixed-history BF16 replay gate on a real CUDA device."""

import json
import os
from pathlib import Path

import pytest

from _support.child_process import run_python_child
from tools.compare_graph_workloads import compare


pytestmark = [pytest.mark.integration, pytest.mark.cuda]
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("workload", ("chat", "agent", "long-answer", "mixed"))
def test_bf16_replay_matches_eager(workload, tmp_path):
    model = os.environ.get("JITTOR_VLLM_TEST_MODEL")
    traces = os.environ.get("JITTOR_VLLM_WORKLOAD_TRACES")
    assert model and Path(model).is_dir(), "Select a local Qwen3 BF16 checkpoint"
    assert traces, "Set JITTOR_VLLM_WORKLOAD_TRACES to the directory of independent native runs"
    trace = Path(traces) / f"{workload}.json"
    assert trace.is_file(), trace
    artifact_root = Path(os.environ.get("JITTOR_VLLM_WORKLOAD_OUTPUT_DIR", tmp_path))
    artifacts = artifact_root / workload
    artifacts.mkdir(parents=True, exist_ok=False)
    kv_mib = os.environ.get("JITTOR_VLLM_WORKLOAD_KV_MIB", "512")
    graphs = {}
    paths = {}
    for mode in ("eager", "graph"):
        output = artifacts / f"jittor-{mode}.json"
        child = run_python_child([
            str(ROOT / "tools/benchmark_graph_workloads.py"), "--backend", f"jittor-{mode}",
            "--model", model, "--dtype", "bfloat16", "--workload", workload, "--kv-mib", kv_mib,
            "--warmup", "4", "--reps", "1", "--trace", str(trace), "--measure-logits",
            "--output", str(output),
        ], timeout=int(os.environ.get("JITTOR_VLLM_TEST_TIMEOUT", "1200")), text=True)
        output.with_suffix(".stdout.txt").write_text(child.stdout)
        output.with_suffix(".stderr.txt").write_text(child.stderr)
        assert child.returncode == 0, child.stdout + "\n" + child.stderr
        evidence = json.loads(output.read_text())
        counters = evidence["proof"]["graphs"]
        graphs[mode] = {
            phase: sum(step["graph"] for engine in counters for step in engine[phase])
            for phase in ("prefill", "decode")
        }
        paths[mode] = output
    report = compare(paths["eager"], paths["graph"])
    report["graph_launches"] = graphs
    (artifacts / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    assert graphs["eager"] == {"prefill": 0, "decode": 0}, graphs
    assert graphs["graph"]["decode"] > 0, graphs
    if workload in ("chat", "long-answer"):
        assert graphs["graph"]["prefill"] > 0, graphs
    assert report["bitwise_equal"], artifacts / "comparison.json"
