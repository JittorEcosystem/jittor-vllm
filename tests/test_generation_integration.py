"""Real single-CUDA greedy generation from an explicitly supplied local model.

Fresh processes exercise both the historical CLI and the official LLM API and
check execution evidence. These are engine smoke tests, not an independent
numerical oracle or whole-model-family claim.
Run this file explicitly with --adapter-suite runtime. Missing prerequisites
are failures, never successful skips.
"""
import json
import os
from pathlib import Path

import pytest

from _support.child_process import run_python_child

pytestmark = pytest.mark.integration


def test_single_cuda_greedy_token_ids_from_local_checkpoint(tmp_path):
    configured = os.environ.get("JITTOR_VLLM_TEST_MODEL")
    assert configured, "Set JITTOR_VLLM_TEST_MODEL to the local checkpoint for this real engine test"
    model = Path(configured).expanduser().resolve()
    assert model.is_dir(), "JITTOR_VLLM_TEST_MODEL must name an existing local directory"
    tokens = json.loads(os.environ.get("JITTOR_VLLM_TEST_TOKEN_IDS", "[1,7,13,5]"))
    assert isinstance(tokens, list) and tokens and all(type(token) is int and token >= 0 for token in tokens)
    timeout = int(os.environ.get("JITTOR_VLLM_TEST_TIMEOUT", "600"))
    assert timeout > 0, "JITTOR_VLLM_TEST_TIMEOUT must be positive"
    output = tmp_path / "generation.json"
    isolation = ["-I"] if os.environ.get("JITTOR_VLLM_TEST_USE_INSTALLED") == "1" else []
    result = run_python_child(isolation + [
        "-B", "-m", "jittor_vllm.cli", "generate", "--experimental",
        "--model", str(model), "--prompt-token-ids", json.dumps(tokens),
        "--device", "cuda", "--dtype", "float32", "--attention-backend", "TRITON_ATTN",
        "--max-tokens", "3", "--max-model-len", "32", "--ignore-eos",
        "--kv-cache-memory-bytes", "16777216", "--output", str(output),
    ], timeout=timeout, text=True)
    (tmp_path / "stdout.txt").write_text(result.stdout, encoding="utf8")
    (tmp_path / "stderr.txt").write_text(result.stderr, encoding="utf8")
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert output.is_file(), "CLI succeeded without its execution-evidence artifact"
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["command"] == "generate" and report["runtime_executed"] is True
    assert report["frontend"] == "jittor" and report["device"] == "cuda:0"
    assert report["backend_fallback_count_delta"] == 0
    assert Path(report["model"]["path"]).resolve() == model
    before, after = report["worker_before"], report["worker_after"]
    assert before["pid"] == after["pid"] != os.getpid()
    for worker in (before, after):
        assert worker["frontend"] == "jittor"
        assert worker["parameters_are_jittor_vars"] is True
        assert worker["device"] == "cuda:0" and worker["parameter_devices"] == ["cuda:0"]
        assert worker["parameter_count"] > 0
    assert before["fallback_count"] == after["fallback_count"]
    assert report["prompt_token_ids"] == tokens
    assert len(report["outputs"]) == 1
    generated = report["outputs"][0]["token_ids"]
    assert len(generated) == 3 and all(type(token) is int and token >= 0 for token in generated)
    assert report["outputs"][0]["finish_reason"] == "length"


def test_upstream_llm_api_uses_installed_adapter_and_jittor_worker(tmp_path):
    configured = os.environ.get("JITTOR_VLLM_TEST_MODEL")
    assert configured, "Set JITTOR_VLLM_TEST_MODEL to a local checkpoint"
    model = Path(configured).expanduser().resolve()
    assert model.is_dir(), "JITTOR_VLLM_TEST_MODEL must be an existing directory"
    assert os.environ.get("JITTOR_VLLM_EXPERIMENTAL_ENGINE") == "1", (
        "Configure the upstream recipe: JITTOR_VLLM_EXPERIMENTAL_ENGINE=1")
    assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn", (
        "Configure VLLM_WORKER_MULTIPROC_METHOD=spawn")
    assert "jittor_vllm_runtime_guard" in os.environ.get("VLLM_PLUGINS", "").split(","), (
        "Select the installed jittor_vllm_runtime_guard general plugin")
    assert os.environ.get("JITTOR_VLLM_SERVE") in (None, "", "0"), (
        "Use the upstream recipe without a legacy serving session")
    assert not os.environ.get("JITTOR_VLLM_SERVE_SESSION"), (
        "Clear the legacy JITTOR_VLLM_SERVE_SESSION variable")
    # This marker is defined by the pinned compat shim, not a distribution name.
    shim_candidates = [Path(part) / "torch" / "__init__.py"
                       for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part]
    assert any(path.is_file() and "_jittor_torch_shim_placeholder" in path.read_text(encoding="utf8")
               for path in shim_candidates), (
        "Deploy jittor.compat.shim and prepend its directory to PYTHONPATH")
    tokens = json.loads(os.environ.get("JITTOR_VLLM_TEST_TOKEN_IDS", "[1,7,13,5]"))
    assert isinstance(tokens, list) and tokens and all(type(token) is int and token >= 0 for token in tokens)
    timeout = int(os.environ.get("JITTOR_VLLM_TEST_TIMEOUT", "600"))
    assert timeout > 0, "JITTOR_VLLM_TEST_TIMEOUT must be positive"
    output = tmp_path / "upstream-generation.json"
    # Deliberately use upstream imports as the first framework entry. No
    # adapter activation/generation helper can mask broken shim discovery.
    program = '''
import json
import os
from pathlib import Path
import sys
from vllm import LLM, SamplingParams

model, tokens, destination = sys.argv[1:]
tokens = json.loads(tokens)
llm = LLM(
    model=model, skip_tokenizer_init=True, dtype="float32",
    tensor_parallel_size=1, enforce_eager=True, compilation_config=0,
    trust_remote_code=False, seed=7, max_model_len=32, max_num_seqs=1,
    max_num_batched_tokens=32, enable_chunked_prefill=False,
    enable_prefix_caching=False, disable_custom_all_reduce=True,
    async_scheduling=False, gpu_memory_utilization=0.5,
    attention_config={"backend": "TRITON_ATTN"},
    kv_cache_memory_bytes=16777216,
    worker_extension_cls="jittor_vllm.worker.RuntimeEvidenceExtension",
)
before = llm.collective_rpc("jittor_runtime_evidence")
outputs = llm.generate(
    [{"prompt_token_ids": tokens}],
    SamplingParams(temperature=0.0, max_tokens=3, seed=7,
                   ignore_eos=True, detokenize=False),
    use_tqdm=False,
)
after = llm.collective_rpc("jittor_runtime_evidence")
Path(destination).write_text(json.dumps({
    "entry_point": "vllm.LLM.generate", "pid": os.getpid(),
    "worker_before": before, "worker_after": after,
    "prompt_token_ids": outputs[0].prompt_token_ids,
    "outputs": [{"token_ids": list(item.token_ids), "finish_reason": item.finish_reason}
                for item in outputs[0].outputs],
}), encoding="utf8")
'''
    installed = os.environ.get("JITTOR_VLLM_TEST_USE_INSTALLED") == "1"
    child_environment = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if installed:
        checkout = Path(__file__).resolve().parents[1]
        child_environment["PYTHONPATH"] = os.pathsep.join(
            part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep)
            if part and Path(part).expanduser().resolve() != checkout)
    result = run_python_child(
        ["-B", "-c", program, str(model), json.dumps(tokens), str(output)],
        env=child_environment, repo_paths=not installed,
        cwd=str(tmp_path), timeout=timeout, text=True,
    )
    (tmp_path / "upstream-stdout.txt").write_text(result.stdout, encoding="utf8")
    (tmp_path / "upstream-stderr.txt").write_text(result.stderr, encoding="utf8")
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert output.is_file(), "Upstream API exited without its evidence artifact"
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["entry_point"] == "vllm.LLM.generate"
    assert report["pid"] != os.getpid()
    assert len(report["worker_before"]) == len(report["worker_after"]) == 1
    before, after = report["worker_before"][0], report["worker_after"][0]
    for worker in (before, after):
        assert worker["pid"] == worker["guard_pid"] == report["pid"]
        assert worker["frontend"] == "jittor" and worker["parameters_are_jittor_vars"] is True
        assert worker["device"] == "cuda:0" and worker["parameter_devices"] == ["cuda:0"]
        assert worker["parameter_count"] > 0 and worker["model_class"]
        assert worker["versions"]["vllm"] == "0.29.0"
        assert worker["session"] is None
        assert worker["start_method"] == "in_process"
        assert worker["fallback_count"] == worker["fallback_baseline"]
        checks = worker["runtime_checks"]
        assert {item["name"] for item in checks} == {
            "device_execution", "accelerator_memory_info", "int32_cumsum",
            "noncontiguous_dtype_view", "backend_fallback"}
        assert all(item["status"] == "passed" for item in checks)
    assert before["parameter_count"] == after["parameter_count"]
    assert before["fallback_count"] == after["fallback_count"]
    assert report["prompt_token_ids"] == tokens
    assert len(report["outputs"]) == 1
    generated = report["outputs"][0]["token_ids"]
    assert len(generated) == 3 and all(type(token) is int and token >= 0 for token in generated)
    assert report["outputs"][0]["finish_reason"] == "length"
