"""Real single-CUDA greedy generation from an explicitly supplied local model.

This launches a fresh CLI process and checks its execution evidence. It is an
engine smoke, not an independent numerical oracle or whole-model-family claim.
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
        "-B", "-m", "jittor_vllm_adapters.cli", "generate", "--experimental",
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
