"""Real CUDA graph regression against an independently collected native oracle."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from _support.child_process import run_python_child

pytestmark = [pytest.mark.integration, pytest.mark.cuda]
ROOT = Path(__file__).resolve().parents[1]


def test_prefill_and_decode_match_native_full_logits(tmp_path):
    model = os.environ.get("JITTOR_VLLM_TEST_MODEL")
    reference = os.environ.get("JITTOR_VLLM_GRAPH_REFERENCE")
    assert model and Path(model).is_dir(), "Set JITTOR_VLLM_TEST_MODEL to the local Qwen3 checkpoint"
    assert reference and Path(reference).is_file(), "Collect an independent native reference first"
    configured_output = os.environ.get("JITTOR_VLLM_GRAPH_OUTPUT")
    candidate = Path(configured_output) if configured_output else tmp_path / "candidate.json"
    assert not candidate.exists(), "Use a fresh output path; preserve earlier evidence"
    result = run_python_child([
        str(ROOT / "tools/validate_graph_generation.py"), "--backend", "jittor",
        "--model", model, "--output", str(candidate),
    ], timeout=int(os.environ.get("JITTOR_VLLM_TEST_TIMEOUT", "1200")), text=True)
    candidate.with_suffix(".stdout.txt").write_text(result.stdout)
    candidate.with_suffix(".stderr.txt").write_text(result.stderr)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    spec = importlib.util.spec_from_file_location("graph_comparison", ROOT / "tools/compare_graph_generation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.compare(reference, candidate)
    candidate.with_suffix(".comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["passed"], "See the complete snapshot comparison artifact"
