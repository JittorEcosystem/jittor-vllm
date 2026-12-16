"""Reject invalid numerical evidence without importing a tensor runtime."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def evidence(tmp_path):
    tool = Path(__file__).resolve().parents[1] / "tools/compare_graph_generation.py"
    spec = importlib.util.spec_from_file_location("graph_comparison", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = dict(backend="torch", model_identity={"weights": "abc"}, config={"dtype": "float32"},
                     warmup_requests=40, collector_sha256="same", numerical_attention="ieee",
                     records=[], contexts={}, snapshot_keys=[])
    arrays = {}
    for i in range(8):
        name = f"case{i}"
        reference["records"].append(dict(case=name, prompts=["a", "b"], token_ids=[[1] * 64, [2] * 64]))
        for step in (0, 1, 7, 15, 31, 47, 63):
            key = f"{name}_{step}"
            reference["snapshot_keys"].append(key)
            reference["contexts"][key] = dict(request_ids=[f"{40 + 2*i}-ref", f"{41 + 2*i}-ref"],
                                              seq_lens=[step + 5, step + 6])
            arrays[key] = np.array([[1., 2., 3.], [4., 5., 6.]], dtype=np.float32)
    candidate = copy.deepcopy(reference)
    candidate.update(backend="jittor", fallback_count=0,
                     graph_proof=[dict(prefill={"shape": {"graph": 1}}, decode={"shape": {"graph": 1}})])
    refpath, newpath = tmp_path / "reference.json", tmp_path / "candidate.json"

    def run():
        refpath.write_text(json.dumps(reference))
        newpath.write_text(json.dumps(candidate))
        np.savez(str(refpath) + ".npz", **arrays)
        np.savez(str(newpath) + ".npz", **new_arrays)
        return module.compare(refpath, newpath)

    new_arrays = {key: array.copy() for key, array in arrays.items()}
    return reference, candidate, new_arrays, run


def test_graph_comparison_aligns_requests_instead_of_batch_positions(evidence):
    _, candidate, arrays, run = evidence
    for key, context in candidate["contexts"].items():
        context["request_ids"].reverse()
        context["seq_lens"].reverse()
        arrays[key] = arrays[key][::-1]
    report = run()
    assert report["passed"] and len(report["snapshots"]) == 56


@pytest.mark.parametrize("fault", ["model", "config", "collector", "missing-graph", "fallback",
                                  "duplicate-request", "wrong-shape", "missing-snapshot"])
def test_graph_comparison_rejects_incomparable_evidence(evidence, fault):
    _, candidate, arrays, run = evidence
    key = candidate["snapshot_keys"][0]
    if fault == "model": candidate["model_identity"]["weights"] = "different"
    elif fault == "config": candidate["config"]["dtype"] = "float16"
    elif fault == "collector": candidate["collector_sha256"] = "different"
    elif fault == "missing-graph": candidate["graph_proof"][0]["prefill"]["shape"]["graph"] = 0
    elif fault == "fallback": candidate["fallback_count"] = 1
    elif fault == "duplicate-request": candidate["contexts"][key]["request_ids"] = ["40-x", "40-y"]
    elif fault == "wrong-shape": arrays[key] = arrays[key][:, :2]
    else: arrays.pop(key)
    with pytest.raises(AssertionError):
        run()


@pytest.mark.parametrize("fault", ["logits", "nonfinite", "sequence-state", "token"])
def test_graph_comparison_does_not_accept_numerical_or_state_errors(evidence, fault):
    _, candidate, arrays, run = evidence
    key = candidate["snapshot_keys"][0]
    if fault == "logits": arrays[key][0, 0] += 1e-2
    elif fault == "nonfinite": arrays[key][0, 0] = np.nan
    elif fault == "sequence-state": candidate["contexts"][key]["seq_lens"][0] += 1
    else: candidate["records"][0]["token_ids"][0][0] = 99
    assert not run()["passed"]
