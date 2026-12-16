#!/usr/bin/env python3
"""Compare every saved logit after aligning request ordinal and sequence state."""
import argparse
import json
from pathlib import Path

import numpy as np

# Frozen before the model experiments; never calibrated to candidate failures.
ATOL = 1e-4
RTOL = 1e-5


def ordinals(context):
    values = [int(value.split("-", 1)[0]) for value in context["request_ids"]]
    assert len(values) == len(set(values)), "Duplicate request ordinal"
    return values


def compare(reference_path, candidate_path):
    reference_path, candidate_path = Path(reference_path), Path(candidate_path)
    reference = json.loads(reference_path.read_text())
    candidate = json.loads(candidate_path.read_text())
    assert reference["backend"] == "torch" and candidate["backend"] == "jittor"
    for field in ("model_identity", "config", "snapshot_keys", "warmup_requests",
                  "collector_sha256", "numerical_attention"):
        assert reference[field] == candidate[field], f"Mismatched {field}"
    assert candidate["fallback_count"] == 0
    assert reference["numerical_attention"] == "ieee"
    assert len(reference["records"]) == len(candidate["records"]) == 8
    assert len(reference["snapshot_keys"]) == 56
    for phase in ("prefill", "decode"):
        assert any(stats.get("graph", 0) > 0 for item in candidate["graph_proof"]
                   for stats in item[phase].values()), f"No real {phase} graph replay"
    report = dict(policy=dict(atol=ATOL, rtol=RTOL, finite_required=True),
                  cases=[], snapshots=[], passed=True)
    start_ordinal = reference["warmup_requests"]
    with np.load(str(reference_path) + ".npz") as ref_arrays, np.load(str(candidate_path) + ".npz") as new_arrays:
        assert set(ref_arrays.files) == set(new_arrays.files) == set(reference["snapshot_keys"])
        for rc, nc in zip(reference["records"], candidate["records"]):
            assert rc["case"] == nc["case"] and rc["prompts"] == nc["prompts"]
            count = len(rc["prompts"])
            exact = rc["token_ids"] == nc["token_ids"]
            assert len(rc["token_ids"]) == len(nc["token_ids"]) == count
            assert all(len(row) == 64 for row in rc["token_ids"] + nc["token_ids"])
            report["cases"].append(dict(case=rc["case"], requests=count, token_ids_exact=exact))
            report["passed"] &= exact
            keys = [key for key in reference["snapshot_keys"] if key.startswith(rc["case"] + "_")]
            assert {int(key.rsplit("_", 1)[1]) for key in keys} == {0, 1, 7, 15, 31, 47, 63}
            for key in keys:
                rctx, nctx = reference["contexts"][key], candidate["contexts"][key]
                ri, ni = ordinals(rctx), ordinals(nctx)
                assert set(ri) == set(ni) == set(range(start_ordinal, start_ordinal + count))
                order = [ni.index(value) for value in ri]
                assert len(rctx["seq_lens"]) >= count and len(nctx["seq_lens"]) >= count
                lengths_match = rctx["seq_lens"][:count] == [nctx["seq_lens"][i] for i in order]
                step = int(key.rsplit("_", 1)[1])
                states_match = lengths_match and all(rc["token_ids"][i - start_ordinal][:step] ==
                    nc["token_ids"][i - start_ordinal][:step] for i in ri)
                rv, nv = ref_arrays[key], new_arrays[key][order]
                assert rv.shape == nv.shape and rv.shape[0] == count
                assert rv.dtype == nv.dtype == np.float32
                finite = bool(np.isfinite(rv).all() and np.isfinite(nv).all())
                delta = np.abs(nv.astype(np.float64) - rv)
                close = delta <= ATOL + RTOL * np.abs(rv)
                passed = bool(states_match and finite and close.all())
                relative = delta / np.maximum(np.abs(rv), ATOL)
                report["snapshots"].append(dict(key=key, shape=list(rv.shape),
                    states_match=states_match, finite=finite, passed=passed,
                    out_of_tolerance=int((~close).sum()), elements=int(rv.size),
                    max_abs_error=float(delta.max()), mean_abs_error=float(delta.mean()),
                    p99_abs_error=float(np.quantile(delta, .99)),
                    rmse=float(np.sqrt(np.mean(delta * delta))),
                    relative_error=dict(denominator_floor=ATOL, p99=float(np.quantile(relative, .99))),
                    argmax_exact=bool(np.array_equal(nv.argmax(-1), rv.argmax(-1)))))
                report["passed"] &= passed
            start_ordinal += count
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"passed={report['passed']}; cases={len(report['cases'])}; snapshots={len(report['snapshots'])}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
