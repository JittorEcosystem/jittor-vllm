"""Compare full-vocabulary snapshots collected at an identical token history."""

import argparse
import json
from pathlib import Path

import numpy as np


def aligned_rows(report, step, logits):
    context = report["contexts"][step]
    request_ids = report["records"][-1]["request_ids"]
    if len(context["request_ids"]) != len(context["seq_lens"]) or len(logits) != len(context["request_ids"]):
        raise ValueError(f"Logits and request metadata differ at step {step}")
    rows = {}
    for request_id, seq_len, row in zip(context["request_ids"], context["seq_lens"], logits):
        # The core appends a unique suffix to the frontend's numeric request ID.
        ordinal = request_ids.index(request_id.split("-", 1)[0])
        if ordinal in rows:
            raise ValueError(f"Duplicate request at step {step}, ordinal {ordinal}")
        rows[ordinal] = (seq_len, row)
    return rows


def compare(reference, candidate):
    native, measured = (json.loads(path.read_text()) for path in (reference, candidate))
    for report in (native, measured):
        if not report["observations"] or not report["trace_sha256"]:
            raise ValueError("Both inputs must contain snapshots from forced token histories")
        if report["backend"].startswith("jittor") and report["proof"]["fallback_count"] != 0:
            raise ValueError("The Jittor run used backend fallback")
    for field in ("config", "model", "gpu", "prompt_sha256", "budgets"):
        if native["identity"][field] != measured["identity"][field]:
            raise ValueError(f"Different run identity field: {field}")
    if (native["identity"]["versions"]["vllm"] != measured["identity"]["versions"]["vllm"]
            or native["workload"] != measured["workload"]
            or native["trace_sha256"] != measured["trace_sha256"]
            or native["records"][-1]["token_ids"] != measured["records"][-1]["token_ids"]):
        raise ValueError("The runs did not use the same vLLM version, workload and token history")
    if not native["contexts"] or native["contexts"].keys() != measured["contexts"].keys():
        raise ValueError("Selected decode steps differ or were not recorded")

    rows = []
    with (np.load(str(reference) + ".npz") as reference_logits,
          np.load(str(candidate) + ".npz") as candidate_logits):
        if set(reference_logits.files) != set(candidate_logits.files) or set(reference_logits.files) != set(native["contexts"]):
            raise ValueError("Snapshot archives and metadata name different steps")
        for step in sorted(native["contexts"], key=int):
            before = aligned_rows(native, step, reference_logits[step])
            after = aligned_rows(measured, step, candidate_logits[step])
            if before.keys() != after.keys():
                raise ValueError(f"Different requests at decode step {step}")
            for ordinal, (length, expected) in sorted(before.items()):
                actual_length, actual = after[ordinal]
                if (length != actual_length or expected.shape != actual.shape
                        or expected.dtype != actual.dtype or not np.isfinite(expected).all()
                        or not np.isfinite(actual).all()):
                    raise ValueError(f"Incompatible or nonfinite snapshot at step {step}, ordinal {ordinal}")
                error = actual.astype(np.float64) - expected.astype(np.float64)
                abs_error = np.abs(error)
                expected_top, actual_top = int(expected.argmax()), int(actual.argmax())
                reference_norm = np.linalg.norm(expected.astype(np.float64))
                rows.append({
                    "step": int(step), "ordinal": ordinal, "sequence_length": length,
                    "bitwise_equal": np.array_equal(expected.view(np.uint8), actual.view(np.uint8)),
                    "max_abs": float(abs_error.max()), "mean_abs": float(abs_error.mean()),
                    "p99_abs": float(np.quantile(abs_error, 0.99)),
                    "rmse": float(np.sqrt(np.mean(error ** 2))),
                    "relative_l2": float(np.linalg.norm(error) / reference_norm) if reference_norm else None,
                    "argmax_equal": expected_top == actual_top,
                    "reference_score_gap": float(expected[expected_top] - expected[actual_top]),
                })
    if not rows:
        raise ValueError("No aligned logits rows")
    return {
        "reference": native["backend"], "candidate": measured["backend"],
        "workload": native["workload"], "rows": rows,
        "bitwise_equal": all(row["bitwise_equal"] for row in rows),
        "max_abs": max(row["max_abs"] for row in rows),
        "argmax_equal": sum(row["argmax_equal"] for row in rows),
        "compared_logits_rows": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-exact", action="store_true", help="Fail when any aligned row differs bitwise")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    report = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.require_exact and not report["bitwise_equal"]:
        raise SystemExit(f"Aligned logits differ. See {args.output}.")


if __name__ == "__main__":
    main()
