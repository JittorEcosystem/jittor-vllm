#!/usr/bin/env python3
"""Prepare bounded ACL benchmarks; execution requires explicit --execute.

The admitting caller owns device locks, allocation and outer process evidence.
No resource acquisition, retries, forced termination or source override occurs.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def plan(case, model=None):
    from jittor_vllm.acl_scope import FRAMEWORK_COMMIT, MODEL_BLOCKERS
    return {"case": case, "device_executed": False, "framework_imported": False,
            "support_claim": False, "models_initialized": 0,
            "framework_commit": FRAMEWORK_COMMIT, "framework_source_override": False,
            "physical_backend": "acl", "logical_api": "cuda", "dtype": "bfloat16",
            "shape": [1,2,16,128] if case == "attention" else None,
            "status": "PREPARED_NOT_RUN" if case == "attention" else "BLOCKED",
            "blockers": [] if case == "attention" else list(MODEL_BLOCKERS)}


def execute(case, model):
    if case != "attention":
        from jittor_vllm.acl_scope import reject_model_benchmark
        reject_model_benchmark()
    from jittor_vllm.acl_scope import require_single_rank_environment
    require_single_rank_environment(os.environ)
    import numpy as np
    from jittor_vllm import runtime
    from jittor_vllm.version_contract import acl_variant_selected
    if not acl_variant_selected():
        raise RuntimeError("Explicit JT_BACKEND=acl and JITTOR_VLLM_PLATFORM=acl required")
    jt, torch = runtime._activate_frontend()
    from jittor_vllm.acl_platform import tensor_identity
    capability = jt.capability.accelerator("acl")
    if not capability.enabled or capability.evidence.get("build_backend") != "acl":
        raise RuntimeError("Native ACL capability required")
    if int(jt.core.backend_fallback_count()) != 0:
        raise RuntimeError("Nonzero activation fallback count")
    report = plan(case, model)
    report.update(device_executed=True, framework_imported=True)
    with jt.runtime.scope(use_cuda=1, device_id=int(jt.core.current_device()), backend_fallback="error"):
        if case == "attention":
            import torch.nn.functional as F
            values = np.linspace(-0.5, 0.5, 1*2*16*128, dtype=np.float32).reshape(1,2,16,128)
            q = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
            k = torch.tensor(values[...,::-1,:].copy(), dtype=torch.bfloat16, device="cuda")
            v = torch.tensor(np.cos(values).astype(np.float32), dtype=torch.bfloat16, device="cuda")
            inputs = [tensor_identity(t) for t in (q,k,v)]
            # Oracle uses the *quantized* BF16 inputs actually supplied to ACL.
            qn,kn,vn = [t.float().cpu().numpy().astype(np.float64) for t in (q,k,v)]
            score = np.matmul(qn,kn.swapaxes(-1,-2)) / math.sqrt(128)
            score -= score.max(axis=-1,keepdims=True)
            probs = np.exp(score); probs /= probs.sum(axis=-1,keepdims=True)
            expected = np.matmul(probs,vn)
            F.scaled_dot_product_attention(q,k,v).sync()  # one warmup
            timings = []
            for _ in range(3):
                jt.sync_all(True); start = time.monotonic_ns()
                result = F.scaled_dot_product_attention(q,k,v)
                result.sync(); jt.sync_all(True)
                timings.append((time.monotonic_ns()-start)/1e9)
            output = tensor_identity(result)
            observed = result.float().cpu().numpy()
            if not np.isfinite(observed).all() or not np.allclose(observed,expected,rtol=0.02,atol=0.02):
                raise RuntimeError("BF16 attention comparison failed")
            report.update(compute_status="PASS", oracle="independent NumPy float64 on quantized inputs",
                          rtol=0.02,atol=0.02, max_abs=float(np.max(np.abs(observed-expected))),
                          inputs=inputs,output=output,seconds=timings)
    after = int(jt.core.backend_fallback_count())
    if after != 0:
        raise RuntimeError("Nonzero backend fallback count")
    report.update(parent_fallback_after=after,
                  process_terminal_status="EXTERNAL_CALLER_MUST_RECORD",
                  worker_fallback_and_residency="NOT_APPLICABLE")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("attention","qwen3"),required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--execute",action="store_true")
    args = parser.parse_args(argv)
    result = execute(args.case,args.model) if args.execute else plan(args.case,args.model)
    print(json.dumps(result,indent=2))
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
