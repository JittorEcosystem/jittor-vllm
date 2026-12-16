"""One authorized native worker; no framework import before all pure gates."""
import argparse
import ctypes
import hashlib
import inspect
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

from npu_simt_policy import CALLS, CODE, digest, dump, native_record, parameters, require
from npu_simt_cache import delta, environment, inventory, modules_receipt, verify_lock_identity


def tool_identity(config=None):
    modules = modules_receipt()
    own = Path(__file__).resolve()
    modules = [r for r in modules if r["module"] != "npu_simt_worker"]
    modules.append(dict(module="npu_simt_worker", path=str(own), sha256=digest(own)))
    forbidden = sorted(n for n in ("jittor", "jittor_core", "torch", "torch_npu") if n in sys.modules)
    require(not forbidden, "identity-only unexpectedly imported framework")
    result = dict(python=sys.executable, argv=sys.argv, cwd=os.getcwd(), modules=modules,
                  python_version=list(sys.version_info[:3]), machine=os.uname().machine,
                  framework_modules=forbidden, device_calls=0, Core_loads=0)
    if config is not None:
        result["executor_commit"] = config["executor_commit"]
        result["frozen_environment_valid"] = bool(environment(config))
        result["kernel_lock_identity"] = verify_lock_identity(config["kernel_lock"])
    return result


def identity(pid=None):
    pid = pid or os.getpid()
    tail = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, start_ticks=int(tail[19]), uid=Path(f"/proc/{pid}").stat().st_uid)


def sdk_mapping(toolkit, physical):
    path = (Path(toolkit) / "lib64/libascendcl.so").resolve(strict=True)
    lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    calls = []

    def call(name, value=None):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_int)] if value is None else [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        output = ctypes.c_int(-999)
        rc = fn(ctypes.byref(output)) if value is None else fn(value, ctypes.byref(output))
        calls.append(dict(api=name, input=value, return_code=rc, output=output.value))
        require(rc == 0, f"{name} returned {rc}")
        return output.value

    user = call("aclrtGetDevice")
    logic = call("aclrtGetLogicDevIdByUserDevId", user)
    phy = call("aclrtGetPhyDevIdByLogicDevId", user)
    require(call("aclrtGetUserDevIdByLogicDevId", logic) == user, "SDK reverse user mapping")
    require(call("aclrtGetLogicDevIdByPhyDevId", phy) == user, "SDK reverse physical mapping")
    require(phy == physical and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(physical), "SDK physical allocation")
    return dict(user=user, logical=logic, physical=phy, calls=calls,
                library=str(path), library_sha256=digest(path))


def history(jt):
    return str(jt.core.async_launch_history("acl", 0))


def highest(text):
    return max([int(x) for x in re.findall(r"\bseq=(\d+)", text)] + [0])


def emit(jt, data, toolkit):
    # Source-bound native history must resolve to this exact public CodeOp call.
    output = jt.code((17,), "float32", [], backend="acl",
                     cuda_header='#include "npu_simt_bridge.h"\n', cuda_src=CODE, data=data)
    paths = [str(Path(__file__).resolve().parent), str(Path(toolkit) / "include"),
             str(Path(toolkit) / "lib64")]
    require(all(re.fullmatch(r"[A-Za-z0-9_./+\-]+", p) for p in paths), "unsafe compiler paths")
    output.compile_options = {
        "FLAGS: -I%s -I%s -L%s -Wl,-rpath,%s -lopapi -lascendcl" %
        (paths[0], paths[1], paths[2], paths[2]): 1}
    return output


def loaded_cann_objects(toolkit):
    objects = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or Path(fields[5]).name not in ("libopapi.so", "libascendcl.so"):
            continue
        path = Path(fields[5]).resolve(strict=True)
        require(path.is_relative_to(Path(toolkit).resolve()), "unexpected loaded CANN path")
        entry = objects.setdefault(str(path), dict(path=str(path), sha256=digest(path), ranges=[]))
        lo, hi = fields[0].split("-")
        entry["ranges"].append([int(lo, 16), int(hi, 16)])
    require(any(Path(p).name == "libopapi.so" for p in objects), "actual libopapi mapping absent")
    return list(objects.values())


def launch_ticket(config, output, parent):
    packet = Path(config["packet_directory"])
    request = json.loads((packet / "PERMISSION_REQUEST.json").read_text())
    grant = json.loads((packet / "ROOT_GO.json").read_text())
    intent = json.loads((packet / "once-intent.json").read_text())
    manifest = json.loads((packet / "RUN_MANIFEST.json").read_text())
    require(grant.get("schema") == "ROOT_GO_SIMT_CODEOP_V1" and grant.get("execute_once") is True
            and grant.get("run_id") == config["run_id"] and grant.get("physical_device") == 3,
            "worker explicit grant")
    require(grant.get("manifest_sha256") == request["manifest_sha256"] == digest(packet / "RUN_MANIFEST.json")
            and grant.get("request_sha256") == digest(packet / "PERMISSION_REQUEST.json")
            and grant.get("executor_commit") == request["executor_commit"], "worker grant identity")
    require(intent["controller"] == parent, "one-shot controller binding")
    for row in manifest["files"]:
        f = Path(row["path"])
        require(f.stat().st_size == row["bytes"] and digest(f) == row["sha256"], "worker manifest")
    lease = json.loads((output / "LEASE.json").read_text())
    fd = Path(f"/proc/{parent['pid']}/fd/{lease['fd']}").stat()
    lock = config["kernel_lock"]
    verify_lock_identity(lock, fd)
    text = Path("/proc/locks").read_text()
    require(re.search(r"FLOCK\s+ADVISORY\s+WRITE\s+%d\s+\S+:%d\s" %
                      (parent["pid"], lock["ino"]), text), "actual parent kernel lock")


def run(config, output_dir, result):
    runtime = config["runtime"]
    require(config["runtime_binding_status"] == "BOUND_CPU_VERIFIED", "runtime profile not bound")
    require(os.environ.get("SIMT_CONTROLLER_PID"), "controller launch ticket required")
    parent = identity(int(os.environ["SIMT_CONTROLLER_PID"]))
    require(parent["pid"] == os.getppid() and str(parent["start_ticks"]) == os.environ["SIMT_CONTROLLER_START"], "parent identity")
    launch_ticket(config, output_dir, parent)
    require(all(os.environ.get(k) == v for k, v in environment(config).items()), "actual worker environment differs")
    loaded = tool_identity(config)
    for row in loaded["modules"]:
        require(Path(row["path"]).parent == Path(config["worktree"]) / "tools", "actual worker import origin")
    dump(output_dir / "ACTUAL_WORKER_EXECUTOR_IDENTITY.json", loaded)
    require(os.environ.get("JITTOR_NO_BUILD") == "1" and os.environ.get("JITTOR_TORCH_SHIM") == "0", "no-Core-build/native namespace")
    require(not any(k.startswith("JT_HCCL_") for k in os.environ), "WORLD forbidden")
    require(os.environ.get("JT_BACKEND") == "acl" and os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "3", "backend/allocation")
    result["phase"] = "CORE_LOAD"
    import jittor as jt  # The sole Core load; this line is never run by CPU checks.
    import numpy as np

    result["Core_loads"] = 1
    require(Path(jt.__file__).resolve().parent == Path(runtime["framework_directory"]).resolve(), "framework origin")
    require(Path(jt.core.__file__).resolve() == Path(runtime["core_file"]).resolve()
            and digest(jt.core.__file__) == runtime["core_sha256"], "Core binary identity")
    require(jt.Var is jt.core.Var and jt.compiler.has_acl
            and jt.compiler.build_config.backend == "acl" and jt.compiler.core_build_is_current(), "current native ACL Core")
    require(Path(jt.compiler.cache_path).resolve() == Path(runtime["core_file"]).resolve().parent, "Core cache identity")
    require(inspect.getattr_static(jt.Var, "device").fget.__module__ == "jittor._core.var", "native getter source")
    result["native_identity"] = dict(jittor_file=jt.__file__, core_file=jt.core.__file__,
        Core_sha256=digest(jt.core.__file__), source_current=True, backend="acl", native_Var=True)
    result["fallback_before"] = int(jt.core.backend_fallback_count())
    require(result["fallback_before"] == 0, "initial fallback")
    tensors = []
    creation_lines = [i for i, text in enumerate(Path(__file__).read_text().splitlines(), 1)
                      if text.startswith("    output = jt.code(")]
    require(len(creation_lines) == 1, "exact public CodeOp callsite")
    result["phase"] = "SDK_MAPPING"
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
        require(str(jt.flags.backend_fallback) == "error", "fallback error policy")
        result["sdk_mapping"] = sdk_mapping(runtime["toolkit"], 3)
        user = result["sdk_mapping"]["user"]
        require(user == 0 and int(jt.current_device()) == user, "mask3 runtime ordinal")
        for call in CALLS:
            require(time.monotonic_ns() - result["started_monotonic_ns"] < 180 * 10**9,
                    "worker deadline: no additional SIMT call permitted")
            cid = call[0]
            result["phase"] = "PUBLIC_CODEOP_BUILD_OR_JIT"
            data = parameters(call, user)
            issued = dict(data)
            before = history(jt)
            before_seq = highest(before)
            tensor = emit(jt, data, runtime["toolkit"])
            # CodeOp owns a value copy. This mutation must not alter its CANN inputs.
            data["seed_lo"] = 0
            data["offset_lo"] = 0 if call[2] == 4 else 4
            tensors.append(tensor)  # Keep every original allocation alive.
            result["phase"] = "SIMT_EXECUTION"
            tensor.sync()
            after = history(jt)
            dump(output_dir / f"history-{cid}.json", dict(before=before, after=after,
                 before_high_water=before_seq, note="Outer CodeOp stream is not inner CANN stream"))
            selected = native_record(after, before_seq, Path(__file__).resolve(), creation_lines[0])
            meta = dict(device=str(tensor.device), location=tensor.location(),
                        placement_backend=int(tensor.placement_backend), device_id=int(tensor.device_id))
            require(meta == dict(device=f"cuda:{user}", location="device", placement_backend=-1, device_id=user), "settled native ACL allocation")
            ptr = int(tensor.raw_ptr)
            result["phase"] = "READBACK"
            values = tensor.numpy()
            require(values.shape == (17,) and values.dtype == np.dtype("float32"), "original output shape/dtype")
            raw_path = output_dir / f"draw-{cid}.npy"
            np.save(raw_path, values, allow_pickle=False)
            result["draws"].append(dict(call_id=cid, issued_parameters=issued,
                source_metadata_changed_after_emit=True, dtype="float32", shape=[17],
                placement=meta, raw_pointer=str(ptr), values=values.tolist(),
                bits_uint32=values.view(np.uint32).tolist(), raw_output_file=str(raw_path),
                raw_output_sha256=digest(raw_path), native_selected=selected))
            dump(output_dir / "worker-partial.json", result)
            cache = delta(json.loads(Path(runtime["cache_baseline"]).read_text()),
                          inventory(runtime["cache_roots"]), runtime["cache_write_policy"],
                          dict(result, finished_wall_ns=time.time_ns()), complete=True)
            dump(output_dir / f"cache-delta-{cid}.json", cache)
            require(cache["allowed"], "SIMT cache scope at call boundary: " + str(cache["violations"]))
        result["fallback_after"] = int(jt.core.backend_fallback_count())
    result["fallback_after_scope"] = int(jt.core.backend_fallback_count())
    result["loaded_CANN_objects"] = loaded_cann_objects(runtime["toolkit"])
    require(not any(n in sys.modules for n in ("vllm", "torch_npu")), "model/torch-npu runtime forbidden")
    result["status"] = "PASS_STATELESS_SIMT_ONLY"
    result["phase"] = "COMPLETE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output")
    ap.add_argument("--identity-only", action="store_true")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.identity_only:
        print(json.dumps(tool_identity(config)))
        return 0
    require(args.output, "native output namespace required")
    output = Path(args.output).resolve()
    result = dict(status="FAIL", phase="PREIMPORT_GATES", **identity(), Core_loads=0,
                  Core_builds=0, draws=[], first_error=None, N0_N5_A0_A1="NOT_EVALUATED",
                  started_wall_ns=time.time_ns(), started_monotonic_ns=time.monotonic_ns())
    try:
        run(config, output, result)
    except BaseException:
        result["first_error"] = traceback.format_exc()
        sys.stderr.write(result["first_error"])
    finally:
        jt = sys.modules.get("jittor")
        result["fallback_finally"] = int(jt.core.backend_fallback_count()) if jt is not None and hasattr(jt, "core") else None
        result["finished_monotonic_ns"] = time.monotonic_ns()
        result["finished_wall_ns"] = time.time_ns()
        dump(output / "worker.json", result)
    return 0 if result["status"] == "PASS_STATELESS_SIMT_ONLY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
