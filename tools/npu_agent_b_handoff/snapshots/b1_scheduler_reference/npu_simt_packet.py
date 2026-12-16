"""CPU verification / once-only controller. No device work in --check-only."""
import argparse
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from npu_simt_policy import assess, digest, dump, read_receipts, require
from npu_simt_worker import identity
from npu_simt_cache import delta, environment, modules_receipt, verify_lock_identity


def verify_files(rows):
    for row in rows:
        path = Path(row["path"])
        require(path.is_file() and path.stat().st_size == row["bytes"]
                and digest(path) == row["sha256"], "file identity changed: " + str(path))


def inventory(roots):
    rows = {}
    for root in roots:
        root = Path(root).resolve(strict=True)
        for p in sorted(root.rglob("*")):
            require(not p.is_symlink(), "cache symlinks require a separately reviewed profile")
            if not p.is_file():
                continue
            st = p.stat()
            rows[str(p)] = dict(bytes=st.st_size, sha256=digest(p), uid=st.st_uid,
                               mode=st.st_mode, device=st.st_dev, inode=st.st_ino,
                               mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
    return rows


def verify_packet(directory, require_runtime=True, fresh=True):
    directory = Path(directory).resolve()
    config = json.loads((directory / "RUN_CONFIG.json").read_text())
    manifest_path = directory / "RUN_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    request = json.loads((directory / "PERMISSION_REQUEST.json").read_text())
    require(request["manifest_sha256"] == digest(manifest_path), "manifest binding")
    require(request["execution_authorized"] is False, "request must not masquerade as approval")
    verify_lock_identity(config["kernel_lock"])
    verify_files(manifest["files"])
    require(config["physical_device"] == 3 and config["draws_max"] == 8
            and config["worker_count"] == config["Core_loads_max"] == 1
            and config["Core_builds"] == config["retries"] == 0, "experiment scope")
    actual = subprocess.check_output(["git", "-C", config["worktree"], "rev-parse", "HEAD"], text=True).strip()
    require(actual == request["executor_commit"], "executor Commit")
    require(not subprocess.check_output(["git", "--no-optional-locks", "-C", config["worktree"],
                "status", "--porcelain", "--untracked-files=no"], text=True), "dirty executor")
    if require_runtime:
        require(config["runtime_binding_status"] == "BOUND_CPU_VERIFIED"
                and request["status"] == "READY_FOR_NEW_ONE_SHOT_AUTHORIZATION", "legal existing Core/runtime profile unbound")
        runtime = config["runtime"]
        require(runtime["usage_authorization_receipt"] and runtime["private_cache_owner"] == "B", "B runtime ownership")
        require(all(k in runtime for k in ("python", "framework_directory", "core_file", "core_sha256",
                "core_stamp", "core_stamp_sha256", "toolkit", "environment", "cache_roots", "cache_baseline")), "runtime profile incomplete")
        require(digest(runtime["core_file"]) == runtime["core_sha256"]
                and digest(runtime["core_stamp"]) == runtime["core_stamp_sha256"], "Core/stamp")
        baseline = json.loads(Path(runtime["cache_baseline"]).read_text())
        require(inventory(runtime["cache_roots"]) == baseline, "exact private cache seal")
        require(not fresh or not Path(config["output"]).exists(), "future namespace already used")
        environment(config)
        owner = json.loads(Path(runtime["usage_authorization_receipt"]).read_text())
        require(owner["cache_owner"] == "B" and owner["preparation_authorized"] is True
                and owner["device_execution_authorized"] is False, "preparation is not ROOT GO")
    return config, manifest, request


def prelock_identity(directory, config, request):
    """Exercise actual worker import path using the exact future environment."""
    env = environment(config)
    worker = str(Path(config["worktree"]) / "tools/npu_simt_worker.py")
    command = [config["runtime"]["python"], "-B", worker, "--config",
               str(directory / "RUN_CONFIG.json"), "--identity-only"]
    child = subprocess.run(command, env=env, cwd=config["worktree"], capture_output=True,
                           text=True, timeout=30, check=False)
    require(child.returncode == 0, "prelock actual import failed: " + child.stderr)
    receipt = json.loads(child.stdout)
    require(receipt["executor_commit"] == request["executor_commit"]
            and receipt["argv"][0] == worker and receipt["cwd"] == config["worktree"]
            and receipt["framework_modules"] == [] and receipt["frozen_environment_valid"]
            and receipt["kernel_lock_identity"] == config["kernel_lock"], "prelock argv/identity")
    require(Path(receipt["python"]).resolve() == Path(config["runtime"]["python"]).resolve(), "prelock interpreter path")
    require(receipt["python_version"] == config["runtime"]["python_version"]
            and receipt["machine"] == config["runtime"]["machine"], "prelock interpreter ABI")
    expected = {r["path"]: r["sha256"] for r in json.loads((directory / "RUN_MANIFEST.json").read_text())["files"]}
    require({r["module"] for r in receipt["modules"]} == {"npu_simt_policy", "npu_simt_cache", "npu_simt_worker"}, "prelock modules incomplete")
    for row in receipt["modules"]:
        require(Path(row["path"]).parent == Path(config["worktree"]) / "tools"
                and expected.get(row["path"]) == row["sha256"], "prelock Python source origin mismatch")
    for row in modules_receipt():
        require(expected.get(row["path"]) == row["sha256"], "controller actual tool import mismatch")
    own = Path(__file__).resolve()
    require(str(own) == str(Path(config["worktree"]) / "tools/npu_simt_packet.py")
            and expected.get(str(own)) == digest(own), "controller source binding")
    return dict(identity_only_command=command, native_command=command[:-1] + ["--output", config["output"]],
                controller_path=str(own), controller_sha256=digest(own), actual_worker_import=receipt)


def validate_grant(directory, config, request):
    path = directory / "ROOT_GO.json"
    grant = json.loads(path.read_text())
    require(grant.get("schema") == "ROOT_GO_SIMT_CODEOP_V1" and grant.get("execute_once") is True,
            "new explicit one-shot grant required")
    require(grant.get("run_id") == config["run_id"] and grant.get("physical_device") == 3
            and grant.get("executor_commit") == request["executor_commit"]
            and grant.get("manifest_sha256") == request["manifest_sha256"]
            and grant.get("request_sha256") == digest(directory / "PERMISSION_REQUEST.json"), "grant binding")
    require(grant.get("host") == socket.gethostname() == "cscg-hw00"
            and grant.get("uid") == os.getuid() == 10028, "grant host/UID")
    require(Path("/proc/self/ns/pid").readlink().as_posix() == "pid:[4026531836]", "actual host PID namespace required")
    require(not (directory / "once-intent.json").exists(), "one-shot already consumed")
    return grant


def evaluate_resource_text(text):
    # Frozen single-card management format; unknown layouts fail closed.
    require(re.search(r"\|\s*3\s+910B3\s*\|\s*OK", text), "NPU3/910B3 health unknown")
    require("0000:82:00.0" in text and "No running processes found in NPU 3" in text,
            "physical identity or idle-card admission absent")
    m = re.search(r"(\d+)\s*/\s*(65536)\s*\|", text)
    require(m and int(m[2]) - int(m[1]) >= 16384, "NPU3 free memory insufficient/unknown")
    return dict(physical=3, free_mib=int(m[2]) - int(m[1]), total_mib=int(m[2]),
                policy="registered cooperative lock plus healthy idle listed card; opaque handles UNKNOWN")


def registered_tasks():
    """Read only tagged own-account processes/FDs; never inspect their caches."""
    result = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            cmd = (path / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            if not any(s in cmd for s in ("agent-a", "agent-b", "hccl", "HCCL")):
                continue
            devices = []
            for fd in (path / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                    if any(s in target for s in ("/dev/davinci", "/dev/devmm", "/dev/hisi_hdc")):
                        devices.append(dict(fd=fd.name, path=target))
                except FileNotFoundError:
                    continue
            result.append(dict(identity=identity(int(path.name)), devices=devices, fd_visibility="READABLE"))
        except FileNotFoundError:
            continue
        except PermissionError:
            # Only a tagged candidate's unreadable FD directory reaches here.
            result.append(dict(pid=int(path.name), fd_visibility="UNKNOWN"))
    return result


def shared_cache_users(runtime):
    """Reject another same-account process explicitly using B's cache."""
    result = []
    wanted = runtime["environment"]["JITTOR_HOME"]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            raw = (p / "environ").read_bytes().split(b"\0")
            values = dict(x.split(b"=", 1) for x in raw if b"=" in x)
            if values.get(b"JITTOR_HOME", b"").decode(errors="replace") == wanted:
                result.append(dict(identity=identity(int(p.name)), shared_cache=wanted))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # No claim over uninspectable unrelated processes. Tagged-device
            # visibility and the kernel lease remain separate fail-closed gates.
            continue
    return result


def classify_error(worker, events):
    if worker.get("phase") in ("CORE_LOAD", "PREIMPORT_GATES", "SDK_MAPPING"):
        return "RUNTIME_OR_IDENTITY_BEFORE_BRIDGE"
    bad = next((r for r in events if r["return_code"] != 0), None)
    if bad:
        api = bad["api"]
        if "GetWorkspaceSize" in api:
            return "CANN_SIMT_INTERFACE"
        if api in ("aclnnSimThreadExponential", "aclrtSynchronizeStream"):
            return "CANN_SIMT_DEVICE_EXECUTION"
        return "PUBLIC_BRIDGE_RESOURCE_OR_DEVICE_CONTEXT"
    if not events:
        return "PUBLIC_CODEOP_COMPILE_OR_BRIDGE_NOT_ENTERED"
    return "OUTPUT_OR_EVIDENCE_OR_EXIT"


def execute(directory):
    stage_started = time.monotonic()
    config, manifest, request = verify_packet(directory)
    validate_grant(directory, config, request)
    prelock = prelock_identity(directory, config, request)
    runtime = config["runtime"]
    lock = config["kernel_lock"]
    with open(lock["path"], "r+b", buffering=0) as lease:
        st = os.fstat(lease.fileno())
        verify_lock_identity(lock, st)
        fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_packet(directory)  # Exact source/cache recheck under the original lock.
        output = Path(config["output"])
        output.mkdir(exist_ok=False)
        with (directory / "once-intent.json").open("x") as f:
            json.dump(dict(controller=identity(), monotonic_ns=time.monotonic_ns(),
                           executor_commit=request["executor_commit"], attempts=1), f)
        child = None
        result = dict(status="FAIL", phase="ADMISSION", forced_signals=[], retries=0,
                      worker_count=0, Core_builds=0, first_error=None)
        dump(output / "LEASE.json", dict(controller=identity(), fd=lease.fileno(),
             device=st.st_dev, inode=st.st_ino, held_by_frozen_control_flow=True,
             opaque_service_handles="UNKNOWN"))
        dump(output / "PRELOCK_EXECUTOR_IDENTITY.json", prelock)
        try:
            tasks = registered_tasks()
            dump(output / "REGISTERED_TASKS.json", tasks)
            require(all(t.get("fd_visibility") == "READABLE" and not t["devices"] for t in tasks),
                    "registered A/B/HCCL device activity or visibility unresolved")
            users = shared_cache_users(runtime)
            dump(output / "SHARED_CACHE_USERS.json", users)
            require(not users, "another process explicitly uses B private cache")
            # This is the single management query, never run by --check-only.
            resource = subprocess.run(config["management_command"], capture_output=True,
                                      text=True, timeout=30, check=False)
            (output / "npu-smi.stdout").write_text(resource.stdout)
            (output / "npu-smi.stderr").write_text(resource.stderr)
            require(resource.returncode == 0, "NPU3 management command failed")
            dump(output / "RESOURCE.json", evaluate_resource_text(resource.stdout))
            # B owns this cache. The new grant plus actual tagged-task snapshot,
            # original kernel lock and fresh exact cache seal replace A's
            # unbound transfer receipt; no claim of another session's approval.
            verify_packet(directory, fresh=False)
            env = dict(environment(config))
            require(not any(k.startswith("JT_HCCL_") for k in env), "WORLD forbidden")
            require(env.get("JITTOR_NO_BUILD") == "1" and env.get("JITTOR_TORCH_SHIM") == "0"
                    and env.get("ASCEND_RT_VISIBLE_DEVICES") == "3" and env.get("JT_BACKEND") == "acl", "runtime env")
            env.update(PYTHONDONTWRITEBYTECODE="1", SIMT_CONTROLLER_PID=str(os.getpid()),
                       SIMT_CONTROLLER_START=str(identity()["start_ticks"]))
            command = [runtime["python"], "-B", str(Path(config["worktree"]) / "tools/npu_simt_worker.py"),
                       "--config", str(directory / "RUN_CONFIG.json"), "--output", str(output)]
            require(command == prelock["native_command"], "actual native command changed after prelock")
            require(time.monotonic() - stage_started < config["batch_device_timeout_seconds"] - 180,
                    "insufficient remaining frozen device-stage time")
            result["phase"] = "ONE_WORKER"
            with (output / "worker.stdout").open("w") as stdout, (output / "worker.stderr").open("w") as stderr:
                child = subprocess.Popen(command, env=env, cwd=config["worktree"],
                                         stdout=stdout, stderr=stderr, start_new_session=True)
                result["worker_count"] = 1
                bound = identity(child.pid)
                dump(output / "WORKER_IDENTITY.json", dict(identity=bound, command=command))
                started = time.monotonic()
                timeout = False
                while child.poll() is None:
                    if not timeout and time.monotonic() - started > 180:
                        timeout = True
                        result.update(status="HOLD_TIMEOUT_LOCK_RETAINED", timed_out=True)
                        dump(output / "RESULT.json", result)
                        # Do not signal/terminate or release a lease over a live worker.
                        # This persistent safety hold is not an extension of the PASS deadline.
                    time.sleep(0.25)
                result.update(worker_exit_code=child.returncode, worker_identity=bound,
                              timed_out=timeout, elapsed_seconds=time.monotonic()-started)
            worker = json.loads((output / "worker.json").read_text())
            require(worker["pid"] == bound["pid"] and worker["start_ticks"] == bound["start_ticks"], "worker result identity")
            events = read_receipts((output / "worker.stderr").read_text())
            dump(output / "CANN_RECEIPTS.json", events)
            result["first_error_layer"] = classify_error(worker, events)
            assess(worker, events, child.returncode, child.returncode == 0, timeout, [])
            require(not Path(f"/proc/{bound['pid']}").exists(), "worker terminal evidence missing")
            leftovers = []
            for pid in Path("/proc").iterdir():
                if not pid.name.isdigit():
                    continue
                try:
                    fields = (pid / "stat").read_text().rsplit(")", 1)[1].split()
                    if int(fields[3]) == bound["pid"]:
                        leftovers.append(int(pid.name))
                except (OSError, ValueError, IndexError):
                    continue
            require(not leftovers, "own worker session not empty")
            verify_files(manifest["files"])
            post = inventory(runtime["cache_roots"])
            dump(output / "CACHE_POST.json", post)
            cache_report = delta(json.loads(Path(runtime["cache_baseline"]).read_text()), post,
                                 runtime["cache_write_policy"], worker)
            dump(output / "CACHE_DELTA.json", cache_report)
            require(cache_report["allowed"], "cache write scope failed: " + str(cache_report["violations"]))
            require(time.monotonic() - stage_started <= config["batch_device_timeout_seconds"], "device-stage deadline")
            result.update(status="PASS_STATELESS_SIMT_BRIDGE_ONLY", first_error_layer=None,
                          N0_N5_A0_A1="NOT_EVALUATED", Engine="NOT_RUN", worker=worker,
                          worker_session_empty=True, critical_files_unchanged=True)
        except BaseException:
            result["first_error"] = traceback.format_exc()
        finally:
            if child is not None and child.poll() is None:
                result["status"] = "HOLD_SUPERVISION_ERROR_LOCK_RETAINED"
                dump(output / "RESULT.json", result)
                while child.poll() is None:
                    time.sleep(0.25)
            if result["worker_count"]:
                # Post-failure snapshot only; never relabel it as a new legal initial seal.
                try:
                    post = inventory(runtime["cache_roots"])
                    dump(output / "CACHE_POST.json", post)
                    worker = json.loads((output / "worker.json").read_text()) if (output / "worker.json").exists() else None
                    report = delta(json.loads(Path(runtime["cache_baseline"]).read_text()), post,
                                   runtime["cache_write_policy"], worker,
                                   complete=result["status"] == "PASS_STATELESS_SIMT_BRIDGE_ONLY")
                    dump(output / "CACHE_DELTA_FINAL.json", report)
                    require(report["allowed"], "unauthorized cache delta at final closeout")
                    verify_files(manifest["files"])
                    result["critical_files_unchanged"] = True
                except BaseException:
                    result["postcheck_error"] = traceback.format_exc()
                    result["status"] = "FAIL_CLOSEOUT"
            dump(output / "RESULT.json", result)
        fcntl.flock(lease.fileno(), fcntl.LOCK_UN)
    dump(output / "LOCK_RELEASED.json", dict(controller=identity(), fd_closed=True,
          original_inode=lock["ino"], no_extra_signals=True))
    return 0 if result["status"] == "PASS_STATELESS_SIMT_BRIDGE_ONLY" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--execute-once", action="store_true")
    args = ap.parse_args()
    directory = Path(args.packet).resolve()
    if args.check_only:
        config, _, request = verify_packet(directory)
        receipt = prelock_identity(directory, config, request)
        receipt["kernel_lock_identity"] = verify_lock_identity(config["kernel_lock"])
        receipt["lock_acquisitions"] = 0
        prepare = directory / "prepare"
        prepare.mkdir(exist_ok=True)
        dump(prepare / "CHECK_ONLY_IDENTITY.json", receipt)
        require(not Path(config["output"]).exists(), "prepare wrote formal output")
        print(json.dumps(dict(code_packet_identity="PASS", runtime_binding=config["runtime_binding_status"],
                              device_calls=0, framework_imports=0)))
        return 0 if config["runtime_binding_status"] == "BOUND_CPU_VERIFIED" else 2
    return execute(directory)


if __name__ == "__main__":
    raise SystemExit(main())
