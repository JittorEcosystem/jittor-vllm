#!/usr/bin/env python3
"""Single-role backend for the B1 batch harness.

The scheduler/reservation database belongs to test_harness.py. This module
verifies its immutable plan and emits lossless, per-role raw evidence.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET



# Private observation; original assertions, device scope and return codes remain unchanged.
import importlib.util as _b1_perf_import
_b1_perf_spec = _b1_perf_import.spec_from_file_location("_b1_perf_timing", Path(__file__).with_name("b1_perf_timing.py"))
_T = _b1_perf_import.module_from_spec(_b1_perf_spec)
sys.modules[_b1_perf_spec.name] = _T
_b1_perf_spec.loader.exec_module(_T)

_b1_cache_spec = _b1_perf_import.spec_from_file_location("_b1_compile_cache", Path(__file__).with_name("b1_compile_cache.py"))
_C = _b1_perf_import.module_from_spec(_b1_cache_spec)
sys.modules[_b1_cache_spec.name] = _C
_b1_cache_spec.loader.exec_module(_C)

SCHEMA = "b1-batch-role-receipt-v1"
LEDGER = Path('/var/tmp/jittor-b1-manual-10029/lora_hidden_small1296_candidate0d_cached_20261213/BATCH_EXECUTION_LEDGER.jsonl')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def append_ledger(row):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LEDGER.with_suffix(".lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(canonical(row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _read_all_thread_children(pid, proc_root=Path("/proc")):
    """Read visible per-TID children; never infer ownership from an unreadable TID."""
    children = set()
    try:
        tids = list((proc_root / str(pid) / "task").iterdir())
    except (OSError, PermissionError, ProcessLookupError):
        return []
    for tid_path in tids:
        try:
            children.update(int(x) for x in (tid_path / "children").read_text().split())
        except (OSError, ValueError, PermissionError, ProcessLookupError):
            continue
    return sorted(children)


def proc_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {
            "pid": pid,
            "birth_ticks": fields[19],
            "pid_namespace": os.readlink("/proc/self/ns/pid"),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        }
    except (OSError, IndexError):
        return None


def resolve_framework_pin(adapter: Path):
    compat = json.loads((adapter / "compatibility.json").read_text())
    return compat["framework_source"]["commit"]


def verify_identity(plan):
    identity = plan["exact_source_identity"]
    adapter = Path(plan["adapter_worktree"]).resolve()
    upstream = adapter / "upstream" / "vllm"
    head = subprocess.check_output(
        ["git", "-C", str(adapter), "rev-parse", "HEAD"], text=True
    ).strip()
    expected_head = identity.get("adapter_head") or identity.get("main_sha")
    if not expected_head or head != expected_head:
        raise ValueError(f"ADAPTER_HEAD_MISMATCH:{head}:{expected_head}")
    framework = resolve_framework_pin(adapter)
    expected_framework = identity.get("framework_pin") or identity.get("framework_commit")
    if not expected_framework or framework != expected_framework:
        raise ValueError(f"FRAMEWORK_PIN_MISMATCH:{framework}:{expected_framework}")
    upstream_lock = json.loads((adapter / "upstream" / "lock.json").read_text())
    expected_upstream = identity.get("upstream_commit") or identity.get("upstream_sha")
    if not expected_upstream or upstream_lock["commit"] != expected_upstream:
        raise ValueError(f"UPSTREAM_PIN_MISMATCH:{upstream_lock['commit']}:{expected_upstream}")
    # The lock file is declarative; verify the checkout actually being imported.
    upstream_git_head = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    upstream_root = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "--show-toplevel"], text=True
    ).strip()
    # This pinned source archive is tracked inside the adapter checkout rather
    # than as a nested Git repository. Record the real enclosing HEAD and verify
    # the checked-in lock plus every source used by this batch below.
    if Path(upstream_root).resolve() != adapter:
        raise ValueError(f"UPSTREAM_TREE_ROOT_MISMATCH:{upstream_root}:{adapter}")
    if upstream_git_head != head:
        raise ValueError(f"UPSTREAM_TRACKED_TREE_HEAD_MISMATCH:{upstream_git_head}:{head}")
    upstream_dirty = subprocess.check_output(
        ["git", "-C", str(upstream), "status", "--porcelain"], text=True
    )
    if upstream_dirty.strip():
        raise ValueError("UPSTREAM_CHECKOUT_DIRTY")

    expected_sources = identity.get("source_sha256_by_path") or {}
    if not expected_sources:
        raise ValueError("SOURCE_HASH_MAP_MISSING")
    node_sources = {}
    for node in plan["ordered_node_ids"]:
        source = node.split("::", 1)[0]
        rel = PurePosixPath(source)
        if rel.is_absolute() or ".." in rel.parts or not source.startswith("tests/"):
            raise ValueError(f"INVALID_OFFICIAL_NODE_SOURCE:{node}")
        candidates = (source, str(upstream / source), str((adapter / "upstream" / "vllm" / source).resolve()))
        expected = next((expected_sources[c] for c in candidates if c in expected_sources), None)
        source_path = upstream / source
        if expected is None:
            raise ValueError(f"EXPECTED_SOURCE_SHA_MISSING:{source}")
        actual = sha_file(source_path)
        if actual != expected:
            raise ValueError(f"SOURCE_SHA_MISMATCH:{source}:{actual}:{expected}")
        node_sources[source] = actual
    # Identity is immutable for the whole harness version.  Keep the complete
    # map in the plan/receipt; this per-batch proof is a separate small subset.
    if identity.get("source_sha256_by_path") != expected_sources:
        raise ValueError("SOURCE_MAP_MUTATED")
    return {
        "adapter_head": head,
        "framework_pin": framework,
        "upstream_commit": upstream_lock["commit"],
        "upstream_tracked_tree_head": upstream_git_head,
        "upstream_tree_root": upstream_root,
        "source_sha256_by_path": {p: node_sources[p] for p in sorted(node_sources)},
    }


def verify_reservation(plan):
    reservation = plan.get("reservation")
    if not isinstance(reservation, dict):
        raise ValueError("RESERVATION_MISSING")
    expected_sha = sha_bytes(canonical(reservation).encode())
    if plan.get("reservation_sha256") != expected_sha:
        raise ValueError("RESERVATION_SHA_MISMATCH")
    nodes = plan["ordered_node_ids"]
    keys = reservation.get("task_keys")
    if not isinstance(keys, list) or len(keys) != len(nodes) or len(set(keys)) != len(keys):
        raise ValueError("ATOMIC_RESERVATION_NODE_COUNT_MISMATCH")
    if len(set(nodes)) != len(nodes):
        raise ValueError("DUPLICATE_NODE_IN_PLAN")
    if reservation.get("version") != sha_bytes(canonical(plan["exact_source_identity"]).encode()):
        raise ValueError("RESERVATION_VERSION_MISMATCH")
    if not reservation.get("controller"):
        raise ValueError("RESERVATION_CONTROLLER_IDENTITY_MISSING")
    # The original backend keyed reservations by the full immutable identity.
    # The controller now keys by its already-verified version digest to avoid
    # repeating the large source-hash map for each node. Accept both encodings
    # so plans created before and after that optimization remain verifiable.
    expected_keys_full_identity = [
        sha_bytes(canonical([plan["exact_source_identity"], n, plan["backend_device"]]).encode())
        for n in nodes
    ]
    expected_keys_version = [
        sha_bytes(canonical([reservation["version"], n, plan["backend_device"]]).encode())
        for n in nodes
    ]
    if keys not in (expected_keys_version, expected_keys_full_identity):
        raise ValueError("RESERVATION_NOT_EXACT_NODE_DEVICE_ATOMIC_SET")
    key_scheme = (
        "version_digest" if keys == expected_keys_version else "full_source_identity"
    )
    return {"sha256": expected_sha, "task_keys": keys,
            "task_key_scheme": key_scheme, "all_nodes_both_roles_eligible": True}


def free_memory_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def cpu_resource_preflight(policy):
    available = free_memory_bytes()
    required = int(policy.get("required_free_memory_bytes", 0))
    cpus = os.cpu_count() or 1
    max_load_per_cpu = policy.get("max_load_per_cpu")
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    reasons = []
    if available is None:
        reasons.append("MEMAVAILABLE_NOT_OBSERVED")
    elif available < required:
        reasons.append("HOST_MEMORY_BELOW_POLICY")
    if max_load_per_cpu is not None and load1 is not None and load1 / cpus > float(max_load_per_cpu):
        reasons.append("HOST_LOAD_ABOVE_POLICY")
    return {
        "backend_device": "cpu",
        "available_memory_before_bytes": available,
        "required_free_memory_bytes": required,
        "cpu_count": cpus,
        "load_average_before": [load1, load5, load15],
        "max_load_per_cpu": max_load_per_cpu,
        "gate_pass": not reasons,
        "gate_reasons": reasons,
    }


def _load_owner_guard(cfg):
    """Load the reviewed V8 monitor by frozen path and SHA; never fork its policy."""
    path = Path(cfg["owner_guard_path"]).resolve()
    expected = cfg["owner_guard_sha256"]
    if not path.is_file() or sha_file(path) != expected:
        raise RuntimeError("OWNER_GUARD_IDENTITY_MISMATCH")
    # Freeze an immutable copy beside this batch's raw outputs.
    snapshot = Path(cfg["batch_output_dir"]) / "owner_guard_v4.py"
    if snapshot.exists():
        if sha_file(snapshot) != expected:
            raise RuntimeError("OWNER_GUARD_SNAPSHOT_MISMATCH")
    else:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("xb") as out, path.open("rb") as src:
            out.write(src.read())
    import importlib.util
    spec = importlib.util.spec_from_file_location("b1_reviewed_owner_guard", snapshot)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, snapshot


def _gpu_snapshot(uuid_value):
    def run(args):
        return subprocess.run(["nvidia-smi", *args], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    rows = run(["--query-gpu=index,uuid,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader"]).splitlines()
    row = next((x.strip() for x in rows if uuid_value in x), None)
    if row is None:
        raise RuntimeError("GPU_UUID_NOT_PRESENT_IN_QUERY")
    app_text = run(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"])
    xml = ET.fromstring(run(["-q", "-x"]))
    gpu = next((x for x in xml.findall("./gpu") if x.findtext("uuid") == uuid_value), None)
    if gpu is None:
        raise RuntimeError("GPU_UUID_NOT_PRESENT_IN_XML")
    errors = gpu.find("ecc_errors")
    if errors is None:
        raise RuntimeError("GPU_ECC_NOT_OBSERVED")
    ecc = {kind: {key: int(errors.find(kind).findtext(key) or 0) for key in (
        "sram_correctable", "sram_uncorrectable_parity", "sram_uncorrectable_secded",
        "dram_correctable", "dram_uncorrectable")} for kind in ("volatile", "aggregate")}
    cols = [x.strip() for x in row.split(",")]
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "query_row": row,
        "index": int(cols[0]),
        "uuid": uuid_value,
        "free_MiB": int(cols[2].split()[0]),
        "utilization_percent": int(cols[3].split()[0]),
        "temperature_C": int(cols[4].split()[0]),
        "apps_csv": app_text,
        "recovery_action": gpu.findtext("gpu_recovery_action"),
        "ecc": ecc,
    }


def _run_cuda_guarded(plan, role, argv, cwd, env, stdout_path, cfg, lock_file):
    """Run one batched role under the already-reviewed V8 ownership/resource guard."""
    guard, guard_snapshot = _load_owner_guard(cfg)
    policy = plan["resource_policy"]
    uuid_value = policy["gpu_uuid"]
    coord_lock = Path(policy["coordination_lock"]).resolve()
    if coord_lock != Path(cfg["coordination_lock"]).resolve():
        raise RuntimeError("COORDINATION_LOCK_CONFIG_MISMATCH")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    pre = _gpu_snapshot(uuid_value)
    max_own = int(policy.get("max_own_MiB", 4096))
    min_free = int(policy.get("min_free_MiB", 2048))
    min_start_free = max(max_own + min_free, int(policy.get("min_start_free_MiB", 0)))
    healthy = pre["recovery_action"] == "None" and not any(v for row in pre["ecc"].values() for v in row.values())
    if not healthy or pre["free_MiB"] < min_start_free:
        return {
            "started": False, "gate_pass": False,
            "continuation_allowed": False,
            "gate_reasons": (["GPU_HEALTH_NOT_PASS"] if not healthy else []) +
                            (["GPU_FREE_BELOW_START_BUDGET"] if pre["free_MiB"] < min_start_free else []),
            "pre": {k: v for k, v in pre.items() if k != "apps_csv"},
            "app_rows": guard.parse_gpu_app_rows(pre["apps_csv"], uuid_value),
            "cleanup_pass": True, "guard_path": str(guard_snapshot),
            "guard_sha256": sha_file(guard_snapshot),
        }
    def read_id(pid):
        try:
            return guard.parse_proc_stat(pid, Path(f"/proc/{pid}/stat").read_text())
        except (OSError, ValueError, PermissionError, ProcessLookupError):
            return None
    def read_children(pid):
        return _read_all_thread_children(pid)
    baseline = {}
    unreadable_baseline = []
    for pid, _mib in guard.parse_gpu_app_rows(pre["apps_csv"], uuid_value):
        item = read_id(pid)
        if item is None:
            unreadable_baseline.append(pid)
        else:
            baseline[pid] = item.starttime
    if unreadable_baseline:
        return {"started":False,"gate_pass":False,
            "gate_reasons":["BASELINE_GPU_PID_IDENTITY_UNVERIFIABLE"],
            "unreadable_baseline_pids":unreadable_baseline,
            "pre":{k:v for k,v in pre.items() if k != "apps_csv"},
            "pre_app_rows":guard.parse_gpu_app_rows(pre["apps_csv"],uuid_value),
            "cleanup_pass":True,"continuation_allowed":False,
            "guard_path":str(guard_snapshot),"guard_sha256":sha_file(guard_snapshot)}
    core = cfg.get("core", {})
    core_path = Path(core["path"]).resolve()
    core_before = sha_file(core_path)
    if core_before != core["sha256"]:
        raise RuntimeError("CORE_IDENTITY_BEFORE_MISMATCH")

    started = time.time()
    stdout_handle = stdout_path.open("xb")
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout_handle,
                            stderr=subprocess.STDOUT, start_new_session=True)
    root_pid = proc.pid
    first = guard.collect_known_process_tree(root_pid, (), read_identity=read_id, read_children=read_children)
    root_stat = first.get(root_pid)
    root_start = root_stat.starttime if root_stat is not None else None
    tracker = guard.OwnerTracker(root_pid=root_pid, root_starttime=root_start or -1,
        pgid=root_pid, residual_grace_seconds=float(policy.get("residual_grace_seconds", 10)),
        unknown_persist_samples=int(policy.get("unknown_persist_samples", 2)),
        baseline_foreign_pids=baseline)
    if root_stat is not None and root_stat.pgid == root_pid:
        tracker.members[root_pid] = (root_stat.starttime, root_pid, started)
    samples, rechecked = [], set()
    max_own_seen = max_residual = max_unknown = max_conservative = 0
    min_free_seen = pre["free_MiB"]
    stop_reason = None

    def sample(label):
        nonlocal max_own_seen, max_residual, max_unknown, max_conservative, min_free_seen, stop_reason, rechecked
        snap = _gpu_snapshot(uuid_value)
        table = guard.collect_known_process_tree(root_pid, tracker.members,
            read_identity=read_id, read_children=read_children)
        table = guard.add_exact_baseline_identities(table, tracker.baseline_foreign_pids, read_identity=read_id)
        apps = guard.parse_gpu_app_rows(snap["apps_csv"], uuid_value)
        classified = guard.classify_gpu_apps(apps=apps, proc_table=table, tracker=tracker, now=time.time())
        requested = sorted(set(classified["new_foreign_pids"] + classified["persistent_unknown_pids"]))
        pending = [pid for pid in requested if pid not in rechecked]
        recheck = None
        if pending:
            recheck, identities, rechecked = guard.recheck_exact_gpu_pids(pending, rechecked, read_identity=read_id)
            table.update(identities)
            classified = guard.classify_gpu_apps(apps=apps, proc_table=table, tracker=tracker, now=time.time())
        own = classified["owned_MiB"] + classified["owned_residual_MiB"]
        conservative = own + classified["unknown_MiB"]
        max_own_seen = max(max_own_seen, own)
        max_residual = max(max_residual, classified["owned_residual_MiB"])
        max_unknown = max(max_unknown, classified["unknown_MiB"])
        max_conservative = max(max_conservative, conservative)
        min_free_seen = min(min_free_seen, snap["free_MiB"])
        samples.append({"label": label, "snapshot": {k:v for k,v in snap.items() if k != "apps_csv"},
            "app_rows": apps, "ownership": classified, "exact_pid_recheck": recheck,
            "conservative_budget_MiB": conservative, "root_pid": root_pid,
            "root_starttime": root_start,
            "proc_owner_snapshot": [{"pid": pid, "ppid": item.ppid, "pgid": item.pgid, "starttime": item.starttime}
                for pid,item in sorted(table.items()) if pid == root_pid or pid in tracker.members]})
        ok = snap["recovery_action"] == "None" and not any(v for row in snap["ecc"].values() for v in row.values())
        stop_reason = stop_reason or guard.resource_budget_stop_reason(
            health_ok=ok, free_mib=snap["free_MiB"], min_free_mib=min_free,
            owned_mib=classified["owned_MiB"], residual_mib=classified["owned_residual_MiB"],
            unknown_mib=classified["unknown_MiB"], max_total_mib=max_own,
            timeout=time.time()-started > float(policy.get("max_seconds", 900)))

    monitor_error = None
    while proc.poll() is None and stop_reason is None:
        try:
            time.sleep(1)
            sample("monitor")
        except Exception as exc:
            # Monitoring failure is a failed resource gate. Only verified
            # members of this process group may be signaled below.
            monitor_error = repr(exc)
            stop_reason = "RESOURCE_SAMPLE_FAILED"
    termination = {"sigterm_pids": [], "sigkill_pids": [], "group_signal_used": False}
    termination_errors = []
    if stop_reason:
        pidfd_open = getattr(os, "pidfd_open", None)
        pidfd_send = getattr(signal, "pidfd_send_signal", None)
        signaler = guard.signal_verified_member_pids
        try:
            termination["sigterm_pids"] = signaler(members=tracker.members, pgid=tracker.pgid,
                signum=signal.SIGTERM, read_identity=read_id, send_signal=os.kill,
                pidfd_open=pidfd_open, pidfd_send_signal=pidfd_send,
                close_fd=os.close if pidfd_open and pidfd_send else None)
        except Exception as exc:
            termination_errors.append("SIGTERM:" + repr(exc))
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                termination["sigkill_pids"] = signaler(members=tracker.members, pgid=tracker.pgid,
                    signum=signal.SIGKILL, read_identity=read_id, send_signal=os.kill,
                    pidfd_open=pidfd_open, pidfd_send_signal=pidfd_send,
                    close_fd=os.close if pidfd_open and pidfd_send else None)
            except Exception as exc:
                termination_errors.append("SIGKILL:" + repr(exc))
    rc = proc.wait()
    stdout_handle.close()
    final_status, capture_error = "COMPLETE", monitor_error
    try:
        sample("post_exit_final")
    except Exception as exc:
        final_status, capture_error = "NOT_COLLECTED", repr(exc)
        stop_reason = stop_reason or "RESOURCE_SAMPLE_FAILED"
        samples.append({"label":"post_exit_final", "resource_evidence_status":"NOT_COLLECTED", "capture_error":capture_error})
    if termination_errors:
        final_status = "NOT_COLLECTED"
        capture_error = ";".join([x for x in (capture_error, *termination_errors) if x])
    gate = guard.resource_gate_decision(process_exit_code=rc, stop_reason=stop_reason,
        final_sample_status=final_status, root_identity_captured=root_start is not None)
    # Test assertions affect strict owner-exit acceptance, not whether the
    # shared GPU remains safe for the next role. The resource stop predicate is
    # independent and still requires a complete final sample and known owner.
    continuation_allowed = (stop_reason is None and final_status == "COMPLETE" and root_start is not None)
    after = sha_file(core_path)
    cleanup = not _process_group_exists({"pid": root_pid})
    return {"started": True, "gate_pass": gate["resource_gate_pass"],
        "continuation_allowed": continuation_allowed, "process_exit_code": rc,
        "stop_reason": stop_reason, "resource_evidence_status": final_status,
        "resource_capture_error": capture_error, "pre": {k:v for k,v in pre.items() if k != "apps_csv"},
        "pre_app_rows": guard.parse_gpu_app_rows(pre["apps_csv"], uuid_value),
        "samples": samples, "peak_own_MiB": max_own_seen, "peak_owned_residual_MiB": max_residual,
        "peak_unknown_MiB": max_unknown, "peak_conservative_MiB": max_conservative,
        "minimum_free_MiB": min_free_seen, "cleanup_pass": cleanup,
        "termination": termination, "termination_errors":termination_errors,
        "monitor_error":monitor_error,"root_pid": root_pid, "root_starttime": root_start,
        "core_before_sha256": core_before, "core_after_sha256": after,
        "core_unchanged": after == core_before, "guard_path": str(guard_snapshot),
        "guard_sha256": sha_file(guard_snapshot), "process_identity_history": [
            {"pid": pid,"starttime":v[0],"pgid":v[1],"last_confirmed_epoch":v[2]} for pid,v in sorted(tracker.members.items())]}


def classify_nodes(planned, evidence):
    reports = evidence.get("reports", [])
    by_node = {}
    for report in reports:
        node = report.get("nodeid")
        if node is None:
            continue
        by_node.setdefault(node, {})[report.get("when")] = report
    output = []
    for node in planned:
        phases = by_node.get(node, {})
        normalized = {}
        durations = {}
        for phase in ("setup", "call", "teardown"):
            report = phases.get(phase)
            normalized[phase] = report.get("outcome") if report else "not_run"
            durations[phase] = float(report.get("duration_seconds", 0.0)) if report else 0.0
        outcomes = list(normalized.values())
        wasxfail = any(bool(phases.get(p, {}).get("wasxfail")) for p in ("setup", "call", "teardown"))
        if wasxfail and phases.get("call", {}).get("outcome") == "passed":
            status = "XPASS"
        elif wasxfail:
            status = "XFAIL"
        elif all(x == "passed" for x in outcomes):
            status = "PASS"
        elif phases.get("call", {}).get("outcome") == "failed":
            status = "FAIL"
        elif phases.get("setup", {}).get("outcome") == "failed" or phases.get("teardown", {}).get("outcome") == "failed":
            status = "ERROR"
        elif "skipped" in outcomes:
            status = "SKIP"
        elif any(x == "not_run" for x in outcomes):
            status = "NOT_RUN"
        else:
            status = "ERROR"
        failed = next((p for p in ("setup", "call", "teardown") if normalized[p] == "failed"), None)
        detail = phases.get(failed, {}).get("detail") if failed else None
        output.append({
            "nodeid": node,
            "status": status,
            **normalized,
            "phase_durations_s": durations,
            "total_duration_s": sum(durations.values()),
            "failed_phase": failed,
            "wasxfail": wasxfail,
            "xfail_reason": next((phases.get(p, {}).get("wasxfail") for p in ("setup", "call", "teardown") if phases.get(p, {}).get("wasxfail")), None),
            "short_error": str(detail).splitlines()[0][:1000] if detail else None,
        })
    return output


def cuda_role_run(plan, role):
    cfg = plan.get("backend_config", {})
    output_root = Path(plan["output_dir"]).resolve()
    role_dir = output_root / role
    if role_dir.exists():
        raise FileExistsError(f"FRESH_ROLE_OUTPUT_REQUIRED:{role_dir}")
    role_dir.mkdir(parents=True, exist_ok=False)
    cfg = {**cfg, "batch_output_dir": str(output_root)}
    _T.configure(role_dir / "PERF_BACKEND.json", role=role, kind="backend")
    role_id = uuid.uuid4().hex
    t0 = time.time()
    append_ledger({"event":"START", "role_attempt_id":role_id, "batch_id":plan["batch_id"],
        "role":role, "backend_device":"cuda", "node_ids":plan["ordered_node_ids"],
        "plan_sha256":sha_file(Path(plan["_plan_path"])), "started_epoch":t0,
        "source_identity":plan["exact_source_identity"]})
    receipt_path = role_dir / "receipt.json"
    stdout_path, stderr_path = role_dir / "stdout.log", role_dir / "stderr.log"
    evidence_path, launch_path = role_dir / "evidence.json", role_dir / "launch.json"
    status, error, evidence, source_identity, reservation = "INFRA_ERROR", None, {}, None, None
    argv, env_desc, launch_receipt = [], {}, {}
    resource = {"gate_pass":False,"cleanup_pass":False,"gate_reasons":["NOT_STARTED"]}
    process_rc = None
    core_before = core_after = None
    try:
        source_identity = verify_identity(plan)
        reservation = verify_reservation(plan)
        uuid_value = plan["resource_policy"]["gpu_uuid"]
        coord_lock = Path(plan["resource_policy"]["coordination_lock"]).resolve()
        if str(coord_lock) != str(Path(cfg["coordination_lock"]).resolve()):
            raise RuntimeError("COORDINATION_LOCK_CONFIG_MISMATCH")
        # Preserve the venv/bin/python symlink in argv.  Resolving it points at
        # the base runtime and drops pyvenv.cfg, which can hide venv packages.
        py = Path(cfg["python_by_role"][role])
        runner = Path(cfg["runner_path"]).resolve()
        runner_src = Path(cfg["runner_source_path"]).resolve()
        if not py.is_file() or not os.access(py, os.X_OK):
            raise RuntimeError("PYTHON_MISSING_OR_NOT_EXECUTABLE")
        if sha_file(runner) != cfg["runner_sha256"]:
            raise RuntimeError("PRIVATE_RUNNER_SHA_MISMATCH")
        if sha_file(runner_src) != cfg["runner_source_sha256"]:
            raise RuntimeError("UPSTREAM_RUNNER_SHA_MISMATCH")
        core = cfg["core"]
        core_path = Path(core["path"]).resolve()
        core_before = sha_file(core_path)
        if core_before != core["sha256"]:
            raise RuntimeError("CORE_IDENTITY_BEFORE_MISMATCH")
        env = os.environ.copy()
        for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
            env.pop(key, None)
        overrides = cfg["environment_by_role"][role]
        if not isinstance(overrides, dict):
            raise ValueError("ROLE_ENVIRONMENT_MUST_BE_OBJECT")
        if overrides.get("CUDA_VISIBLE_DEVICES") != uuid_value:
            raise RuntimeError("CUDA_UUID_ENVIRONMENT_MISMATCH")
        env.update({str(k):str(v) for k,v in overrides.items()})
        role_scratch = output_root / role
        for name in ("home", "tmp", "cache", "triton"):
            path = role_scratch / name
            path.mkdir(parents=True, exist_ok=True)
            env[{"home":"HOME", "tmp":"TMPDIR", "cache":"XDG_CACHE_HOME", "triton":"TRITON_CACHE_DIR"}[name]] = str(path)
        env["VLLM_TARGET_DEVICE"] = "cuda"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        tools_dir = str(Path(plan["adapter_worktree"]).resolve() / "tools")
        env["PYTHONPATH"] = os.pathsep.join(x for x in (env.get("PYTHONPATH", ""), tools_dir) if x)
        env_desc = {k:env.get(k) for k in ("VLLM_TARGET_DEVICE","CUDA_VISIBLE_DEVICES","JT_USE_CUDA","JT_BACKEND","JITTOR_HOME","OMP_NUM_THREADS","MKL_NUM_THREADS") if env.get(k) is not None}
        args = ["--backend", "torch" if role == "native" else "jittor", "--device", "cuda",
                "--evidence", str(evidence_path), "--", *plan["ordered_node_ids"]]
        argv = [str(py), str(runner), *args]
        lock_path = coord_lock
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = lock_path.open("a+")
        try:
            # Admission and lock are repeated immediately before every role.
            launch_receipt = {"argv":argv,"cwd":str(Path(plan["adapter_worktree"]).resolve()/"upstream/vllm"),
                "python":str(py),"runner_path":str(runner),"runner_sha256":cfg["runner_sha256"],
                "runner_source_path":str(runner_src),"runner_source_sha256":cfg["runner_source_sha256"],
                "env_allowlist":env_desc,"coordination_lock":str(lock_path),"started_epoch":time.time()}
            write_new(launch_path, launch_receipt)
            # The V8 monitor captures combined stdout/stderr. Keep a real empty
            # stderr sidecar so the evidence schema describes the actual capture.
            with stderr_path.open("xb"):
                pass
            # Keep the same advisory lock held for preflight, execution and cleanup.
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with _C.session(plan, role, env, role_dir):
                guarded = _run_cuda_guarded(plan, role, argv,
                    str(Path(plan["adapter_worktree"]).resolve()/"upstream/vllm"), env,
                    stdout_path, cfg, lock_file)
            process_rc = guarded.get("process_exit_code")
            resource = {"policy":plan["resource_policy"],"gate_pass":guarded["gate_pass"],
                "gate_reasons":guarded.get("gate_reasons",[]),"continuation_allowed":guarded.get("continuation_allowed"),
                "unreadable_baseline_pids":guarded.get("unreadable_baseline_pids",[]),
                "pre":guarded.get("pre"),"pre_app_rows":guarded.get("pre_app_rows"),
                "samples":guarded.get("samples",[]),"peak_own_MiB":guarded.get("peak_own_MiB"),
                "peak_owned_residual_MiB":guarded.get("peak_owned_residual_MiB"),
                "peak_unknown_MiB":guarded.get("peak_unknown_MiB"),
                "peak_conservative_MiB":guarded.get("peak_conservative_MiB"),
                "minimum_free_MiB":guarded.get("minimum_free_MiB"),
                "root_pid":guarded.get("root_pid"),"root_starttime":guarded.get("root_starttime"),
                "process_identity_history":guarded.get("process_identity_history",[]),
                "termination":guarded.get("termination"),"resource_evidence_status":guarded.get("resource_evidence_status"),
                "resource_capture_error":guarded.get("resource_capture_error"),
                "cleanup_pass":guarded.get("cleanup_pass") is True,
                "owner_guard_path":guarded.get("guard_path"),"owner_guard_sha256":guarded.get("guard_sha256")}
            if evidence_path.is_file():
                evidence = json.loads(evidence_path.read_text())
            else:
                raise RuntimeError("RUNNER_EVIDENCE_MISSING")
            core_after = sha_file(core_path)
            launch_receipt.update(ended_epoch=time.time(), exit_code=process_rc,
                resource_gate_pass=resource["gate_pass"], continuation_allowed=resource.get("continuation_allowed"))
            if evidence.get("phase") == "complete" and not evidence.get("error_type"):
                status = "COMPLETE"
            elif not resource["gate_pass"]:
                status = "BLOCKED"
            else:
                status = "INFRA_ERROR"
        finally:
            lock_file.close()
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
        if status != "BLOCKED":
            status = "INFRA_ERROR"
    per_node = classify_nodes(plan["ordered_node_ids"], evidence) if evidence else [
        {"nodeid":n,"status":"NOT_RUN","setup":"not_run","call":"not_run","teardown":"not_run",
         "phase_durations_s":{},"total_duration_s":0.0,"failed_phase":None,"wasxfail":False,"short_error":None}
        for n in plan["ordered_node_ids"]]
    fallback_before, fallback_after = evidence.get("fallback_before"), evidence.get("fallback_after")
    delta = (fallback_after-fallback_before) if role == "jittor" and isinstance(fallback_before,int) and isinstance(fallback_after,int) else (0 if role == "native" else None)
    output = {"schema":SCHEMA,"batch_id":plan["batch_id"],"role":role,"backend_device":"cuda","status":status,
        "planned_node_ids":plan["ordered_node_ids"],"collected_node_ids":evidence.get("collected",[]),
        "remaining_not_run_node_ids":[r["nodeid"] for r in per_node if "not_run" in (r["setup"],r["call"],r["teardown"])],
        "source_identity":plan["exact_source_identity"],"verified_source_identity":source_identity,
        "reservation":{"sha256":reservation["sha256"] if reservation else None,"task_keys":reservation["task_keys"] if reservation else [],
            "all_nodes_both_roles_eligible":reservation is not None,"plan_path":plan.get("_plan_path")},
        "runner":{"path":cfg.get("runner_path"),"sha256":cfg.get("runner_sha256"),
            "source_path":cfg.get("runner_source_path"),"source_sha256":cfg.get("runner_source_sha256")},
        "launch":{**launch_receipt,"environment":env_desc,"exit_code":process_rc},
        "pytest":{"process_exit_code":process_rc,"runner_phase":evidence.get("phase"),"per_node":per_node,
            "collected_node_ids":evidence.get("collected",[]),"collection_errors":evidence.get("collection_errors",[]),
            "wasxfail_by_node":{r["nodeid"]:r.get("wasxfail") for r in evidence.get("reports",[]) if r.get("wasxfail")}},
        "fallback":{"before":fallback_before,"after":fallback_after,"delta":delta,"applicable":role=="jittor"},
        "resource":resource,
        "core":{"path":str(core_path) if 'core_path' in locals() else cfg.get("core",{}).get("path"),
            "before_sha256":core_before,"after_sha256":core_after,
            "unchanged":bool(core_before and core_after and core_before==core_after)},
        "raw":{"stdout_path":str(stdout_path),"stderr_path":str(stderr_path),"capture_mode":"stdout_and_stderr_merged_in_stdout",
            "evidence_path":str(evidence_path),
            "launch_path":str(launch_path),"stdout_sha256":_safe_sha(stdout_path),"stderr_sha256":_safe_sha(stderr_path),
            "evidence_sha256":_safe_sha(evidence_path)},"error":error,"duration_seconds":time.time()-t0}
    try:
        write_new(receipt_path, output)
    except FileExistsError:
        pass
    append_ledger({"event":"TERMINAL","role_attempt_id":role_id,"batch_id":plan["batch_id"],"role":role,
        "backend_device":"cuda","node_ids":plan["ordered_node_ids"],"status":status,"process_exit_code":process_rc,
        "duration_seconds":output["duration_seconds"],"receipt_path":str(receipt_path),
        "receipt_sha256":_safe_sha(receipt_path),"raw":output["raw"],"source_identity":source_identity or plan["exact_source_identity"],
        "per_node":per_node})
    # Ordinary pytest failures are a completed role and must not suppress the
    # other backend. Infrastructure/resource failures remain nonzero.
    return 0 if status == "COMPLETE" else 2


def role_run(plan, role):
    if role not in ("native", "jittor"):
        raise ValueError("ROLE_MUST_BE_NATIVE_OR_JITTOR")
    if plan.get("backend_device") == "cuda":
        return cuda_role_run(plan, role)
    if plan.get("backend_device") != "cpu":
        raise ValueError("UNSUPPORTED_BACKEND_DEVICE")
    cfg = plan.get("backend_config", {})
    output_root = Path(plan["output_dir"]).resolve()
    role_dir = output_root / role
    if role_dir.exists():
        raise FileExistsError(f"FRESH_ROLE_OUTPUT_REQUIRED:{role_dir}")
    role_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.time()
    role_id = uuid.uuid4().hex
    started = {
        "event": "START", "role_attempt_id": role_id, "batch_id": plan["batch_id"],
        "role": role, "backend_device": "cpu", "node_ids": plan["ordered_node_ids"],
        "plan_sha256": sha_file(Path(plan["_plan_path"])), "started_epoch": t0,
        "source_identity": plan["exact_source_identity"],
    }
    append_ledger(started)

    receipt_path = role_dir / "receipt.json"
    stdout_path = role_dir / "stdout.log"
    stderr_path = role_dir / "stderr.log"
    evidence_path = role_dir / "evidence.json"
    launch_path = role_dir / "launch.json"
    status = "INFRA_ERROR"
    process_rc = None
    process_identity = None
    resource = cpu_resource_preflight(plan.get("resource_policy", {}))
    source_identity = None
    evidence = {}
    argv = []
    env_desc = {}
    core_before = core_after = None
    child_peak_rss = None
    cleanup_pass = False
    error = None
    runner_exit = None

    try:
        source_identity = verify_identity(plan)
        reservation = verify_reservation(plan)
        if not resource["gate_pass"]:
            status = "BLOCKED"
            raise RuntimeError("CPU_RESOURCE_GATE:" + ",".join(resource["gate_reasons"]))

        runner_path = Path(cfg["runner_path"]).resolve()
        runner_sha = cfg["runner_sha256"]
        if sha_file(runner_path) != runner_sha:
            raise RuntimeError("PRIVATE_RUNNER_SHA_MISMATCH")
        source_runner_path = Path(cfg["runner_source_path"]).resolve()
        source_runner_sha = cfg["runner_source_sha256"]
        if sha_file(source_runner_path) != source_runner_sha:
            raise RuntimeError("UPSTREAM_RUNNER_SHA_MISMATCH")

        python = cfg["python_by_role"][role]
        if not Path(python).is_file():
            raise RuntimeError(f"PYTHON_MISSING:{python}")
        core = cfg.get("core_by_role", {}).get(role, cfg.get("core", {}))
        core_path = Path(core["path"]).resolve()
        expected_core = core["sha256"]
        core_before = sha_file(core_path)
        if core_before != expected_core:
            raise RuntimeError("CORE_IDENTITY_BEFORE_MISMATCH")

        env = os.environ.copy()
        for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
            env.pop(key, None)
        overrides = cfg.get("environment_by_role", {}).get(role, {})
        if not isinstance(overrides, dict):
            raise ValueError("ROLE_ENVIRONMENT_MUST_BE_OBJECT")
        forbidden = {"PYTEST_ADDOPTS", "PYTEST_PLUGINS", "CUDA_VISIBLE_DEVICES"}
        if forbidden.intersection(overrides):
            raise ValueError("FORBIDDEN_BATCH_ENV_OVERRIDE")
        env.update({str(k): str(v) for k, v in overrides.items()})
        tools_dir = str(Path(plan["adapter_worktree"]).resolve() / "tools")
        upstream_dir = str(Path(plan["adapter_worktree"]).resolve() / "upstream" / "vllm")
        py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(x for x in (py_path, tools_dir) if x)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["VLLM_TARGET_DEVICE"] = "cpu"
        env_desc = {k: env.get(k) for k in ("VLLM_TARGET_DEVICE", "JT_USE_CUDA", "JT_BACKEND", "OMP_NUM_THREADS", "MKL_NUM_THREADS") if env.get(k) is not None}

        arguments = ["--backend", "torch" if role == "native" else "jittor",
                     "--device", "cpu", "--evidence", str(evidence_path)]
        argv = [python, str(runner_path), *arguments, "--", *plan["ordered_node_ids"]]
        launch = {
            "argv": argv,
            "cwd": upstream_dir,
            "started_epoch": time.time(),
            "env_allowlist": env_desc,
            "runner_path": str(runner_path),
            "runner_sha256": runner_sha,
            "runner_source_path": str(source_runner_path),
            "runner_source_sha256": source_runner_sha,
            "timeout_seconds": cfg.get("timeout_seconds"),
        }
        write_new(launch_path, launch)
        timeout = cfg.get("timeout_seconds")
        with stdout_path.open("x", encoding="utf-8") as stdout_f, stderr_path.open("x", encoding="utf-8") as stderr_f:
            proc = subprocess.Popen(argv, cwd=upstream_dir, env=env, stdout=stdout_f, stderr=stderr_f,
                                    start_new_session=True, text=True)
            process_identity = proc_identity(proc.pid)
            try:
                runner_exit = proc.wait(timeout=float(timeout) if timeout else None)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    runner_exit = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    runner_exit = proc.wait()
                status = "INFRA_ERROR"
                error = "ROLE_TIMEOUT"
            launch["ended_epoch"] = time.time()
            launch["exit_code"] = runner_exit
            launch["process_identity"] = process_identity
            launch["timed_out"] = error == "ROLE_TIMEOUT"
            write_new(role_dir / "launch_terminal.json", launch)

        if evidence_path.is_file():
            evidence = json.loads(evidence_path.read_text())
        else:
            raise RuntimeError("RUNNER_EVIDENCE_MISSING")
        if error is None:
            status = "COMPLETE"
        process_rc = runner_exit
        remaining = [n for n in plan["ordered_node_ids"] if n not in evidence.get("collected", [])]
        per_node = classify_nodes(plan["ordered_node_ids"], evidence)
        if resource["gate_pass"] and process_rc is not None and process_rc != 0:
            # pytest assertion failures are ordinary complete results; infra errors
            # are distinguished by the runner's terminal phase / evidence fields.
            if evidence.get("phase") not in ("complete",) or evidence.get("error_type"):
                status = "INFRA_ERROR"
        core_after = sha_file(core_path)
        cleanup_pass = process_rc is not None and not _process_group_exists(process_identity)
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
        if status != "BLOCKED":
            status = "INFRA_ERROR"
    finally:
        if core_before is not None and core_after is None:
            try:
                cp = Path(cfg.get("core_by_role", {}).get(role, cfg.get("core", {}))["path"])
                core_after = sha_file(cp)
            except Exception:
                pass
        core_unchanged = bool(core_before and core_after and core_before == core_after)
        fallback_before = evidence.get("fallback_before")
        fallback_after = evidence.get("fallback_after")
        fallback_delta = (fallback_after - fallback_before) if isinstance(fallback_before, int) and isinstance(fallback_after, int) else None
        if role == "native":
            fallback_delta = 0
        launch_receipt = {
            "argv": argv,
            "environment": env_desc,
            "started_utc_epoch": t0,
            "ended_utc_epoch": time.time(),
            "exit_code": process_rc,
            "process_identity": process_identity,
        }
        collection_errors = evidence.get("collection_errors", [])
        if not evidence:
            per_node = [{"nodeid": n, "status": "NOT_RUN", "setup": "not_run", "call": "not_run", "teardown": "not_run",
                         "phase_durations_s": {}, "total_duration_s": 0.0, "failed_phase": None, "short_error": None}
                        for n in plan["ordered_node_ids"]]
        else:
            per_node = classify_nodes(plan["ordered_node_ids"], evidence)
        remaining = [n for n, r in zip(plan["ordered_node_ids"], per_node)
                     if "not_run" in (r.get("setup"), r.get("call"), r.get("teardown"))]
        output = {
            "schema": SCHEMA,
            "batch_id": plan.get("batch_id"),
            "role": role,
            "backend_device": plan.get("backend_device"),
            "status": status,
            "planned_node_ids": plan.get("ordered_node_ids", []),
            "collected_node_ids": evidence.get("collected", []),
            "remaining_not_run_node_ids": remaining,
            "source_identity": plan.get("exact_source_identity"),
            "verified_source_identity": source_identity,
            "reservation": {
                "sha256": (reservation.get("sha256") if "reservation" in locals() else None),
                "task_keys": (reservation.get("task_keys") if "reservation" in locals() else []),
                "all_nodes_both_roles_eligible": (reservation is not None if "reservation" in locals() else False),
                "plan_path": plan.get("_plan_path"),
            },
            "runner": {
                "path": cfg.get("runner_path"),
                "sha256": cfg.get("runner_sha256"),
                "source_path": cfg.get("runner_source_path"),
                "source_sha256": cfg.get("runner_source_sha256"),
            },
            "launch": launch_receipt,
            "pytest": {
                "process_exit_code": process_rc,
                "runner_phase": evidence.get("phase"),
                "per_node": per_node,
                "collection_errors": collection_errors,
            },
            "fallback": {
                "before": fallback_before,
                "after": fallback_after,
                "delta": fallback_delta,
                "applicable": role == "jittor",
            },
            "resource": {
                "policy": plan.get("resource_policy", {}),
                "gate_pass": resource.get("gate_pass") is True,
                "pre": resource,
                "post": {"available_memory_bytes": free_memory_bytes()},
                "own_peak_rss_bytes": child_peak_rss,
                "unknown_upper_bound_bytes": 0,
                "cleanup_pass": cleanup_pass,
                "cpu_only": True,
            },
            "core": {"path": cfg.get("core_by_role", {}).get(role, cfg.get("core", {})).get("path"),
                     "before_sha256": core_before, "after_sha256": core_after, "unchanged": core_unchanged},
            "raw": {
                "stdout_path": str(stdout_path), "stderr_path": str(stderr_path),
                "evidence_path": str(evidence_path),
                "launch_path": str(launch_path),
                "stdout_sha256": _safe_sha(stdout_path),
                "stderr_sha256": _safe_sha(stderr_path),
                "evidence_sha256": _safe_sha(evidence_path),
            },
            "error": error,
            "duration_seconds": max(0.0, time.time() - t0),
        }
        try:
            write_new(receipt_path, output)
        except FileExistsError:
            # Fresh output is part of the execution contract; do not overwrite.
            pass
        terminal = {
            "event": "TERMINAL", "role_attempt_id": role_id, "batch_id": plan.get("batch_id"),
            "role": role, "backend_device": "cpu", "node_ids": plan.get("ordered_node_ids", []),
            "status": status, "process_exit_code": process_rc,
            "duration_seconds": max(0.0, time.time() - t0),
            "receipt_path": str(receipt_path), "receipt_sha256": _safe_sha(receipt_path),
            "raw": output["raw"], "source_identity": source_identity or plan.get("exact_source_identity"),
            "per_node": per_node,
        }
        append_ledger(terminal)
    return 0 if status == "COMPLETE" else 2


def _safe_sha(path):
    try:
        return sha_file(Path(path))
    except OSError:
        return None


def _process_group_exists(identity):
    if not identity:
        return False
    try:
        os.killpg(identity["pid"], 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=("native", "jittor"))
    args = parser.parse_args()
    path = args.plan.resolve()
    plan = json.loads(path.read_text())
    plan["_plan_path"] = str(path)
    return role_run(plan, args.role)



# Pure observation around existing calls; no cached values, guard or result substitutions.
for _name in ("verify_identity", "verify_reservation", "sha_file", "_gpu_snapshot", "append_ledger", "write_new", "_run_cuda_guarded"):
    globals()[_name] = _T.wrap(globals()[_name], "backend_" + _name)

if __name__ == "__main__":
    raise SystemExit(main())
