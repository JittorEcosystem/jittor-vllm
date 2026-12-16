"""Bounded B-owned cache additions; no framework imports or cache writes."""
import json
import re
import stat
from pathlib import Path


def verify_lock_identity(lock, observed=None):
    """One canonical dev/ino stat contract, shared by preflight/controller/worker.

    This only inspects metadata. It never takes a lease or imports a framework.
    No aliases/defaults: historical device/inode spellings must fail explicitly.
    """
    from npu_simt_policy import require
    fields = {"path", "dev", "ino", "uid", "mode", "bytes", "mtime_ns", "ctime_ns"}
    require(isinstance(lock, dict) and set(lock) == fields,
            "kernel lock schema must be exactly path/dev/ino/uid/mode/bytes/mtime_ns/ctime_ns")
    require(isinstance(lock["path"], str) and Path(lock["path"]).is_absolute(),
            "kernel lock path must be absolute")
    require(all(type(lock[k]) is int for k in fields - {"path"}), "kernel lock metadata must be integers")
    require(lock["uid"] == 10028 and lock["bytes"] == 0 and stat.S_ISREG(lock["mode"]),
            "kernel lock owner/type/size")
    path = Path(lock["path"])
    require(not path.is_symlink(), "kernel lock symlink forbidden")
    st = path.stat() if observed is None else observed
    actual = dict(path=str(path), dev=st.st_dev, ino=st.st_ino, uid=st.st_uid,
                  mode=st.st_mode, bytes=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
    require(actual == lock, "original kernel lock stat identity mismatch")
    return actual


def inventory(roots):
    from npu_simt_policy import digest, require
    rows = {}
    for root in roots:
        for p in sorted(Path(root).resolve(strict=True).rglob("*")):
            require(not p.is_symlink(), "cache symlink outside frozen policy")
            if p.is_file():
                st = p.stat()
                rows[str(p)] = dict(bytes=st.st_size, sha256=digest(p), uid=st.st_uid,
                    mode=st.st_mode, device=st.st_dev, inode=st.st_ino,
                    mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
    return rows


def delta(before, after, policy, worker=None, complete=True):
    """Return all violations so raw differences survive a failed closeout."""
    added = sorted(after.keys() - before.keys())
    missing = sorted(before.keys() - after.keys())
    changed = sorted(p for p in before.keys() & after.keys() if before[p] != after[p])
    violations = ["existing cache file missing: " + p for p in missing]
    ledgers = []
    for p in changed:
        a, b = before[p], after[p]
        if p not in policy["lock_ledgers"] or worker is None:
            violations.append("existing file changed: " + p)
            continue
        # The compiler's original coordination ledger is not a JIT artifact.
        # Never allow a different inode/owner/mode to be hidden as bookkeeping.
        if any(a[k] != b[k] for k in ("device", "inode", "uid", "mode")):
            violations.append("lock ledger identity changed: " + p)
            continue
        try:
            record = json.loads(Path(p).read_text())
            ok = (record["pid"] == worker["pid"]
                  and worker["started_wall_ns"] // 10**9 <= record["time"]
                  <= worker["finished_wall_ns"] // 10**9 + 1
                  and policy["worker_script"] in record["cmd"])
            if not ok:
                raise ValueError("not this worker ledger")
            ledgers.append(dict(path=p, record=record))
        except (OSError, KeyError, ValueError, TypeError):
            violations.append("unbound lock ledger record: " + p)
    groups = {}
    jit = Path(policy["jit_directory"])
    for p in added:
        path = Path(p)
        if path.parent != jit:
            violations.append("addition outside canonical JIT directory: " + p)
            continue
        m = re.fullmatch(r"(code__source_backend_acl__IN_SIZE_0__.*_op)(\.cc|\.so|\.so\.d|\.so\.key)", path.name)
        if not m:
            violations.append("unapproved JIT product or leftover temporary: " + p)
            continue
        groups.setdefault(m[1], {})[m[2]] = p
    if len(groups) > 1 or (complete and len(groups) != 1):
        violations.append("expected one public SIMT CodeOp specialization")
    products = []
    for stem, files in groups.items():
        try:
            if complete and set(files) != {".cc", ".so", ".so.d", ".so.key"}:
                raise ValueError("incomplete compiler product quartet")
            if ".cc" not in files:
                raise ValueError("source absent")
            source = Path(files[".cc"]).read_text()
            for fragment in ('#include "npu_simt_bridge.h"', "npu_simt_probe::run(out0_p", "#define source_backend acl", "#define IN_SIZE 0", "#define out0_type float32"):
                if fragment not in source:
                    raise ValueError("non-SIMT CodeOp source: " + fragment)
            if ".so.d" in files and policy["bridge_header"] not in Path(files[".so.d"]).read_text().replace("\\\n", ""):
                raise ValueError("dependency does not bind frozen bridge header")
            if ".so" in files:
                elf = Path(files[".so"]).read_bytes()[:20]
                if elf[:5] != b"\x7fELF\x02" or int.from_bytes(elf[18:20], "little") != 183:
                    raise ValueError("not ELF64 AArch64")
            if ".so.key" in files and not Path(files[".so.key"]).stat().st_size:
                raise ValueError("empty compiler cache key")
            products.append(dict(stem=stem, files=files))
        except (OSError, ValueError) as error:
            violations.append(stem + ": " + str(error))
    return dict(allowed=not violations, added=added, missing=missing, changed=changed,
                allowed_lock_ledgers=ledgers, SIMT_products=products, violations=violations,
                old_results_rewritten=False, automatically_resealed=False)


def environment(config):
    env = config["runtime"]["environment"]
    expected = {"JT_BACKEND": "acl", "JITTOR_NO_BUILD": "1", "JITTOR_TORCH_SHIM": "0",
                "ASCEND_RT_VISIBLE_DEVICES": "3", "JITTOR_VLLM_ACL_PHYSICAL_DEVICES": "3",
                "JT_BUILD_NVCC_FLAGS": "", "PYTHONDONTWRITEBYTECODE": "1"}
    if any(env.get(k) != v for k, v in expected.items()) or any(k.startswith("JT_HCCL_") for k in env):
        raise RuntimeError("B frozen environment/allocation/build fingerprint mismatch")
    root = Path(config["packet_directory"]) / "isolated-runtime"
    for k in ("TMPDIR", "CCACHE_DIR", "ASCEND_WORK_PATH", "ASCEND_CACHE_PATH", "ASCEND_PROCESS_LOG_PATH"):
        p = Path(env[k])
        if not p.is_relative_to(root):
            raise RuntimeError("non-isolated runtime output: " + k)
    return env


def modules_receipt():
    """Actual loaded pure tool origins, checked before locks/Core and by worker."""
    import sys
    from npu_simt_policy import digest
    result = []
    for name in ("npu_simt_policy", "npu_simt_cache", "npu_simt_worker"):
        m = sys.modules.get(name)
        if m is not None:
            p = Path(m.__file__).resolve()
            result.append(dict(module=name, path=str(p), sha256=digest(p)))
    return result
