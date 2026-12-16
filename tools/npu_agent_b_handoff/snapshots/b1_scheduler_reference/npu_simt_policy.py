"""Pure stdlib policy. Importing this module does not import a framework."""
import hashlib
import json
import math
import re
from pathlib import Path

FRAMEWORK = "0a23c2410cf3571e15200466b4caf4019f90d8cf"
ADAPTER = "2e08a3b4bb442fd6230a3c23e73964a86e5dc3a5"
CALLS = ((1, 12345, 0), (2, 12345, 4), (3, 67890, 0),
         (4, 12345, 0), (5, 12345, 4), (6, 67890, 0),
         (7, 0xFEDCBA9876543210, 0), (8, 0xFEDCBA9876543210, 0))
REPLAYS = ((1, 4), (2, 5), (3, 6), (7, 8))
CODE = """npu_simt_probe::run(out0_p, out0_shape0, data.at("call_id"),
 data.at("seed_lo"), data.at("seed_hi"), data.at("offset_lo"),
 data.at("offset_hi"), data.at("user_ordinal"));"""


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def parameters(call, ordinal):
    cid, seed, offset = call
    require(type(cid) is int and 1 <= cid <= 8, "call id")
    require(type(seed) is int and 0 <= seed < 2**64, "seed bits")
    require(type(offset) is int and offset in (0, 4), "offset")
    require(type(ordinal) is int and ordinal >= 0, "ordinal")
    return dict(call_id=cid, seed_lo=seed & 0xFFFFFFFF, seed_hi=seed >> 32,
                offset_lo=offset & 0xFFFFFFFF, offset_hi=offset >> 32,
                user_ordinal=ordinal)


def decode_lanes(data, prefix):
    a, b = data[prefix + "_lo"], data[prefix + "_hi"]
    require(all(type(x) in (int, float) and math.isfinite(x) and
                0 <= x < 2**32 and int(x) == x for x in (a, b)), "uint32 lanes")
    return int(a) | (int(b) << 32)


def read_receipts(stderr):
    return [json.loads(line.removeprefix("SIMT_RECEIPT "))
            for line in stderr.splitlines() if line.startswith("SIMT_RECEIPT ")]


def native_record(text, before, worker_file, expected_line=None):
    require("backend=acl device=" in text, "native ACL report absent")
    require("unavailable_threads=0" in text and "unrecorded_origin_captures=0" in text,
            "native origin visibility incomplete")
    selected = []
    for line in text.splitlines():
        m = re.search(r"seq=(\d+) stream=(\d+).*op=code\b", line)
        source = str(worker_file) + ":" + (str(expected_line) if expected_line is not None else "")
        if m and int(m[1]) > before and source in line and "(path truncated)" not in line:
            if expected_line is not None and not re.search(re.escape(source) + r"(?:\s|$)", line):
                continue
            selected.append(dict(sequence=int(m[1]), outer_stream=m[2], raw=line))
    require(selected, "fresh source-bound CodeOp event absent")
    return selected


def validate_receipts(events, call, pid, pointer, ordinal):
    cid, seed, offset = call
    rows = [e for e in events if e["call_id"] == cid]
    require(rows and rows[0]["api"] == "begin" and rows[-1]["api"] == "end", "CANN call incomplete")
    names = [r["api"] for r in rows]
    needed = ["aclrtGetDevice", "aclrtCreateStream", "aclCreateTensor",
              "aclnnSimThreadExponentialGetWorkspaceSize", "aclSetAclOpExecutorRepeatable",
              "aclnnSimThreadExponential", "aclrtSynchronizeStream",
              "aclDestroyAclOpExecutor", "aclDestroyTensor", "aclrtDestroyStream"]
    require(all(names.count(n) == 1 for n in needed), "CANN API receipts missing/duplicated")
    require([names.index(n) for n in needed] == sorted(names.index(n) for n in needed), "CANN order")
    require(len(rows) == 12 + 2 * int("aclrtMalloc" in names), "unexpected CANN receipt")
    if "aclrtMalloc" in names:
        require(names.count("aclrtMalloc") == names.count("aclrtFree") == 1, "workspace lifecycle")
    launch = next(r for r in rows if r["api"] == "aclnnSimThreadExponential")
    require(int(launch["inner_stream"]) != 0, "inner CANN stream unknown")
    for row in rows:
        require(row["pid"] == pid and row["return_code"] == 0, "CANN failed/wrong PID")
        require(int(row["seed_bits"]) == seed and int(row["offset"]) == offset, "CANN parameter mismatch")
        require(int(row["output_pointer"]) == pointer and row["count"] == 17 and row["lambda"] == 1
                and row["dtype"] == "float32", "CANN allocation/count mismatch")
    require(launch["user_device"] == ordinal, "CANN ordinal mismatch")
    times = [r["monotonic_ns"] for r in rows]
    require(times == sorted(times), "receipt clock")
    return dict(call_id=cid, seed_bits=str(seed), offset=offset,
                output_pointer=str(pointer), inner_stream=launch["inner_stream"],
                API_return_codes={r["api"]: r["return_code"] for r in rows})


def assess(worker, events, exitcode, natural, timed_out, forced_signals):
    require(worker["status"] == "PASS_STATELESS_SIMT_ONLY", "worker did not pass")
    require(exitcode == 0 and natural and not timed_out and not forced_signals, "natural exit required")
    require(worker["Core_loads"] == 1 and worker["Core_builds"] == 0, "Core scope")
    require(all(worker[k] == 0 for k in ("fallback_before", "fallback_after",
            "fallback_after_scope", "fallback_finally")), "fallback incomplete/nonzero")
    require(len(worker["draws"]) == 8 and len(events) <= 112, "draw/receipt bound")
    require({e["call_id"] for e in events} == set(range(1, 9)), "unexpected draw id")
    pid, ordinal = worker["pid"], worker["sdk_mapping"]["user"]
    for call, draw in zip(CALLS, worker["draws"]):
        require(draw["call_id"] == call[0], "draw identity")
        require(draw["dtype"] == "float32" and draw["shape"] == [17], "draw type/shape")
        meta = draw["placement"]
        # Exact native Var FollowRuntime source contract, not compat Tensor npu label.
        require(meta == dict(device=f"cuda:{ordinal}", location="device",
                             placement_backend=-1, device_id=ordinal), "native ACL placement mismatch")
        require(draw["native_selected"], "missing native outer event")
        require(len(draw["values"]) == 17 and all(math.isfinite(v) and v >= 0 for v in draw["values"]),
                "invalid exponential outputs")
        require(len(draw["bits_uint32"]) == 17, "raw output bits")
        draw["CANN_receipt"] = validate_receipts(events, call, pid, int(draw["raw_pointer"]), ordinal)
        launch = next(e for e in events if e["call_id"] == call[0] and e["api"] == "aclnnSimThreadExponential")
        for field in ("simt_entry", "workspace_entry"):
            address = int(launch[field])
            require(any(Path(obj["path"]).name == "libopapi.so" and
                        any(lo <= address < hi for lo, hi in obj["ranges"])
                        for obj in worker["loaded_CANN_objects"]), "CANN symbol address/library mapping")
    by_id = {d["call_id"]: d for d in worker["draws"]}
    for a, b in REPLAYS:
        require(by_id[a]["bits_uint32"] == by_id[b]["bits_uint32"], "seed/offset replay differs")
    worker["changed_seed_observed_equal"] = by_id[1]["bits_uint32"] == by_id[3]["bits_uint32"]
    worker["changed_offset_observed_equal"] = by_id[1]["bits_uint32"] == by_id[2]["bits_uint32"]
    # Record equality either way; it is not a proof of consumption/independence.
    return worker
