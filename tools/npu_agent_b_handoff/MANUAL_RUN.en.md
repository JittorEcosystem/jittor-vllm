# Manual operations for the NPU handoff

[中文](MANUAL_RUN.md) · [Context](HANDOFF.en.md)

Use the existing VS Code/SSH terminal on `cscg-hw00` as `tuser028`. The login alias/IP was not verified; retain your established login method. No test is currently running and no process or lock needs cleanup.

## Required: checkout identity and source verification

```bash
LAB=/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab
ST="$LAB/_state"
cd "$LAB/worktrees/agent-b-handoff-20261216"
hostname
id -u
git status --short --branch
git log -1 --format='%H %s'
python3 tools/npu_agent_b_handoff/verify_archive.py --check-server-sources
```

Expected host/UID:cscg-hw00/10028; branch`tools/npu-agent-b-handoff-20261216`;343 byte-identical source files and `SOURCE_ARCHIVE_IDENTITY_AND_SYNTAX_PASS`. These Host commands were executed without device operations. Later legitimate original-source changes require review, not hash rewriting.

Fresh clone on another machine, not independently tested there and containing no server environment:

```bash
git clone --branch tools/npu-agent-b-handoff-20261216 https://github.com/JittorEcosystem/jittor-vllm.git jittor-vllm-npu-handoff
cd jittor-vllm-npu-handoff
python3 tools/npu_agent_b_handoff/verify_archive.py
```

Confirm the final commit against server `$ST/npu-agent-b-handoff-20261216/PUSH_RECEIPT.json`. Do not switch a dirty existing checkout. Reading this handoff requires no reinstall,model download or Core rebuild.

## Required: inspect B1 results

```bash
B1PKG="$ST/b1-9456-alias-merge-reception-20261215"
B1PY="$ST/b1-f2b-ce3-host-reception-20261205/env311/bin/python"
"$B1PY" -B "$B1PKG/runtime/host_check_entry.py" --config "$B1PKG/physical0/CONFIG.json" status
cat "$B1PKG/ACTUAL_FIXED121_CONTINUOUS_SCREENING_RESULT_V2_20261215.json"
less "$B1PKG/ACTUAL_SCREENING_121_NODES_20261215.tsv"
less "$B1PKG/physical0/run/batch-003/execution/worker.stdout"
less "$B1PKG/physical0/run/batch-003/execution/worker.stderr"
cat "$B1PKG/physical0/run/batch-005/execution/PROCESS_TERMINAL.json"
```

The status command was verified with exit0:pytest7.4.4,QUEUE_EXHAUSTED,batches5,imports5,121SCREENING,empty remaining list. It is not running. The consumed ROOT_GO cannot resume this phase. Full-controller throughput904.15/hour is neither paired throughput nor pure kernel speed. Inspect original assertions,ACL windows,fallback,natural exit and cache receipts together; SCREENING cannot promote the formal ledger.

## Required: inspect B2 and pending authority

```bash
G55="$ST/b2-g55-21db-core-offline-request-20261214"
G4="$ST/b2-http955e-bootstrap-corrected-request-20261214"
NEXT="$ST/b2-http955e-zero-build-continuation-request-20261215"
cat "$G55/ACTUAL_QUALIFICATION_TIMEOUT_DISPOSITION_V2_20261215.json"
cat "$G4/ACTUAL_CORE_PASS_HTTP_NOT_RUN_DISPOSITION_20261215.json"
cat "$NEXT/PERMISSION_REQUEST.json"
sha256sum "$NEXT/RUN_MANIFEST.json" "$NEXT/PERMISSION_REQUEST.json"
```

Expect Manifest`edadc49f…`,Request`0376c6b0…`; complete hashes in HANDOFF. Group55 has no linked Core;Group4 has a qualified Core but zeroHTTP. The new request is unapproved and no ROOT_GO exists. Never manufacture an approval record.

## Optional: read-only process and resource observations

```bash
ps -u 10028 -o pid,ppid,etime,args --width 200 | rg 'screening_controller|screening_worker|phase_controller|native_controller|native_worker|g55_worker|received_engine_worker' || true
npu-smi info
```

The search may match itself; verify PID,PPID,start time and argv. It sends no signals. A management snapshot is not complete admission: sustained activity,classified sharing,V2,Core/cache and authority still apply. No fresh NPU admission was performed during handoff. NPU3 HealthOK alone does not establish recovery.

## Optional: verify Core bytes without loading

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib,json
s=Path('/beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state')
b=json.loads((s/'b1-9456-alias-merge-reception-20261215/physical0/CONFIG.json').read_text())
g=json.loads((s/'b2-http955e-zero-build-continuation-request-20261215/QUALIFIED_CORE_PROVENANCE.json').read_text())
for record in (b['Core'],b['stamp'],g['newCore'],g['stamp']):
    p=Path(record['path'])
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],str(p)
    print('IDENTITY_MATCH',p,record['sha256'])
PY
```

All four identities were verified. File existence/hash does not establish runtime acceptance. Stop the affected device task on mismatches; never rewrite stamps or substitute an old Core.

## Next actual run: new Group4 exact approval required

There is currently **no immediately reusable authorized device command**. All three old once-only stages are consumed; HTTP continuation is pending. Obtain direct approval for the new exact Request and formal tool review, establish a fresh legitimate ROOT_GO/USER_AUTHORIZATION through the frozen workflow, then perform current resource/V2/source/cache checks.

The following argv was checked against the manifest and actual existing paths; the continuation itself has not run. It remains commented intentionally:

```bash
# NOT CURRENTLY AUTHORIZED. Only after exact new user/tool approval and a valid ROOT_GO:
# /usr/bin/timeout --signal=TERM --kill-after=10s 1320s \
#   /beegfs/home/tuser028/qwen35-jittor/third_party/jittor-lab/_state/b2-http955e-formal-request-20261214/env/bin/python -I -B \
#   "$NEXT/phase_controller.py" --execute --root-go "$NEXT/ROOT_GO.json"
```

Use the original controller's frozen environment,guards and V2. Do not separately run the Runtime validator with --check-only,bypass prior auto-review rejection,rebuild Core,extend60sHTTP or start concurrent B1.

Expected future results are under `$NEXT/execution/PHASE_RESULT.json` and materialized `$NEXT/http-packet/` (not yet created; confirm the actual materialized path). Original requests,responses,Tokens,Core provenance,fallback0,shutdown,natural per-process exits,V2 release and all cache guards must pass before independent full-Support review. Exit0 or Core qualification alone cannot add a Support PASS.

## Stop and resume

No current task needs stopping. Existing B1 supports batch-boundary stop and checked resume, but the exhausted phase cannot be resumed. For a future approved and unfinished phase, the existing command forms are:

```bash
# Use the NEW exact stage's paths and remaining authority; old paths below are only examples:
# "$B1PY" -B "$B1PKG/runtime/host_check_entry.py" --config "$B1PKG/physical0/CONFIG.json" stop
# "$B1PY" -B "$B1PKG/runtime/host_check_entry.py" --config "$B1PKG/physical0/CONFIG.json" --grant "$B1PKG/physical0/ROOT_GO.json" resume
```

Do not copy old grants or run these examples as a new phase. B2 relies on original process supervision and natural cleanup. Check exact ownership and process-start identity before emergency intervention; never use `pkill python`/`killall`,delete locks/databases/caches,or affect external processes. No persistent background service is installed; closing the window does not guarantee continuation or recovery.

## Interpretation and manual boundaries

PASS means every corresponding contract requirement was actually met. SCREENING is recorded separately. FAIL preserves the actual failed assertion; PARTIAL means only some entries passed;BLOCKED names the real unmet condition;NOT_RUN means never executed. Collection,Host checks and build success cannot substitute for NPU acceptance.

Safe manual actions include read-only status,logs,SHA checks and forwarding exact requests/errors. New authorization generation,cache bridges,device rebinding,Core builds,unknown-process handling and numerical contract changes must follow the original gates rather than guessed edits. Preserve all raw evidence and model assets.
