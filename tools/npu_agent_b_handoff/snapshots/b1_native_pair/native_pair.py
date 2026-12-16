#!/usr/bin/env python3
"""Host-only provenance and strict pair aggregator. Never initializes a device."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ST = HERE.parent
NATIVE = ST / 'manual-native-npu-20261209/venv'
SITE = NATIVE / 'lib/python3.11/site-packages'
WHEEL = ST / 'npu-formal029-product-20261104-r1/dependency-full-148-r1/wheelhouse/vllm-0.29.0+cpu-cp38-abi3-manylinux_2_34_aarch64.whl'
EXPECTED_WHEEL = 'f14a4c18c0ba55f6932f41064f8fe345387e99e3ec76bb9c4a63b6069e876ca0'
TARGET = HERE / 'formal-vllm'
LEDGER = ST / 'b-resume-b1-b2-20261212/SCREENING_CURRENT_LEDGER.json'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def metadata_check():
    dists = {d.metadata['Name'].lower().replace('_', '-'): d for d in md.distributions(path=[str(SITE)])}
    versions = {n: dists[n].version if n in dists else None for n in ('torch', 'torch-npu', 'pytest', 'numpy', 'vllm', 'vllm-ascend', 'jittor', 'jittor-vllm')}
    installed = list(md.distributions(path=[str(TARGET)]))
    matches = [d for d in installed if d.metadata['Name'].lower() == 'vllm']
    if sha(WHEEL) != EXPECTED_WHEEL or len(matches) != 1:
        raise RuntimeError('Formal wheel SHA / independent distribution cardinality mismatch')
    v = matches[0]
    requirements = [x for x in v.requires or [] if x.startswith('torch==')]
    return {'schema': 'NATIVE_RECEPTION_HOST_ONLY_V1', 'native_python': str(NATIVE/'bin/python'),
            'native_site': str(SITE), 'native_versions': versions,
            'formal_vllm_target': str(TARGET), 'formal_vllm_version': v.version,
            'wheel': str(WHEEL), 'wheel_sha256': EXPECTED_WHEEL,
            'torch_requirements': requirements,
            'status': 'PARTIAL_HOST_RECEPTION_BLOCKED_RUNTIME_DISCOVERY',
            'declared_torch_requirement_satisfied': False,
            'actual_vllm_extension_abi_compatibility': 'UNKNOWN_NOT_LOADED',
            'reason': 'Formal wheel installed without dependencies; its torch 2.13 declaration is not satisfied by independent torch 2.10. Actual original collect reaches torch_npu availability discovery, denied by Host-only gate. A supervised original-node runner is now Host-tested. Official b3d3bb6 NPUPlatform declares eager, but exact required triton-ascend3.2.2 wheel lacks Gluon and plugin initialization would synthesize stubs, so that mode is refused. A separate exact no-compile original Unpack mode avoids that plugin without overriding platform/skip. No claim that pure Torch nodes require full Ascend Engine deployment.',
            'native_original_node_device_runner': 'IMPLEMENTED_HOST_GATES_PASS_NPU_NOT_RUN',
            'native_device_execution': 'NOT_RUN', 'core_builds': 0,
            'no_jittor_site_added': True, 'no_torch_version_override': True}

def validated_side(record, backend, result='PASS'):
    if result not in ('PASS','FAIL'): return False
    if record.get('backend') != backend: return False
    proof = record.get('proof', {})
    required = ('original_pytest_node', 'original_test_entered', 'original_assertions', 'full_setup_call_teardown',
                'real_native_cpu_execution' if backend=='NATIVE_TORCH_CPU' else 'real_npu_execution', 'exact_operator_source', 'zero_fallback',
                'natural_exit', 'candidate_verified', 'resources_and_lock_verified')
    if not all(proof.get(k) is True for k in required): return False
    if record.get('status') != result or record.get('evidence_complete') is not True: return False
    if result == 'FAIL' and not (proof.get('original_assertion_or_exception') is True and record.get('first_error')): return False
    if backend in ('NATIVE_TORCH_NPU','NATIVE_TORCH_CPU') and not (proof.get('independent_torch') is True and proof.get('jittor_not_loaded') is True): return False
    if not record.get('evidence_path') or not Path(record['evidence_path']).is_file(): return False
    if not record.get('evidence_sha256') or sha(record['evidence_path']) != record['evidence_sha256']: return False
    if not record.get('node_id') or not record.get('source_sha256') or not record.get('input_contract_sha256'): return False
    if not record.get('source_path') or not Path(record['source_path']).is_file() or sha(record['source_path']) != record['source_sha256']: return False
    if not record.get('framework_identity') or not record.get('device_provenance'): return False
    if backend == 'JITTOR_NPU' and not record.get('core_identity'): return False
    return True

def pair_result(native, jittor):
    if not native or not jittor:
        present=native or jittor
        if present and present.get('status') in ('BLOCKED','NOT_RUN','SKIP'): return 'BLOCKED'
        if present and present.get('status') == 'FAIL':
            backend=present.get('backend')
            if backend in ('NATIVE_TORCH_NPU','JITTOR_NPU') and validated_side(present,backend,'FAIL'): return 'SINGLE_SIDE_FAIL'
            return 'EVIDENCE_INCOMPLETE'
        return 'UNPAIRED_SCREENING'
    if native.get('status') in ('BLOCKED', 'NOT_RUN', 'SKIP') or jittor.get('status') in ('BLOCKED', 'NOT_RUN', 'SKIP'):
        return 'BLOCKED'
    # Same original node includes all parameter values; same seed/input contract
    # is mandatory. Merely producing two assertion PASS strings is insufficient.
    keys = ('node_id', 'source_sha256', 'input_contract_sha256')
    if native.get('backend') != 'NATIVE_TORCH_CPU': keys += ('physical_device', 'device_model')
    for key in keys:
        if native.get(key) != jittor.get(key) or native.get(key) is None:
            return 'PAIR_IDENTITY_MISMATCH'
    nbackend = native.get('backend')
    if nbackend not in ('NATIVE_TORCH_NPU','NATIVE_TORCH_CPU') or jittor.get('backend') != 'JITTOR_NPU': return 'EVIDENCE_INCOMPLETE'
    if not all(validated_side(r,b,r.get('status')) for r,b in ((native,nbackend),(jittor,'JITTOR_NPU'))): return 'EVIDENCE_INCOMPLETE'
    if nbackend == 'NATIVE_TORCH_CPU': return 'INDEPENDENT_CPU_REFERENCE_ONLY'
    nf, jf = native.get('status') == 'FAIL', jittor.get('status') == 'FAIL'
    if nf and jf: return 'BOTH_FAIL'
    if nf or jf: return 'SINGLE_SIDE_FAIL'
    if validated_side(native, 'NATIVE_TORCH_NPU') and validated_side(jittor, 'JITTOR_NPU'):
        return 'STRICT_DUAL_NPU_PASS'
    return 'EVIDENCE_INCOMPLETE'

def aggregate(records):
    nodes = {}
    for r in records:
        if r.get('backend') not in ('NATIVE_TORCH_NPU', 'NATIVE_TORCH_CPU','JITTOR_NPU'): raise ValueError('Not an independent reference backend')
        k = r['node_id']; b = r['backend']
        if b in nodes.setdefault(k, {}): raise ValueError('Duplicate node/backend; choose audited latest attempt explicitly')
        nodes[k][b] = r
    rows = []
    for k, sides in sorted(nodes.items()):
        if 'NATIVE_TORCH_NPU' in sides and 'NATIVE_TORCH_CPU' in sides: raise ValueError('Choose one explicit Native reference category per pairing')
        n, j = sides.get('NATIVE_TORCH_NPU',sides.get('NATIVE_TORCH_CPU')), sides.get('JITTOR_NPU')
        rows.append({'node_id': k, 'native': (n or {}).get('status', 'NOT_RUN'),
                     'jittor': (j or {}).get('status', 'NOT_RUN'), 'pair_status': pair_result(n, j)})
    counts = {}
    for r in rows: counts[r['pair_status']] = counts.get(r['pair_status'], 0) + 1
    side_counts = {}
    for r in records:
        key = r['backend'] + '_' + r.get('status','UNKNOWN')
        verified = r.get('status') in ('PASS','FAIL') and validated_side(r,r['backend'],r['status'])
        key = ('VERIFIED_' if verified else 'UNVERIFIED_') + key
        side_counts[key] = side_counts.get(key,0)+1
    return {'schema': 'INDEPENDENT_NATIVE_JITTOR_PAIR_SUMMARY_V1', 'counts': counts, 'side_counts': side_counts,'nodes': rows,
            'formal_ledger_updates': 0, 'note': 'No automatic formal promotion; this tool only validates and summarizes submitted evidence records.'}

def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('preflight')
    ag = sub.add_parser('aggregate'); ag.add_argument('records', type=Path)
    sc = sub.add_parser('screening-status'); sc.add_argument('--ledger', type=Path, default=LEDGER)
    st = sub.add_parser('status'); st.add_argument('--ledger', type=Path, default=LEDGER); st.add_argument('--records',type=Path)
    ex = sub.add_parser('export'); ex.add_argument('--ledger', type=Path, default=LEDGER); ex.add_argument('--output', type=Path, required=True)
    fail = sub.add_parser('export-failures'); fail.add_argument('--ledger',type=Path,default=LEDGER)
    args = p.parse_args()
    if args.command == 'preflight': value = metadata_check()
    elif args.command == 'aggregate' or (args.command == 'status' and args.records): value = aggregate(json.loads(args.records.read_text()))
    elif args.command == 'export-failures':
        data=json.loads(args.ledger.read_text()); rows=[r for r in data['nodes'] if r['status']=='SCREENING_ASSERTION_FAIL']
        value={'schema':'EXISTING_SCREENING_FAILURE_EXPORT_V1','scope':'JITTOR_SCREENING_NOT_STRICT_NATIVE_PAIR','count':len(rows),
               'nodes':[{'node_id':r['node_id'],'jittor_status':r['status'],'native':'NOT_RUN','candidate':r['candidate'],
                         'Core':r['Core'],'evidence':r['evidence'],'raw_worker':r['raw_worker'],'first_error':'See original raw_worker report; no inferred root cause'}for r in rows]}
    else:
        data = json.loads(args.ledger.read_text()); value = {'schema': 'EXISTING_SCREENING_PAIR_STATUS_V1', 'scope':'HISTORICAL_SCREENING_LEDGER_ONLY_NOT_LIVE_PAIR_RECORDS','ledger': str(args.ledger),
            'distinct_selectors': len(data['nodes']), 'independent_native_run': 0, 'strict_dual_npu_pass': 0,
            'nodes': [{'node_id': r['node_id'], 'native': 'NOT_RUN', 'jittor_screening': r['status'],
                       'pair_status': 'UNPAIRED_SCREENING', 'evidence': r['evidence']} for r in data['nodes']]}
    if args.command == 'export':
        if args.output.exists(): raise RuntimeError('Refuse to overwrite prior export; choose a new versioned output path')
        with args.output.open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['node_id', 'native', 'jittor_screening', 'pair_status', 'evidence'], delimiter='\t')
            w.writeheader(); w.writerows(value['nodes'])
        value = {'exported': str(args.output), 'rows': len(value['nodes']), 'sha256': sha(args.output)}
    print(json.dumps(value, ensure_ascii=False, indent=2))
if __name__ == '__main__': main()
