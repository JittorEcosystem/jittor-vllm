"""Preserve identity-checked observations when batch acceptance fails.

This Host-only diagnostic path cannot accept a batch, reseal a cache, clear a
stop, modify a ledger, or authorize another execution.
"""
import json
import os
from pathlib import Path

from npu_screen_generic import check_pins, pin, read, require


def collect(descriptor, started_ns, error):
    d = descriptor
    check_pins([d['config'], d['grant']])
    cfg = read(d['config']['path'])
    root = Path(cfg['output'])
    state_path = root / 'state.json'
    state = read(state_path)
    require(state['config_sha256'] == d['config']['sha256'] and
            state['grant_sha256'] == d['grant']['sha256'], 'unaccepted state identity')
    require(cfg['nodes'] == d['nodes'] and cfg['uid'] == os.getuid(),
            'unaccepted requested scope/owner')
    evidence = [pin(state_path), d['config'], d['grant']]
    seen, observations = set(), []
    for batch in sorted(root.glob('batch-*')):
        result = batch / 'execution/result.json'
        process = batch / 'execution/PROCESS_TERMINAL.json'
        if not result.exists() or not process.exists():
            continue
        for path in (batch, result, process):
            require(not path.is_symlink() and path.resolve(strict=True) == path and
                    path.stat().st_uid == cfg['uid'], 'foreign unaccepted evidence')
        require(result.stat().st_mtime_ns >= started_ns and
                process.stat().st_mtime_ns >= started_ns, 'stale unaccepted evidence')
        raw, proc = read(result), read(process)
        require(raw['schema'] == 'GENERIC_NPU_SCREENING_RESULT_V1' and
                raw['worker_pid'] == proc['process']['pid'] and
                proc['process']['uid'] == cfg['uid'], 'unaccepted worker identity')
        nodes = raw['requested']
        require(len(nodes) == len(set(nodes)) and set(nodes) <= set(d['nodes']) and
                not seen.intersection(nodes) and set(raw['nodes']) <= set(nodes),
                'unaccepted node scope/duplicates')
        seen.update(nodes)
        evidence.extend((pin(result), pin(process)))
        for node, record in raw['nodes'].items():
            require(record.get('formal_pass') is False, 'raw formal promotion forbidden')
            reports = record.get('reports', [])
            require(all(row.get('node') == node for row in reports),
                    'unaccepted report belongs to another node')
            first = next((row for row in reports if row.get('outcome') == 'failed'), None)
            observations.append(dict(node_id=node, raw_status=record.get('status'),
                raw_record=record, first_failed_report=first, batch=str(batch),
                worker_pid=raw['worker_pid'], process_exit_code=proc['process_exit_code'],
                framework=d['framework'], adapter=d['adapter'],
                physical_device=d['physical_device'], core_sha256=d['core_sha256'],
                Native_result='NOT_RUN', acceptance='UNACCEPTED', formal_pass=False))
    return dict(schema='UNACCEPTED_SCREENING_RAW_OBSERVATIONS_V1',
        primary_rejection=str(error), observations=observations, evidence=evidence,
        actual_observed_nodes=len(observations), formal_pass=False,
        cache_accepted=False, safe_to_continue=False, ledger_updated=False,
        automatic_retry=False, original_stop_retained=True)


def preserve(descriptor, started_ns, error, destination):
    """Exclusive sidecar only; diagnostics never replace the primary failure."""
    try:
        receipt = collect(descriptor, started_ns, error)
    except Exception as observation_error:
        receipt = dict(schema='UNACCEPTED_SCREENING_RAW_OBSERVATIONS_V1',
            primary_rejection=str(error), collection_error=repr(observation_error),
            observations=[], formal_pass=False, cache_accepted=False,
            safe_to_continue=False, ledger_updated=False, automatic_retry=False)
    with Path(destination).open('x') as stream:
        json.dump(receipt, stream, indent=2); stream.write('\n')
    return receipt
