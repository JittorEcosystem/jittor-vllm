"""Per-node evidence isolation for one original pytest session.

This module does not import a framework or submit any device computation. The
caller supplies actual state and fallback observations from the admitted worker.
"""
import copy
import json
import os
from pathlib import Path
import time


class BatchSession:
    def __init__(self, nodes, evidence):
        if not evidence or len(nodes) != len(set(nodes)) or not 1 <= len(nodes) <= 100:
            raise ValueError('a new evidence destination and 1-100 unique nodes are required')
        self.nodes = tuple(nodes)
        self.directory = Path(str(evidence) + '.nodes')
        self.directory.mkdir(parents=True, exist_ok=False)
        self.results = {}
        self.active = None

    def begin(self, node, aggregate, state_before, fallback_before):
        if self.active is not None or node in self.results:
            raise RuntimeError('overlapping or duplicate node evidence')
        if node != self.nodes[len(self.results)]:
            raise RuntimeError('collected order differs from the frozen batch')
        row = copy.deepcopy({k: v for k, v in aggregate.items()
                             if k not in ('timing_ns', 'reports', 'collected',
                                          'collection_errors', '_collection_started_ns')})
        row.update(node=node, collected=[node], reports=[], collection_errors=[],
                   phase='pytest', exit_code=1, timing_ns={},
                   fallback_before=fallback_before,
                   shared_worker_state_before=state_before,
                   shared_worker_pid=os.getpid(),
                   per_node_scope='one original pytest protocol, setup/call/teardown',
                   node_started_monotonic_ns=time.monotonic_ns())
        row['shared_batch_boundary'] = dict(
            schema='ONE_PYTEST_NODE_BOUNDARY_V1',node=node,ordinal=len(self.results)+1,
            worker_pid=os.getpid(),Core_module_id=state_before['core_object'],
            entered_monotonic_ns=row['node_started_monotonic_ns'])
        self.active = node
        return row

    def end(self, row, state_after, original_evidence_passed, original_isolated):
        node = row['node']
        if self.active != node:
            raise RuntimeError('mismatched node ownership')
        row['shared_worker_state_after'] = state_after
        row['phase'] = 'complete'
        reports = row['reports']
        passed = (len(reports) == 3 and
                  {r['when'] for r in reports} == {'setup', 'call', 'teardown'} and
                  all(r['nodeid'] == node and r['outcome'] == 'passed'
                      and not r.get('wasxfail') for r in reports))
        row['exit_code'] = 0 if passed else 1
        observer_error = None
        try:
            row['npu_assertion_evidence_complete'] = bool(
                passed and not row.get('protocol_observer_exception')
                and not row.get('protocol_metadata_errors')
                and original_evidence_passed(row, node))
            if passed and not row['npu_assertion_evidence_complete']:
                row['exit_code'] = 1
                row['failure_class'] = 'EVIDENCE'
            row['global_state_clean'] = row['shared_worker_state_before'] == state_after
            row['safe_to_continue'] = bool(row['global_state_clean']
                                           and not row.get('protocol_observer_exception')
                                           and not row.get('protocol_metadata_errors') and
                                           original_isolated(row, node))
        except BaseException as error:
            observer_error = error
            row.update(npu_assertion_evidence_complete=False,
                       safe_to_continue=False, exit_code=1,
                       failure_class='OBSERVER_EXCEPTION',
                       observer_exception={'type': type(error).__name__,
                                           'message': str(error)})
        skipped = bool(reports) and any(r['outcome'] == 'skipped' for r in reports)
        if skipped:
            row['node_status'] = 'SKIP'
            # Official setup skips need no fabricated call/ACL witness. A skip
            # can continue only with completed original teardown and no global
            # state, metadata or fallback disturbance.
            row['safe_to_continue'] = bool(
                row.get('global_state_clean') and not row.get('protocol_observer_exception')
                and not row.get('protocol_metadata_errors')
                and all(row.get(k) == 0 for k in ('fallback_before','fallback_after',
                                                'fallback_after_scope','fallback_finally'))
                and any(r['when'] == 'teardown' and r['outcome'] == 'passed' for r in reports)
                and all(r['outcome'] in ('passed','skipped') and not r.get('wasxfail') for r in reports))
        else:
            row['node_status'] = ('PASS_PENDING_NATURAL_WORKER_EXIT'
                              if row['npu_assertion_evidence_complete'] and
                              row['safe_to_continue'] else 'FAIL')
        row['node_finished_monotonic_ns'] = time.monotonic_ns()
        row['node_protocol_seconds'] = (row['node_finished_monotonic_ns'] -
                                        row['node_started_monotonic_ns']) / 1e9
        destination = self.directory / ('%03d.json' % (len(self.results) + 1))
        with destination.open('x') as handle:
            json.dump(row, handle, indent=2)
            handle.write('\n')
        self.results[node] = row
        self.active = None
        if observer_error is not None:
            raise observer_error
