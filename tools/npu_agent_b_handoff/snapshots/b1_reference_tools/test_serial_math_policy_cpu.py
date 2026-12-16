"""CPU tool-policy tests only; no framework import or simulated ACL PASS."""
import copy
import json
from pathlib import Path
import sys
import unittest

import basic_batch as basic
import run_upstream_tests as runner

U = Path(__file__).resolve().parents[3]
RAW = next((U / 'next-pooler-list-methods/execution/future-run/nodes').glob('05*/pooler.json'))
REAL = json.loads(RAW.read_text())['pooler_node_evidence']
NODE = basic.SERIAL_MATH_NODES[0]


class SerialPolicy(unittest.TestCase):
    def test_no_framework_import(self):
        self.assertFalse(set(sys.modules) & {'torch', 'jittor', 'vllm', 'jittor_core'})

    def test_new_math_none_is_not_resident(self):
        row = copy.deepcopy(REAL['graph']['output'])
        row.update(stage='execution', shape=[1, 2], location='none',
                   allocation_scope='NO_STANDALONE_ALLOCATION_OBSERVED')
        basic.validate_identity(row, 'execution', NODE)
        for field, value in [('placement_backend', 0), ('device_id', 1),
                             ('device', 'cpu'), ('location', 'cpu'),
                             ('allocation_scope', 'DEVICE_STORAGE_OBSERVED')]:
            bad = dict(row, **{field: value})
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                basic.validate_identity(bad, 'execution', NODE)

    def test_input_none_and_old_output_none_still_reject(self):
        row = copy.deepcopy(REAL['graph']['input'])
        row.update(stage='execution', shape=[1, 2], location='none')
        with self.assertRaises(RuntimeError):
            basic.validate_identity(row, 'execution', NODE)
        old = copy.deepcopy(REAL['graph']['output'])
        old.update(stage='execution', location='none')
        with self.assertRaises(RuntimeError):
            basic.validate_identity(old, 'execution', REAL['node'])

    def test_actual_old_report_format_and_prior_overwrite(self):
        # Policy replay only: reports print 16 rows, ring retains 64.
        basic.serial_history_window(REAL['before'], REAL['early_history'])
        basic.serial_history_window(REAL['before'].replace('overwritten=0', 'overwritten=100'),
                                    REAL['early_history'].replace('overwritten=0', 'overwritten=130'))

    def test_current_window_over_capacity_rejects(self):
        before = REAL['before']
        early = REAL['early_history'].replace('seq=37 ', 'seq=100 ')
        with self.assertRaises(RuntimeError):
            basic.serial_history_window(before, early)

    def test_wrong_backend_and_missing_origin_reject(self):
        for early in (REAL['early_history'].replace('backend=acl', 'backend=cpu'),
                      REAL['early_history'].replace('unrecorded_origin_captures=0',
                                                    'unrecorded_origin_captures=1')):
            with self.subTest(early=early[:100]), self.assertRaises(RuntimeError):
                basic.serial_history_window(REAL['before'], early)

    def test_same_source_old_node_and_missing_target_reject(self):
        with self.assertRaises(RuntimeError):
            basic.validate_witness(REAL['witness'], NODE)
        with self.assertRaises(RuntimeError):
            basic.selected_events(NODE, REAL['early_history'], REAL['early_history'])
        with self.assertRaises(RuntimeError):
            basic.selected_events(NODE, REAL['before'],
                                  REAL['early_history'].replace('methods.py:106', 'methods.py:999'))

    def test_range_unique_ordered_new_nodes(self):
        nodes = list(basic.SERIAL_MATH_NODES)
        self.assertEqual(runner.serial_selection(nodes)[0], nodes)
        for args in (nodes[:2], nodes[::-1], nodes + [nodes[0]], [REAL['node']] + nodes[:2]):
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                runner.serial_selection(args)

    def test_local_fail_preserved_healthy_worker_zero(self):
        summary = {'nodes': [dict(status='FAIL', node_exit_code=1, safe_to_continue=True),
                             dict(status='PASS_PENDING_NATURAL_WORKER_EXIT',
                                  node_exit_code=0, safe_to_continue=True)]}
        self.assertEqual(runner.serial_completion(summary), ('COMPLETED_WITH_NODE_FAILURES', 0))
        self.assertEqual(summary['nodes'][0]['status'], 'FAIL')

    def test_global_failure_stops_and_nonzero(self):
        summary = {'nodes': [dict(status='FAIL_GLOBAL_ISOLATION', safe_to_continue=False),
                             dict(status='NOT_RUN')]}
        self.assertEqual(runner.serial_completion(summary)[1], 1)

    def test_safe_yield_not_full_pass(self):
        summary = {'yielded_at_safe_boundary': True,
                   'nodes': [dict(status='PASS_PENDING_NATURAL_WORKER_EXIT', safe_to_continue=True),
                             dict(status='NOT_RUN')]}
        self.assertEqual(runner.serial_completion(summary), ('YIELDED_AT_SAFE_BOUNDARY', 0))
        summary['nodes'][0]['safe_to_continue'] = False
        self.assertEqual(runner.serial_completion(summary)[1], 1)

    def test_timing_survives_exception(self):
        record = {}
        with self.assertRaises(ValueError):
            with runner.measured(record, 'passive_cpu_test'):
                raise ValueError('controlled CPU timing exit')
        self.assertGreater(record['timing_ns']['passive_cpu_test'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
