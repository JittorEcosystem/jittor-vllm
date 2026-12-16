"""Bounded B policy tests; saved real observations, no framework/device import."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import basic_batch as basic
import pooler_batch as pooler
import run_upstream_tests as runner

U = Path(__file__).resolve().parents[3]
AUDIT = json.loads((U / 'residency-common-gap-20261119/RAW14_OBSERVATION_AUDIT.json').read_text())
NODE = 'tests/model_executor/layers/test_pooler_methods.py::TestMeanPool::test_computes_mean'
REAL_ROW = next(r for r in AUDIT['rows'] if r['node'] == NODE)
REAL = json.loads(Path(REAL_ROW['raw']).read_text())['pooler_node_evidence']


def observed_output(row):
    evidence = json.loads(Path(row['raw']).read_text())['pooler_node_evidence']
    role = next(r for r in row['execution_observations'] if r.startswith('output'))
    result = copy.deepcopy(evidence['graph'][role])
    result.update(row['execution_observations'][role]['fields'])
    result.update(stage='execution', role=role,
                  allocation_scope='NO_STANDALONE_ALLOCATION_OBSERVED')
    return result


class ResidencyPolicy(unittest.TestCase):
    def test_saved_thirteen_metadata_and_exact_witness(self):
        self.assertEqual(len(pooler.POST_ASSERT_MATH_RESULT_ROLES), 14)
        seen = 0
        for row in AUDIT['rows']:
            if not row['output_fields_persisted']:
                continue  # Unknown old output must not be invented or accepted.
            result = observed_output(row)
            evidence = json.loads(Path(row['raw']).read_text())['pooler_node_evidence']
            basic.validate_identity(result, 'execution', row['node'])
            basic.validate_witness(evidence['witness'], row['node'])
            self.assertEqual(result['location'], 'none')
            self.assertNotEqual(result['allocation_scope'], 'DEVICE_STORAGE_OBSERVED')
            seen += 1
        self.assertEqual(seen, 13)

    def test_bad_metadata_and_false_residence_rejected(self):
        original = observed_output(REAL_ROW)
        cases = [('device', 'cpu'), ('placement_backend', 0), ('device_id', 1),
                 ('location', 'cpu'), ('location', 'disk'), ('dtype', 'torch.float16'),
                 ('shape', [9, 9]), ('role', 'unapproved_output'),
                 ('allocation_scope', 'DEVICE_STORAGE_OBSERVED')]
        for key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                basic.validate_identity(dict(original, **{key: value}), 'execution', NODE)
        for field, value in [('backend', 'cpu'), ('physical_device', 0), ('user_device', 1)]:
            bad = copy.deepcopy(original);bad['sdk_mapping'][field] = value
            with self.subTest(SDK=field), self.assertRaises(RuntimeError):
                basic.validate_identity(bad, 'execution', NODE)
        bad = copy.deepcopy(original);bad['tensor_origin']['contract_matches'] = False
        with self.assertRaises(RuntimeError):basic.validate_identity(bad, 'execution', NODE)

    def test_input_and_copy_storage_remain_strict(self):
        value = copy.deepcopy(REAL['graph']['input'])
        value.update(stage='execution', location='none')
        with self.assertRaises(RuntimeError):basic.validate_identity(value, 'execution', NODE)
        value = observed_output(REAL_ROW)
        copy_node = basic.COPY_POOL_NODES[0]
        value.update(role='output0', shape=basic.SPECS[copy_node]['roles']['output0'])
        with self.assertRaises(RuntimeError):basic.validate_identity(value, 'execution', copy_node)

    def test_missing_stale_unrelated_wrong_worker_device_evidence_rejected(self):
        with self.assertRaises(RuntimeError):basic.validate_witness(None, NODE)
        with self.assertRaises(RuntimeError):basic.selected_events(NODE, REAL['early_history'], REAL['early_history'])
        with self.assertRaises(RuntimeError):basic.selected_events(NODE, REAL['before'], REAL['early_history'].replace('methods.py:106', 'methods.py:999'))
        for field, value in [('backend', 'cpu'), ('user', 1), ('physical', 0), ('worker_pid', -1)]:
            bad = copy.deepcopy(REAL['witness']);bad[field] = value
            payload = {k:v for k,v in bad.items() if k != 'sha256'}
            import hashlib
            bad['sha256'] = hashlib.sha256(basic.canonical(payload)).hexdigest()
            with self.subTest(field=field), self.assertRaises(RuntimeError):basic.validate_witness(bad, NODE)
        with self.assertRaises(RuntimeError):
            basic.validate_witness(REAL['witness'], basic.SERIAL_MATH_NODES[0])
        early = REAL['early_history'].replace('overwritten=0', 'overwritten=1')
        with self.assertRaises(RuntimeError):basic.selected_events(NODE, REAL['before'], early)

    def test_legacy_fail_not_automatically_accepted(self):
        self.assertIn('first_error', REAL)
        self.assertNotEqual(REAL['parameters'], basic.PARAMS[NODE])
        with self.assertRaises(RuntimeError):basic.validate_evidence(REAL, NODE)
        self.assertFalse(set(sys.modules) & {'torch', 'jittor', 'vllm', 'jittor_core'})

    def test_clock_helpers_and_public_hooks_preserve_error_and_tracers(self):
        import pytest  # Tool validation only, not official Host or ACL evidence.
        tree = ast.parse(Path(runner.__file__).read_text())
        execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        evidence = next(n for n in ast.walk(execute) if isinstance(n, ast.ClassDef) and n.name == 'Evidence')
        wanted = {'pytest_load_initial_conftests', 'pytest_sessionstart', 'pytest_sessionfinish'}
        methods = [n for n in evidence.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        self.assertEqual({n.name for n in methods}, wanted)
        before = (sys.getprofile(), sys.gettrace())
        old_autoload = os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD')
        os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
        try:
            for error in (False, True):
                record = {};timing = runner.PytestPhaseTiming(record)
                plugin_ast = ast.Module(body=[ast.ClassDef(name='TimingPlugin', bases=[], keywords=[], body=copy.deepcopy(methods), decorator_list=[])], type_ignores=[])
                ast.fix_missing_locations(plugin_ast)
                ns = dict(pytest=pytest, measured=runner.measured, record=record,
                          pytest_timing=timing, time=runner.time)
                exec(compile(plugin_ast, runner.__file__, 'exec'), ns)
                with tempfile.TemporaryDirectory(prefix='b1-public-hook-cpu-') as d:
                    path = Path(d)
                    (path/'conftest.py').write_text("raise RuntimeError('CPU_TIMING_ERROR_PATH')\n" if error else '"""Empty tool fixture module."""\n')
                    timing.main_enter()
                    try:
                        code = int(pytest.main([d, '--confcutdir', d, '--collect-only', '-q', '-p', 'no:cacheprovider'], plugins=[ns['TimingPlugin']()]))
                    finally:timing.main_exit()
                self.assertEqual(code, 4 if error else 5)
                self.assertGreater(record['timing_ns']['pytest_initial_conftest_loading_including_discovery_and_imports'], 0)
                if not error:
                    self.assertGreater(record['timing_ns']['pytest_main_enter_to_observer_sessionstart'], 0)
                    self.assertGreater(record['timing_ns']['pytest_sessionfinish_hook_to_main_return'], 0)
                self.assertEqual((sys.getprofile(), sys.gettrace()), before)
        finally:
            if old_autoload is None:os.environ.pop('PYTEST_DISABLE_PLUGIN_AUTOLOAD', None)
            else:os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = old_autoload
        self.assertFalse(set(sys.modules) & {'torch', 'jittor', 'vllm', 'jittor_core'})


if __name__ == '__main__':unittest.main(verbosity=2)
