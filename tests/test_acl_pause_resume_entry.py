"""Real source and launch controls, not simulated pause or device acceptance."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from jittor_vllm import acl_pause_resume as api, acl_upstream, runtime


class PauseResumeEntryHostTests(unittest.TestCase):
    def setUp(self):
        self.entry = (Path(os.environ['JITTOR_VLLM_TEST_UPSTREAM_ROOT']) /
                      'examples/features/pause_resume/pause_resume_offline.py')
        self.site = Path(os.environ['JITTOR_VLLM_TEST_VLLM_SITE'])

    def environment(self):
        return {
            'JT_BACKEND': 'acl', 'JITTOR_VLLM_PLATFORM': 'acl',
            'JITTOR_VLLM_ACL_BASIC_ENGINE': '1',
            'JITTOR_VLLM_ACL_GREEDY_ENGINE': '1',
            'JITTOR_VLLM_ACL_HTTP': '1',
            'JITTOR_VLLM_EXPERIMENTAL_ENGINE': '1',
            'VLLM_USE_V2_MODEL_RUNNER': '0',
            'VLLM_ENABLE_V1_MULTIPROCESSING': '1',
            'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
            'ASCEND_RT_VISIBLE_DEVICES': '0',
            'JITTOR_VLLM_ACL_PHYSICAL_DEVICES': '0',
        }

    def test_original_source_and_argv_preserved(self):
        argv = ['example', str(self.entry), '--']
        before = argv[:]
        self.assertEqual(hashlib.sha256(self.entry.read_bytes()).hexdigest(), api.EXAMPLE_SHA256)
        self.assertEqual(acl_upstream.example_arguments(argv), (self.entry.resolve(), []))
        self.assertEqual(argv, before)
        self.assertEqual(api.example_arguments(argv[:2]), (self.entry.resolve(), []))

    def test_extra_options_cannot_replace_original_model_or_sampling(self):
        for extra in (['--model', 'other'], ['--dtype', 'float32'], ['--seed', '1'], ['--']):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'no command-line options'):
                api.example_arguments(['example', str(self.entry), '--', *extra])

    def test_changed_source_and_distributed_example_remain_rejected(self):
        dp = self.entry.with_name('data_parallel_pause_resume.py')
        self.assertFalse(api.is_example(['example', str(dp), '--']))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / self.entry.name
            source.write_bytes(self.entry.read_bytes().replace(b'max_tokens=30', b'max_tokens=1'))
            self.assertFalse(api.is_example(['example', str(source), '--']))
            with self.assertRaises(runtime.PrerequisiteError):
                api.example_arguments(['example', str(source), '--'])

    def test_real_providers_and_each_changed_source_rejected(self):
        api.verify_sources(self.site)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in api.SOURCES:
                source = root / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes((self.site / name).read_bytes())
            api.verify_sources(root)
            for name in api.SOURCES:
                source = root / name
                original = source.read_bytes()
                source.write_bytes(original + b'\n# changed provider\n')
                with self.subTest(name=name), self.assertRaisesRegex(runtime.PrerequisiteError, 'provider source changed'):
                    api.verify_sources(root)
                source.write_bytes(original)
            source = root / next(iter(api.SOURCES))
            source.unlink()
            source.symlink_to(self.site / next(iter(api.SOURCES)))
            with self.assertRaisesRegex(runtime.PrerequisiteError, 'provider source changed'):
                api.verify_sources(root)

    def test_correct_explicit_profile(self):
        with patch.dict(os.environ, self.environment(), clear=True):
            api.require_environment()

    def test_non_target_and_incompatible_profiles_rejected(self):
        overrides = [
            {'JT_BACKEND': 'cpu'}, {'JITTOR_VLLM_PLATFORM': 'cpu'},
            {'JITTOR_VLLM_ACL_BASIC_ENGINE': '0'}, {'VLLM_USE_V2_MODEL_RUNNER': '1'},
            {'VLLM_ENABLE_V1_MULTIPROCESSING': '0'}, {'VLLM_WORKER_MULTIPROC_METHOD': 'fork'},
            {'JITTOR_VLLM_ACL_TENSORIZER': '1'}, {'JITTOR_VLLM_ACL_POOLING_ENGINE': '1'},
            {'JITTOR_VLLM_ACL_PRIVATE_GENERATOR': '1'},
            {'JITTOR_VLLM_ACL_PHYSICAL_DEVICES': '0,1', 'ASCEND_RT_VISIBLE_DEVICES': '0,1'},
            {'ASCEND_RT_VISIBLE_DEVICES': '1'},
        ]
        for override in overrides:
            with self.subTest(override=override), patch.dict(os.environ, self.environment() | override, clear=True):
                with self.assertRaises((RuntimeError, runtime.PrerequisiteError)):
                    api.require_environment()

    def test_launcher_selects_real_async_policy_before_preflight(self):
        # Stop before any Runtime/model construction. Observe launch identity,
        # not a synthetic Worker, response, pause or successful workflow.
        env = self.environment()
        env.pop('JITTOR_VLLM_ACL_HTTP')
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                   PYTHONDONTWRITEBYTECODE='1', JITTOR_VLLM_ACTIVATE='0')
        code = '''
import json, os, sys
from unittest.mock import patch
from jittor_vllm import acl_upstream
observed = {}
stop = LookupError('Host launch observation complete')
def observe(argv):
    observed.update(argv=argv[:], env=dict(os.environ))
    raise stop
with patch.object(acl_upstream, 'preflight', observe):
    try:
        acl_upstream.main(['--host-check-only', 'example', sys.argv[1], '--'])
    except LookupError as error:
        assert error is stop
    else:
        raise AssertionError('The launch observer was not reached')
assert 'HF_HUB_OFFLINE' not in os.environ
assert not any(n in sys.modules for n in ('torch', 'jittor', 'jittor_core'))
print(json.dumps(observed))
'''
        result = subprocess.run([sys.executable, '-B', '-c', code, str(self.entry)],
                                env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        import json
        observed = json.loads(result.stdout)
        self.assertEqual(observed['argv'], ['example', str(self.entry), '--'])
        for name, expected in {'JITTOR_VLLM_ACL_HTTP': '1', 'JITTOR_VLLM_SERVE': '1',
                               'VLLM_ENABLE_V1_MULTIPROCESSING': '1',
                               'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
                               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}.items():
            self.assertEqual(observed['env'][name], expected)
        self.assertEqual(observed['env']['JITTOR_VLLM_ACL_ORIGINAL_API_SERVER'], '0')


if __name__ == '__main__':
    unittest.main()
