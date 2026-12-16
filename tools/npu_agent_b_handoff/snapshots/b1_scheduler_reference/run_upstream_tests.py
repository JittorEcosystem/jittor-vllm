#!/usr/bin/env python3
"""Run unchanged upstream tests with an explicit, verified framework identity."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

from upstream_inventory import check, SNAPSHOT


def verify_backend(torch, backend, jt=None):
    native = jt is not None and issubclass(torch.Tensor, jt.Var)
    if (backend == 'jittor') != native:
        raise RuntimeError('Requested %s but torch.Tensor has a different owner' % backend)


def execute(backend, device, evidence, arguments):
    record = dict(backend=backend, requested_device=device, probe_device=None,
                  placement_scope='Probe and parent-process fallback counters only; inspect each test and workers separately.',
                  collected=[], reports=[], collection_errors=[], exit_code=1, phase='import')
    try:
        import torch
        jt = None
        if backend == 'jittor':
            import jittor as jt
        else:
            jt = sys.modules.get('jittor')
        verify_backend(torch, backend, jt)
        import pytest
        import hashlib
        import importlib.metadata
        record.update(torch_file=torch.__file__, torch_version=torch.__version__,
                      vllm_version=importlib.metadata.version('vllm'))
        if backend == 'jittor':
            import jittor.compat.torch.installers.compiler as compiler
            record['compat_compiler_sha256'] = hashlib.sha256(Path(compiler.__file__).read_bytes()).hexdigest()
            record['compat_compiler_file'] = compiler.__file__
        record['upstream_commit'] = json.loads((SNAPSHOT.parent / 'lock.json').read_text())['commit']
        class Evidence:
            def pytest_collection_finish(self, session):
                record['collected'] = [item.nodeid for item in session.items]
            def pytest_collectreport(self, report):
                if report.failed:
                    record['collection_errors'].append(dict(nodeid=report.nodeid, error=str(report.longrepr)))
            def pytest_runtest_logreport(self, report):
                record['reports'].append(dict(nodeid=report.nodeid, when=report.when,
                    outcome=report.outcome, wasxfail=getattr(report, 'wasxfail', None),
                    detail=str(report.longrepr) if report.longrepr else None))
        with ExitStack() as stack:
            if backend == 'jittor':
                stack.enter_context(jt.runtime.scope(use_cuda=int(device == 'cuda'), backend_fallback='error'))
                record['jittor_file'] = jt.__file__
                record['fallback_before'] = int(jt.core.backend_fallback_count())
            record['phase'] = 'device_probe'
            probe = torch.ones(2, device=device).sum()
            if backend == 'jittor' and not isinstance(probe, jt.Var):
                raise RuntimeError('Probe did not execute as a Jittor tensor')
            record['probe_device'] = str(probe.device)
            if str(probe.device).split(':')[0] != device or float(probe.item()) != 2.0:
                raise RuntimeError('Device execution probe failed')
            print('Verified upstream test backend:', backend, device, flush=True)
            record['phase'] = 'pytest'
            status = int(pytest.main(arguments, plugins=[Evidence()]))
            record['phase'] = 'synchronize'
            if backend == 'jittor':
                jt.sync_all()
                record['fallback_after'] = int(jt.core.backend_fallback_count())
                if record['fallback_after'] != record['fallback_before']:
                    status = 1
            record['exit_code'] = status
        record['phase'] = 'complete'
        return status
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            record.update(exit_code=1, error_type=type(error).__name__, error=str(error))
        if evidence:
            path = Path(evidence)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as handle:
                json.dump(record, handle, indent=2)
                handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('jittor', 'torch'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--suite', choices=('host-contracts', 'output-contracts'))
    parser.add_argument('--evidence', type=Path, help='New external JSON output, never overwritten')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    options = parser.parse_args()
    args = options.arguments
    if args[:1] == ['--']:
        args = args[1:]
    if options.suite:
        suite = json.loads((SNAPSHOT.parents[1] / 'support/upstream-suites.json').read_text())['suites'][options.suite]
        if options.device != suite['device'] or any(a.startswith('tests/') for a in args):
            parser.error('suite requires its declared device and cannot be mixed with explicit test paths')
        args = suite['nodes'] + args
    if not args or not any(a.startswith('tests/') for a in args):
        parser.error('explicit upstream tests/<path> selection required')
    if options.evidence and options.evidence.exists():
        parser.error('evidence already exists')
    check()
    env = os.environ.copy()
    # PYTHONPATH may contain the deployed torch shim: retain it, then verify
    # ownership in the same process that runs pytest. Never silently use Torch.
    for key in ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    arguments = ['-c', str(SNAPSHOT / 'pyproject.toml'), '--confcutdir', str(SNAPSHOT),
                 '-p', 'no:cacheprovider'] + args
    worker = ('import runpy,sys; m=runpy.run_path(sys.argv[1]); '
              'raise SystemExit(m["execute"](sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5:]))')
    # run_path needs the sibling inventory module without changing shim priority.
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH'), str(Path(__file__).resolve().parent)]))
    command = [sys.executable, '-u', '-c', worker, str(Path(__file__).resolve()),
               options.backend, options.device,
               str(options.evidence.resolve()) if options.evidence else ''] + arguments
    return subprocess.run(command, cwd=SNAPSHOT, env=env, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
