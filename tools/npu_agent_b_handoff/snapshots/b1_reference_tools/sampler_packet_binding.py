"""Fail-closed launch identity for the unchanged, pinned r29 Sampler runner.

Only source/argument checks and framework-free Python imports happen here.
No lock, SDK, Core, Tensor operation, environment dump or device discovery.
"""
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess

EXECUTOR = '1ebd840a1021191d2081ce2d8f78ff845db4971c'
SAMPLER_NODE = 'tests/v1/sample/test_sampler.py::test_sampler_allowed_token_ids[2-1-cuda:0]'
MODULES = {
    'run_upstream_tests': '96b31393b4c82c8d18732a151a68ba374f3c1bfd6b6cf48a22fdc4595289d093',
    'sampler_evidence': '2db8de3c2cac4e4c958acf0ec09210ae6dc72b4aebcec72b3010cde5f4bffe33',
    'upstream_inventory': 'dc56df2edce177ef0fa2b7699633e6397b02effbafb50523b2e440eafa90261b',
}


class BindingError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise BindingError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(config):
    """Construct argv from typed fields; never rewrite an inherited argv string."""
    return [config['python_executable'], '-B', config['runner'],
            '--backend', 'jittor', '--device', 'npu', '--physical-device', '3',
            '--timeout', '180', '--evidence', config['sampler_evidence_path'],
            '--', '-q', '-x', SAMPLER_NODE]


def validate_static(config, source, manifest_source, files):
    b = config['executor_binding']
    expected = source['executor']
    require(config['executor_commit'] == source['executor'] ==
            manifest_source['executor'] == b['commit'] and
            re.fullmatch('[0-9a-f]{40}', expected) is not None,
            'executor commit declaration mismatch')
    root = Path(b['worktree'])
    require(root.is_absolute() and str(root.resolve()) == str(root), 'noncanonical worktree')
    runner = str(root / 'tools/run_upstream_tests.py')
    require(config['runner'] == b['runner'] == runner, 'declared runner path mismatch')
    require(config['official_node'] == SAMPLER_NODE, 'wrong official node')
    require(config['sampler_command'] == command(config), 'actual launch argv does not match declared runner')
    require(source['executor_worktree'] == manifest_source['executor_worktree'] == str(root),
            'source/manifest executor worktree mismatch')
    require(source['runner_bytes_sha256'] == manifest_source['runner_bytes_sha256'] ==
            b['runner_sha256'], 'declared script SHA mismatch')
    require(Path(config['python_executable']).is_absolute(), 'Python must be absolute')
    require(config['controller_cwd'] == str(Path(config['sampler_evidence_path']).parent.parent),
            'controller cwd/evidence scope mismatch')
    require(config['worker_cwd'] == str(root / 'upstream/vllm'), 'worker cwd mismatch')
    env = config['environment']
    require(env.get('PYTHONDONTWRITEBYTECODE') == '1' and 'PYTHONHOME' not in env,
            'unreviewed Python home or bytecode writes')
    require(env.get('PYTHONPATH', '') == b['controller_pythonpath'], 'controller PYTHONPATH mismatch')
    require(b['worker_pythonpath'] == os.pathsep.join(filter(None, [env.get('PYTHONPATH'), str(root / 'tools')])),
            'worker PYTHONPATH mismatch')
    head = subprocess.check_output(['git', '--no-optional-locks', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    require(head == expected, 'actual executor checkout commit mismatch')
    require(subprocess.run(['git','--no-optional-locks','-C',str(root),
        'merge-base','--is-ancestor',EXECUTOR,expected],capture_output=True).returncode==0,
        'executor is not the reviewed r29 lineage')
    status = subprocess.check_output(['git', '--no-optional-locks', '-C', str(root), 'status', '--porcelain'], text=True)
    require(not status.strip(), 'executor checkout not clean')
    digests = dict(run_upstream_tests=source['runner_bytes_sha256'],
        sampler_evidence=source['sampler_evidence_sha256'],upstream_inventory=MODULES['upstream_inventory'])
    require(source['sampler_evidence_sha256'] == manifest_source['sampler_evidence_sha256'],
            'helper source SHA declaration mismatch')
    for name, digest in digests.items():
        path = str(root / 'tools' / (name + '.py'))
        require(b['modules'].get(name) == dict(path=path, sha256=digest), 'module declaration mismatch: ' + name)
        require(files.get(path) == sha(path) == digest, 'module SHA/manifest mismatch: ' + name)
        blob = subprocess.check_output(['git', '--no-optional-locks', '-C', str(root),
                                        'show', expected + ':tools/' + name + '.py'])
        require(hashlib.sha256(blob).hexdigest() == digest, 'script not from pinned commit: ' + name)
    return b


# Same runpy.run_path loading primitive as the original r29 worker. The two
# modes reproduce controller sibling precedence and worker PYTHONPATH/cwd.
# The runner's main() is used only with its genuine --prepare-only option.
PROBE = r'''
import contextlib, hashlib, importlib.abc, io, json, os, pathlib, runpy, sys
forbidden = {'jittor','torch','vllm','jittor_core','torch_npu','acl'}
assert not forbidden & set(sys.modules), 'framework present before identity import'
class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in forbidden:
            raise RuntimeError('CPU identity import refuses framework: ' + fullname)
sys.meta_path.insert(0, NoFramework())
def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)) and os.fsdecode(args[0]).startswith('/dev/'):
        raise RuntimeError('CPU identity import refuses device files')
    if event in ('ctypes.dlopen', 'subprocess.Popen', 'os.system'):
        raise RuntimeError('CPU identity import refuses native loads or process launch')
sys.addaudithook(audit)
request = json.loads(sys.argv[1]); runner = request['runner']; mode = request['mode']
if mode == 'controller': sys.path.insert(0, str(pathlib.Path(runner).parent))
module = runpy.run_path(runner)
def ref(path):
    path = str(pathlib.Path(path).resolve())
    return dict(path=path, sha256=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest())
modules = {'run_upstream_tests': ref(module['__file__'])}
for name in ('sampler_evidence', 'upstream_inventory'):
    modules[name] = ref(sys.modules[name].__file__)
functions = {name: str(pathlib.Path(module[name].__code__.co_filename).resolve()) for name in ('execute','main')}
plan = None
if mode == 'controller':
    argv = request['argv'][2:]; pivot = argv.index('--'); argv.insert(pivot, '--prepare-only')
    sys.argv = argv
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert module['main']() == 0
    messages = [json.loads(line) for line in output.getvalue().splitlines() if line.strip()]
    assert len(messages) == 2 and messages[0].get('snapshot_files') == 2376, 'unexpected source-check output'
    plan = messages[1]
assert not forbidden & set(sys.modules), 'identity import activated a framework'
print(json.dumps(dict(mode=mode,python_executable=sys.executable,cwd=os.getcwd(),
    pythonpath=os.environ.get('PYTHONPATH',''),load_mechanism='runpy.run_path without execute()',
    modules=modules,function_code_paths=functions,snapshot=str(module['SNAPSHOT']),plan=plan,
    framework_modules=[],device_calls=0,core_loads=0,locks_acquired=0)))
'''


def validate_observation(config, observation, mode):
    b = config['executor_binding']
    require(observation.get('mode') == mode, 'wrong identity probe mode')
    require(observation.get('python_executable') == config['python_executable'], 'wrong actual Python')
    require(observation.get('cwd') == config[mode + '_cwd'], 'wrong actual cwd')
    require(observation.get('pythonpath') == b[mode + '_pythonpath'], 'wrong actual PYTHONPATH')
    require(observation.get('modules') == b['modules'], 'wrong actual imported module path/SHA')
    require(observation.get('function_code_paths') == dict(execute=config['runner'], main=config['runner']),
            'execute/main code from wrong file')
    require(observation.get('snapshot') == config['worker_cwd'], 'wrong actual official snapshot')
    require(observation.get('framework_modules') == [] and all(observation.get(k) == 0 for k in
            ('device_calls', 'core_loads', 'locks_acquired')), 'identity probe crossed CPU boundary')
    if mode == 'controller':
        plan = observation.get('plan', {})
        require(plan.get('status') == 'PREPARED_NOT_EXECUTED' and plan.get('framework_imported') is False,
                'runner did not provide CPU-only plan')
        require(plan.get('cwd') == config['worker_cwd'] and plan.get('command', [None]*5)[4] == config['runner'],
                'planned child command points to wrong executor')
        require(plan['command'][0] == config['python_executable'] and plan['command'][-1] == SAMPLER_NODE,
                'planned child Python/node mismatch')


def verify_startup(config, source, manifest):
    files = {r['path']: r['sha256'] for r in manifest['files']}
    validate_static(config, source, manifest['source'], files)
    observations = {}
    for mode in ('controller', 'worker'):
        env = dict(config['environment'], PYTHONPATH=config['executor_binding'][mode + '_pythonpath'])
        payload = dict(mode=mode, runner=config['runner'], argv=config['sampler_command'])
        probe = subprocess.run([config['python_executable'], '-B', '-u', '-c', PROBE, json.dumps(payload)],
            cwd=config[mode + '_cwd'], env=env, capture_output=True, text=True, timeout=30)
        require(probe.returncode == 0, 'CPU actual-module import failed (' + mode + '): ' + probe.stderr[-4000:])
        observation = json.loads(probe.stdout)
        validate_observation(config, observation, mode)
        observations[mode] = observation
    return dict(status='PASS_ACTUAL_EXECUTOR_IMPORT_BEFORE_DEVICE_LOCK',executor_commit=source['executor'],
                runner=config['runner'],runner_sha256=config['executor_binding']['runner_sha256'],
                modules=observations,device_calls=0,core_loads=0,locks_acquired=0)


def validate_worker_receipt(config, test, receipt):
    """Additional postcondition; never a substitute for the pre-lock check."""
    return (test.get('runner_sha256') == config['executor_binding']['runner_sha256'] and
            receipt.get('command', [None]*5)[4] == config['runner'] and
            receipt.get('command', [None])[0] == config['python_executable'])
