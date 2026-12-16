"""Build the r31 witness packet from preserved r30 post state.

Structured argv and pre-lock actual imports are retained from r30. Only the
submission observation moves to the first original evaluation edge; the
device/once/lease/timeouts, Tensor, numeric and exit conditions stay inherited.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from sampler_packet_binding import EXECUTOR, MODULES, command


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('control template no longer has one reviewed insertion site: ' + old[:80])
    return text.replace(old, new, 1)


def render_controller(text):
    text = replace_once(text, "def verify_files():\n", '''STARTUP_IDENTITY = None


def checked_binding(config, manifest):
    source_path = Path(config['source_identity'])
    files = {r['path']: r['sha256'] for r in manifest['files']}
    assert sha(HERE / 'RUN_CONFIG.json') == files[str(HERE / 'RUN_CONFIG.json')], 'unbound RUN_CONFIG'
    assert sha(source_path) == files[str(source_path)], 'unbound SOURCE_IDENTITY'
    source = read(source_path)
    guard = source['packet_binding_guard']
    assert sha(guard['path']) == guard['sha256'] == files[guard['path']], 'unbound binding guard'
    spec = importlib.util.spec_from_file_location('frozen_sampler_binding', guard['path'])
    binding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binding)
    return binding


def verify_files():
    global STARTUP_IDENTITY
    config = read(HERE / 'RUN_CONFIG.json')
    manifest = read(HERE / 'RUN_MANIFEST.json')
    binding = checked_binding(config, manifest)
    STARTUP_IDENTITY = binding.verify_startup(config, read(config['source_identity']), manifest)
''')
    text = replace_once(text, "    utilities, host = host_helpers(config)\n", """    utilities, host = host_helpers(config)
    assert str(host.STAGE) == config['controller_cwd'], 'actual supervisor cwd mismatch'
    host.write_once(HERE / 'PRELOCK_EXECUTOR_IDENTITY.json', STARTUP_IDENTITY)
""")
    text = replace_once(text, "        result.update(assess(test, process, outer, config, clean))\n", """        binding = checked_binding(config, read(HERE / 'RUN_MANIFEST.json'))
        assert binding.validate_worker_receipt(config, test, process), 'actual worker executor receipt mismatch'
        result['executor_binding'] = 'PASS_PRELOCK_IMPORT_AND_ACTUAL_WORKER_RECEIPT'
        result.update(assess(test, process, outer, config, clean))
""")
    text = replace_once(text, "status='PASS_CPU_PACKET_ONLY', manifest_sha256=digest, device_calls=0",
        "status='PASS_CPU_PACKET_AND_ACTUAL_IMPORT_IDENTITY', manifest_sha256=digest, device_calls=0, executor_identity=STARTUP_IDENTITY")
    return text


def render_host(text):
    text = text.replace('r29 ROOT GO', 'r30 ROOT GO')
    return replace_once(text, "  cache_files=1122,core_sha256=config['core_sha256'],agent_a_stop_declarations=stops,",
        "  cache_files=1122,core_sha256=config['core_sha256'],executor_import_identity=packet.STARTUP_IDENTITY,agent_a_stop_declarations=stops,")


def prepare(old, here):
    old = old.resolve(); here = here.resolve()
    if here.exists():
        raise RuntimeError('new packet directory must not exist')
    if sha(old / 'RUN_MANIFEST.json') != '7da97d5342f1b6dfb9b3c11023c881d006bbe8c4c4c34abc24353d91f0c01ce9':
        raise RuntimeError('historical r30 manifest changed')
    prior = {r['path']:r['sha256'] for r in read(old / 'RUN_MANIFEST.json')['files']}
    assert sha(old / 'RUN_CONFIG.json') == prior[str(old / 'RUN_CONFIG.json')]
    here.mkdir(mode=0o700)
    def write(name, value):
        with (here / name).open('x') as f:
            json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')
    def ref(p):
        return dict(path=str(p), sha256=sha(p))
    guard_root = Path(__file__).resolve().parents[1]
    repair = subprocess.check_output(['git', '--no-optional-locks', '-C', str(guard_root), 'rev-parse', 'HEAD'], text=True).strip()
    c = read(old / 'RUN_CONFIG.json'); source = read(old / 'SOURCE_IDENTITY.json')
    root = guard_root
    assert c['executor_commit'] == source['executor'] == EXECUTOR
    digests={name:sha(root / 'tools' / (name+'.py')) for name in MODULES}
    assert digests['upstream_inventory']==MODULES['upstream_inventory']
    history = [ref(p) for p in sorted(old.rglob('*')) if p.is_file()]
    write('R30_HISTORY_PRESERVATION.json', dict(files=history, original_records_modified=False))
    c.update(run_id=here.name, date='2026-11-15', python_executable=c['sampler_command'][0],
        runner=str(root / 'tools/run_upstream_tests.py'), executor_commit=repair,
        sampler_evidence_path=str(here / 'future-run/sampler.json'), controller_cwd=str(here),
        worker_cwd=str(root / 'upstream/vllm'), cache_inventory=str(here / 'R30_POST_CACHE_BASELINE.json'),
        source_identity=str(here / 'SOURCE_IDENTITY.json'), acceptance_policy=str(here / 'ACCEPTANCE_POLICY.json'))
    c['environment'] = {k: v.replace(str(old), str(here)) for k, v in c['environment'].items()}
    c['environment']['PYTHONDONTWRITEBYTECODE'] = '1'
    c['sampler_command'] = command(c)
    c['executor_binding'] = dict(commit=repair, worktree=str(root), runner=c['runner'],
        runner_sha256=digests['run_upstream_tests'],
        modules={name: dict(path=str(root / 'tools' / (name + '.py')), sha256=digest) for name,digest in digests.items()},
        controller_pythonpath=c['environment'].get('PYTHONPATH', ''),
        worker_pythonpath=os.pathsep.join(filter(None, [c['environment'].get('PYTHONPATH'), str(root / 'tools')])))
    source.update(executor=repair,executor_parent='3f652f986ac7a6fd92d15c6bf3cff4cf73ce5d9b',
        executor_worktree=str(root),runner_bytes_sha256=digests['run_upstream_tests'],
        sampler_evidence_sha256=digests['sampler_evidence'],
        packet_binding_commit=repair, packet_binding_worktree=str(guard_root),
        packet_binding_guard=ref(guard_root / 'tools/sampler_packet_binding.py'),
        tensor_contract_change=False, executor_unchanged_from_r29=False,
        previous_executor=EXECUTOR,diagnostic_change='Preserve exact ACL submission predicate in a sealed first-original-evaluation witness; Tensor/SDK/fallback/numeric/exit gates unchanged.')
    write('RUN_CONFIG.json', c); write('SOURCE_IDENTITY.json', source)
    (here / 'run_packet.py').write_bytes((old / 'run_packet.py').read_bytes())
    (here / 'HOST_POSTCHECK.py').write_bytes((old / 'HOST_POSTCHECK.py').read_bytes())
    for name in ('ACTUAL_INSTALLATION.json', 'ACCEPTANCE_POLICY.json'):
        (here / name).write_bytes((old / name).read_bytes())
    policy=read(here / 'ACCEPTANCE_POLICY.json')
    policy['required'].append('Preserve a sealed bounded native ACL witness immediately after the first original scalar assertion; later ring overwrite cannot replace it. Missing/stale/wrong-site/device/backend or overwritten independent evidence refuses.')
    (here / 'ACCEPTANCE_POLICY.json').write_text(json.dumps(policy,indent=2)+'\n')
    post = read(old / 'future-run/POST_CACHE_OBSERVATION.json')['files']
    actual = {str(p): sha(p) for root_path in c['cache_roots'] for p in Path(root_path).rglob('*') if p.is_file()}
    assert len(post) == 1165 and actual == {r['path']:r['sha256'] for r in post}
    host=(old / 'HOST_DEVICE_EXECUTOR.py').read_text().replace(EXECUTOR,repair).replace('1122','1165').replace('r30 ROOT GO','r31 ROOT GO')
    (here / 'HOST_DEVICE_EXECUTOR.py').write_text(host)
    write('R30_POST_CACHE_BASELINE.json', dict(files=post, basis=ref(old / 'future-run/POST_CACHE_OBSERVATION.json'),
        previous_identity=ref(old / 'POST_RUN_IDENTITY_AND_CACHE.json'), execution_authorized=False, old_grant_reusable=False))
    core = read(old / 'CORE_REUSE_AUDIT.json')
    assert sha(c['core_file']) == core['binary_sha256'] and sha(c['core_stamp']) == core['stamp_sha256']
    core.update(current_equals_saved_r28_post=False,current_equals_saved_r29_post=False,current_equals_saved_r30_post=True,private_cache_files=1165,
        basis=ref(old / 'POST_RUN_IDENTITY_AND_CACHE.json'),build_or_load_this_stage=0)
    write('CORE_REUSE_AUDIT.json', core)
    write('BASELINE_TRANSITION.json', dict(previous_manifest=ref(old / 'RUN_MANIFEST.json'),
        previous_actual_result=ref(old / 'DEVICE_RESULT.json'), transition=read(old / 'POST_RUN_IDENTITY_AND_CACHE.json'),
        old_records_modified=False, old_permission_reusable=False, installed_environment_changed=False))
    write('PREPARATION_SOURCE.json', dict(builder=ref(Path(__file__).resolve()),
        packet_binding_commit=repair,executor_commit=repair, frozen_r29_logic_unchanged_except_witness_timing=True,
        no_remote_integration='Explicit user requires exact r29 commit only; no fetch/merge into frozen executor.',
        device_calls=0,core_loads=0,core_builds=0))
    return c


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path); parser.add_argument('new', type=Path)
    args = parser.parse_args()
    prepare(args.old, args.new)
