"""Host-only launch contract; no Framework imports or Engine child creation."""
import multiprocessing
import stat
from pathlib import Path
import os
import sys


KEYS = ('PYTHONPATH','VLLM_CACHE_ROOT','B2_ORIGINAL_SCORE_API','PYTHONDONTWRITEBYTECODE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY','B2_WORKFLOW_KIND', 'JITTOR_VLLM_ACL_BASIC_ENGINE','JITTOR_VLLM_ACL_GREEDY_ENGINE','HF_HUB_CACHE','VLLM_WORKER_MULTIPROC_METHOD', 'VLLM_ENABLE_V1_MULTIPROCESSING',
        'CCACHE_DIR', 'JT_PROBE_CACHE', 'JITTOR_NO_BUILD', 'JT_BUILD_NVCC_FLAGS', 'JT_BACKEND',
        'JITTOR_VLLM_ACL_PHYSICAL_DEVICES', 'ASCEND_RT_VISIBLE_DEVICES',
        'JITTOR_HOME', 'XDG_CACHE_HOME', 'TMPDIR', 'JITTOR_TORCH_KEEP_TMPDIR')


def require_environment(environ):
    assert environ.get('PYTHONDONTWRITEBYTECODE') == '1', 'registry/EngineCore must inherit bytecode-disabled environment'
    score_api=environ.get('B2_ORIGINAL_SCORE_API')=='1'
    assert environ.get('JITTOR_VLLM_ACL_BASIC_ENGINE') == ('0' if score_api else '1'), 'exact BASIC_ENGINE companion profile'
    assert environ.get('JITTOR_VLLM_ACL_GREEDY_ENGINE') == '1', 'candidate GREEDY_ENGINE companion flag required'
    assert Path(environ['HF_HUB_CACHE']).is_dir(), 'frozen independent OPT repository mapping required'
    assert environ.get('VLLM_WORKER_MULTIPROC_METHOD') == 'spawn', 'VLLM_WORKER_MULTIPROC_METHOD must be explicitly spawn'
    phase = environ['B2_WORKFLOW_KIND']
    assert phase in ('serialize', 'deserialize', 'http'), 'unbound workflow phase'
    assert environ.get('JITTOR_VLLM_ACL_TENSORIZER') == ('0' if score_api else '1'), 'exact loader profile'
    assert environ.get('JITTOR_VLLM_ACL_POOLING_ENGINE') == ('1' if score_api else '0'), 'exact pooling profile'
    if score_api:assert phase=='http' and environ.get('JITTOR_VLLM_ACL_JINA_V3')=='0', 'original Qwen score HTTP profile only'
    assert environ.get('TRANSFORMERS_OFFLINE') == '1', 'local immutable model lookup'
    if phase == 'serialize':
        assert environ.get('HF_HUB_OFFLINE') == '0', 'serialize exact metadata-only public policy'
        assert environ.get('JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY') == '1', 'serialize metadata-only opt-in'
    else:
        assert environ.get('HF_HUB_OFFLINE') == '1', 'fresh deserialize/service process is offline'
        assert 'JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY' not in environ, 'metadata policy must be unset outside serialize'
    expected_mp = '1' if phase == 'http' else '0'
    assert environ.get('VLLM_ENABLE_V1_MULTIPROCESSING') == expected_mp, 'exact public entry multiprocessing contract'
    assert environ.get('JITTOR_TORCH_KEEP_TMPDIR') == '1', 'explicit official KEEP_TMPDIR=1 required'
    path = Path(environ['TMPDIR'])
    assert path.is_absolute() and not path.is_symlink() and len(os.fsencode(path)) + 45 <= 107, 'owned short TMPDIR required'
    info = path.stat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700, 'TMPDIR ownership or mode'


def snapshot(phase):
    require_environment(os.environ)
    return dict(phase=phase, pid=os.getpid(), ppid=os.getppid(), python=sys.executable,
                environment={key: os.environ.get(key) for key in KEYS},
                framework_modules=[name for name in ('jittor', 'torch', 'vllm', 'jittor_core') if name in sys.modules])


def _projection_child(queue):
    queue.put(snapshot('ACTUAL_STDLIB_SPAWN_CHILD_HOST_PROJECTION'))


def spawn_projection():
    parent = snapshot('ACTUAL_ENGINE_LAUNCH_ENVIRONMENT_HOST_PROJECTION')
    ctx = multiprocessing.get_context('spawn')
    queue = ctx.Queue()
    child = ctx.Process(target=_projection_child, args=(queue,))
    child.start()
    receipt = queue.get(timeout=20)
    child.join(timeout=20)
    assert child.exitcode == 0 and receipt['pid'] == child.pid and receipt['ppid'] == os.getpid()
    assert receipt['environment'] == parent['environment'] and not receipt['framework_modules']
    queue.close()
    queue.join_thread()
    return dict(parent=parent, child=receipt, child_exit_code=child.exitcode,
                Engine_executed=False, Core_loads=0, device_calls=0,
                scope='Real stdlib spawn inheritance only; future Engine remains one in-process worker')
