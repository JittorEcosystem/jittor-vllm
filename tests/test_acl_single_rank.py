"""Real Python ProcessGroup/SQLite control, with explicit opaque Core metadata.

No device, native Core, collective or model computation is exercised here.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from _support.paths import compat_source
from jittor.compat.transaction import InstallTransaction
from jittor_vllm import acl_single_rank as single
from test_acl_doctor import provider_wheel  # noqa: F401


@pytest.fixture(params=['qwen', 'basic'])
def control(tmp_path, monkeypatch, request, provider_wheel):
    import jittor as jt
    import torch
    from jittor.compat import torch as domain
    acl_platform = ModuleType('jittor_vllm.acl_platform')
    acl_platform._require_acl = lambda: 1
    monkeypatch.setitem(sys.modules, acl_platform.__name__, acl_platform)
    monkeypatch.setenv('JT_BACKEND', 'acl')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'acl')
    monkeypatch.setenv('JITTOR_VLLM_ACL_GREEDY_ENGINE', '1')
    monkeypatch.setenv('VLLM_USE_V2_MODEL_RUNNER', '0')
    monkeypatch.setenv('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
    monkeypatch.delenv('JITTOR_VLLM_ACL_BASIC_ENGINE', raising=False)
    for name in ('JT_NCCL_WORLD_SIZE', 'JT_NCCL_RANK', 'JT_HCCL_WORLD_SIZE', 'JT_HCCL_RANK',
                 'WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'JT_HCCL_LOCAL_RANK'):
        monkeypatch.delenv(name, raising=False)
    root = compat_source().parent
    # Supply wheel provenance for the same pinned provider exercised below.
    rel = 'compat/torch/installers/distributed.py'
    site, _ = provider_wheel('jittor-compat', {'jittor/' + rel: (root / rel).read_bytes()})
    runtime_root = site / 'jittor'
    (runtime_root / '__init__.py').touch()
    for rel in single.FRAMEWORK_SOURCES:
        source = root / ('python/jittor/' + rel if not rel.startswith('compat/') else rel)
        dest = runtime_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    monkeypatch.setattr(jt, '__file__', str(runtime_root / '__init__.py'), raising=False)
    monkeypatch.setattr(jt, 'rank', 0, raising=False)
    monkeypatch.setattr(jt, 'world_size', 1, raising=False)
    monkeypatch.setattr(jt, 'compile_extern', NS(), raising=False)
    monkeypatch.setattr(jt, 'current_device', lambda: 0, raising=False)
    monkeypatch.setattr(domain, 'namespace_owner', lambda value: jt if value is torch else None, raising=False)
    # Explicit native Core/device boundary: public provider code and Store are real.
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module
    store = load('jittor.distributed.store', runtime_root / 'distributed/store.py')
    pg = load('jittor.distributed.process_group', runtime_root / 'distributed/process_group.py')
    native = ModuleType('jittor.distributed')
    for name in ('init_process_group', 'destroy_process_group', 'is_initialized', 'get_rank',
                 'get_world_size', 'get_backend', 'get_default_store', 'get_default_group'):
        setattr(native, name, getattr(pg, name))
    monkeypatch.setitem(sys.modules, 'jittor.distributed', native)
    monkeypatch.setattr(jt, 'distributed', native, raising=False)
    owner = ModuleType('jittor.compat.torch.installers.distributed')
    path = runtime_root / 'compat/torch/installers/distributed.py'
    owner.__file__ = str(path)
    owner.jt, owner.os = jt, __import__('os')
    owner._process_group, owner._store_rendezvous = pg, store.rendezvous
    state = dict(initialized=False, store=None)
    dist = ModuleType('torch.distributed')
    context = NS(state={'distributed_api': dict(state=state, world_group=pg.ProcessGroup(name='world'), dist=dist)})
    owner.get_install_context = lambda _: context
    names = ('_backend_matches_active', '_native_distributed_active', '_distributed_rank',
             '_distributed_world_size', '_group_size', '_init_process_group', '_destroy_process_group',
             '_get_rank', '_get_world_size', '_api_dist_get_backend', '_api_dist_is_initialized',
             '_api_dist_is_backend_available', '_api_dist_is_gloo_available')
    tree = ast.parse(path.read_bytes())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == len(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec', dont_inherit=True), vars(owner))
    monkeypatch.setitem(sys.modules, owner.__name__, owner)
    for public, real in {'init_process_group':'_init_process_group', 'destroy_process_group':'_destroy_process_group',
                         'is_initialized':'_api_dist_is_initialized', 'get_rank':'_get_rank',
                         'get_world_size':'_get_world_size', 'get_backend':'_api_dist_get_backend',
                         'is_backend_available':'_api_dist_is_backend_available', 'is_gloo_available':'_api_dist_is_gloo_available'}.items():
        setattr(dist, public, getattr(owner, real))
    monkeypatch.setattr(torch, 'distributed', dist, raising=False)
    config = NS(model_config=NS(model='Qwen/Qwen3-0.6B', revision=None, model_weights='',
                                hf_config_path=None, hf_overrides={},
                                logprobs_mode='processed_logits', enforce_eager=True, use_fp64_gumbel=False,
                                quantization=None, dtype='bfloat16', architectures=['Qwen3ForCausalLM']),
                parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                    worker_cls='vllm.v1.worker.gpu_worker.Worker', distributed_executor_backend='uni',
                    disable_custom_all_reduce=True, world_size=1, nnodes=1, enable_elastic_ep=False),
                scheduler_config=NS(async_scheduling=False, max_num_seqs=1, enable_chunked_prefill=False),
                use_v2_model_runner=False, speculative_config=None, compilation_config=NS(mode=0),
                attention_config=NS(backend=NS(name='FLASH_ATTN')))
    if request.param == 'basic':
        monkeypatch.setenv('JITTOR_VLLM_ACL_BASIC_ENGINE', '1')
        config.model_config.model = 'facebook/opt-125m'
        config.model_config.revision = None
        config.model_config.model_weights = ''
        config.model_config.hf_config_path = None
        config.model_config.hf_overrides = {}
        config.model_config.architectures = ['OPTForCausalLM']
        config.model_config.logprobs_mode = 'raw_logprobs'
    vconfig = ModuleType('vllm.config')
    vconfig.get_current_vllm_config_or_none = lambda: config
    monkeypatch.setitem(sys.modules, 'vllm.config', vconfig)
    source = '''events = []
def init_distributed_environment(world_size=-1, rank=-1, distributed_init_method="env://", local_rank=-1, backend="nccl", timeout=None):
    if not torch.distributed.is_initialized():
        if not torch.distributed.is_backend_available(backend):
            assert torch.distributed.is_gloo_available(), "Fallback Gloo backend is not available."
    events.append("original-world-setup")
    if fail: raise RuntimeError("original failure")
def destroy_distributed_environment():
    events.append("original-destroy")
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
'''
    path = tmp_path / 'parallel_state.py'
    path.write_text(source)
    module = ModuleType(single.TARGET_MODULE)
    module.__file__, module.torch = str(path), torch
    module.envs = NS(VLLM_DISTRIBUTED_USE_SPLIT_GROUP=False)
    module.fail = False
    exec(compile(source, str(path), 'exec', dont_inherit=True), vars(module))
    monkeypatch.setattr(single, 'SOURCE_SHA256', hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(single, '_owned', None)
    tx = InstallTransaction('ACL singleton control')
    args = dict(world_size=1, rank=0, local_rank=0, backend='hccl', timeout=None,
                distributed_init_method=(tmp_path / 'rendezvous.sqlite').as_uri())
    value = NS(module=module, native=native, pg=pg, dist=dist, owner=owner, config=config,
               tx=tx, args=args, path=path, torch=torch, root=runtime_root, profile=request.param)
    yield value
    if single._owned is not None:
        single._release()
    if tx.state == 'open':
        tx.rollback()


def install(v):
    v.tx.acquire()
    try:
        assert single.patch_parallel_state(v.module)
    finally:
        v.tx.release()


@pytest.mark.parametrize('fault', [None, 'manifest', 'version', 'source', 'record', 'code', 'defaults'])
def test_private_canonical_provider_layout(control, provider_wheel, monkeypatch, tmp_path, fault):
    v = control
    monkeypatch.setenv('JITTOR_VLLM_ACL_PRIVATE_GENERATOR', '1')
    rel = 'compat/torch/installers/distributed.py'
    raw = (v.root / rel).read_bytes()
    # Reuse the pinned public implementation as an explicit private-pin fixture.
    monkeypatch.setattr(single, 'PRIVATE_DISTRIBUTED_SHA256', hashlib.sha256(raw).hexdigest())
    site, info = provider_wheel('jittor-compat', {'jittor/' + rel: raw})
    canonical = tmp_path / 'canonical-compat'
    shutil.move(str(v.root / 'compat'), canonical)
    (v.root / 'compat').symlink_to(canonical, target_is_directory=True)
    (v.root / '__init__.py').write_text('')
    egg = canonical / 'jittor_compat.egg-info'
    egg.mkdir()
    (egg / 'PKG-INFO').write_text('Name: jittor-compat\nVersion: 2.0.2\n')
    (egg / 'SOURCES.txt').write_text('torch/installers/distributed.py\n')
    if fault == 'manifest': (egg / 'SOURCES.txt').write_text('other.py\n')
    elif fault == 'version': (egg / 'PKG-INFO').write_text('Name: jittor-compat\nVersion: 2.0.3\n')
    elif fault == 'source': (canonical / 'torch/installers/distributed.py').write_bytes(raw + b'\n')
    elif fault == 'record': (info / 'RECORD').write_text('')
    elif fault == 'code': v.dist.init_process_group.__code__ = (lambda: None).__code__
    elif fault == 'defaults': v.dist.init_process_group.__defaults__ = (2,)
    if fault:
        with pytest.raises(RuntimeError): single._providers(v.torch)
    else:
        assert single._providers(v.torch) == (v.native, v.dist)
        monkeypatch.setenv('JITTOR_VLLM_ACL_PRIVATE_GENERATOR', '0')
        with pytest.raises(RuntimeError, match='escaped'): single._providers(v.torch)
    assert not v.native.is_initialized()


def test_original_refusal_then_real_singleton_and_cleanup(control):
    v = control
    with pytest.raises(AssertionError, match='Fallback Gloo'):
        v.module.init_distributed_environment(**v.args)
    install(v)
    v.module.init_distributed_environment(**v.args)
    assert v.native.get_backend() == v.dist.get_backend() == 'hccl'
    assert v.native.get_world_size() == v.dist.get_world_size() == 1
    store = v.native.get_default_store()
    store.set('actual-sqlite', 'shared'); assert store.get('actual-sqlite') == b'shared'
    group = v.pg.new_group([0])
    assert group.size() == 1 and group._get_backend_name() == 'hccl'
    # Original truthful availability answers are never replaced.
    assert not v.dist.is_backend_available('hccl') and not v.dist.is_gloo_available()
    v.module.init_distributed_environment(**v.args)
    assert v.native.get_default_store() is store
    v.module.destroy_distributed_environment()
    assert not v.native.is_initialized() and not v.dist.is_initialized()
    assert v.module.events == ['original-world-setup', 'original-world-setup', 'original-destroy']
    v.tx.rollback()
    with pytest.raises(AssertionError, match='Fallback Gloo'):
        v.module.init_distributed_environment(**v.args)


@pytest.mark.parametrize('fault', ['world', 'rank', 'local_rank', 'bool', 'backend', 'url', 'nodes', 'elastic', 'split', 'seeded_path', 'world_env'])
def test_scope_refuses_before_registration(control, monkeypatch, fault):
    v = control
    if fault in ('world', 'rank', 'local_rank', 'backend', 'url', 'bool'):
        key, value = {'world':('world_size',2), 'rank':('rank',1), 'local_rank':('local_rank',1),
                      'backend':('backend','nccl'), 'url':('distributed_init_method','env://'),
                      'bool':('world_size',True)}[fault]
        v.args[key] = value
    elif fault == 'nodes': v.config.parallel_config.nnodes = 2
    elif fault == 'elastic': v.config.parallel_config.enable_elastic_ep = True
    elif fault == 'split': v.module.envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP = True
    elif fault == 'seeded_path': v.config.model_config.logprobs_mode = 'raw_logits'
    else: monkeypatch.setenv('JT_HCCL_WORLD_SIZE', '2')
    install(v)
    with pytest.raises(RuntimeError): v.module.init_distributed_environment(**v.args)
    assert not v.native.is_initialized() and not v.dist.is_initialized()


def test_original_failure_releases_native_and_compat_state(control):
    v = control; install(v); v.module.fail = True
    with pytest.raises(RuntimeError, match='original failure'):
        v.module.init_distributed_environment(**v.args)
    assert not v.native.is_initialized() and not v.dist.is_initialized()


def test_explicit_profile_required_and_wrong_profile_never_falls_back(control, monkeypatch):
    v = control
    if v.profile == 'basic':
        monkeypatch.delenv('JITTOR_VLLM_ACL_BASIC_ENGINE')
    else:
        monkeypatch.setenv('JITTOR_VLLM_ACL_BASIC_ENGINE', '1')
    install(v)
    with pytest.raises(RuntimeError, match='Qwen3 processed_logits|OPT-125m/raw_logprobs'):
        v.module.init_distributed_environment(**v.args)
    assert not v.native.is_initialized() and not v.dist.is_initialized()


def test_foreign_registration_is_not_adopted_or_destroyed(control):
    v = control; v.native.init_process_group(backend='hccl', world_size=1, rank=0)
    install(v)
    with pytest.raises(RuntimeError, match='existing foreign'):
        v.module.init_distributed_environment(**v.args)
    assert v.native.is_initialized() and single._owned is None
    v.native.destroy_process_group()


@pytest.mark.parametrize('fault', ['source', 'code', 'defaults', 'provider'])
def test_wrong_source_or_actual_provider_refused(control, fault):
    v = control
    if fault == 'source': v.path.write_text(v.path.read_text() + '# drift\n')
    elif fault == 'code': v.module.init_distributed_environment.__code__ = (lambda: None).__code__
    elif fault == 'defaults': v.module.init_distributed_environment.__defaults__ = (2,)
    else: v.dist.is_backend_available = lambda backend: True
    if fault == 'provider':
        install(v)
        with pytest.raises(RuntimeError, match='owner changed|code changed'):
            v.module.init_distributed_environment(**v.args)
    else:
        with pytest.raises(RuntimeError, match='SHA changed|code changed|defaults changed|owner changed'):
            install(v)
    assert not v.native.is_initialized()


def test_registration_idempotence_and_foreign_shutdown_refusal(control):
    v = control; install(v)
    assert single.patch_parallel_state(v.module) is False
    v.module.destroy_distributed_environment = lambda: None
    with pytest.raises(RuntimeError, match='replaced externally'):
        single.patch_parallel_state(v.module)
    # Restore the slot before asking the real transaction to undo it.
    v.module.destroy_distributed_environment = vars(v.module)[single._MARKER][1]


@pytest.mark.parametrize('fault', ['old_framework', 'namespace', 'stale_core'])
def test_old_framework_owner_or_core_is_not_relabelled(control, monkeypatch, fault):
    v = control
    if fault == 'old_framework':
        path = v.root / 'compat/torch/installers/distributed.py'
        path.write_bytes(path.read_bytes() + b'\n')
    elif fault == 'namespace':
        from jittor.compat import torch as domain
        monkeypatch.setattr(domain, 'namespace_owner', lambda value: None)
    else:
        provider = sys.modules['jittor_vllm.acl_platform']
        def stale():
            raise RuntimeError('ACL Core does not match its installed source/build identity')
        monkeypatch.setattr(provider, '_require_acl', stale)
    install(v)
    with pytest.raises(RuntimeError, match='source changed|Jittor-owned|Core does not match'):
        v.module.init_distributed_environment(**v.args)
    assert not v.native.is_initialized()


@pytest.mark.parametrize('backend,platform,flag', [('cuda','cuda','1'), ('acl','acl','0'), ('acl','cuda','1')])
def test_cuda_and_non_target_path_not_patched(control, monkeypatch, backend, platform, flag):
    monkeypatch.setenv('JT_BACKEND', backend); monkeypatch.setenv('JITTOR_VLLM_PLATFORM', platform)
    monkeypatch.setenv('JITTOR_VLLM_ACL_GREEDY_ENGINE', flag)
    assert single.patch_parallel_state(control.module) is False
