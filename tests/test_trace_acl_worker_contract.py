"""Host-only ACL V2 lifecycle contracts; test doubles are not ACL evidence."""
import ast
from contextlib import nullcontext, contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'jittor_vllm/trace_acl_worker.py'


@pytest.fixture
def harness(monkeypatch):
    calls = []

    def module(name, **values):
        value = ModuleType(name)
        value.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    def device(kind, index=None):
        return NS(type=kind, index=index)

    class Base:
        def __init__(self, config, local_rank, rank, method, is_driver_worker=False):
            self.vllm_config = config
            for name, value in vars(config).items():
                if name.endswith('_config'):
                    setattr(self, name, value)
            self.local_rank, self.rank = local_rank, rank
            self.distributed_init_method = method
            self.model_runner = self.device = None

        def set_kv_cache_layout(self, value):
            calls.append(('layout', value))

    module('vllm.config', set_current_vllm_config=lambda config: nullcontext())
    module('vllm.v1.worker.worker_base', WorkerBase=Base,
           CompilationTimes=lambda **values: values)
    spec = importlib.util.spec_from_file_location('jittor_vllm._acl_worker_contract', SOURCE)
    worker_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_module)
    native = NS(initialized=False, group=object(), store=object())
    dist = NS(initialized=False)

    def init_native(**kwargs):
        assert kwargs['backend'] == 'hccl'
        assert kwargs['rank'] == 0 and kwargs['world_size'] == 1
        assert kwargs['init_method'].startswith('file://')
        native.initialized = True
        calls.append('native_init')

    def init_dist(**kwargs):
        assert kwargs == dict(backend='hccl', store=native.store, world_size=1, rank=0)
        dist.initialized = True
        calls.append('compat_init')

    def destroy(owner, label):
        owner.initialized = False
        calls.append(label)

    native.init_process_group = init_native
    native.destroy_process_group = lambda: destroy(native, 'native_destroy')
    native.is_initialized = lambda: native.initialized
    native.get_default_store = lambda: native.store
    native.get_default_group = lambda: native.group
    dist.init_process_group = init_dist
    dist.destroy_process_group = lambda: destroy(dist, 'compat_destroy')
    dist.is_initialized = lambda: dist.initialized
    torch = NS(device=device, distributed=dist)
    jt = module('jittor', distributed=native, sync_all=lambda value: calls.append(('sync', value)),
                core=NS(backend_fallback_count=lambda: 0))
    monkeypatch.setattr(worker_module, 'api', NS(_frontend=lambda: (jt, torch),
                                             _guard_module=lambda mod: calls.append('source_guard')))
    monkeypatch.setattr(worker_module, 'acl_variant_selected', lambda: True)
    module('jittor_vllm.trace_acl_engine', require_config=lambda config: calls.append('policy'))
    module('jittor_vllm.acl_single_rank', _providers=lambda torch: (native, dist),
           _identity=lambda n, d: calls.append('identity'))
    mapping = dict(user_device=0, logical_device=3, physical_device=3, backend='acl')
    module('jittor_vllm.acl_platform',
           AclPlatform=NS(set_device=lambda dev: calls.append(('device', dev.index))),
           device_identity=lambda index: dict(mapping))
    module('jittor_vllm.acl_worker', worker_device=lambda rank: 0)
    parallel = module('vllm.distributed.parallel_state',
                      envs=NS(VLLM_DISTRIBUTED_USE_SPLIT_GROUP=False))
    for name in worker_module._GROUP_NAMES:
        setattr(parallel, name, None)

    def world(**kwargs):
        assert kwargs['backend'] == 'hccl'
        parallel._WORLD = object()
        calls.append('world_init')

    def model_groups(*args, **kwargs):
        assert args == (1, 1) and kwargs == {'backend': 'hccl'}
        parallel._TP = object()
        calls.append('groups_init')

    def destroy_groups():
        for name in worker_module._GROUP_NAMES:
            if name != '_WORLD':
                setattr(parallel, name, None)
        calls.append('groups_destroy')

    parallel.init_distributed_environment = world
    parallel.ensure_model_parallel_initialized = model_groups
    parallel.destroy_model_parallel = destroy_groups
    parallel.destroy_distributed_environment = lambda: (setattr(parallel, '_WORLD', None), calls.append('world_destroy'))
    module('vllm.distributed', parallel_state=parallel)
    module('vllm.utils.torch_utils', set_random_seed=lambda seed: calls.append(('seed', seed)))

    class Runner:
        model_memory_usage = 20

        def __init__(self, config, dev):
            calls.append('runner_init')

        def load_model(self, **kwargs):
            calls.append(('load', kwargs))

        def profile_run(self):
            calls.append('profile')

        def execute_model(self, scheduler):
            calls.append(('execute', scheduler))
            return 'executed'

        def sample_tokens(self, grammar):
            calls.append(('sample', grammar))
            return 'sampled'

        def shutdown(self):
            calls.append('runner_shutdown')

    runner_mod = module('vllm.v1.worker.gpu.model_runner', GPUModelRunner=Runner)
    module('vllm.v1.worker.gpu', model_runner=runner_mod)
    module('vllm.v1.worker.gpu.warmup',
           warmup_kernels=lambda runner, execute, sample: calls.append(('warmup', runner, execute, sample)))
    initial = NS(total_memory=1000, free_memory=900)
    result = NS(after_profile=NS(total_memory=1000, free_memory=700),
                non_kv_cache_memory=250, transient_peak_headroom=50)

    @contextmanager
    def profiling(snapshot, weights_memory):
        assert snapshot is initial and weights_memory == 20
        calls.append('profile_enter')
        yield result
        calls.append('profile_exit')

    monkeypatch.setattr(worker_module, '_memory_api', lambda: NS(
        MemorySnapshot=lambda **kw: initial, memory_profiling=profiling))
    config = NS(use_v2_model_runner=True, model_config=NS(enable_trace_replay=True,
        seed=7, logprobs_mode='raw_logprobs'), parallel_config=NS(nnodes=1),
        device_config=NS(device=device('cuda')), cache_config=NS(
            gpu_memory_utilization=.8, kv_cache_memory_bytes=None),
        compilation_config=NS(compilation_time=0, encoder_compilation_time=0),
        _get_v2_model_runner_unsupported_features=lambda: [])
    return NS(module=worker_module, config=config, calls=calls, native=native,
              dist=dist, parallel=parallel, runner_mod=runner_mod, initial=initial,
              result=result, mapping=mapping)


def new_worker(h):
    return h.module.TraceACLWorker(h.config, 0, 0, 'file:///host-contract-unused')


def test_worker_delegates_original_v2_lifecycle_and_full_warmup(harness):
    h = harness
    worker = new_worker(h)
    worker.init_device()
    worker.load_model()
    assert worker.determine_available_memory() == 550
    assert h.calls.index('profile_enter') < h.calls.index('profile') < h.calls.index('profile_exit')
    assert worker.compile_or_warm_up_model() == dict(language_model=0, encoder=0)
    warmup = next(call for call in h.calls if isinstance(call, tuple) and call[0] == 'warmup')
    assert warmup[1] is worker.model_runner
    assert warmup[2].__self__ is worker and warmup[3].__self__ is worker
    assert worker.execute_model('schedule') == 'executed'
    assert worker.sample_tokens('grammar') == 'sampled'
    worker.shutdown()
    count = len(h.calls)
    worker.shutdown()
    assert len(h.calls) == count
    assert not h.native.initialized and not h.dist.initialized
    assert h.calls.index('runner_shutdown') < h.calls.index('groups_destroy')
    assert h.calls.index('world_destroy') < h.calls.index('native_destroy')


def test_explicit_cache_budget_still_runs_original_profile(harness):
    h = harness
    h.config.cache_config.kv_cache_memory_bytes = 100
    worker = new_worker(h)
    worker.init_device()
    assert worker.determine_available_memory() == 100
    assert 'profile' in h.calls
    worker.shutdown()


@pytest.mark.parametrize('stage', ['native', 'compat', 'groups', 'runner'])
def test_initialization_failure_releases_owned_groups(harness, monkeypatch, stage):
    h = harness
    worker = new_worker(h)

    def fail(*args, **kwargs):
        raise RuntimeError('injected constructor failure')

    if stage == 'native':
        original = h.native.init_process_group
        def native_fail(**kw):
            original(**kw)
            fail()
        monkeypatch.setattr(h.native, 'init_process_group', native_fail)
    elif stage == 'compat':
        monkeypatch.setattr(h.dist, 'init_process_group', fail)
    elif stage == 'groups':
        monkeypatch.setattr(h.parallel, 'ensure_model_parallel_initialized', fail)
    else:
        monkeypatch.setattr(h.runner_mod, 'GPUModelRunner', fail)
    with pytest.raises(RuntimeError, match='injected'):
        worker.init_device()
    assert not h.native.initialized and not h.dist.initialized
    assert all(getattr(h.parallel, name) is None for name in h.module._GROUP_NAMES)
    assert worker._closed


def test_foreign_group_is_neither_adopted_nor_destroyed(harness):
    h = harness
    worker = new_worker(h)
    h.native.initialized = True
    foreign = h.native.group
    with pytest.raises(RuntimeError, match='preexisting'):
        worker.init_device()
    worker.shutdown()
    assert h.native.initialized and h.native.group is foreign
    assert 'native_destroy' not in h.calls
    assert not any(isinstance(call, tuple) and call[0] == 'device' for call in h.calls)


def test_changed_group_owner_refuses_cleanup(harness):
    h = harness
    worker = new_worker(h)
    worker.init_device()
    original = h.native.group
    h.native.group = object()
    with pytest.raises(RuntimeError, match='no longer owns'):
        worker.shutdown()
    assert 'native_destroy' not in h.calls
    h.native.group = original
    worker.shutdown()


@pytest.mark.parametrize('case', ['v1', 'upstream_feature', 'shim', 'node', 'dummy', 'rank', 'rendezvous'])
def test_runtime_refusals(harness, monkeypatch, case):
    h = harness
    if case == 'v1':
        h.config.use_v2_model_runner = False
    elif case == 'upstream_feature':
        h.config._get_v2_model_runner_unsupported_features = lambda: ['speculative']
    elif case == 'shim':
        monkeypatch.setitem(sys.modules, 'vllm.v1.worker.cpu.shm', ModuleType('shim'))
    elif case == 'node':
        h.config.parallel_config.nnodes = 2
    with pytest.raises((ValueError, RuntimeError, NotImplementedError)):
        if case == 'dummy':
            new_worker(h).load_model(load_dummy_weights=True)
        elif case == 'rank':
            h.module.TraceACLWorker(h.config, False, 0, 'file:///unused')
        elif case == 'rendezvous':
            h.module.TraceACLWorker(h.config, 0, 0, 'tcp://localhost:1234')
        else:
            new_worker(h)


@pytest.mark.parametrize('case', ['total', 'released', 'headroom', 'explicit', 'utilization', 'budget'])
def test_measured_cache_budget_refusals(harness, case):
    h = harness
    util, explicit = .8, None
    if case == 'total':
        h.result.after_profile.total_memory = 2000
    elif case == 'released':
        h.result.after_profile.free_memory = 950
    elif case == 'headroom':
        h.result.transient_peak_headroom = -1
    elif case == 'explicit':
        explicit = True
    elif case == 'utilization':
        util = 1
    else:
        explicit = 651
    with pytest.raises((RuntimeError, ValueError)):
        h.module._cache_budget(h.initial, h.result, util, explicit)


def test_source_uses_public_worker_and_original_v2_without_namespace_patches():
    tree = ast.parse(SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    assert [base.id for base in cls.bases] == ['WorkerBase']
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert 'vllm.v1.worker.gpu' in imported
    assert 'vllm.v1.worker.gpu.warmup' in imported
    assert 'vllm.v1.worker.gpu_worker' not in imported
    assert 'vllm.v1.worker.cpu_worker' not in imported
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id in ('setattr', 'exec') for node in ast.walk(tree))


@pytest.mark.parametrize('case', ['mapping', 'fallback'])
def test_real_fence_rejects_changed_device_or_fallback(harness, monkeypatch, case):
    h = harness
    worker = new_worker(h)
    worker.init_device()
    if case == 'mapping':
        h.mapping['physical_device'] = 4
    else:
        monkeypatch.setattr(sys.modules['jittor'].core, 'backend_fallback_count', lambda: 1)
    with pytest.raises(RuntimeError, match='mapping changed|backend fallback'):
        worker.synchronize_device()
    # The same refusal must not skip destruction of this worker's groups.
    with pytest.raises(RuntimeError, match='mapping changed|backend fallback'):
        worker.shutdown()
    assert not h.native.initialized and not h.dist.initialized
    assert 'runner_shutdown' in h.calls


def test_original_runner_shutdown_failure_still_cleans_groups(harness, monkeypatch):
    h = harness
    worker = new_worker(h)
    worker.init_device()

    def fail():
        raise RuntimeError('runner shutdown failure')

    monkeypatch.setattr(worker.model_runner, 'shutdown', fail)
    with pytest.raises(RuntimeError, match='runner shutdown failure'):
        worker.shutdown()
    assert worker.model_runner is None
    assert not h.native.initialized and not h.dist.initialized


def test_shared_policy_rejection_happens_before_any_device_operation(harness, monkeypatch):
    h = harness

    def refuse(config):
        raise NotImplementedError('shared ACL policy rejection')

    monkeypatch.setattr(sys.modules['jittor_vllm.trace_acl_engine'], 'require_config', refuse)
    with pytest.raises(NotImplementedError, match='shared ACL policy rejection'):
        new_worker(h)
    assert h.calls == []
