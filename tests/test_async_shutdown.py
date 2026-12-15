"""Portable source/transaction fixtures, separate from original-source ZMQ replay."""
import asyncio
import base64
import hashlib
from importlib.metadata import PathDistribution
from pathlib import Path
import os
import sys
from types import ModuleType, SimpleNamespace as N

import pytest

from jittor.compat import transaction
from jittor_vllm import async_shutdown as patch

SOURCES = {
    'vllm.utils.async_utils': '''import asyncio
from asyncio import Task, AbstractEventLoop
from collections.abc import Callable
def cancel_task_threadsafe(task: Task):
    if task and not task.done():
        run_in_loop(task.get_loop(), task.cancel)
def run_in_loop(loop: AbstractEventLoop, function: Callable, *args):
    if in_loop(loop):
        function(*args)
    elif not loop.is_closed():
        loop.call_soon_threadsafe(function, *args)
def in_loop(event_loop: AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() == event_loop
    except RuntimeError:
        return False
''',
    'vllm.v1.metrics.prometheus': '''def shutdown_prometheus():
    events.append('metrics')
''',
    'vllm.v1.engine.core_client': '''class MPClient:
    def shutdown(self, timeout=None):
        self.resources()
class BackgroundResources:
    def __call__(self):
        self.events.append('transport')
        if self.error is not None:
            raise self.error
class AsyncMPClient:
    async def get_output_async(self):
        pass
    def _ensure_output_queue_task(self):
        pass
''',
    'vllm.v1.engine.output_processor': '''class OutputProcessor:
    def get_num_unfinished_requests(self):
        return len(self.request_states)
''',
    patch.TARGET_MODULE: '''class AsyncLLM:
    def shutdown(self, timeout: float | None = None) -> None:
        shutdown_prometheus()
        if renderer := getattr(self, 'renderer', None):
            renderer.shutdown()
        if engine_core := getattr(self, 'engine_core', None):
            engine_core.shutdown(timeout=timeout)
        handler = getattr(self, 'output_handler', None)
        if handler is not None:
            cancel_task_threadsafe(handler)
    def _run_output_handler(self):
        pass
''',
}


@pytest.fixture
def source_fixture(tmp_path, monkeypatch):
    """Real source/RECORD metadata fixture; never passed off as upstream vLLM."""
    for key in tuple(os.environ):
        if key.startswith('JITTOR_VLLM_') or key in ('JT_BACKEND', 'VLLM_WORKER_MULTIPROC_METHOD'):
            monkeypatch.delenv(key)
    for key, value in dict(JT_BACKEND='cpu', JITTOR_VLLM_PLATFORM='cpu',
            JITTOR_VLLM_CPU_POOLING_ENGINE='1', JITTOR_VLLM_ACL_JINA_V3='1',
            VLLM_WORKER_MULTIPROC_METHOD='spawn').items():
        monkeypatch.setenv(key, value)
    modules = {}
    records = []
    constants = ('ASYNC_UTILS_SHA256', 'PROMETHEUS_SHA256', 'CORE_CLIENT_SHA256', 'OUTPUT_PROCESSOR_SHA256', 'SOURCE_SHA256')
    events = []
    for (name, source), constant in zip(SOURCES.items(), constants):
        relative = name.replace('.', '/') + '.py'
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        # Explicit fixture-only source identities, production constants unchanged.
        monkeypatch.setattr(patch, constant, digest)
        records.append('%s,sha256=%s,%s' % (relative,
            base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip('='), len(raw)))
        module = ModuleType(name)
        module.__file__ = str(path)
        module.events = events
        exec(compile(raw, str(path), 'exec', dont_inherit=True), vars(module))
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
    upstream = ModuleType('vllm')
    upstream.__version__ = '0.29.0'
    monkeypatch.setitem(sys.modules, 'vllm', upstream)
    info = tmp_path / 'vllm-0.29.0+cpu.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: vllm\nVersion: 0.29.0+cpu\n')
    (info / 'WHEEL').write_text('Wheel-Version: 1.0\nGenerator: explicit-host-fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n')
    (info / 'RECORD').write_text('\n'.join(records) + '\n')
    monkeypatch.setattr(patch.metadata, 'distribution', lambda name: PathDistribution(info))
    target = modules[patch.TARGET_MODULE]
    target.cancel_task_threadsafe = modules['vllm.utils.async_utils'].cancel_task_threadsafe
    target.shutdown_prometheus = modules['vllm.v1.metrics.prometheus'].shutdown_prometheus
    return N(target=target, modules=modules, upstream=upstream, info=info, events=events)


def instance(fixture, handler=None, error=None):
    obj = fixture.target.AsyncLLM()
    obj.output_handler = handler
    obj.renderer = N(shutdown=lambda: fixture.events.append('renderer'))
    resources = fixture.modules['vllm.v1.engine.core_client'].BackgroundResources()
    resources.events = fixture.events
    resources.error = error
    processor = fixture.modules['vllm.v1.engine.output_processor'].OutputProcessor()
    processor.request_states = {}
    obj.output_processor = processor
    def engine_shutdown(timeout=None):
        fixture.events.append(('engine', timeout))
        resources()
    obj.engine_core = N(shutdown=engine_shutdown, resources=resources)
    return obj


def test_transaction_idempotence_rollback_and_retained_wrapper(source_fixture):
    f = source_fixture
    original = f.target.AsyncLLM.shutdown
    resources_cls = f.modules['vllm.v1.engine.core_client'].BackgroundResources
    resources_original = resources_cls.__call__
    with transaction.runtime_hook('test.async-shutdown.transaction') as tx:
        assert patch.patch_async_shutdown(f.target)
        wrapper = f.target.AsyncLLM.shutdown
        resource_wrapper = resources_cls.__call__
        assert not patch.patch_async_shutdown(f.target)
        obj = instance(f)
        assert obj.shutdown(4) is None
        assert f.events == ['metrics', 'renderer', ('engine', 4), 'transport']
        tx.rollback()
        assert f.target.AsyncLLM.shutdown is original
        assert not hasattr(f.target, patch._MARKER)
        with pytest.raises(RuntimeError, match='transaction owner'):
            wrapper(obj)
        assert resources_cls.__call__ is resources_original
        with pytest.raises(RuntimeError, match='transaction owner'):
            resource_wrapper(obj.engine_core.resources)
        assert patch._SHUTDOWN_SCOPE.get() is None
    with transaction.runtime_hook('test.async-shutdown.reinstall') as tx:
        assert patch.patch_async_shutdown(f.target)
        tx.rollback()
    assert f.target.AsyncLLM.shutdown is original
    assert not hasattr(f.target, patch._MARKER)


def test_same_loop_cancel_repeated_shutdown_and_timeout(source_fixture):
    f = source_fixture
    async def run():
        task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        obj = instance(f, task)
        with transaction.runtime_hook('test.async-shutdown.same-loop') as tx:
            assert patch.patch_async_shutdown(f.target)
            obj.shutdown(timeout=3.5)
            await asyncio.gather(task, return_exceptions=True)
            assert task.cancelled()
            obj.shutdown(timeout=0)
            assert f.events == ['metrics', 'renderer', ('engine', 3.5), 'transport',
                                'metrics', 'renderer', ('engine', 0), 'transport']
            tx.rollback()
    asyncio.run(run())


@pytest.mark.parametrize('cleanup_error', [False, True])
def test_cross_thread_cancel_error_preserved_and_cleanup_error_wins(source_fixture, monkeypatch, cleanup_error):
    f = source_fixture
    async def run():
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        real = loop.call_soon_threadsafe
        cancel_error = ValueError('first cancellation submission failed')
        cleanup = RuntimeError('original transport cleanup failed') if cleanup_error else None
        submitted = []
        def submit(callback, *args, **kwargs):
            if getattr(callback, '__name__', None) == 'cancel_if_drained':
                submitted.append(callback)
                if len(submitted) == 1:
                    raise cancel_error
            return real(callback, *args, **kwargs)
        monkeypatch.setattr(loop, 'call_soon_threadsafe', submit)
        obj = instance(f, task, cleanup)
        with transaction.runtime_hook('test.async-shutdown.cancel-error') as tx:
            patch.patch_async_shutdown(f.target)
            with pytest.raises(type(cleanup or cancel_error)) as caught:
                await asyncio.to_thread(obj.shutdown, 9)
            assert caught.value is (cleanup or cancel_error)
            if cleanup:
                assert caught.value.__context__ is cancel_error
            assert f.events == ['metrics', 'renderer', ('engine', 9), 'transport']
            tx.rollback()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


def test_pending_closed_loop_is_rejected_but_original_cleanup_runs(source_fixture):
    f = source_fixture
    loop = asyncio.new_event_loop()
    coro = asyncio.Event().wait()
    task = loop.create_task(coro)
    loop.close()
    try:
        with transaction.runtime_hook('test.async-shutdown.closed-loop') as tx:
            patch.patch_async_shutdown(f.target)
            with pytest.raises(RuntimeError, match='loop is closed'):
                instance(f, task).shutdown(11)
            assert f.events == ['metrics', 'renderer', ('engine', 11), 'transport']
            tx.rollback()
    finally:
        coro.close()
        task._log_destroy_pending = False  # Explicit unusable-loop fixture only.


@pytest.mark.parametrize('mutation', ['source', 'record', 'module_owner', 'loaded_code',
    'helper', 'distribution_version', 'module_version', 'defaults', 'marker',
    'outside_root', 'foreign_code_filename'])
def test_source_version_code_and_owner_rejection(source_fixture, monkeypatch, mutation):
    f = source_fixture
    target = f.target
    if mutation == 'source':
        Path(target.__file__).write_text(Path(target.__file__).read_text() + '\n# changed\n')
    elif mutation == 'record':
        (f.info / 'RECORD').write_text('')
    elif mutation == 'module_owner':
        monkeypatch.setitem(sys.modules, patch.TARGET_MODULE, ModuleType(patch.TARGET_MODULE))
    elif mutation == 'loaded_code':
        monkeypatch.setattr(target.AsyncLLM, 'shutdown', lambda self, timeout=None: None)
    elif mutation == 'helper':
        monkeypatch.setattr(target, 'cancel_task_threadsafe', lambda task: None)
    elif mutation == 'distribution_version':
        (f.info / 'METADATA').write_text('Name: vllm\nVersion: 0.29.1\n')
    elif mutation == 'module_version':
        f.upstream.__version__ = '0.29.0+cpu'
    elif mutation == 'defaults':
        target.AsyncLLM.shutdown.__defaults__ = (1,)
    elif mutation == 'outside_root':
        path = Path(target.__file__)
        escaped = f.info.parent.parent / (f.info.parent.name + '-outside.py')
        escaped.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(escaped)
    elif mutation == 'foreign_code_filename':
        path = f.info.parent / 'foreign.py'
        path.write_bytes(Path(target.__file__).read_bytes())
        fn = target.AsyncLLM.shutdown
        fn.__code__ = fn.__code__.replace(co_filename=str(path))
    elif mutation == 'marker':
        monkeypatch.setattr(target, patch._MARKER, (1, 2, 3), raising=False)
    original = target.AsyncLLM.shutdown
    with transaction.runtime_hook('test.async-shutdown.reject') as tx:
        with pytest.raises(RuntimeError):
            patch.patch_async_shutdown(target)
        assert target.AsyncLLM.shutdown is original
        tx.rollback()


def test_post_install_source_change_is_rejected(source_fixture):
    f = source_fixture
    with transaction.runtime_hook('test.async-shutdown.changed-after-install') as tx:
        patch.patch_async_shutdown(f.target)
        path = Path(f.target.__file__)
        path.write_text(path.read_text() + '# modified after install\n')
        with pytest.raises(RuntimeError, match='source changed'):
            instance(f).shutdown()
        tx.rollback()


@pytest.mark.parametrize('backend,profile,spawn,expected', [
    ('cuda', 'JITTOR_VLLM_ACL_HTTP', True, False),
    ('cpu', 'JITTOR_VLLM_ACL_HTTP', True, False),
    ('acl', 'JITTOR_VLLM_ACL_HTTP', True, True),
    ('acl', 'JITTOR_VLLM_ACL_HTTP', False, False),
    ('cpu', 'JITTOR_VLLM_CPU_POOLING_ENGINE', True, True),
    ('cpu', 'JITTOR_VLLM_CPU_CAUSAL_ENGINE', True, True),
    ('cpu', None, True, False),
])
def test_explicit_profile_selection(monkeypatch, backend, profile, spawn, expected):
    for key in ('JITTOR_VLLM_ACL_HTTP', 'JITTOR_VLLM_CPU_POOLING_ENGINE',
                'JITTOR_VLLM_CPU_CAUSAL_ENGINE', 'JITTOR_VLLM_ACL_JINA_V3',
                'JITTOR_VLLM_CPU_UNQUANTIZED_GEMM'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('JT_BACKEND', backend)
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM', backend)
    monkeypatch.setenv('VLLM_WORKER_MULTIPROC_METHOD', 'spawn' if spawn else 'fork')
    if profile:
        monkeypatch.setenv(profile, '1')
    if profile == 'JITTOR_VLLM_CPU_POOLING_ENGINE':
        monkeypatch.setenv('JITTOR_VLLM_ACL_JINA_V3', '1')
    if profile == 'JITTOR_VLLM_CPU_CAUSAL_ENGINE':
        monkeypatch.setenv('JITTOR_VLLM_CPU_UNQUANTIZED_GEMM', '1')
    assert patch.selected() is expected
    if not expected:
        assert patch.patch_async_shutdown(N()) is False


def test_public_after_import_install_repeat_and_rollback(source_fixture, monkeypatch):
    from jittor.compat import module_patcher
    f = source_fixture
    original = f.target.AsyncLLM.shutdown
    before_registry = module_patcher.registered_module_patches()
    before_finders = tuple(sys.meta_path)
    class EntryPoint:
        name = 'test_async_shutdown_only'
        value = 'jittor_vllm.async_shutdown:PATCHES'
        def load(self):
            return patch.PATCHES
    monkeypatch.setattr(module_patcher, '_entry_points', lambda group: [EntryPoint()])
    tx = transaction.InstallTransaction('async-shutdown-public-after-import')
    tx.acquire()
    try:
        for expected_status in ('patched', 'unchanged'):
            report = module_patcher.install_module_patches(
                transaction=tx, expected_entry_points=('test_async_shutdown_only',))
            assert report.ok, report
            assert any(r.kind == 'module' and r.name == patch.TARGET_MODULE
                       and r.status == expected_status for r in report.results)
        retained = f.target.AsyncLLM.shutdown
        instance(f).shutdown(timeout=1)
        tx.rollback()
        assert f.target.AsyncLLM.shutdown is original
        assert not hasattr(f.target, patch._MARKER)
        assert module_patcher.registered_module_patches() == before_registry
        assert tuple(sys.meta_path) == before_finders
        with pytest.raises(RuntimeError, match='transaction owner'):
            retained(instance(f))
    finally:
        tx.release()


def test_wrong_handler_type_still_runs_original_cleanup(source_fixture):
    f = source_fixture
    class ForeignTask:
        def done(self):
            return True
    with transaction.runtime_hook('test.async-shutdown.foreign-task') as tx:
        patch.patch_async_shutdown(f.target)
        with pytest.raises(RuntimeError, match='not an original Task'):
            instance(f, ForeignTask()).shutdown(2)
        assert f.events == ['metrics', 'renderer', ('engine', 2), 'transport']
        tx.rollback()


def test_deselected_after_install_delegates_original(source_fixture, monkeypatch):
    f = source_fixture
    with transaction.runtime_hook('test.async-shutdown.deselected') as tx:
        patch.patch_async_shutdown(f.target)
        monkeypatch.setenv('JT_BACKEND', 'cuda')
        monkeypatch.setenv('JITTOR_VLLM_PLATFORM', 'cuda')
        instance(f).shutdown(7)
        assert f.events == ['metrics', 'renderer', ('engine', 7), 'transport']
        tx.rollback()


def test_scope_survives_manager_drain_and_is_cleared_on_engine_error(source_fixture):
    f = source_fixture
    async def run():
        task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        obj = instance(f, task)
        obj.output_processor.request_states['pending'] = object()
        failure = ValueError('manager drain failed')
        def engine_shutdown(timeout=None):
            assert not task.cancelling(), 'consumption must stay live during engine drain'
            assert patch._SHUTDOWN_SCOPE.get()[0] is obj.engine_core.resources
            raise failure
        obj.engine_core.shutdown = engine_shutdown
        with transaction.runtime_hook('test.async-shutdown.manager-error') as tx:
            patch.patch_async_shutdown(f.target)
            with pytest.raises(ValueError) as caught:
                obj.shutdown(5)
            assert caught.value is failure
            assert not task.cancelling()
            assert patch._SHUTDOWN_SCOPE.get() is None
            tx.rollback()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


def test_pending_check_runs_on_consuming_loop_and_skips_early_cancel(source_fixture, monkeypatch):
    f = source_fixture
    async def run():
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        obj = instance(f, task)
        obj.output_processor.request_states['pending'] = object()
        callbacks = []
        real = loop.call_soon_threadsafe
        def submit(callback, *args, **kwargs):
            if getattr(callback, '__name__', None) == 'cancel_if_drained':
                callbacks.append(callback)
            return real(callback, *args, **kwargs)
        monkeypatch.setattr(loop, 'call_soon_threadsafe', submit)
        # Resource boundary only, with a real scope installed as original shutdown
        # would do. Do not invoke upstream's later cancellation in this assertion.
        providers = (f.modules['vllm.utils.async_utils'].cancel_task_threadsafe,
            f.modules['vllm.utils.async_utils'].run_in_loop,
            type(obj.output_processor), type(obj.output_processor).get_num_unfinished_requests)
        with transaction.runtime_hook('test.async-shutdown.pending') as tx:
            patch.patch_async_shutdown(f.target)
            def cleanup():
                token = patch._SHUTDOWN_SCOPE.set((obj.engine_core.resources, task,
                                                  obj.output_processor, providers))
                try:
                    obj.engine_core.resources()
                finally:
                    patch._SHUTDOWN_SCOPE.reset(token)
            await asyncio.to_thread(cleanup)
            assert len(callbacks) == 1 and not task.cancelling()
            assert f.events == ['transport']
            tx.rollback()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


def test_queued_boundary_callback_does_not_outlive_public_rollback(source_fixture):
    f = source_fixture
    loop = asyncio.new_event_loop()
    task = loop.create_task(asyncio.Event().wait())
    obj = instance(f, task)
    providers = (f.modules['vllm.utils.async_utils'].cancel_task_threadsafe,
        f.modules['vllm.utils.async_utils'].run_in_loop,
        type(obj.output_processor), type(obj.output_processor).get_num_unfinished_requests)
    try:
        with transaction.runtime_hook('test.async-shutdown.queued-rollback') as tx:
            patch.patch_async_shutdown(f.target)
            token = patch._SHUTDOWN_SCOPE.set((obj.engine_core.resources, task,
                                              obj.output_processor, providers))
            try:
                obj.engine_core.resources()
            finally:
                patch._SHUTDOWN_SCOPE.reset(token)
            tx.rollback()
        loop.run_until_complete(asyncio.sleep(0))
        assert not task.cancelling()
        assert patch._SHUTDOWN_SCOPE.get() is None
    finally:
        task.cancel()
        loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
        loop.close()


def test_overlapping_shutdown_threads_keep_resource_scope_separate(source_fixture):
    import threading
    f = source_fixture
    async def run():
        tasks = [asyncio.create_task(asyncio.Event().wait()) for _ in range(2)]
        await asyncio.sleep(0)
        objects = [instance(f, task) for task in tasks]
        barrier = threading.Barrier(2)
        for obj, task in zip(objects, tasks):
            original = obj.engine_core.shutdown
            def engine_shutdown(timeout=None, obj=obj, task=task, original=original):
                assert patch._SHUTDOWN_SCOPE.get()[0] is obj.engine_core.resources
                assert not task.cancelling()
                barrier.wait(timeout=2)
                assert patch._SHUTDOWN_SCOPE.get()[0] is obj.engine_core.resources
                original(timeout=timeout)
            obj.engine_core.shutdown = engine_shutdown
        with transaction.runtime_hook('test.async-shutdown.overlapping') as tx:
            patch.patch_async_shutdown(f.target)
            await asyncio.gather(*(asyncio.to_thread(obj.shutdown, 6) for obj in objects))
            await asyncio.gather(*tasks, return_exceptions=True)
            assert all(task.cancelled() for task in tasks)
            assert patch._SHUTDOWN_SCOPE.get() is None
            tx.rollback()
    asyncio.run(run())
