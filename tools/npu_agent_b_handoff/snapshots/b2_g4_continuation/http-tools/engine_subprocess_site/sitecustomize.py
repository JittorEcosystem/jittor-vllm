"""Observe the original registry child through the official shim's chained hook.

No Framework import, registry replacement, backend registration or initialization.
The original official sitecustomize remains first after shim activation.
"""
import atexit
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def canonical_state(value):
    """Snapshot every field and exact builtin type without losing tuple identity."""
    kind = type(value)
    if kind is dict:
        assert all(type(key) is str for key in value), 'state keys must be strings'
        return ['dict', [[key, canonical_state(value[key])] for key in sorted(value)]]
    if kind in (list, tuple):
        return [kind.__name__, [canonical_state(item) for item in value]]
    if kind is float:
        assert math.isfinite(value), 'nonfinite actual state value'
        return ['float', value.hex()]
    assert kind in (str, bool, int, type(None)), 'unsupported actual state type: ' + kind.__name__
    return [kind.__name__, value]


def state_differences(before, after, path='$'):
    if before == after:
        return []
    if before is None or after is None or before[0] != after[0] or before[0] not in ('dict', 'list', 'tuple'):
        return [dict(path=path, before=before, after=after)]
    if before[0] == 'dict':
        left, right = dict(before[1]), dict(after[1])
        return [item for key in sorted(set(left) | set(right))
                for item in state_differences(left.get(key), right.get(key), path + '/' + key.replace('~', '~0').replace('/', '~1'))]
    return [item for index in range(max(len(before[1]), len(after[1])))
            for item in state_differences(before[1][index] if index < len(before[1]) else None,
                                          after[1][index] if index < len(after[1]) else None, path + '/' + str(index))]


def select_target(config):
    target = config['installed_product_target']
    assert target in sys.path, 'independent target missing from inherited child path'
    # Official shim child paths precede inherited PYTHONPATH. Keep its startup first,
    # but place the isolated Adapter before the older Adapter in native Rsite.
    framework_site = str(Path(config['framework_directory']).parent)
    if target == framework_site:
        assert target in sys.path, 'normal co-located Framework/Adapter site missing'
        return  # Normal installation: package_identity still checks distribution and every payload.
    prior = [p for p in sys.path if p != target]
    assert framework_site in prior, 'native Framework site missing'
    index = prior.index(framework_site)
    sys.path[:] = prior[:index] + [target] + prior[index:]


def package_identity(config):
    # A normal lazy import, resolved by inherited PYTHONPATH rather than sys.path edits.
    import jittor_vllm
    package = Path(jittor_vllm.__file__).resolve().parent
    assert str(package) == config['installed_product_directory'], 'registry product origin'
    assert list(jittor_vllm.__path__) == [str(package)], 'registry namespace'
    dist = importlib.metadata.distribution('jittor-vllm')
    assert str(Path(dist.locate_file('')).resolve()) == config['installed_product_target'], 'registry distribution origin'
    for relative, expected in config['product_payload'].items():
        assert sha(package / relative) == expected, relative
    return dict(package_directory=str(package), distribution_root=str(Path(dist.locate_file('')).resolve()),
                payload_files=len(config['product_payload']))


def read_loaded_native():
    # Read only already-loaded objects; never import/load Jittor for observation.
    jt = sys.modules.get('jittor')
    if jt is None or getattr(jt, 'core', None) is None:
        return dict(Core_loaded=False)
    core = jt.core
    return dict(Core_loaded=True, core_file=core.__file__, core_sha256=sha(core.__file__),
                framework_file=jt.__file__, cache_path=jt.compiler.cache_path,
                fallback_final=int(core.backend_fallback_count()),
                source_current=bool(jt.compiler.core_build_is_current()), backend=jt.compiler.build_config.backend)


def validate_loaded_native(result, config):
    if not result['Core_loaded']:
        return
    assert Path(result['core_file']).resolve() == Path(config['core_file']).resolve()
    assert result['core_sha256'] == config['core_sha256']
    assert Path(result['framework_file']).resolve().parent == Path(config['framework_directory']).resolve()
    assert result['source_current'] and result['backend'] == 'acl'
    assert result['fallback_final'] == 0


def loaded_native(config):
    result = read_loaded_native()
    validate_loaded_native(result, config)
    return result


def persist_native_before_final(output, identity, events):
    # Observation only. Persist actual values before lifecycle/Core assertions;
    # this file never grants product or native acceptance.
    native = read_loaded_native()
    write(output / ('engine-spawn-%s.pre-final-native.json' % identity['pid']),
          dict(identity=identity, events=dict(events), status='ACTUAL_NATIVE_OBSERVATION_ONLY_NOT_FINAL_PASS', native=native))
    return native


def require_registry_engine_flags(config, environ):
    # Explicit workflow separation keeps the original 9d21 Tensorizer flags;
    # the unrelated Support11 pooling contract remains exact.
    profile = config.get('support68_step_trace_profile')
    if profile is not None or config.get('support3_original_clients') or config.get('support4_original_batch_chat') or config.get('support18_original_api'):
        assert profile in (None, 'SUPPORT68_TWO_NATURAL_SYNC_WINDOWS_MODE1_V1')
        expected = ('1', '1', '0', '1')
    else:
        expected = ('0', '1', '1', '0')
    keys = ('JITTOR_VLLM_ACL_BASIC_ENGINE', 'JITTOR_VLLM_ACL_GREEDY_ENGINE',
            'JITTOR_VLLM_ACL_POOLING_ENGINE', 'JITTOR_VLLM_ACL_TENSORIZER')
    assert tuple(environ[key] for key in keys) == expected, 'registry workflow flags changed'
    assert tuple(config['environment'][key] for key in keys) == expected


def observe(config):
    if config.get('registry_expected_count') != 1:
        write(Path(config['output']) / ('registry-%s.startup-refused.json' % os.getpid()),
              dict(pid=os.getpid(), error='Unapproved cold registry child refused before Framework'))
        os._exit(74)  # sitecustomize suppresses ordinary exceptions.
    output = Path(config['output'])
    receipt = dict(pid=os.getpid(), ppid=os.getppid(), python=sys.executable,
                   orig_argv=sys.orig_argv, PYTHONPATH=os.environ.get('PYTHONPATH'), TMPDIR=os.environ.get('TMPDIR'), KEEP_TMPDIR=os.environ.get('JITTOR_TORCH_KEEP_TMPDIR'),
                   VLLM_WORKER_MULTIPROC_METHOD=os.environ.get('VLLM_WORKER_MULTIPROC_METHOD'),
                   BASIC_ENGINE=os.environ.get('JITTOR_VLLM_ACL_BASIC_ENGINE'),GREEDY_ENGINE=os.environ.get('JITTOR_VLLM_ACL_GREEDY_ENGINE'),HF_HUB_CACHE=os.environ.get('HF_HUB_CACHE'))
    try:
        assert os.environ['JITTOR_TORCH_KEEP_TMPDIR'] == '1', 'official registry KEEP_TMPDIR'
        assert os.environ['TMPDIR'] == config['temporary_output_policy']['root'], 'registry TMPDIR identity'
        require_registry_engine_flags(config, os.environ)
        assert os.environ['HF_HUB_CACHE']==config['environment']['HF_HUB_CACHE']
        for key in config['shared_runtime_environment_keys']:
            assert os.environ.get(key) == config['environment'].get(key), 'child environment: ' + key
        select_target(config)
        receipt.update(package_identity(config), status='PASS_INSTALLED_LAZY_SOURCE')
        assert not any(x in sys.modules for x in ('jittor', 'torch', 'vllm', 'jittor_core'))
        receipt['framework_modules_at_hook'] = []
        write(output / ('registry-%s.startup.json' % os.getpid()), receipt)
    except BaseException as error:
        receipt.update(status='FAIL_SOURCE', error=repr(error))
        write(output / ('registry-%s.startup.json' % os.getpid()), receipt)
        # Python suppresses sitecustomize exceptions; a wrong source must really stop.
        os._exit(74)

    def final():
        result = dict(pid=os.getpid(), ppid=os.getppid(), status='PASS_ACTUAL_REGISTRY_RECEIPT')
        try:
            result.update(package_identity(config))
            result['loaded_product_modules'] = {
                n: str(Path(m.__file__).resolve()) for n, m in list(sys.modules.items())
                if n == 'jittor_vllm' or n.startswith('jittor_vllm.')}
            assert all(Path(p).is_relative_to(Path(config['installed_product_directory']))
                       for p in result['loaded_product_modules'].values())
            result['native'] = loaded_native(config)
        except BaseException as error:
            result.update(status='FAIL_ACTUAL_REGISTRY_RECEIPT', error=repr(error))
        write(output / ('registry-%s.final.json' % os.getpid()), result)
    atexit.register(final)


# This is the unchanged upstream registry command, not every Python subprocess.
if len(sys.orig_argv) >= 3 and sys.orig_argv[-2:] == ['-m', 'vllm.model_executor.models.registry']:
    path = os.environ.get('B2_ENGINE_SOURCE_CONFIG')
    if path:
        observe(json.loads(Path(path).read_text()))


# Additional observation is confined to the exact stdlib spawn command used by the
# actual original EngineCore. It never activates/imports a tensor runtime.
def counter_clock_domain():
    import time
    perf = vars(time.get_clock_info('perf_counter'))
    mono = vars(time.get_clock_info('monotonic'))
    assert perf['implementation'] == mono['implementation'] == 'clock_gettime(CLOCK_MONOTONIC)'
    assert all(info['monotonic'] is True and info['adjustable'] is False and info['resolution'] > 0
               for info in (perf, mono))
    return dict(host=os.uname().nodename, boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                pid_namespace=os.readlink('/proc/self/ns/pid'),
                perf_counter=perf, monotonic=mono,
                scope='Actual process clock metadata; equal Linux CLOCK_MONOTONIC domains only')


def load_core_current_counter_module(config):
    # Pure source admission before any lifecycle lease, Framework or Core.
    import importlib.util as _counter_import
    assert str(Path(__file__).resolve()) == config['http_receiver_hook']['path']
    assert sha(__file__) == config['http_receiver_hook']['sha256'], 'counter Engine hook source identity'
    counter_clock_domain()
    _counter_config = config['core_current_passive_counter']
    assert set(_counter_config) == {'observer_sha256', 'source_path', 'source_sha256'}
    _counter_source = Path(config['framework_directory'])/'build/compiler.py'
    assert Path(_counter_config['source_path']).resolve(strict=True) == _counter_source.resolve(strict=True)
    assert sha(_counter_source) == _counter_config['source_sha256'], 'counter compiler source identity'
    _counter_path = Path(__file__).resolve().parent/'core_current_passive_counter.py'
    assert sha(_counter_path) == _counter_config['observer_sha256'], 'counter observer source identity'
    _counter_spec = _counter_import.spec_from_file_location('bound_core_current_counter', _counter_path)
    counter_module = _counter_import.module_from_spec(_counter_spec)
    _counter_spec.loader.exec_module(counter_module)
    return counter_module


def observe_engine_spawn(config):
    # Timing source admission must fail before even connecting a lifecycle
    # lease. This is pure file/code inspection, never an Engine simulation.
    counter_module = None
    if config.get('core_current_passive_counter'):
        counter_module = load_core_current_counter_module(config)
        _counter_config = config['core_current_passive_counter']
    timing_module = None
    if config.get('group4_passive_timing'):
        assert str(Path(__file__).resolve()) == config['http_receiver_hook']['path'], 'actual timing Engine hook path'
        assert sha(__file__) == config['http_receiver_hook']['sha256'], 'actual timing Engine hook source changed'
        import importlib.util as _timing_import
        helper = Path(__file__).resolve().parent.parent/'group4_passive_timing.py'
        spec = _timing_import.spec_from_file_location('bound_group4_passive_timing', helper)
        timing_module = _timing_import.module_from_spec(spec); spec.loader.exec_module(timing_module)
        timing_module.verify(config)
    # The caller has authenticated CPython spawn command grammar. Hold the
    # exact API lease before any Framework/Core import, not just at shutdown.
    import importlib.util as _lease_import
    _lease_path = Path(__file__).resolve().parent.parent/'process_lease_lifecycle.py'
    _lease_spec = _lease_import.spec_from_file_location('bound_engine_lifetime', _lease_path)
    _lease_module = _lease_import.module_from_spec(_lease_spec); _lease_spec.loader.exec_module(_lease_module)
    global _actual_engine_lifetime_lease
    _actual_engine_lifetime_lease = _lease_module.connect_engine_from_config(config)
    import multiprocessing.process
    from types import CodeType
    contract = config['http_process_contract']
    output = Path(config['output'])
    identity = dict(pid=os.getpid(), ppid=os.getppid(), uid=os.getuid(),
                    start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
                    orig_argv=list(sys.orig_argv), python=sys.executable)
    native_observer = None
    step_observer = None
    passive_timing = None
    core_current_timing = None
    core_current_clock_domain = None
    if config.get('support68_step_trace_profile'):
        import importlib.util
        helper = Path(__file__).resolve().parent.parent/'support68_step_trace.py'
        spec = importlib.util.spec_from_file_location('bound_support68_step_trace', helper)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        step_observer = module.NaturalStepObservation(config)
    if config.get('expected_response_model') == 'jinaai/jina-embeddings-v3' or config.get('native_submission_profile') == 'qwen3_pooling_original_http':
        import importlib.util
        helper = Path(__file__).resolve().parent.parent/'jina_native_launch_observation.py'
        spec = importlib.util.spec_from_file_location('bound_jina_native_launch',helper)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        native_observer = module.NativeLaunchObservation(config)
    events = dict(bootstrap_calls=0, bootstrap_returns=0, process_returns=0)
    actual_state = None
    actual_state_canonical = None
    registered = False
    previous = sys.getprofile()
    assert previous is None, 'unexpected existing EngineCore profile'
    assert config['workflow_kind'] == 'http'
    assert os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] == '1'
    assert os.environ['VLLM_WORKER_MULTIPROC_METHOD'] == 'spawn'
    for key in config['shared_runtime_environment_keys']:
        assert os.environ.get(key) == config['environment'].get(key), 'EngineCore environment: ' + key
    assert Path(sys.executable).resolve() == Path(config['worker_command'][0]).resolve()
    select_target(config)
    identity.update(package_identity(config))
    assert not any(n in sys.modules for n in ('jittor', 'torch', 'vllm', 'jittor_core'))
    for row in contract['lifecycle_sources']:
        assert sha(row['path']) == row['sha256'], 'lifecycle source changed'
    bootstrap_path = Path(contract['acl_async_source'])
    bootstrap_filename = str(bootstrap_path)
    module_code = compile(bootstrap_path.read_bytes(), bootstrap_filename, 'exec', dont_inherit=True)
    expected_bootstrap = next(code for code in module_code.co_consts if isinstance(code, CodeType) and code.co_name == 'bootstrap')
    actual_process_bootstrap = multiprocessing.process.BaseProcess._bootstrap.__code__
    assert str(Path(actual_process_bootstrap.co_filename).resolve()) == contract['stdlib_process_source']
    write(output / ('engine-spawn-%s.startup.json' % os.getpid()), identity)

    def refuse(error):
        path = output / ('engine-spawn-%s.identity-error.json' % os.getpid())
        if not path.exists():
            write(path, dict(identity=identity, events=events, error_type=type(error).__name__, error=str(error)))
        raise error

    def counter_failure(stage, error):
        # Diagnostic failures cannot suppress original product/safety exceptions.
        # No Tensor inspection, callable invocation or additional source-current call.
        row = dict(stage=stage, error_type=type(error).__name__, error=str(error)[:512],
                   status='COUNTER_OBSERVATION_INCOMPLETE_NOT_PRODUCT_FAILURE',
                   identity=identity, product_control_flow_unchanged=True)
        try:
            write(output / ('engine-spawn-%s.core-current-%s-error.json' % (os.getpid(), stage)), row)
        except Exception as save_error:
            print(json.dumps(dict(core_current_counter_error=row,
                evidence_write_error_type=type(save_error).__name__)), file=sys.stderr, flush=True)

    def finish():
        receipt = dict(identity=identity, events=dict(events), status='FAIL_ENGINE_FINAL', bootstrap_state=actual_state)
        try:
            receipt['native'] = persist_native_before_final(output, identity, events)
            if step_observer is not None:
                receipt['support68_step_trace'] = step_observer.finish()
            state_module = sys.modules['jittor_vllm.worker']
            live_state = state_module._STATE
            receipt['state'] = json.loads(json.dumps(live_state))
            receipt['bootstrap_state_canonical'] = actual_state_canonical
            receipt['observed_state_canonical'] = canonical_state(live_state)
            receipt['state_differences'] = state_differences(actual_state_canonical, receipt['observed_state_canonical'])
            # This durable observation must exist even when a following assertion
            # rejects lifecycle, Core or state. Never substitute the old snapshot.
            write(output / ('engine-spawn-%s.pre-final-state.json' % os.getpid()), receipt)
            if native_observer is not None:
                receipt['jina_native_submission'] = native_observer.finish()
            assert registered and events == dict(bootstrap_calls=1, bootstrap_returns=1, process_returns=1, process_exit_code=0)
            validate_loaded_native(receipt['native'], config)
            assert receipt['native']['Core_loaded'] is True, 'actual EngineCore never loaded Core'
            assert receipt['observed_state_canonical'] == actual_state_canonical, 'EngineCore actual typed state changed before final observation'
            receipt.update(status='PASS_ACTUAL_ENGINE_FINAL')
        except BaseException as error:
            receipt.update(error_type=type(error).__name__, error=str(error))
        write(output / ('engine-spawn-%s.final.json' % os.getpid()), receipt)
        if core_current_timing is not None:
            try:
                counter_snapshot = core_current_timing.snapshot()
                counter_snapshot['clock_domain'] = core_current_clock_domain
                write(output / ('engine-spawn-%s.core-current-timing.json' % os.getpid()), counter_snapshot)
            except Exception as counter_error:
                counter_failure('snapshot', counter_error)
        if passive_timing is not None:
            passive_timing.finish()

    def profile(frame, event, argument):
        nonlocal actual_state, actual_state_canonical, registered, core_current_timing, core_current_clock_domain
        if native_observer is not None:
            native_observer.profile(frame,event,argument)
        if step_observer is not None:
            step_observer.profile(frame,event,argument)
        if event not in ('call', 'return'):
            return
        code = frame.f_code
        if core_current_timing is not None and code is core_current_timing.code:
            core_current_timing.profile(frame, event, argument)
        try:
            if code.co_filename == bootstrap_filename and code.co_name == 'bootstrap':
                assert code == expected_bootstrap, 'foreign actual bootstrap code'
                module = sys.modules['jittor_vllm.acl_async']
                assert module.bootstrap.__code__ is code, 'foreign bootstrap owner'
                assert Path(module.__file__).resolve() == bootstrap_path
                if event == 'call':
                    events['bootstrap_calls'] += 1
                    assert events['bootstrap_calls'] == 1, 'repeated EngineCore initialization'
                else:
                    events['bootstrap_returns'] += 1
                    state = sys.modules['jittor_vllm.worker']._STATE
                    snapshot = canonical_state(state)
                    raw = dict(identity=identity, events=dict(events), actual_state=state, state_canonical=snapshot)
                    write(output / ('engine-spawn-%s.bootstrap.json' % os.getpid()), raw)
                    assert events['bootstrap_returns'] == 1 and not registered
                    assert type(state) is dict and state['pid'] == identity['pid'] and state['uid'] == identity['uid']
                    assert state['start_ticks'] == identity['start_ticks'] and state['parent_pid'] == identity['ppid']
                    assert state['session'] == os.environ[module.SESSION]
                    assert str(state['parent_pid']) == os.environ[module.PARENT]
                    assert str(state['parent_start_ticks']) == os.environ[module.PARENT_TICKS]
                    assert state['physical_backend'] == 'acl' and state['start_method'] == 'spawn'
                    assert state['fallback_baseline'] == 0
                    assert loaded_native(config)['Core_loaded'] is True
                    actual_state = json.loads(json.dumps(state))
                    actual_state_canonical = snapshot
                    registered = True
                    if counter_module is not None:
                        try:
                            core_current_clock_domain = counter_clock_domain()
                            _actual_compiler = sys.modules['jittor'].compiler
                            _actual_function = _actual_compiler.core_build_is_current
                            _actual_code = getattr(_actual_function, '__code__', None)
                            _actual_globals = getattr(_actual_function, '__globals__', None)
                            write(output / ('engine-spawn-%s.core-current-attachment.json' % os.getpid()),
                                  dict(identity=identity, clock_domain=core_current_clock_domain,
                                       actual_compiler_type=type(_actual_compiler).__module__+'.'+type(_actual_compiler).__qualname__,
                                       actual_function_type=type(_actual_function).__module__+'.'+type(_actual_function).__qualname__,
                                       actual_function_id=id(_actual_function), actual_code_id=id(_actual_code),
                                       actual_code_filename=None if _actual_code is None else _actual_code.co_filename,
                                       actual_globals_id=id(_actual_globals),
                                       actual_globals_name=None if not isinstance(_actual_globals, dict) else _actual_globals.get('__name__'),
                                       actual_globals_function_is_same=isinstance(_actual_globals, dict) and _actual_globals.get('core_build_is_current') is _actual_function,
                                       expected_source=dict(_counter_config),
                                       meaning='Actual metadata before counter constructor assertion; no target call or Tensor operation'))
                            core_current_timing = counter_module.CoreCurrentCounter(
                                _actual_function,
                                source_path=_counter_config['source_path'],
                                source_sha256=_counter_config['source_sha256'])
                        except Exception as counter_error:
                            counter_failure('init', counter_error)
                    # Product registered _close_scope inside bootstrap; LIFO observes
                    # actual state/Core before that original scope is closed.
                    atexit.register(finish)
            elif code is actual_process_bootstrap and event == 'return':
                events['process_returns'] += 1
                events['process_exit_code'] = argument
                write(output / ('engine-spawn-%s.original-process-exit.json' % os.getpid()), dict(identity=identity, events=dict(events)))
                assert registered, 'spawn did not execute the bound real EngineCore bootstrap'
                assert events['process_returns'] == 1 and type(argument) is int and argument == 0, 'original EngineCore abnormal exit'
                if core_current_timing is not None:
                    try:
                        core_current_timing.detach()
                    except Exception as counter_error:
                        counter_failure('detach', counter_error)
                sys.setprofile(previous)
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as error:
            refuse(error)
    sys.setprofile(profile)
    if config.get('group4_passive_timing'):
        passive_timing = timing_module.PassiveTiming(config, 'EngineCore', profile).install()


if '--multiprocessing-fork' in sys.orig_argv:
    path = os.environ.get('B2_ENGINE_SOURCE_CONFIG')
    if path:
        config = json.loads(Path(path).read_text())
        if config['workflow_kind'] == 'http':
            # Verify exact command grammar generated by the real CPython source.
            import ast as _ast
            try:
                position = sys.orig_argv.index('-c')
                assert sys.orig_argv[-1] == '--multiprocessing-fork' and len(sys.orig_argv) == position + 3
                tree = _ast.parse(sys.orig_argv[position + 1])
                assert len(tree.body) == 2
                first, second = tree.body
                assert isinstance(first, _ast.ImportFrom) and first.module == 'multiprocessing.spawn'
                assert [(a.name, a.asname) for a in first.names] == [('spawn_main', None)]
                call = second.value
                assert isinstance(second, _ast.Expr) and isinstance(call, _ast.Call)
                assert isinstance(call.func, _ast.Name) and call.func.id == 'spawn_main' and not call.args
                assert {k.arg for k in call.keywords} == {'tracker_fd', 'pipe_handle'}
                assert all(isinstance(k.value, _ast.Constant) and type(k.value.value) is int and k.value.value >= 0 for k in call.keywords)
                observe_engine_spawn(config)
            except BaseException as error:
                output = Path(config['output'])
                destination = output / ('engine-spawn-%s.startup-refused.json' % os.getpid())
                if not destination.exists():
                    write(destination, dict(pid=os.getpid(), error_type=type(error).__name__, error=str(error),
                        framework_modules=[n for n in ('jittor', 'torch', 'vllm', 'jittor_core') if n in sys.modules],
                        lifecycle_lease_connected=globals().get('_actual_engine_lifetime_lease') is not None))
                os._exit(74)  # Python suppresses sitecustomize exceptions.
