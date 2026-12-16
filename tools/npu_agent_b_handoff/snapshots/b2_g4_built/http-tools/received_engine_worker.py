"""Run the unchanged received Engine entry with the installed package selected."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
from passive_comm_sources import PassiveCommunicationSources
from received_engine_environment import require_environment, snapshot, spawn_projection
from physical_device_binding import require_config


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def require_actual_score_hook_before_runtime(c):
    if not (c.get('support12_original_score_api') or c.get('support18_original_api') or c.get('support4_original_batch_chat') or c.get('group4_passive_timing')):
        return None
    hook = Path(c['http_receiver_hook']['path'])
    expected_path = c['installed_product_target'] + os.pathsep + str(hook.parent) + (os.pathsep + str(Path(c['framework_directory']).parent) if c.get('support18_original_api') or c.get('support4_original_batch_chat') or c.get('group4_passive_timing') else '')
    assert os.environ.get('PYTHONPATH') == c['environment']['PYTHONPATH'] == expected_path, 'exact original Score API startup hook PYTHONPATH'
    actual = sys.modules.get('sitecustomize')
    assert actual is not None, 'original child lifecycle hook was not loaded at real Python startup'
    assert Path(actual.__file__).resolve() == hook.resolve(), 'foreign startup sitecustomize source'
    assert sha(actual.__file__) == c['http_receiver_hook']['sha256'], 'startup hook source SHA changed'
    function = actual.observe_engine_spawn
    assert function.__module__ == 'sitecustomize' and function.__qualname__ == 'observe_engine_spawn'
    assert Path(function.__code__.co_filename).resolve() == hook.resolve(), 'foreign Engine observer code source'
    assert not any(x in sys.modules for x in ('jittor', 'torch', 'vllm', 'jittor_core')), 'hook must be active before Runtime'
    assert sys.getprofile() is None, 'normal API preimport must not fabricate an Engine spawn'
    return dict(status='PASS_ACTUAL_PYTHON_STARTUP_HOOK_BEFORE_RUNTIME', source=str(hook), sha256=sha(actual.__file__), module=actual.__name__, observer_code_source=function.__code__.co_filename, actual_PYTHONPATH=os.environ['PYTHONPATH'], Engine_spawn_executed=False, Core_loads=0, NPU_calls=0)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--identity-only', action='store_true')
    p.add_argument('--environment-only', action='store_true')
    args = p.parse_args()
    c = json.loads(args.config.read_text())
    if not args.identity_only and not args.environment_only:
        import importlib.util as _lease_iu
        _lease_root=Path(__file__).resolve().parent.parent
        _lease_s=_lease_iu.spec_from_file_location('http955e_source_lease',_lease_root/'executor_support.py');_lease_m=_lease_iu.module_from_spec(_lease_s);_lease_s.loader.exec_module(_lease_m)
        _lease_m.lease(Path(os.environ['F2B_HOST_RECEIPT_DIR']))
    if c.get('support4_original_batch_chat'):
        from group4_contract import contract
        contract(c)  # Pure source check before package/Framework/Runtime import.
    score_hook = require_actual_score_hook_before_runtime(c)
    require_environment(os.environ)
    require_config(dict(c, environment=os.environ))
    assert os.environ['TMPDIR'] == c['temporary_output_policy']['root'], 'isolated official rendezvous TMPDIR'
    if c.get('support62_fastapi_cli'):
        from group62_fastapi_contract import require_launch
        fastapi_launch=require_launch(c,os.environ)
    else:
        assert os.environ['PYTHONPATH'].split(os.pathsep)[0] == c['installed_product_target'], 'product PYTHONPATH inheritance'
        fastapi_launch=None
    assert os.environ['B2_ENGINE_SOURCE_CONFIG'] == str(args.config), 'child config identity'
    # New Adapter install is isolated; native Framework stays at its Core-qualified path.
    assert 'jittor_vllm' not in sys.modules
    sys.path.insert(0, c['installed_product_target'])
    # Package import is explicitly lazy. No Framework is imported for identity.
    import jittor_vllm
    package = Path(jittor_vllm.__file__).resolve().parent
    assert str(package) == c['installed_product_directory'], 'actual installed product origin'
    assert list(jittor_vllm.__path__) == [str(package)], 'product namespace path'
    dist = importlib.metadata.distribution('jittor-vllm')
    assert Path(dist.locate_file('')).resolve() == package.parent
    for relative, expected in c['product_payload'].items():
        assert sha(package / relative) == expected, relative
    assert not any(x in sys.modules for x in ('jittor', 'torch', 'vllm', 'jittor_core'))
    entry = Path(c['received_entry'])
    assert sha(entry) == c['received_entry_sha256']
    if 'official_entry' in c:
        assert sha(c['official_entry']) == c['official_entry_sha256']
    receipt = dict(python=sys.executable, worker=str(Path(__file__).resolve()),
                   worker_sha256=sha(__file__), received_entry=str(entry),
                   received_entry_sha256=sha(entry), package_directory=str(package),
                   distribution_root=str(dist.locate_file('')), payload_files=len(c['product_payload']),
                   framework_modules=[], Core_loads=0, device_calls=0,
                   launch_environment=dict(environment=snapshot('ACTUAL_WORKER_STARTUP')['environment'],
                                           python=sys.executable))
    if score_hook is not None:receipt['actual_score_api_startup_hook']=score_hook
    if fastapi_launch is not None:receipt['official_fastapi_launch']=fastapi_launch
    assert os.environ['JT_BUILD_NVCC_FLAGS'] == ''
    assert os.environ['JITTOR_NO_BUILD'] == '1'
    assert os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES'] == str(c['physical_device'])
    assert os.environ['ASCEND_RT_VISIBLE_DEVICES'] == str(c['physical_device'])
    if args.environment_only:
        print(json.dumps(spawn_projection()), flush=True)
        return 0
    if args.identity_only:
        print(json.dumps(receipt), flush=True)
        return 0
    output = Path(c['output'])
    if fastapi_launch is not None:
        argv=[os.fsdecode(x) for x in Path('/proc/self/cmdline').read_bytes().split(b'\0') if x]
        assert argv==c['worker_command'],'official CLI must exec the exact declared Python worker'
        write(output/'ACTUAL_OFFICIAL_CLI_EXEC_IDENTITY.json',dict(actual_worker_pid=os.getpid(),actual_worker_argv=argv,declared_official_prefix=c['official_instrument_prefix'],exec_semantics='Official CLI execl retains supervised PID; no additional service launcher process claimed'))
    from process_lease_lifecycle import start_api_lease
    lifetime_lease=start_api_lease(int(os.environ['B2_LIFETIME_LEASE_FD']),c['kernel_lock'],json.loads((args.config.parent/'once-intent.json').read_text())['controller'],output,c['worker_timeout_seconds'])
    write(output / 'ACTUAL_WORKER_IDENTITY.json', receipt)
    write(output / 'ACTUAL_WORKER_ENVIRONMENT.json', snapshot('ACTUAL_ENGINE_WORKER_STARTUP'))
    sys.argv = [str(entry), '--model', c['model_path'], '--execute']
    observer = PassiveCommunicationSources(package.parent,
        dependency_site=Path(c['framework_directory']).parent).start()
    passive_timing = None
    if c.get('group4_passive_timing'):
        from group4_passive_timing import PassiveTiming
        previous = sys.getprofile()
        assert observer.enabled and getattr(previous, '__self__', None) is observer
        assert getattr(previous, '__func__', None) is PassiveCommunicationSources.profile, 'unknown API profile owner'
        passive_timing = PassiveTiming(c, 'API', previous).install()
    error = None
    try:
        # Pre-imported package.__path__ keeps subsequent modules in this venv.
        try:
            runpy.run_path(str(entry), run_name='__main__')
        except SystemExit as exited:
            if exited.code not in (0, None):
                raise
    except BaseException as exc:
        error = dict(type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        write(output / 'FIRST_ERROR.json', error)
        raise
    finally:
        native = dict(Core_loaded=False)
        try:
            for name, module in list(sys.modules.items()):
                if name == 'jittor_vllm' or name.startswith('jittor_vllm.'):
                    location = getattr(module, '__file__', None)
                    assert location and Path(location).resolve().is_relative_to(package), name
            jt = sys.modules.get('jittor')
            if jt is not None and getattr(jt, 'core', None) is not None:
                native = dict(Core_loaded=True, core_file=jt.core.__file__,
                              core_sha256=sha(jt.core.__file__),
                              framework_file=jt.__file__, cache_path=jt.compiler.cache_path,
                              fallback_final=int(jt.core.backend_fallback_count()),
                              source_current=bool(jt.compiler.core_build_is_current()),
                              backend=jt.compiler.build_config.backend)
                assert Path(native['core_file']).resolve() == Path(c['core_file']).resolve()
                assert native['core_sha256'] == c['core_sha256']
                assert Path(jt.__file__).resolve().parent == Path(c['framework_directory']).resolve()
                assert native['source_current'] and native['backend'] == 'acl'
                assert Path(native['cache_path']).resolve() == Path(c['core_file']).resolve().parent
                assert native['fallback_final'] == 0
            if error is None:
                assert native['Core_loaded'], 'Engine never loaded the native Core'
        except BaseException as diagnostic:
            native['identity_error'] = str(diagnostic)
            if error is None:
                raise
        finally:
            try:
                write(output / 'NATIVE_CORE_RECEIPT.json', native)
            finally:
                try:
                    if passive_timing is not None:
                        passive_timing.finish()
                finally:
                    observer.finish(output / 'ACTUAL_COMMUNICATION_SOURCES.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
