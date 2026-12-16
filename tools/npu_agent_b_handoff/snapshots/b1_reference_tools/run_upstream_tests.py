#!/usr/bin/env python3
"""Run unchanged upstream tests with an explicit, verified framework identity."""
import argparse
import hashlib
import inspect
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import time

MODULE_IMPORT_STARTED_NS=time.monotonic_ns()

from upstream_inventory import check, SNAPSHOT
from sampler_evidence import SAMPLER_NODE, SamplerObserver, reports_passed as sampler_reports_passed
from support_batch import NODES as BATCH_NODES, PenaltyObserver, reports_passed as batch_reports_passed
from pooler_batch import NODES as POOLER_NODES, PoolerObserver, PublicDeviceScope, reports_passed as pooler_reports_passed
from basic_batch import NODES as BASIC_NODES, SERIAL_MATH_NODES, SPECS as BASIC_SPECS, BasicObserver, reports_passed as basic_reports_passed

NPU_NODE = ("tests/v1/sample/test_batched_count_greater_than.py::"
            "test_batched_count_greater_than_correctness")
ACL_PLATFORM_SHA256 = '2ceb3cb297bbe473bc11943acb4171d16f10d7cef92f8539466afcca44f5e2f7'
ACL_PLATFORM_CLASS_SHA256 = 'c3d11ed3a0ff18ca2a3a29b79e51aed76bb8d6271b3339bd7e3bc299cbfc1e6a'
ACL_DEVICE_GETTER_MODULE = 'jittor.compat.torch.installers.tensor.method_api'
ACL_DEVICE_GETTER_SHA256 = 'a8edeca926f3121f50b89b834beca8b9c23c843b51ce14bbf37a97d7549b4d57'


def process_identity(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(') ', 1)[1].split()
    return dict(pid=pid, uid=root.stat().st_uid, start_ticks=int(fields[19]))


def device_environment(device, physical_device, environment):
    """Select a single ACL device before importing any framework; no probing."""
    env = environment.copy()
    if device != "npu":
        if physical_device is not None:
            raise ValueError("--physical-device is only valid with --device npu")
        return env
    if physical_device is None or physical_device < 0:
        raise ValueError("npu requires an explicitly admitted --physical-device")
    distributed = [key for key in env if key.startswith(("JT_HCCL_", "JT_NCCL_", "OMPI_", "PMI_"))
                   or key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")]
    if distributed:
        raise ValueError("single-process NPU test refuses distributed environment: " + ",".join(sorted(distributed)))
    required = {"JT_BACKEND": "acl", "JITTOR_VLLM_PLATFORM": "acl",
                "JITTOR_VLLM_ACL_PHYSICAL_DEVICES": str(physical_device),
                "JT_HCCL_LOCAL_RANK": "0",
                "backend_fallback": "error",
                "ASCEND_RT_VISIBLE_DEVICES": str(physical_device),
                "ASCEND_DEVICE_ID": "0"}
    for key, value in required.items():
        if key in env and env[key] != value:
            raise ValueError("conflicting NPU environment: " + key)
        env[key] = value
    return env


def platform_cache_snapshot():
    """Read an already loaded module dictionary; never invoke __getattr__."""
    module = sys.modules.get('vllm.platforms')
    namespace = vars(module) if module else {}
    cached = namespace.get('_current_platform')
    return dict(module_loaded=module is not None,
                cached_object_present=cached is not None,
                cached_class_module=type(cached).__module__ if cached is not None else None,
                cached_class_qualname=type(cached).__qualname__ if cached is not None else None,
                init_trace=namespace.get('_init_trace'))


def platform_identity_snapshot(platform, expected_class):
    """Observe class/data origins without evaluating platform descriptors.

    This evidence never selects, replaces or relaxes a platform. The original
    strict identity/attribute checks below remain authoritative.
    """
    def origin(cls):
        module = sys.modules.get(cls.__module__)
        result = dict(module=cls.__module__, qualname=cls.__qualname__,
                      module_file=vars(module).get('__file__') if module else None)
        try:
            source = inspect.getsourcefile(cls)
            result['class_source_file'] = source
            result['class_source_sha256'] = (
                hashlib.sha256(Path(source).read_bytes()).hexdigest()
                if source and Path(source).is_file() else None)
        except (TypeError, OSError):
            result.update(class_source_file=None, class_source_sha256=None)
        return result
    fields = {}
    missing = object()
    for name, expected in [('device_type', 'cuda'), ('physical_backend', 'acl'),
                           ('dist_backend', 'hccl')]:
        value = inspect.getattr_static(platform, name, missing)
        if value is missing:
            fields[name] = dict(expected=expected, observed=None,
                                observation='MISSING', matches=False)
        elif type(value) in (str, int, float, bool, type(None)):
            fields[name] = dict(expected=expected, observed=value,
                                observation='STATIC_DATA', matches=value == expected)
        else:
            fields[name] = dict(expected=expected, observed=None,
                                observation='DESCRIPTOR_OR_OBJECT_NOT_EVALUATED',
                                value_type=type(value).__qualname__, matches=None)
    module = sys.modules.get('vllm.platforms')
    namespace = vars(module) if module else {}
    return dict(actual_class=origin(type(platform)), expected_class=origin(expected_class),
                exact_class_identity=type(platform) is expected_class, fields=fields,
                resolver_module_file=namespace.get('__file__'),
                cached_object_is_observed=(namespace.get('_current_platform') is platform),
                init_trace=namespace.get('_init_trace'),
                selector_environment={key: os.environ.get(key) for key in
                    ('JT_BACKEND', 'JITTOR_VLLM_PLATFORM', 'VLLM_TARGET_DEVICE', 'VLLM_PLUGINS')},
                observation='read-only static data; no descriptor execution')


def require_npu(torch, jt, record):
    compiler = jt.compiler
    if not (getattr(compiler, "has_acl", False) and
            getattr(getattr(compiler, "build_config", None), "backend", None) == "acl"):
        raise RuntimeError("npu requires an actual ACL build; CPU/CUDA fallback refused")
    if not compiler.core_build_is_current():
        raise RuntimeError('ACL Core is not current for its installed official source')
    capability = jt.capability.accelerator("acl")
    if not capability.enabled or capability.evidence.get('build_backend') != 'acl':
        raise RuntimeError("Jittor ACL capability is not enabled")
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError('Logical CUDA API is not owned by Jittor')
    if not torch.cuda.is_available() or int(jt.core.backend_device_count('acl')) < 1:
        raise RuntimeError('No real ACL device is available')
    from jittor_vllm import acl_platform
    platform_file = Path(acl_platform.__file__).resolve(strict=True)
    if hashlib.sha256(platform_file.read_bytes()).hexdigest() != ACL_PLATFORM_SHA256:
        raise RuntimeError('ACL platform source differs from the fixed candidate')
    from jittor_vllm import _acl_platform
    class_file = Path(_acl_platform.__file__).resolve(strict=True)
    if hashlib.sha256(class_file.read_bytes()).hexdigest() != ACL_PLATFORM_CLASS_SHA256:
        raise RuntimeError('ACL platform class source differs from the fixed candidate')
    if acl_platform.AclPlatform is not _acl_platform.AclPlatform:
        raise RuntimeError('Public ACL class alias differs from its implementation')
    record['platform_cache_before_original_read'] = platform_cache_snapshot()
    from vllm.platforms import current_platform
    record['platform_guard'] = platform_identity_snapshot(current_platform, acl_platform.AclPlatform)
    if (type(current_platform) is not acl_platform.AclPlatform
            or current_platform.device_type != 'cuda'
            or current_platform.physical_backend != 'acl'
            or current_platform.dist_backend != 'hccl'):
        raise RuntimeError('Official platform is not the reviewed logical CUDA / physical ACL implementation')
    current_platform.set_device('cuda:0')
    identity = acl_platform.device_identity(0)
    if (identity['backend'] != 'acl' or identity['api_device_type'] != 'cuda'
            or identity['user_device'] != 0 or not identity['runtime_masked']
            or str(identity['physical_device']) != os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES']):
        raise RuntimeError('Actual SDK mapping differs from the requested physical NPU')
    record["npu_identity"] = dict(build_backend="acl", has_acl=True,
        platform_device=current_platform.device_type, platform_class=type(current_platform).__name__,
        platform_file=str(platform_file), platform_sha256=ACL_PLATFORM_SHA256,
        platform_class_file=str(class_file), platform_class_sha256=ACL_PLATFORM_CLASS_SHA256,
        sdk_mapping=identity, requested_physical_device=os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES'])
    vllm = sys.modules.get('vllm')
    record['vllm_file'] = getattr(vllm, '__file__', None)
    record['vllm_module_version'] = getattr(vllm, '__version__', None)


def npu_tensor_origin_snapshot(tensor):
    """Inspect existing types/property only; never evaluate a Tensor descriptor.

    The pinned compat property, not an arbitrary npu string, establishes the
    label contract. No imports, native loads or platform selection occur here.
    """
    def typename(cls):
        module = sys.modules.get(cls.__module__)
        return dict(module=cls.__module__, qualname=cls.__qualname__,
                    module_file=vars(module).get('__file__') if module else None)
    result = dict(tensor_type=typename(type(tensor)), device_property=None,
                  contract_matches=False, error=None)
    try:
        descriptor = inspect.getattr_static(tensor, 'device')
        owner = next((cls for cls in type(tensor).__mro__
                      if vars(cls).get('device') is descriptor), None)
        row = dict(descriptor_type=typename(type(descriptor)),
                   defining_class=typename(owner) if owner else None,
                   is_property=isinstance(descriptor, property))
        result['device_property'] = row
        if not isinstance(descriptor, property) or not inspect.isfunction(descriptor.fget):
            return result
        getter = descriptor.fget
        row.update(getter_module=getter.__module__, getter_qualname=getter.__qualname__,
                   getter_first_line=getter.__code__.co_firstlineno)
        module = sys.modules.get(ACL_DEVICE_GETTER_MODULE)
        namespace = vars(module) if module else {}
        source = Path(getter.__code__.co_filename).resolve(strict=True)
        row.update(source_file=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   same_loaded_getter=getter is namespace.get('_device'),
                   code_matches_module_file=bool(namespace.get('__file__')) and
                       source == Path(namespace['__file__']).resolve(strict=True))
        result['contract_matches'] = (getter.__module__ == ACL_DEVICE_GETTER_MODULE
            and row['same_loaded_getter'] and row['code_matches_module_file']
            and row['source_sha256'] == ACL_DEVICE_GETTER_SHA256)
    except Exception as error:
        result['error'] = dict(type=type(error).__name__, message=str(error)[:500])
    return result


def npu_placement_snapshot(tensor, observation):
    """Read four metadata fields once; never sync, copy or inspect values.

    Keep acquisition errors for the original short-circuit refusal order.
    Only primitive metadata is serialized, never a Tensor repr or contents.
    """
    values, errors, fields = {}, {}, {}
    for name, getter, expected in (
            ('device', lambda: str(tensor.device), 'npu:0'),
            ('location', lambda: tensor.location(), 'device'),
            ('placement_backend', lambda: getattr(tensor, 'placement_backend', None), 2),
            ('device_id', lambda: tensor.device_id, 0)):
        row = dict(expected=expected, observed=None, matches=None, error=None)
        stage = 'read'
        try:
            raw = getter()
            row['observed_type'] = type(raw).__name__
            primitive = type(raw) in (str, int, float, bool, type(None))
            row['observed'] = raw if primitive else None
            row['serializable_primitive'] = primitive
            stage = 'normalize' if name == 'device_id' else 'compare'
            value = int(raw) if name == 'device_id' else raw
            values[name] = value
            if type(value) in (str, int, float, bool, type(None)):
                row['matches'] = value == expected
            if name == 'device_id':
                row['comparison_value'] = value
        except Exception as error:
            errors[name] = error
            row['error'] = dict(stage=stage, type=type(error).__name__, message=str(error)[:500])
        fields[name] = row
    if observation is not None:
        observation.update(fields=fields,
            acquisition_order=['device', 'location', 'placement_backend', 'device_id'],
            original_r18_device_comparison=(values.get('device') == 'cuda:0'
                if 'device' not in errors else None),
            first_rejected_field=next((name for name in fields
                if name in errors or fields[name]['matches'] is False), None),
            device_contract='Official pinned compat metadata: ACL backend2 reports npu:0; allocation API remains cuda:0',
            additional_tensor_construction=False, additional_sync=False,
            observation='Same Tensor metadata only; no Tensor contents, copies, sync or SDK calls; original device_id int normalization retained')
    def take(name):
        if name in errors:
            raise errors[name]
        return values[name]
    return take


def npu_tensor_identity(tensor, jt, observation=None):
    if not isinstance(tensor, jt.Var):
        raise RuntimeError("NPU tensor is not owned by Jittor")
    origin = npu_tensor_origin_snapshot(tensor)
    if observation is not None:
        observation['tensor_origin'] = origin
    take = npu_placement_snapshot(tensor, observation)
    if (take('device') != 'npu:0' or take('location') != 'device' or
            take('placement_backend') != 2 or take('device_id') != 0):
        raise RuntimeError("Tensor did not execute on the selected ACL/NPU device")
    if not origin['contract_matches']:
        raise RuntimeError('NPU Tensor device property is not the pinned official compat implementation')
    from jittor_vllm.acl_platform import tensor_identity
    identity = tensor_identity(tensor)
    if (identity['backend'] != 'acl' or identity['user_device'] != 0
            or identity['location'] != 'device' or identity['placement_backend'] != 2
            or str(identity['physical_device']) != os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES']):
        raise RuntimeError('Tensor SDK physical placement differs from the admitted NPU')
    return dict(owner="jittor.Var", device=take('device'),
                placement_backend=int(take('placement_backend')),
                device_id=take('device_id'), shape=list(tensor.shape),
                dtype=str(tensor.dtype), location=take('location'), sdk_mapping=identity,
                tensor_origin=origin)


def npu_sampler_tensor_identity(tensor, jt, mapping, stage, observation, allocation_required=True):
    """Placement before evaluation, strict residency after original assertions.

    Never materialize, move or query an SDK again. The mapping is the original
    require_npu result; it proves the admitted runtime, not input computation.
    Count/probe retain their existing npu_tensor_identity implementation.
    """
    if stage not in ('graph', 'execution') or not isinstance(tensor, jt.Var):
        raise RuntimeError('Sampler evidence requires an owned Jittor Tensor and stage')
    origin = npu_tensor_origin_snapshot(tensor)
    observation['tensor_origin'] = origin
    take = npu_placement_snapshot(tensor, observation)
    allowed = ('none', 'device') if stage == 'graph' or not allocation_required else ('device',)
    row = observation['fields']['location']
    row.update(execution_expected=('device' if allocation_required else 'ACL graph result; standalone allocation not required'), expected=list(allowed))
    if row['error'] is None:
        row['matches'] = row['observed'] in allowed
    observation['first_rejected_field'] = next((k for k,v in observation['fields'].items()
        if v['error'] is not None or v['matches'] is False), None)
    if (take('device') != 'npu:0' or take('location') not in allowed or
            take('placement_backend') != 2 or take('device_id') != 0):
        raise RuntimeError('Sampler Tensor failed ' + stage + ' ACL placement/residency')
    if not origin['contract_matches']:
        raise RuntimeError('Sampler Tensor getter is not the pinned official implementation')
    if (mapping.get('backend') != 'acl' or mapping.get('api_device_type') != 'cuda'
            or mapping.get('user_device') != 0 or mapping.get('runtime_masked') is not True
            or str(mapping.get('physical_device')) != os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES']):
        raise RuntimeError('Sampler placement differs from authenticated SDK runtime mapping')
    observation.update(stage=stage, allocation_required=allocation_required, location_required=list(allowed),
        location_stage_matches=take('location') in allowed)
    return dict(stage=stage, owner='jittor.Var', tensor_origin=origin,
        device=take('device'), location=take('location'), placement_backend=take('placement_backend'),
        device_id=take('device_id'), shape=list(tensor.shape), dtype=str(tensor.dtype),
        sdk_mapping=dict(mapping), sdk_mapping_scope='authenticated_runtime_mapping')


def npu_sampler_launch_history(jt):
    """Existing native append-only launch records; no start/clear/sync/replay."""
    api = jt.core.async_launch_history
    if not inspect.isbuiltin(api):
        raise RuntimeError('Sampler launch evidence requires the native Core API')
    return api('acl', 0)


def npu_reports_passed(record):
    if record["collected"] != [NPU_NODE] or record["collection_errors"]:
        return False
    reports = record["reports"]
    return (len(reports) == 3 and
            {r["when"] for r in reports} == {"setup", "call", "teardown"} and
            all(r["nodeid"] == NPU_NODE and r["outcome"] == "passed" and
                not r["wasxfail"] for r in reports) and
            set(record.get("official_tensors", {})) == {"x", "values", "result", "expected"} and
            record.get('official_values') == {'result': [2, 2], 'expected': [2, 2]})


def verify_backend(torch, backend, jt=None):
    native = jt is not None and issubclass(torch.Tensor, jt.Var)
    if (backend == 'jittor') != native:
        raise RuntimeError('Requested %s but torch.Tensor has a different owner' % backend)


@contextmanager
def measured(record, label):
    started=time.monotonic_ns()
    try:
        yield
    finally:
        timing=record.setdefault('timing_ns',{})
        timing[label]=timing.get(label,0)+time.monotonic_ns()-started


class PytestPhaseTiming:
    """Passive clocks only; no profiler, tracer, import interception or gate."""
    def __init__(self,record):
        self.record=record;self.entered=None;self.finished=None
    def main_enter(self):self.entered=time.monotonic_ns()
    def session_start(self):
        if self.entered is not None:
            self.record.setdefault('timing_ns',{})['pytest_main_enter_to_observer_sessionstart']=time.monotonic_ns()-self.entered
    def session_finish(self):self.finished=time.monotonic_ns()
    def main_exit(self):
        if self.finished is not None:
            self.record.setdefault('timing_ns',{})['pytest_sessionfinish_hook_to_main_return']=time.monotonic_ns()-self.finished


def serial_state(jt, torch):
    # Passive state only; never allocate, read Tensor contents or synchronize.
    from pooler_batch import public_context_modules
    types,frontend=public_context_modules(torch)
    active=types.active_device_context()
    keys=('JT_BACKEND','JITTOR_VLLM_PLATFORM','JITTOR_VLLM_ACL_PHYSICAL_DEVICES',
          'ASCEND_RT_VISIBLE_DEVICES','ASCEND_DEVICE_ID','JT_BUILD_NVCC_FLAGS')
    core_path = Path(jt.core.__file__).resolve(strict=True)
    core_stat = core_path.stat()
    config_module = sys.modules.get('vllm.config.vllm')
    config_namespace = vars(config_module) if config_module is not None else {}
    current_config = config_namespace.get('_current_vllm_config')
    symbols = {}
    for module_name, names in (
            ('torch', ('mm', 'matmul')),
            ('torch.nn.functional', ('linear',)),
            ('torch.testing', ('assert_close',))):
        module = sys.modules.get(module_name)
        namespace = vars(module) if module is not None else {}
        for name in names:
            value = namespace.get(name)
            symbols[module_name + '.' + name] = id(value) if value is not None else None
    return dict(core_object=id(jt.core),core_file=str(core_path),
        current_vllm_config_is_none=current_config is None,
        current_vllm_config_identity=id(current_config),original_symbol_identities=symbols,
        core_file_identity=[core_stat.st_dev,core_stat.st_ino,core_stat.st_size,core_stat.st_mtime_ns,core_stat.st_ctime_ns],
        default_dtype=str(torch.get_default_dtype()),
        grad_enabled=bool(torch.is_grad_enabled()),
        cwd=os.getcwd(),tensor_class=id(torch.Tensor),
        active=str(active) if active is not None else None,
        recorded_default=str(frontend.default_device()),
        fallback_count=int(jt.core.backend_fallback_count()),
        public_flags=dict(use_cuda=int(jt.flags.use_cuda),device_id=int(jt.flags.device_id),
                          fallback_policy=str(jt.flags.backend_fallback)),
        profile_clear=sys.getprofile() is None,trace_clear=sys.gettrace() is None,
        environment={k:os.environ.get(k) for k in keys})


def serial_isolated(record,node):
    # Within-worker continuation is not a process-exit receipt or final L1 PASS.
    if (record.get('phase')!='complete' or record.get('collected')!=[node]
            or record.get('collection_errors') or record.get('fallback_policy')!='error'
            or not all(record.get(k)==0 for k in
                ('fallback_before','fallback_after','fallback_after_scope','fallback_finally'))):
        return False
    e=record.get('pooler_node_evidence',{});c=e.get('device_context',{})
    if (e.get('cleanup_completed') is not True or e.get('cleanup_error')
            or c.get('restored') is not True or c.get('before')!=c.get('after')):
        return False
    reports=record.get('reports',[])
    if (len(reports)!=3 or {r['when'] for r in reports}!={'setup','call','teardown'}
            or any(r['nodeid']!=node or r.get('wasxfail') or
                (r['outcome']!='passed' if r['when']!='call' else r['outcome'] not in ('passed','failed')) for r in reports)):
        return False
    if record.get('exit_code')==0:
        return basic_reports_passed(record,node)
    original=e.get('original_exception',{});error=e.get('first_error',{})
    assertion=(original.get('type')=='AssertionError' and
        original.get('file')==str(BASIC_SPECS[node]['official']) and
        original.get('line') in e.get('assertion_lines',[]) and not error and
        e.get('pytest_call_exception',{}).get('type')=='AssertionError' and
        e.get('calls')==e.get('returns')==1)
    known=error.get('type')=='RuntimeError' and (error.get('message')=='Pooler evidence refused: fresh original '+BASIC_SPECS[node]['semantic']+' ACL submit missing' or error.get('message') in (
        'Pooler evidence refused: current node history window lost events',
        'Pooler evidence refused: native source capture unavailable'))
    # An original Python API rejection is an isolated product failure only
    # after exact node identity, original teardown, context/fallback and shared
    # state checks above. Native RuntimeError/OOM/device failures are excluded.
    python_api_failure = (original.get('type') in ('TypeError', 'NotImplementedError', 'AttributeError')
        and original.get('file') == str(BASIC_SPECS[node]['official'])
        and not error and e.get('pytest_call_exception', {}).get('type') == original.get('type'))
    return record.get('exit_code')==1 and bool(assertion or known or python_api_failure)


def serial_selection(arguments):
    nodes=[a for a in arguments if a.startswith('tests/')]
    if not 3<=len(nodes)<=5 or len(nodes)!=len(set(nodes)) or nodes!=[n for n in SERIAL_MATH_NODES if n in nodes]:
        raise RuntimeError('serial math requires 3-5 distinct ordered new approved nodes')
    return nodes,[a for a in arguments if not a.startswith('tests/')]


def serial_completion(summary):
    if summary.get('yielded_at_safe_boundary') and all(r.get('safe_to_continue') is True for r in summary['nodes'] if r.get('status')!='NOT_RUN'):
        return 'YIELDED_AT_SAFE_BOUNDARY',0
    completed=all(r.get('safe_to_continue') is True for r in summary['nodes'])
    if completed:
        return ('COMPLETED_ALL_NODE_PASS' if all(r['node_exit_code']==0 for r in summary['nodes'])
                else 'COMPLETED_WITH_NODE_FAILURES'),0
    return 'STOPPED_GLOBAL_OR_YIELD',1


def execute_serial(backend,device,evidence,arguments):
    if (backend,device)!=('jittor','npu') or not evidence:
        raise RuntimeError('serial math is bounded to owned NPU evidence')
    nodes,common=serial_selection(arguments)
    summary=dict(mode='ONE_CORE_SEQUENTIAL_ORIGINAL_PYTEST_SESSIONS',nodes=[],
        worker_pid=os.getpid(),Core_activation_calls=0,Core_builds=0,
        speedup='NOT_MEASURED',phase='activation',timing_ns=dict(module_imports_before_activation=MODULE_IMPORT_ELAPSED_NS),
        timing_scopes='phase durations overlap: pytest includes observer/history/metadata/cleanup; do not sum nested spans')
    try:
        with measured(summary,'frontend_activation_including_Core_and_runtime_imports'):
            from jittor_vllm.runtime import _activate_frontend
            activated=_activate_frontend();summary['Core_activation_calls']=1
        jt,torch=activated
        core_path=Path(jt.core.__file__)
        def core_stat():
            st=core_path.stat()
            return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        core_identity=(id(jt.core),str(core_path),core_stat())
        summary['Core_initial_sha256']=hashlib.sha256(core_path.read_bytes()).hexdigest()
        expected=serial_state(jt,torch)
        summary['ambient_state']=expected
        for index,node in enumerate(nodes):
            path=Path(evidence).with_name(f'{index+1:02d}-node.json')
            entry=dict(node=node,status='NOT_RUN',evidence=str(path));summary['nodes'].append(entry)
            if Path(evidence).resolve().parents[3].joinpath('YIELD_TO_ENGINE').exists():
                entry['reason']='SAFE_BOUNDARY_YIELD_TO_AUTHORIZED_ENGINE_OR_CORE'
                summary['yielded_at_safe_boundary']=True;break
            outer_before=serial_state(jt,torch)
            with measured(entry,'node_execute_total'):
                status=execute(backend,device,str(path),common+[node],activated=activated,core_sha=summary['Core_initial_sha256'])
            record=json.loads(path.read_text());after=serial_state(jt,torch)
            before=record.get('serial_node_entry_state')
            clean=(outer_before==after==expected and before is not None and
                before['public_flags']['use_cuda']==1 and before['public_flags']['device_id'] in (-1,0) and
                before['public_flags']['fallback_policy']=='error' and
                after['active'] is None and
                after['fallback_count']==0 and after['profile_clear'] and after['trace_clear'] and
                (id(jt.core),str(core_path),core_stat())==core_identity)
            entry.update(status='PASS_PENDING_NATURAL_WORKER_EXIT' if status==0 else 'FAIL',
                node_exit_code=status,state_inside_runtime_scope=before,state_before=outer_before,state_after=after,global_state_clean=clean,
                safe_to_continue=clean and serial_isolated(record,node))
            if not entry['safe_to_continue']:
                entry['status']='FAIL_GLOBAL_ISOLATION'
                summary['stop_reason']='GLOBAL_STATE_OR_UNCLASSIFIED_NODE_FAILURE';break
        attempted={r['node'] for r in summary['nodes']}
        summary['nodes'].extend(dict(node=n,status='NOT_RUN') for n in nodes if n not in attempted)
        summary['Core_final_sha256']=hashlib.sha256(core_path.read_bytes()).hexdigest()
        if summary['Core_final_sha256']!=summary['Core_initial_sha256']:
            raise RuntimeError('Core identity changed during shared worker')
        summary['phase']='complete'
        summary['status'],code=serial_completion(summary)
        # Local pytest FAIL stays FAIL; a healthy shared process may still exit 0.
        return code
    except BaseException as error:
        summary.update(phase='failed',fatal_error=dict(type=type(error).__name__,message=str(error)))
        attempted={r['node'] for r in summary['nodes']}
        summary['nodes'].extend(dict(node=n,status='NOT_RUN') for n in nodes if n not in attempted)
        raise
    finally:
        with Path(evidence).open('x') as handle:
            json.dump(summary,handle,indent=2);handle.write('\n')


def execute(backend, device, evidence, arguments, activated=None, core_sha=None, batch_nodes=None):
    record = dict(backend=backend, requested_device=device, probe_device=None,
                  placement_scope='Probe and parent-process fallback counters only; inspect each test and workers separately.',
                  collected=[], reports=[], collection_errors=[], exit_code=1, phase='import')
    worker_started=time.monotonic_ns()
    batch = None
    try:
        jt = None
        activation_started=time.monotonic_ns()
        if activated is not None:
            jt,torch=activated
            record['activation_scope']='already activated same worker; Core not reloaded'
        elif backend == 'jittor' and device == 'npu':
            # This candidate's public activation verifies namespace ownership;
            # a co-installed real Torch CPU wheel is metadata, not this runtime.
            from jittor_vllm.runtime import _activate_frontend
            jt, torch = _activate_frontend()
        elif backend == 'jittor':
            import torch
            import jittor as jt
        else:
            import torch
            jt = sys.modules.get('jittor')
        record.setdefault('timing_ns',{})['activation_or_cached_binding']=time.monotonic_ns()-activation_started
        verify_backend(torch, backend, jt)
        import pytest
        import importlib.metadata
        record.update(torch_file=torch.__file__, torch_version=torch.__version__,
                      vllm_version=importlib.metadata.version('vllm'))
        if backend == 'jittor':
            import jittor.compat.torch.installers.compiler as compiler
            record['compat_compiler_sha256'] = hashlib.sha256(Path(compiler.__file__).read_bytes()).hexdigest()
            record['compat_compiler_file'] = compiler.__file__
        record['runner_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        record['python_executable'] = sys.executable
        record['upstream_commit'] = json.loads((SNAPSHOT.parent / 'lock.json').read_text())['commit']
        def history_timed():
            with measured(record,'native_history_read'):
                return npu_sampler_launch_history(jt)
        def cleanup_sync():
            with measured(record,'original_per_node_cleanup_sync'):
                jt.sync_all(device == 'npu')
        pytest_timing=PytestPhaseTiming(record)
        class Evidence:
            @pytest.hookimpl(hookwrapper=True, tryfirst=True)
            def pytest_runtest_protocol(self, item, nextitem):
                nonlocal record
                if batch is None:
                    yield
                    return
                aggregate = record
                current = None
                state_after = None
                try:
                    boundary_before = serial_state(jt, torch)
                    with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
                        record = batch.begin(item.nodeid, aggregate, boundary_before,
                                             int(jt.core.backend_fallback_count()))
                        current = record
                        current['shared_worker_state_inside_entry'] = serial_state(jt, torch)
                        try:
                            yield
                        finally:
                            current['fallback_after'] = int(jt.core.backend_fallback_count())
                            current['shared_worker_state_inside_exit'] = serial_state(jt, torch)
                finally:
                    pending_error = sys.exc_info()[1]
                    metadata_error = None
                    try:
                        if current is not None:
                            # The original reset_default_torch_device fixture is
                            # allowed to change flags within our runtime scope.
                            # Isolation requires exact state restoration *after*
                            # the existing public scope has naturally exited.
                            try:
                                state_after = serial_state(jt, torch)
                            except BaseException as error:
                                current.setdefault('protocol_metadata_errors', []).append({
                                    'checkpoint': 'state_after_public_scope',
                                    'type': type(error).__name__, 'message': str(error)})
                                metadata_error = error
                            if pending_error is not None:
                                current['protocol_observer_exception'] = {
                                    'type': type(pending_error).__name__, 'message': str(pending_error)}
                            for checkpoint in ('fallback_after_scope', 'fallback_finally'):
                                try:
                                    current[checkpoint] = int(jt.core.backend_fallback_count())
                                except BaseException as error:
                                    current[checkpoint] = None  # unknown is never rewritten as zero
                                    current.setdefault('protocol_metadata_errors', []).append({
                                        'checkpoint': checkpoint, 'type': type(error).__name__,
                                        'message': str(error)})
                                    metadata_error = metadata_error or error
                            batch.end(current, state_after, basic_reports_passed, serial_isolated)
                            if not current['safe_to_continue']:
                                item.session.shouldstop = 'Unsafe node state; remaining nodes NOT_RUN'
                    finally:
                        record = aggregate
                    if metadata_error is not None and pending_error is None:
                        raise metadata_error

            @pytest.hookimpl(hookwrapper=True)
            def pytest_load_initial_conftests(self,early_config,parser,args):
                # Official public hook covers discovery/import plus other hooks,
                # not just Python module body time. Preserve original exceptions.
                with measured(record,'pytest_initial_conftest_loading_including_discovery_and_imports'):
                    yield
            @pytest.hookimpl(hookwrapper=True)
            def pytest_sessionfinish(self,session,exitstatus):
                try:
                    with measured(record,'pytest_sessionfinish_hooks'):
                        yield
                finally:pytest_timing.session_finish()
            def pytest_sessionstart(self,session):
                pytest_timing.session_start()
                record['_collection_started_ns']=time.monotonic_ns()
            @pytest.hookimpl(hookwrapper=True)
            def pytest_runtest_call(self, item):
                # Observe original locals without wrapping/replacing the official function.
                if device != 'npu':
                    yield
                    return
                if sys.getprofile() is not None:
                    raise RuntimeError('NPU tensor observer requires no existing profiler')
                if getattr(item, 'nodeid', None) in (*POOLER_NODES, *BASIC_NODES):
                    if sys.gettrace() is not None:
                        raise RuntimeError('Pooler observer requires no existing tracer')
                    observer_type = BasicObserver if item.nodeid in BASIC_NODES else PoolerObserver
                    observer = observer_type(item,
                        lambda value, observation, stage, **kw: npu_sampler_tensor_identity(
                            value, jt, record['npu_identity']['sdk_mapping'], stage, observation, **kw),
                        record, history_timed)
                    outcome = None
                    try:
                        # Scope only the original test call, never setup/teardown.
                        with PublicDeviceScope(torch, observer.e):
                            sys.setprofile(observer.observe)
                            sys.settrace(observer.trace)
                            try:
                                outcome = yield
                            finally:
                                sys.settrace(None)
                                sys.setprofile(None)
                                if outcome is not None and outcome.excinfo is not None:
                                    observer.e['original_call_failed'] = True
                                    observer.e['pytest_call_exception'] = dict(
                                        type=outcome.excinfo[0].__name__, message=str(outcome.excinfo[1])[:1000])
                        if outcome is not None and outcome.excinfo is None:
                            with measured(record,'observer_post_assert_validation'):
                                observer.complete()  # Context restored, original assertions evaluated.
                    finally:
                        try:
                            cleanup_sync()  # Same original cleanup, timed only.
                            observer.e['cleanup_completed'] = True
                        except BaseException as error:
                            observer.e['cleanup_error'] = dict(type=type(error).__name__, message=str(error)[:1000])
                            raise
                    return
                if getattr(item, 'nodeid', None) in BATCH_NODES:
                    if sys.gettrace() is not None:
                        raise RuntimeError('Batch observer requires no existing tracer')
                    observer = PenaltyObserver(item,
                        lambda value, observation, stage: npu_sampler_tensor_identity(
                            value, jt, record['npu_identity']['sdk_mapping'], stage, observation),
                        record, history_timed)
                    sys.setprofile(observer.observe)
                    sys.settrace(observer.trace)
                    outcome = None
                    try:
                        outcome = yield
                    finally:
                        sys.settrace(None)
                        sys.setprofile(None)
                        try:
                            if outcome is not None and outcome.excinfo is not None:
                                record['batch_node_evidence']['original_call_failed'] = True
                            else:
                                observer.complete()
                        finally:
                            jt.sync_all(device == 'npu')  # Existing cleanup, not execution evidence.
                    return
                if getattr(item, 'nodeid', NPU_NODE) == SAMPLER_NODE:
                    if sys.gettrace() is not None:
                        raise RuntimeError('Sampler launch witness requires no existing tracer')
                    observer = SamplerObserver(item,
                        lambda value, observation, stage: npu_sampler_tensor_identity(
                            value, jt, record['npu_identity']['sdk_mapping'], stage, observation), record,
                        os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES'],
                        SNAPSHOT / 'tests/v1/sample/test_sampler.py',
                        history_timed)
                    sys.setprofile(observer.observe)
                    sys.settrace(observer.trace_first_evaluation)
                    outcome = None
                    try:
                        outcome = yield
                    finally:
                        sys.settrace(None)
                        sys.setprofile(None)
                        try:
                            if outcome is not None and outcome.excinfo is not None:
                                record['sampler_evidence']['original_call_failed'] = True
                            else:
                                observer.complete()  # Original assertions done; no cleanup sync yet.
                                observer.finish()
                        finally:
                            jt.sync_all(device == 'npu')  # Existing cleanup, never execution proof.
                    return
                code = item.obj.__code__
                observed = {}
                def observe(frame, event, arg):
                    if event == 'return' and frame.f_code is code:
                        observed.update({name: frame.f_locals[name]
                                         for name in ('x', 'values', 'result', 'expected')
                                         if name in frame.f_locals})
                sys.setprofile(observe)
                try:
                    yield
                finally:
                    sys.setprofile(None)
                    jt.sync_all(device == 'npu')
                    record['official_tensors'] = {
                        name: npu_tensor_identity(value, jt) for name, value in observed.items()}
                    record['official_values'] = {
                        name: value.tolist() for name, value in observed.items()
                        if name in ('result', 'expected')}
            def pytest_collection_finish(self, session):
                record.setdefault('timing_ns',{})['pytest_session_start_to_collection_finish']=time.monotonic_ns()-record.pop('_collection_started_ns')
                record['collected'] = [item.nodeid for item in session.items]
                record['fixtures'] = {item.nodeid: list(getattr(item, 'fixturenames', ()))
                                      for item in session.items}
            def pytest_collectreport(self, report):
                if report.failed:
                    record['collection_errors'].append(dict(nodeid=report.nodeid, error=str(report.longrepr)))
            def pytest_runtest_logreport(self, report):
                record['reports'].append(dict(nodeid=report.nodeid, when=report.when,
                    outcome=report.outcome, duration_seconds=report.duration, wasxfail=getattr(report, 'wasxfail', None),
                    detail=str(report.longrepr) if report.longrepr else None))
        with ExitStack() as stack:
            if backend == 'jittor':
                stack.enter_context(jt.runtime.scope(use_cuda=int(device in ('cuda', 'npu')), backend_fallback='error'))
                record['jittor_file'] = jt.__file__
                record['fallback_before'] = int(jt.core.backend_fallback_count())
                if device == 'npu' and record['fallback_before'] != 0:
                    raise RuntimeError('NPU initialization already recorded backend fallback')
                if device == 'npu':
                    record['fallback_policy'] = str(jt.flags.backend_fallback)
                    core_file = getattr(jt.core, '__file__', None)
                    record['core_file'] = core_file
                    record['core_sha256'] = core_sha if activated is not None else hashlib.sha256(Path(core_file).read_bytes()).hexdigest() if core_file else None
                    if activated is not None:record['core_sha_scope']='same-worker full SHA at entry/exit; per-node same loaded module/path/stat'
            probe_started=time.monotonic_ns()
            record['phase'] = 'device_probe'
            if device == 'npu':
                require_npu(torch, jt, record)
            api_device = 'cuda:0' if device == 'npu' else device
            probe = torch.ones(2, device=api_device).sum()
            if backend == 'jittor' and not isinstance(probe, jt.Var):
                raise RuntimeError('Probe did not execute as a Jittor tensor')
            if device == 'npu':
                jt.sync_all(device == 'npu')
                record['probe_tensor_observation'] = {}
                record['probe_tensor'] = npu_tensor_identity(probe, jt, record['probe_tensor_observation'])
                if record['probe_tensor']['location'] != 'device':
                    raise RuntimeError('NPU probe is not device resident')
            record['probe_device'] = str(probe.device)
            expected_device_type = 'npu' if device == 'npu' else api_device.split(':')[0]
            if str(probe.device).split(':')[0] != expected_device_type or float(probe.item()) != 2.0:
                raise RuntimeError('Device execution probe failed')
            record.setdefault('timing_ns',{})['original_device_probe_including_any_JIT_and_sync']=time.monotonic_ns()-probe_started
            print('Verified upstream test backend:', backend, device, flush=True)
            record['phase'] = 'pytest'
            if batch_nodes is not None:
                from single_pytest_batch import BatchSession
                batch = BatchSession(batch_nodes, evidence)
                record['batch_mode'] = 'ONE_PYTEST_SESSION_ONE_CORE_ONE_ACL_INITIALIZATION'
                record['Core_activation_calls'] = 1
            if activated is not None:record['serial_node_entry_state']=serial_state(jt,torch)
            with measured(record,'pytest_main_including_collection_observer_and_original_cleanup'):
                pytest_timing.main_enter()
                try:status = int(pytest.main(arguments, plugins=[Evidence()]))
                finally:pytest_timing.main_exit()
            if batch is not None:
                record['pooled_nodes'] = batch.results
                record['pooled_not_run'] = [n for n in batch_nodes if n not in batch.results]
                complete = (record['collected'] == list(batch_nodes) and not record['collection_errors']
                            and not record['pooled_not_run']
                            and all(r['npu_assertion_evidence_complete'] for r in batch.results.values()))
            else:
                complete = (basic_reports_passed(record, record['collected'][0])
                if device == 'npu' and len(record['collected']) == 1 and record['collected'][0] in BASIC_NODES
                else pooler_reports_passed(record, record['collected'][0])
                if device == 'npu' and len(record['collected']) == 1 and record['collected'][0] in POOLER_NODES
                else batch_reports_passed(record, record['collected'][0])
                if device == 'npu' and len(record['collected']) == 1 and record['collected'][0] in BATCH_NODES
                else sampler_reports_passed(record, os.environ['JITTOR_VLLM_ACL_PHYSICAL_DEVICES'])
                if device == 'npu' and record['collected'] == [SAMPLER_NODE]
                else npu_reports_passed(record) if device == 'npu' else True)
            if device == 'npu' and not complete:
                record['npu_assertion_evidence_complete'] = False
                status = 1
            elif device == 'npu':
                record['npu_assertion_evidence_complete'] = True
            record['phase'] = 'synchronize'
            if backend == 'jittor':
                with measured(record,'original_final_sync'):
                    jt.sync_all(device == 'npu')
                record['fallback_after'] = int(jt.core.backend_fallback_count())
                if record['fallback_after'] != record['fallback_before']:
                    status = 1
            record['exit_code'] = status
        if backend == 'jittor':
            record['fallback_after_scope'] = int(jt.core.backend_fallback_count())
            if record['fallback_after_scope'] != record['fallback_before']:
                status = 1
        record['exit_code'] = status
        if batch is not None:
            record['batch_complete_with_isolated_failures'] = (
                record['collected'] == list(batch_nodes) and not record['collection_errors']
                and len(batch.results) == len(batch_nodes)
                and all(r['safe_to_continue'] for r in batch.results.values()))
            record['batch_core_loads'] = 1
            record['batch_core_builds'] = 0
        record['phase'] = 'complete'
        return status
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            record.update(exit_code=1, error_type=type(error).__name__, error=str(error))
        final_error = None
        if backend == 'jittor' and 'fallback_before' in record:
            try:
                record['fallback_finally'] = int(jt.core.backend_fallback_count())
                if record['fallback_finally'] != record['fallback_before'] and error is None:
                    final_error = RuntimeError('Fallback counter changed during execution or cleanup')
            except Exception as counter_error:
                record['fallback_counter_error'] = repr(counter_error)
                if error is None:
                    final_error = counter_error
        if final_error is not None:
            record.update(exit_code=1, error_type=type(final_error).__name__, error=str(final_error))
        record.setdefault('timing_ns',{})['execute_total']=time.monotonic_ns()-worker_started
        if evidence:
            path = Path(evidence)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as handle:
                json.dump(record, handle, indent=2)
                handle.write('\n')
        if final_error is not None:
            raise final_error



def execute_single_session(backend, device, evidence, arguments):
    if (backend, device) != ('jittor', 'npu'):
        raise RuntimeError('single-session batch requires the real admitted ACL backend')
    nodes = [a for a in arguments if a.startswith('tests/')]
    if not 1 <= len(nodes) <= 100 or len(set(nodes)) != len(nodes):
        raise RuntimeError('1-100 distinct exact original selectors required')
    if any(n not in BASIC_NODES for n in nodes):
        raise RuntimeError('every node needs its original strict evidence profile')
    # A finite, explicit argv vocabulary; combined short options, selectors,
    # last-failed/stepwise and plugin injection are rejected before imports.
    common = [a for a in arguments if not a.startswith('tests/')]
    expected_common = ['-c', str(SNAPSHOT / 'pyproject.toml'), '--confcutdir',
                       str(SNAPSHOT), '-p', 'no:cacheprovider', '-q']
    if common != expected_common:
        raise RuntimeError('batch requires its exact source-bound pytest argv')
    return execute(backend, device, evidence, arguments + ['-o', 'maxfail=0'], batch_nodes=nodes)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('jittor', 'torch'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'npu'), required=True)
    parser.add_argument('--suite', choices=('host-contracts', 'output-contracts'))
    parser.add_argument('--evidence', type=Path, help='New external JSON output, never overwritten')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    parser.add_argument('--physical-device', type=int, help='Admitted physical NPU; mapped to npu:0')
    parser.add_argument('--timeout', type=float, default=None, help='Worker lifetime; npu defaults to 180 seconds')
    parser.add_argument('--serial-math', action='store_true', help='3-5 approved new math nodes, sequential pytest sessions in one Core worker')
    parser.add_argument('--prepare-only', action='store_true', help='Validate arguments/source and print plan without framework imports')
    return parser


def main():
    parser = build_parser()
    options = parser.parse_args()
    if options.timeout is None and options.device == 'npu':
        options.timeout = 180
    if options.timeout is not None and not (0 < options.timeout <= 180):
        parser.error('--timeout must be positive and at most 180 seconds')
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
    if options.evidence and (options.evidence.exists()
            or Path(str(options.evidence.resolve()) + '.process.json').exists()
            or Path(str(options.evidence.resolve()) + '.launch.json').exists()):
        parser.error('evidence already exists')
    if options.device == 'npu':
        if options.backend != 'jittor':
            parser.error('this bounded npu runner requires --backend jittor')
        if options.serial_math:
            try:serial_selection(args)
            except RuntimeError as error:parser.error(str(error))
        elif [a for a in args if a.startswith('tests/')] not in ([NPU_NODE], [SAMPLER_NODE], *([node] for node in BATCH_NODES), *([node] for node in POOLER_NODES), *([node] for node in BASIC_NODES)):
            parser.error('npu support is bounded to one audited original Count, Sampler or Pooler node')
    check()
    try:
        env = device_environment(options.device, options.physical_device, os.environ)
    except ValueError as error:
        parser.error(str(error))
    # PYTHONPATH may contain the deployed torch shim: retain it, then verify
    # ownership in the same process that runs pytest. Never silently use Torch.
    for key in ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    arguments = ['-c', str(SNAPSHOT / 'pyproject.toml'), '--confcutdir', str(SNAPSHOT),
                 '-p', 'no:cacheprovider'] + args
    entry='execute_serial' if options.serial_math else 'execute'
    worker = ('import routine_shared_runtime; _routine_fd,_routine_watch=routine_shared_runtime.attach_lease(); import runpy,sys; m=runpy.run_path(sys.argv[1]); '
              'raise SystemExit(m['+repr(entry)+'](sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5:]))')
    # run_path needs the sibling inventory module without changing shim priority.
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH'), str(Path(__file__).resolve().parent)]))
    command = [sys.executable, '-u', '-c', worker, str(Path(__file__).resolve()),
               options.backend, options.device,
               str(options.evidence.resolve()) if options.evidence else ''] + arguments
    if options.prepare_only:
        print(json.dumps(dict(status='PREPARED_NOT_EXECUTED', command=command,
            cwd=str(SNAPSHOT), requested_device=options.device, timeout=options.timeout,
            mapping={k: env[k] for k in ('JT_BACKEND', 'JITTOR_VLLM_PLATFORM',
                     'JITTOR_VLLM_ACL_PHYSICAL_DEVICES', 'JT_HCCL_LOCAL_RANK',
                     'ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_DEVICE_ID')
                     if k in env}, framework_imported=False)))
        return 0
    started = time.monotonic()
    from routine_shared_runtime import attach_lease,child_lease
    _routine_fd,_routine_watch=attach_lease()
    env=child_lease(env,_routine_fd)
    process = subprocess.Popen(command, cwd=SNAPSHOT, env=env, start_new_session=True,pass_fds=(_routine_fd,))
    launched = process_identity(process.pid) if options.device == 'npu' else None
    if options.evidence and options.device == 'npu':
        with Path(str(options.evidence.resolve()) + '.launch.json').open('x') as handle:
            json.dump(dict(test_process=launched, command=command, session_id=process.pid), handle, indent=2)
    timed_out = False
    try:
        status = process.wait(timeout=options.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # Child may have exited after wait timed out; still preserve timeout.
        status = process.wait()
    receipt = dict(test_process_pid=process.pid, test_process_exit_code=status,
                   test_process_identity=launched,
                   timed_out=timed_out, controller_exit_code=124 if timed_out else (status if status >= 0 else 128 - status),
                   duration_seconds=time.monotonic() - started, command=command,
                   independent_worker_exit_codes=None,
                   topology='One pytest child; no model/distributed workers requested')
    if options.evidence:
        with Path(str(options.evidence.resolve()) + '.process.json').open('x') as handle:
            json.dump(receipt, handle, indent=2)
            handle.write('\n')
    return receipt['controller_exit_code']


MODULE_IMPORT_ELAPSED_NS=time.monotonic_ns()-MODULE_IMPORT_STARTED_NS

if __name__ == '__main__':
    raise SystemExit(main())
