"""Source-bound passive state snapshot for the actual configured cohort.

Preserves the original serial_state fields; does not change framework state,
allocate Tensors, synchronize, or relax restoration requirements.
"""
import hashlib
import inspect
import os
from pathlib import Path
import sys


def require(ok, message):
    if not ok:
        raise RuntimeError('SCREENING context evidence refused: ' + message)


def verify_module(module, row, frozen):
    require(module is not None and getattr(module, '__file__', None), 'loaded module missing')
    path = Path(module.__file__).resolve(strict=True)
    require(str(path) == row['path'], 'loaded module path differs')
    require(frozen.get(row['path']) == row['sha256'], 'module not config-pinned')
    require(hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], 'module source differs')
    return module


def public_context_modules(config, torch):
    frozen = {r['path']: r['sha256'] for r in config['pins']}
    result = {}
    for name, relative in [('jittor.compat.torch.types', 'compat/torch/types.py'),
                           ('jittor.compat.torch.frontend', 'compat/torch/frontend.py')]:
        path = Path(config['framework_directory']) / relative
        require(str(path) in frozen, 'context source absent from frozen cohort')
        row = dict(path=str(path), sha256=frozen[str(path)])
        result[name] = verify_module(sys.modules.get(name), row, frozen)
    types = result['jittor.compat.torch.types']
    frontend = result['jittor.compat.torch.frontend']
    require(torch.device is types.device, 'public device class identity')
    for fn in (types.device.__enter__, types.device.__exit__, types.active_device_context):
        require(inspect.isfunction(fn) and str(Path(fn.__code__.co_filename).resolve()) == types.__file__,
                'public context code source')
    require(inspect.isfunction(frontend.default_device) and
            str(Path(frontend.default_device.__code__.co_filename).resolve()) == frontend.__file__,
            'recorded default getter source')
    return types, frontend


def serial_state(config, jt, torch):
    # Passive state only; never allocate, read Tensor contents or synchronize.
    types,frontend=public_context_modules(config,torch)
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
