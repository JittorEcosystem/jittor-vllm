"""V2 Host integration boundaries for real Jittor-owned CPU weights."""
from functools import wraps
from . import trace_replay as api
from .version_contract import cpu_variant_selected

TARGET = 'vllm.model_executor.layers.utils'
SOURCE_SHA256 = 'bc4f5701aad407bdd5a7f02872dfb1e14b75d247199619e218482555451502fe'
_MARKER = '_jittor_trace_cpu_linear'


def patch_cpu_linear(module):
    if not api.selected() or not cpu_variant_selected() or getattr(module, _MARKER, False):
        return False
    jt, torch = api._frontend()
    source, path = api._guard_module(module)
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    original = module.dispatch_cpu_unquantized_gemm
    _verify_function(module, original.__name__, source, path, fn=original)

    @wraps(original)
    def dispatch(layer, remove_weight):
        # Native AMX/oneDNN/zentorch packing consumes ATen storage, not
        # Jittor Var storage. Use the original function's real functional
        # linear branch without claiming any of those native extensions.
        weight = layer.weight
        if (not isinstance(weight, torch.Tensor) or not isinstance(weight, jt.Var)
                or str(weight.device) not in ('cpu', 'meta') or weight.ndim != 2
                or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or type(remove_weight) is not bool):
            raise TypeError('Trace CPU linear requires genuine unquantized 2D frontend weights')
        # Upstream's functional fallback retains weight even when the caller
        # offers remove_weight. It still uses the weight argument at call time.
        set_attr(layer, 'cpu_linear', torch.nn.functional.linear)

    set_attr(module, 'dispatch_cpu_unquantized_gemm', dispatch)
    install_cpu_attention()
    set_attr(module, _MARKER, True)
    return True


def install_cpu_attention():
    if not api.selected() or not cpu_variant_selected():return False
    api._frontend()
    import hashlib
    from importlib import metadata
    from pathlib import Path
    target='vllm.v1.attention.backends.cpu_attn'
    path=Path(metadata.distribution('vllm').locate_file(target.replace('.', '/')+'.py')).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=api.SOURCES[target]:
        raise RuntimeError('Trace CPU attention source SHA changed')
    from vllm.v1.attention.backends.registry import AttentionBackendEnum,register_backend
    from jittor.compat.transaction import current_transaction,TransactionConflict
    backend=AttentionBackendEnum.CPU_ATTN
    if backend.get_path()=='jittor_vllm.trace_attention.TraceCPUAttentionBackend':return False
    if backend.is_overridden():raise RuntimeError('Trace CPU attention refuses a foreign backend registration')
    register_backend(backend,'jittor_vllm.trace_attention.TraceCPUAttentionBackend')
    transaction=current_transaction()
    if transaction is not None:
        def restore():
            if backend.get_path()!='jittor_vllm.trace_attention.TraceCPUAttentionBackend':raise TransactionConflict('Trace CPU attention registry changed externally')
            backend.clear_override()
        transaction.record_undo(restore)
    return True
