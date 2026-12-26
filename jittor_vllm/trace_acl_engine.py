"""Explicit ACL provider admission for the original single-rank V2 Engine.

This selects implemented tensor kernels, not Triton availability. Hardware
identity is checked separately by the real worker before it constructs a model.
"""
import ast
import os
from . import trace_replay as api
from .version_contract import acl_variant_selected

FLAG = 'JITTOR_VLLM_TRACE_ACL_ENGINE'
WORKER = 'jittor_vllm.trace_acl_worker.TraceACLWorker'
ATTENTION = 'jittor_vllm.trace_acl_attention.TraceACLAttentionBackend'
TARGET = 'vllm.config.vllm'
SOURCE_SHA256 = '788430b9211a5b0ccda0be565ad2a0f27e9069370f35d2b1f6a333a6ca135186'
_MARKER = '_jittor_real_trace_acl_engine'


def selected():
    return os.environ.get(FLAG) == '1' and api.selected() and acl_variant_selected()


def require_environment():
    if not selected():
        raise RuntimeError('Explicit ACL V2 trace Engine selection is required')
    expected = {'VLLM_USE_V2_MODEL_RUNNER': '1',
                'VLLM_ENABLE_V1_MULTIPROCESSING': '0', 'JT_AUTO_GRAPH_REPLAY': '0'}
    if any(os.environ.get(k) != v for k, v in expected.items()):
        raise RuntimeError('ACL V2 requires the original V2 uni eager route and disabled automatic graph replay')
    conflicts = ('JITTOR_VLLM_TRACE_CPU_ENGINE', 'JITTOR_VLLM_ACL_BASIC_ENGINE',
                 'JITTOR_VLLM_ACL_GREEDY_ENGINE', 'JITTOR_VLLM_ACL_POOLING_ENGINE',
                 'JITTOR_VLLM_ACL_PRIVATE_GENERATOR', 'JITTOR_VLLM_ACL_HTTP')
    if any(os.environ.get(k) not in (None, '', '0') for k in conflicts):
        raise RuntimeError('ACL V2 refuses conflicting V1/CPU/serving profiles')
    from .acl_scope import require_single_rank_environment
    from .acl_worker import admitted_devices
    require_single_rank_environment(os.environ)
    if len(admitted_devices()) != 1:
        raise RuntimeError('ACL V2 admits one explicitly allocated physical device')
    from .acl_worker import worker_device
    try:
        ordinal = int(os.environ['JT_HCCL_LOCAL_RANK'])
    except (KeyError, ValueError) as error:
        raise RuntimeError('Bind the admitted ACL user ordinal before framework activation') from error
    if ordinal != worker_device(0):
        raise RuntimeError('ACL local user ordinal differs from the admitted physical allocation')
    return True


def require_policy(config, torch):
    """Host-testable configuration contract, never a device attestation."""
    p, m, c = config.parallel_config, config.model_config, config.compilation_config
    from .acl_basic import _original_model_identity
    if (not _original_model_identity(m) or list(m.architectures) != ['OPTForCausalLM']
            or m.dtype != torch.float32
            or m.runner_type != 'generate' or m.quantization is not None
            or m.use_fp64_gumbel or m.is_multimodal_model or m.is_diffusion
            or m.enable_sleep_mode or m.enable_return_routed_experts or m.logits_processors
            or not m.enable_trace_replay or not m.enforce_eager):
        raise NotImplementedError('ACL V2 currently requires original unquantized OPT-125m FP32 trace generation')
    if (config.device_config.device_type != 'cuda' or p.worker_cls != WORKER
            or p.worker_extension_cls or p.distributed_executor_backend != 'uni'
            or (p.world_size, p.tensor_parallel_size, p.pipeline_parallel_size,
                p.data_parallel_size, p.decode_context_parallel_size,
                p.prefill_context_parallel_size) != (1, 1, 1, 1, 1, 1)
            or p.enable_expert_parallel or p.enable_elastic_ep or p.enable_dbo
            or p.enable_fault_tolerance or not p.disable_custom_all_reduce
            or config.speculative_config is not None or config.lora_config is not None
            or config.kv_transfer_config is not None or config.ec_transfer_config is not None
            or config.weight_transfer_config is not None or config.quant_config is not None
            or config.scheduler_config.async_scheduling
            or config.cache_config.enable_prefix_caching or config.cache_config.cache_dtype != 'auto'
            or int(c.mode) != 0 or int(c.cudagraph_mode.value) != 0
            or getattr(config.attention_config.backend, 'name', None) != 'CUSTOM'):
        raise NotImplementedError('ACL V2 requires singleton uni eager CUSTOM attention without CP/spec/LoRA/quant/async/graphs')
    return True


def require_config(config):
    require_environment()
    jt, torch = api._frontend()
    if jt.flags.auto_graph_replay != 0:
        raise RuntimeError('V2 forward-context KV metadata requires JT_AUTO_GRAPH_REPLAY=0')
    return require_policy(config, torch)


def apply_defaults(config):
    if not selected():
        return False
    require_environment()
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    p, c = config.parallel_config, config.compilation_config
    if p.worker_cls not in ('auto', WORKER) or p.worker_extension_cls:
        raise ValueError('ACL V2 refuses a foreign worker or extension')
    if p.distributed_executor_backend not in (None, 'uni'):
        raise ValueError('ACL V2 requires the uni executor')
    if (not config.model_config.enforce_eager or c.mode not in (CompilationMode.NONE, None)):
        raise ValueError('Select --enforce-eager for the ACL V2 profile')
    p.worker_cls = WORKER
    p.distributed_executor_backend = 'uni'
    p.disable_custom_all_reduce = True
    config.scheduler_config.async_scheduling = False
    config.scheduler_config.max_num_batched_tokens = config.model_config.max_model_len
    # Select the public platform default for this bounded eager provider.
    # Runtime require_policy still rejects any later prefix-caching mutation.
    config.cache_config.enable_prefix_caching = False
    c.mode = CompilationMode.NONE
    c.cudagraph_mode = CUDAGraphMode.NONE
    config.attention_config.backend = AttentionBackendEnum.CUSTOM
    install_attention()
    return True


def install_attention():
    if not selected():
        raise RuntimeError('ACL V2 attention requires explicit selection')
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    from jittor.compat.transaction import current_transaction, TransactionConflict
    backend = AttentionBackendEnum.CUSTOM
    if backend.is_overridden():
        if backend.get_path() == ATTENTION:
            return False
        raise RuntimeError('ACL V2 refuses a foreign CUSTOM attention registration')
    register_backend(backend, ATTENTION)
    transaction = current_transaction()
    if transaction is not None:
        def restore():
            if backend.get_path() != ATTENTION:
                raise TransactionConflict('ACL V2 attention registration changed externally')
            backend.clear_override()
        transaction.record_undo(restore)
    return True


def provider(config):
    return require_config(config) if selected() else False


def admission_source(source, filename):
    # Exactly the same two guarded availability expressions, with a separate
    # backend predicate. HAS_TRITON and all upstream feature checks stay intact.
    from .trace_cpu_engine import _class_methods
    _, methods = _class_methods(source, 'VllmConfig')
    nodes = []
    for name in ('use_v2_model_runner', '_validate_v2_model_runner'):
        fn = methods[name]
        matches = [x for x in ast.walk(fn) if isinstance(x, ast.UnaryOp)
                   and isinstance(x.op, ast.Not) and isinstance(x.operand, ast.Name)
                   and x.operand.id == 'HAS_TRITON']
        if len(matches) != 1:
            raise RuntimeError('ACL V2 availability predicate changed: ' + name)
        matches[0].operand = ast.BoolOp(op=ast.Or(), values=[
            ast.Name(id='HAS_TRITON', ctx=ast.Load()),
            ast.Call(func=ast.Name(id='_jittor_real_acl_provider', ctx=ast.Load()),
                     args=[ast.Name(id='self', ctx=ast.Load())], keywords=[])])
        nodes.append(fn)
    return compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                   filename, 'exec', dont_inherit=True)


def patch_config(module):
    if not selected() or getattr(module, _MARKER, False):
        return False
    source, path = api._guard_module(module)
    from .trace_cpu_engine import _verify
    _verify(module, 'VllmConfig', ('use_v2_model_runner', '_validate_v2_model_runner'), source, path)
    namespace = dict(vars(module), _jittor_real_acl_provider=provider)
    exec(admission_source(source, str(path)), namespace)
    from jittor.compat.transaction import set_attr
    for name in ('use_v2_model_runner', '_validate_v2_model_runner'):
        set_attr(module.VllmConfig, name, namespace[name])
    set_attr(module, _MARKER, True)
    return True
