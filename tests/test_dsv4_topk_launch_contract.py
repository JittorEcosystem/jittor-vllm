"""Owned DSV4 launch remapping; opaque tensors, no numerical execution."""
import hashlib
import inspect
from types import SimpleNamespace
from uuid import uuid4

import jittor as jt
import pytest
from jittor.compat.transaction import TransactionConflict, runtime_hook
from jittor_vllm import dsv4_topk_launch as impl


SOURCE = """def kernel(gating_output_ptr, correction_bias_ptr, topk_weights_ptr,
           topk_ids_ptr, routed_scaling_factor, NUM_EXPERTS: tl.constexpr,
           BLOCK_N: tl.constexpr, launch_pdl: tl.constexpr):
    pass
"""


class Tensor(jt.Var):
    def __init__(self, cuda=True):
        self.is_cuda = cuda


class Kernel:
    def __init__(self, fn):
        self.fn = fn
        self.signature = inspect.signature(fn)
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            return 'original-result'
        return launch


@pytest.fixture
def kernel(monkeypatch):
    tl = SimpleNamespace(constexpr=object())
    namespace = {'tl': tl}
    exec(compile(SOURCE, '<DSV4 metadata fixture>', 'exec'), namespace)
    original = Kernel(namespace['kernel'])
    module = SimpleNamespace(_dsv4_topk_kernel=original, tl=tl,
                             current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False))
    monkeypatch.setattr(impl.inspect, 'getsource', lambda obj: SOURCE if callable(obj) else 'module')
    monkeypatch.setattr(impl, '_MODULE_SHA256', hashlib.sha256(b'module').hexdigest())
    monkeypatch.setattr(impl, '_KERNEL_SHA256', hashlib.sha256(SOURCE.encode()).hexdigest())
    monkeypatch.setattr(impl, '_native_cuda', lambda: True)
    return module, original


def owner():
    return runtime_hook(('dsv4-launch-test', uuid4().hex))


def arguments():
    return [Tensor() for _ in range(4)] + [1.5]


@pytest.mark.parametrize('all_keywords', [False, True])
def test_original_arguments_grid_options_and_result(kernel, all_keywords):
    module, original = kernel
    args = arguments()
    with owner() as transaction:
        assert impl.patch_dsv4_launch(module)
        wrapper = module._dsv4_topk_kernel
        assert wrapper.fn is original.fn and wrapper.signature is original.signature
        if all_keywords:
            kw = dict(zip(impl._PARAMETERS, args + [384, 512, False]))
            result = wrapper[(9,)](**kw, num_warps=1, num_stages=2)
        else:
            result = wrapper[(9,)](*args, NUM_EXPERTS=384, BLOCK_N=512,
                                   launch_pdl=False, num_warps=1, num_stages=2)
        assert result == 'original-result'
        assert original.calls == [((9,), tuple(args + [384, 512, False]),
                                   {'num_warps': 1, 'num_stages': 2})]
        assert not impl.patch_dsv4_launch(module)
        transaction.rollback()
    assert module._dsv4_topk_kernel is original


@pytest.mark.parametrize('index', range(4))
@pytest.mark.parametrize('kind', ['cpu', 'non_tensor'])
def test_outside_cuda_tensor_scope_delegates_unchanged(kernel, index, kind):
    module, original = kernel
    args = arguments()
    args[index] = Tensor(False) if kind == 'cpu' else object()
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False, num_warps=1)
    with owner() as transaction:
        impl.patch_dsv4_launch(module)
        module._dsv4_topk_kernel[(1,)](*args, **kwargs)
        assert original.calls == [((1,), tuple(args), kwargs)]
        transaction.rollback()


@pytest.mark.parametrize('case', ['true', 'missing', 'other_backend', 'pdl_platform'])
def test_other_launch_paths_are_not_rewritten(kernel, monkeypatch, case):
    module, original = kernel
    args = arguments()
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False)
    if case == 'true':
        kwargs['launch_pdl'] = True
    if case == 'missing':
        kwargs.pop('launch_pdl')
    if case == 'other_backend':
        monkeypatch.setattr(impl, '_native_cuda', lambda: False)
    if case == 'pdl_platform':
        module.current_platform.is_arch_support_pdl = lambda: True
    with owner() as transaction:
        impl.patch_dsv4_launch(module)
        module._dsv4_topk_kernel[(1,)](*args, **kwargs)
        assert original.calls == [((1,), tuple(args), kwargs)]
        transaction.rollback()


@pytest.mark.parametrize('case', ['missing_block', 'missing_experts', 'duplicate_experts'])
def test_bad_binding_rejected_before_original_launch(kernel, case):
    module, original = kernel
    args = arguments()
    kwargs = dict(NUM_EXPERTS=256, BLOCK_N=256, launch_pdl=False)
    if case == 'missing_block':
        kwargs.pop('BLOCK_N')
    if case == 'missing_experts':
        kwargs.pop('NUM_EXPERTS')
    if case == 'duplicate_experts':
        args += [256, 256, False]
    with owner() as transaction:
        impl.patch_dsv4_launch(module)
        with pytest.raises(TypeError):
            module._dsv4_topk_kernel[(1,)](*args, **kwargs)
        assert original.calls == []
        transaction.rollback()


@pytest.mark.parametrize('case', ['module_source', 'kernel_source', 'signature', 'annotation', 'default'])
def test_drift_rejected_without_partial_installation(kernel, monkeypatch, case):
    module, original = kernel
    if case == 'module_source':
        monkeypatch.setattr(impl, '_MODULE_SHA256', '0' * 64)
    if case == 'kernel_source':
        monkeypatch.setattr(impl, '_KERNEL_SHA256', '0' * 64)
    if case == 'signature':
        original.signature = inspect.Signature()
    if case == 'annotation':
        original.fn.__annotations__['launch_pdl'] = object()
        original.signature = inspect.signature(original.fn)
    if case == 'default':
        original.fn.__defaults__ = (False,)
        original.signature = inspect.signature(original.fn)
    with owner():
        with pytest.raises(RuntimeError, match='source/signature changed'):
            impl.patch_dsv4_launch(module)
        assert module._dsv4_topk_kernel is original


def test_foreign_replacement_not_clobbered_on_rollback(kernel):
    module, _ = kernel
    foreign = object()
    with pytest.raises(TransactionConflict):
        with owner():
            impl.patch_dsv4_launch(module)
            module._dsv4_topk_kernel = foreign
            raise ValueError('force rollback')
    assert module._dsv4_topk_kernel is foreign


def test_module_without_cuda_kernel_is_not_modified():
    module = SimpleNamespace()
    assert impl.patch_dsv4_launch(module) is False
    assert vars(module) == {}


# The fixed Q/KV RMSNorm has its own source-guarded launch boundary. It does
# not change the DSV4 patch or the Framework's general launch-option handling.
QKV_SOURCE = """def kernel(q_ptr,q_out_ptr,q_weight_ptr,q_in_stride,q_out_stride,
           kv_ptr,kv_out_ptr,kv_weight_ptr,kv_in_stride,kv_out_stride,eps,
           Q_SIZE:tl.constexpr,KV_SIZE:tl.constexpr,BLOCK_SIZE:tl.constexpr,
           launch_pdl:tl.constexpr):
    pass
"""


@pytest.fixture
def qkv_kernel(monkeypatch):
    from jittor_vllm import qkv_rmsnorm_launch as op
    tl=SimpleNamespace(constexpr=object());ns={'tl':tl}
    exec(compile(QKV_SOURCE,'<QKV metadata fixture>','exec'),ns)
    original=Kernel(ns['kernel'])
    module=SimpleNamespace(_fused_q_kv_rmsnorm_kernel=original,tl=tl,
                           current_platform=SimpleNamespace(is_arch_support_pdl=lambda:False))
    monkeypatch.setattr(op.inspect,'getsource',lambda obj:QKV_SOURCE if callable(obj)else'qkv-module')
    monkeypatch.setattr(op,'_MODULE_SHA256',hashlib.sha256(b'qkv-module').hexdigest())
    monkeypatch.setattr(op,'_KERNEL_SHA256',hashlib.sha256(QKV_SOURCE.encode()).hexdigest())
    monkeypatch.setattr(op,'_native_cuda',lambda:True)
    return op,module,original


def qkv_args():
    return[Tensor(),Tensor(),Tensor(),768,192,Tensor(),Tensor(),Tensor(),768,576,1.e-6]


@pytest.mark.parametrize('keywords',[False,True])
def test_qkv_rmsnorm_preserves_kernel_arguments_options_and_ownership(qkv_kernel,keywords):
    op,module,original=qkv_kernel;args=qkv_args();kw=dict(Q_SIZE=192,KV_SIZE=576,BLOCK_SIZE=1024,launch_pdl=False)
    expected=tuple(args+[192,576,1024,False])
    with owner()as tx:
        assert op.patch_qkv_rmsnorm_launch(module)
        wrapper=module._fused_q_kv_rmsnorm_kernel
        assert wrapper.fn is original.fn and wrapper.signature is original.signature
        if keywords:kw.update(zip(op._PARAMETERS[:11],args));args=[]
        assert wrapper[(17,2)](*args,**kw,num_warps=4,num_stages=2)=='original-result'
        assert original.calls==[((17,2),expected,{'num_warps':4,'num_stages':2})]
        assert not op.patch_qkv_rmsnorm_launch(module)
        tx.rollback()
    assert module._fused_q_kv_rmsnorm_kernel is original


@pytest.mark.parametrize('case',['pdl_true','pdl_missing','pdl_platform','other_backend','cpu','non_tensor'])
def test_qkv_rmsnorm_outside_scope_delegates_unchanged(qkv_kernel,monkeypatch,case):
    op,module,original=qkv_kernel;args=qkv_args();kw=dict(Q_SIZE=192,KV_SIZE=576,BLOCK_SIZE=1024,launch_pdl=False)
    if case=='pdl_true':kw['launch_pdl']=True
    if case=='pdl_missing':kw.pop('launch_pdl')
    if case=='pdl_platform':module.current_platform.is_arch_support_pdl=lambda:True
    if case=='other_backend':monkeypatch.setattr(op,'_native_cuda',lambda:False)
    if case=='cpu':args[5]=Tensor(False)
    if case=='non_tensor':args[7]=object()
    with owner()as tx:
        op.patch_qkv_rmsnorm_launch(module)
        module._fused_q_kv_rmsnorm_kernel[(1,2)](*args,**kw)
        assert original.calls==[((1,2),tuple(args),kw)]
        tx.rollback()


@pytest.mark.parametrize('case',['missing_block','missing_weight','duplicate_size','unknown_option'])
def test_qkv_rmsnorm_binding_rejection_before_launch(qkv_kernel,case):
    op,module,original=qkv_kernel;args=qkv_args();kw=dict(Q_SIZE=192,KV_SIZE=576,BLOCK_SIZE=1024,launch_pdl=False)
    if case=='missing_block':kw.pop('BLOCK_SIZE')
    if case=='missing_weight':args.pop(7)
    if case=='duplicate_size':args+=[192]
    if case=='unknown_option':kw['not_kernel_option']=4
    with owner()as tx:
        op.patch_qkv_rmsnorm_launch(module)
        if case=='unknown_option':
            module._fused_q_kv_rmsnorm_kernel[(1,2)](*args,**kw)
            assert original.calls[0][2]=={'not_kernel_option':4}
        else:
            with pytest.raises(TypeError):module._fused_q_kv_rmsnorm_kernel[(1,2)](*args,**kw)
            assert original.calls==[]
        tx.rollback()


@pytest.mark.parametrize('case',['module','kernel','signature','annotation','default'])
def test_qkv_rmsnorm_source_drift_rejected_atomically(qkv_kernel,monkeypatch,case):
    op,module,original=qkv_kernel
    if case=='module':monkeypatch.setattr(op,'_MODULE_SHA256','0'*64)
    if case=='kernel':monkeypatch.setattr(op,'_KERNEL_SHA256','0'*64)
    if case=='signature':original.signature=inspect.Signature()
    if case=='annotation':
        original.fn.__annotations__['launch_pdl']=object();original.signature=inspect.signature(original.fn)
    if case=='default':
        original.fn.__defaults__=(False,);original.signature=inspect.signature(original.fn)
    with owner():
        with pytest.raises(RuntimeError,match='source/signature changed'):op.patch_qkv_rmsnorm_launch(module)
    assert module._fused_q_kv_rmsnorm_kernel is original


def test_qkv_rmsnorm_rollback_does_not_overwrite_foreign_replacement(qkv_kernel):
    op,module,_=qkv_kernel;foreign=object()
    with pytest.raises(TransactionConflict):
        with owner():
            op.patch_qkv_rmsnorm_launch(module)
            module._fused_q_kv_rmsnorm_kernel=foreign
            raise ValueError('force rollback')
    assert module._fused_q_kv_rmsnorm_kernel is foreign


@pytest.fixture
def kda_kernels(monkeypatch):
    from jittor_vllm import kda_metadata_launch as op
    tl = SimpleNamespace(constexpr=object())
    module = SimpleNamespace(tl=tl, current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False))
    sources = {}
    definitions = {}
    for name, (_, parameters, tensors, constexpr) in op._KERNELS.items():
        signature = ','.join(p + (': tl.constexpr' if p in constexpr else '') for p in parameters)
        source = 'def kernel(' + signature + '):\n    pass\n'
        ns = {'tl': tl}
        exec(compile(source, '<KDA metadata fixture>', 'exec'), ns)
        original = Kernel(ns['kernel'])
        original.do_not_specialize = ['num_requests'] if 'aligned' in name else ['num_spec_decodes', 'batch_size']
        setattr(module, name, original)
        sources[original.fn] = source
        definitions[name] = (hashlib.sha256(source.encode()).hexdigest(), parameters, tensors, constexpr)
    module._sync_calls = []
    # Host suite exposes an intentionally minimal, opaque Jittor test double.
    monkeypatch.setattr(op.jt, 'sync_all', lambda: module._sync_calls.append('sync'), raising=False)
    monkeypatch.setattr(op, '_KERNELS', definitions)
    monkeypatch.setattr(op, '_MODULE_SHA256', hashlib.sha256(b'kda-module').hexdigest())
    monkeypatch.setattr(inspect, 'getsource', lambda obj: sources[obj] if callable(obj) else 'kda-module')
    monkeypatch.setattr(op, '_native_cuda', lambda: True)
    return op, module, {n: getattr(module, n) for n in definitions}


@pytest.mark.parametrize('name', ['_get_aligned_state_indices_kernel', '_stage_spec_decode_metadata_kernel'])
@pytest.mark.parametrize('keywords', [False, True, 'positionals'])
def test_kda_launch_preserves_arguments_metadata_and_owned_rollback(kda_kernels, name, keywords):
    op, module, originals = kda_kernels
    original = originals[name]
    _, parameters, tensors, _ = op._KERNELS[name]
    values = [Tensor() if p in tensors else False if p == 'launch_pdl' else 3 for p in parameters]
    with owner() as tx:
        assert op.patch_kda_metadata_launch(module)
        wrapped = getattr(module, name)
        assert wrapped.fn is original.fn and wrapped.signature is original.signature
        assert wrapped.do_not_specialize is original.do_not_specialize
        args, kwargs = ([], dict(zip(parameters, values))) if keywords else (values[:len(tensors)], dict(zip(parameters[len(tensors):], values[len(tensors):])))
        if keywords == 'positionals': args, kwargs = values, {}
        assert wrapped[(3,)](*args, **kwargs, num_warps=1, num_stages=2) == 'original-result'
        assert original.calls == [((3,), tuple(values), {'num_warps': 1, 'num_stages': 2})]
        assert module._sync_calls == (['sync'] if 'stage' in name else [])
        assert not op.patch_kda_metadata_launch(module)
        tx.rollback()
    assert all(getattr(module, n) is k for n, k in originals.items())


@pytest.mark.parametrize('case', ['module', 'second_source', 'second_signature', 'missing_second', 'mixed_owned'])
def test_kda_drift_rejected_before_either_install(kda_kernels, monkeypatch, case):
    op, module, originals = kda_kernels
    name = list(originals)[1]
    if case == 'module':
        monkeypatch.setattr(op, '_MODULE_SHA256', '0' * 64)
    elif case == 'second_source':
        defs = dict(op._KERNELS)
        _, *rest = defs[name]
        defs[name] = ('0' * 64, *rest)
        monkeypatch.setattr(op, '_KERNELS', defs)
    elif case == 'second_signature':
        originals[name].signature = inspect.Signature()
    elif case == 'missing_second':
        delattr(module, name)
    else:
        setattr(module, name, op._KernelLaunch(originals[name], module.current_platform, op._KERNELS[name][2]))
    before = {n: getattr(module, n, None) for n in originals}
    with owner():
        with pytest.raises(RuntimeError, match='source/signature changed'):
            op.patch_kda_metadata_launch(module)
    assert all(getattr(module, n, None) is obj for n, obj in before.items())


@pytest.mark.parametrize('name', ['_get_aligned_state_indices_kernel', '_stage_spec_decode_metadata_kernel'])
@pytest.mark.parametrize('case', ['pdl_true', 'missing_pdl', 'other_backend', 'pdl_platform', 'cpu', 'non_tensor', 'bad_binding'])
def test_kda_outside_scope_delegates_and_bad_binding_never_launches(kda_kernels, monkeypatch, name, case):
    op, module, originals = kda_kernels
    _, parameters, tensors, _ = op._KERNELS[name]
    values = [Tensor() if p in tensors else 3 for p in parameters[:-1]]
    kwargs = {'launch_pdl': False}
    if case == 'pdl_true': kwargs['launch_pdl'] = True
    if case == 'missing_pdl': kwargs = {}
    if case == 'other_backend': monkeypatch.setattr(op, '_native_cuda', lambda: False)
    if case == 'pdl_platform': module.current_platform.is_arch_support_pdl = lambda: True
    if case == 'cpu': values[0] = Tensor(False)
    if case == 'non_tensor': values[0] = object()
    if case == 'bad_binding': values.pop()
    with owner() as tx:
        op.patch_kda_metadata_launch(module)
        wrapped = getattr(module, name)
        if case == 'bad_binding':
            with pytest.raises(TypeError): wrapped[(1,)](*values, **kwargs)
            assert originals[name].calls == []
            assert module._sync_calls == []
        else:
            wrapped[(1,)](*values, **kwargs)
            assert originals[name].calls == [((1,), tuple(values), kwargs)]
        tx.rollback()


def test_kda_rollback_does_not_clobber_foreign_replacement(kda_kernels):
    op, module, _ = kda_kernels
    foreign = object()
    name = next(iter(op._KERNELS))
    with pytest.raises(TransactionConflict):
        with owner():
            op.patch_kda_metadata_launch(module)
            setattr(module, name, foreign)
            raise ValueError('rollback')
    assert getattr(module, name) is foreign


def test_kda_no_kernels_no_mutation():
    from jittor_vllm import kda_metadata_launch as op
    module = SimpleNamespace()
    assert not op.patch_kda_metadata_launch(module)
    assert vars(module) == {}


@pytest.fixture
def gather_kernel(monkeypatch):
    from jittor_vllm import kda_metadata_launch as op
    tl = SimpleNamespace(constexpr=object())
    source = 'def kernel(' + ','.join(
        p + (': tl.constexpr' if p in op._GATHER_PARAMETERS[-3:] else '')
        for p in op._GATHER_PARAMETERS) + '):\n    pass\n'
    namespace = {'tl': tl}
    exec(compile(source, '<state gather fixture>', 'exec'), namespace)
    original = Kernel(namespace['kernel'])
    module = SimpleNamespace(_gather_initial_states_kernel=original, tl=tl,
                             current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False))
    monkeypatch.setattr(op, '_GATHER_MODULE_SHA256', hashlib.sha256(b'gather-module').hexdigest())
    monkeypatch.setattr(op, '_GATHER_KERNEL_SHA256', hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(inspect, 'getsource', lambda obj: source if callable(obj) else 'gather-module')
    monkeypatch.setattr(op, '_native_cuda', lambda: True)
    syncs = []
    monkeypatch.setattr(op.jt, 'sync_all', lambda: syncs.append(True), raising=False)
    return op, module, original, syncs


@pytest.mark.parametrize('style', ['mixed', 'keywords', 'positional'])
def test_gather_initial_states_owned_binding_and_no_sync(gather_kernel, style):
    op, module, original, syncs = gather_kernel
    values = [Tensor() for _ in range(4)] + [13, 2, 2, 7, 8, False]
    args, kw = values[:7], dict(zip(op._GATHER_PARAMETERS[7:], values[7:]))
    if style == 'keywords': args, kw = [], dict(zip(op._GATHER_PARAMETERS, values))
    if style == 'positional': args, kw = values, {}
    grid = lambda meta: (1, 3)
    with owner() as tx:
        assert op.patch_gather_initial_states_launch(module)
        wrapped = module._gather_initial_states_kernel
        assert wrapped.fn is original.fn and wrapped.signature is original.signature
        assert wrapped[grid](*args, **kw, num_warps=8, num_stages=1) == 'original-result'
        assert original.calls == [(grid, tuple(values), dict(num_warps=8, num_stages=1))]
        assert not op.patch_gather_initial_states_launch(module)
        assert syncs == []
        tx.rollback()
    assert module._gather_initial_states_kernel is original


@pytest.mark.parametrize('case', ['pdl_true', 'missing_pdl', 'other_backend', 'pdl_platform', 'cpu', 'non_tensor', 'missing_size', 'duplicate_pdl'])
def test_gather_initial_states_delegation_and_binding_rejection(gather_kernel, monkeypatch, case):
    op, module, original, syncs = gather_kernel
    args = [Tensor() for _ in range(4)] + [13, 2, 2]
    kw = dict(row_size=7, BLOCK_SIZE=8, launch_pdl=False)
    if case == 'pdl_true': kw['launch_pdl'] = True
    if case == 'missing_pdl': kw.pop('launch_pdl')
    if case == 'other_backend': monkeypatch.setattr(op, '_native_cuda', lambda: False)
    if case == 'pdl_platform': module.current_platform.is_arch_support_pdl = lambda: True
    if case == 'cpu': args[0] = Tensor(False)
    if case == 'non_tensor': args[2] = object()
    if case == 'missing_size': kw.pop('row_size')
    if case == 'duplicate_pdl': args += [7, 8, False]; kw = {'launch_pdl': False}
    with owner() as tx:
        op.patch_gather_initial_states_launch(module)
        wrapped = module._gather_initial_states_kernel
        if case in ('missing_size', 'duplicate_pdl'):
            with pytest.raises(TypeError): wrapped[(1, 3)](*args, **kw)
            assert original.calls == []
        else:
            wrapped[(1, 3)](*args, **kw)
            assert original.calls == [((1, 3), tuple(args), kw)]
        assert syncs == []
        tx.rollback()


@pytest.mark.parametrize('case', ['module_source', 'kernel_source', 'signature', 'annotation', 'default'])
def test_gather_initial_states_source_signature_guards(gather_kernel, monkeypatch, case):
    op, module, original, _ = gather_kernel
    if case == 'module_source': monkeypatch.setattr(op, '_GATHER_MODULE_SHA256', '0' * 64)
    elif case == 'kernel_source': monkeypatch.setattr(op, '_GATHER_KERNEL_SHA256', '0' * 64)
    elif case == 'signature': original.signature = inspect.Signature()
    else:
        sig = inspect.signature(original.fn)
        parameters = list(sig.parameters.values())
        parameters[-1] = parameters[-1].replace(**({'annotation': object()} if case == 'annotation' else {'default': False}))
        original.fn.__signature__ = original.signature = sig.replace(parameters=parameters)
    with owner():
        with pytest.raises(RuntimeError, match='source/signature changed'):
            op.patch_gather_initial_states_launch(module)
    assert module._gather_initial_states_kernel is original
    assert original.calls == []


def test_gather_initial_states_foreign_owner_and_absence(gather_kernel):
    op, module, _, _ = gather_kernel
    assert not op.patch_gather_initial_states_launch(SimpleNamespace())
    foreign = object()
    with pytest.raises(TransactionConflict):
        with owner():
            op.patch_gather_initial_states_launch(module)
            module._gather_initial_states_kernel = foreign
            raise ValueError('rollback')
    assert module._gather_initial_states_kernel is foreign


@pytest.fixture
def recurrent_kernels(monkeypatch):
    from jittor_vllm import kda_metadata_launch as op
    tl = SimpleNamespace(constexpr=object())
    sources = {}
    class Leaf(Kernel):
        def __init__(self, fn):
            super().__init__(fn)
            self.arg_names = list(self.signature.parameters)
        def run(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return 'original-result'
    class Heuristics:
        def __init__(self, fn, values):
            self.fn, self.values, self.arg_names = fn, values, fn.arg_names
        def run(self, *args, **kwargs):
            for name, fn in self.values.items():
                kwargs[name] = fn({**dict(zip(self.arg_names, args)), **kwargs})
            return self.fn.run(*args, **kwargs)
    def make(parameters, constexpr):
        source = 'def kernel(' + ','.join(p + (': tl.constexpr' if p in constexpr else '') for p in parameters) + '):\n    pass\n'
        namespace = {'tl': tl};exec(compile(source, '<recurrent fixture>', 'exec'), namespace)
        leaf = Leaf(namespace['kernel']);sources[leaf.fn] = source
        return leaf, hashlib.sha256(source.encode()).hexdigest()
    dense, dense_hash = make(op._RECURRENT_PARAMETERS, op._RECURRENT_CONSTEXPR)
    packed, packed_hash = make(op._PACKED_RECURRENT_PARAMETERS, op._PACKED_RECURRENT_CONSTEXPR)
    values = {'IS_SPEC_DECODING': lambda args: args['num_accepted_tokens'] is not None,
              'HAS_DT_BIAS': lambda args: args['dt_bias'] is not None,
              'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None}
    for name, fn in values.items(): sources[fn] = 'heuristic:' + name
    original = Heuristics(dense, values)
    module = SimpleNamespace(fused_recurrent_kda_fwd_kernel=original,
        fused_recurrent_kda_packed_decode_kernel=packed, tl=tl,
        current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False),
        triton=SimpleNamespace(heuristics=lambda values: lambda fn: Heuristics(fn, values)))
    monkeypatch.setattr(op, '_RECURRENT_MODULE_SHA256', hashlib.sha256(b'recurrent-module').hexdigest())
    monkeypatch.setattr(op, '_RECURRENT_KERNEL_SHA256', dense_hash)
    monkeypatch.setattr(op, '_PACKED_RECURRENT_KERNEL_SHA256', packed_hash)
    monkeypatch.setattr(op, '_RECURRENT_HEURISTIC_SHA256', {n:hashlib.sha256(sources[f].encode()).hexdigest() for n,f in values.items()})
    monkeypatch.setattr(inspect, 'getsource', lambda obj: sources.get(obj, 'foreign') if callable(obj) else 'recurrent-module')
    monkeypatch.setattr(op, '_native_cuda', lambda: True)
    syncs=[];monkeypatch.setattr(op.jt, 'sync_all', lambda: syncs.append('sync'), raising=False)
    return op,module,original,dense,packed,syncs


def recurrent_arguments(op):
    kw = {n: Tensor() if n in op._RECURRENT_TENSORS else 3 for n in op._RECURRENT_PARAMETERS}
    kw.update(A_log=None,dt_bias=None,num_accepted_tokens=None,lower_bound=None,launch_pdl=False)
    return kw


@pytest.mark.parametrize('stages', [2,3,4])
@pytest.mark.parametrize('mixed', [False,True])
def test_kda_recurrent_launch_preserves_both_stage_roles_and_original_heuristics(recurrent_kernels, stages, mixed):
    op,module,original,dense,packed,syncs=recurrent_kernels
    kw=recurrent_arguments(op);kw['num_stages']=stages
    args=tuple(kw.pop(n) for n in op._RECURRENT_PARAMETERS[:5]) if mixed else ()
    with owner() as tx:
        assert op.patch_kda_recurrent_launch(module)
        wrapped=module.fused_recurrent_kda_fwd_kernel
        assert wrapped.values is original.values and wrapped.fn.fn is dense.fn
        assert wrapped.run(*args,**kw,grid=(2,),num_warps=1)=='original-result'
        positional,options=dense.calls[0]
        assert options==dict(grid=(2,),warmup=False,num_warps=1)
        # Bound kernel parameters (including declared num_stages/launch_pdl) are
        # passed positionally so modern bridges never receive duplicate kwargs.
        bound=dense.signature.bind(*positional)
        assert bound.arguments['num_stages']==stages
        assert bound.arguments['launch_pdl'] is False
        assert bound.arguments['IS_SPEC_DECODING'] is False
        assert bound.arguments['HAS_DT_BIAS'] is False
        assert bound.arguments['USE_LOWER_BOUND'] is False
        assert syncs==['sync'] and not packed.calls
        assert not op.patch_kda_recurrent_launch(module)
        tx.rollback()
    assert module.fused_recurrent_kda_fwd_kernel is original
    assert module.fused_recurrent_kda_packed_decode_kernel is packed


@pytest.mark.parametrize('case',['cpu','non_tensor','other_backend','pdl_platform','pdl_true','missing_pdl','warmup','positional_stage'])
def test_kda_recurrent_launch_outside_scope_retains_original_call(recurrent_kernels,monkeypatch,case):
    op,module,original,dense,_,syncs=recurrent_kernels
    kw=recurrent_arguments(op);args=()
    if case=='cpu':kw['state']=Tensor(False)
    if case=='non_tensor':kw['q']=object()
    if case=='other_backend':monkeypatch.setattr(op,'_native_cuda',lambda:False)
    if case=='pdl_platform':module.current_platform.is_arch_support_pdl=lambda:True
    if case=='pdl_true':kw['launch_pdl']=True
    if case=='missing_pdl':kw.pop('launch_pdl')
    if case=='positional_stage':args=tuple(kw.values());kw={}
    with owner() as tx:
        op.patch_kda_recurrent_launch(module)
        # Direct leaf call isolates delegation from original outer heuristics.
        module.fused_recurrent_kda_fwd_kernel.fn.run(*args,**kw,grid=(1,),warmup=case=='warmup')
        assert dense.calls==[(args,dict(kw,grid=(1,),warmup=case=='warmup'))]
        assert syncs==[]
        tx.rollback()


@pytest.mark.parametrize('case',['module','dense_source','packed_source','signature','annotation','heuristic_keys','heuristic_function','missing_packed'])
def test_kda_recurrent_launch_all_source_guards_before_either_install(recurrent_kernels,monkeypatch,case):
    op,module,original,dense,packed,syncs=recurrent_kernels
    if case=='module':monkeypatch.setattr(op,'_RECURRENT_MODULE_SHA256','0'*64)
    if case=='dense_source':monkeypatch.setattr(op,'_RECURRENT_KERNEL_SHA256','0'*64)
    if case=='packed_source':monkeypatch.setattr(op,'_PACKED_RECURRENT_KERNEL_SHA256','0'*64)
    if case=='signature':dense.signature=inspect.Signature()
    if case=='annotation':
        sig=dense.signature;ps=list(sig.parameters.values());ps[-2]=ps[-2].replace(annotation=object());dense.fn.__signature__=dense.signature=sig.replace(parameters=ps)
    if case=='heuristic_keys':original.values.pop('HAS_DT_BIAS')
    if case=='heuristic_function':original.values['HAS_DT_BIAS']=lambda args: True
    if case=='missing_packed':module.fused_recurrent_kda_packed_decode_kernel=None
    before=vars(module).copy()
    with owner():
        with pytest.raises(RuntimeError,match='source/signature changed'):op.patch_kda_recurrent_launch(module)
    assert vars(module)==before and syncs==[]


@pytest.mark.parametrize('case',['missing_stage','duplicate_stage'])
def test_kda_recurrent_launch_bad_binding_never_writes(recurrent_kernels,case):
    op,module,_,dense,_,syncs=recurrent_kernels
    kw=recurrent_arguments(op);args=()
    if case=='missing_stage':kw.pop('H')
    else:args=tuple(kw.values())
    with owner() as tx:
        op.patch_kda_recurrent_launch(module)
        with pytest.raises(TypeError):module.fused_recurrent_kda_fwd_kernel.fn.run(*args,**kw,grid=(1,))
        assert not dense.calls and not syncs
        tx.rollback()


def test_kda_recurrent_launch_foreign_owner_conflict(recurrent_kernels):
    op,module,_,_,_,_=recurrent_kernels;foreign=object()
    with pytest.raises(TransactionConflict):
        with owner():
            op.patch_kda_recurrent_launch(module)
            module.fused_recurrent_kda_fwd_kernel=foreign
            raise ValueError('rollback')
    assert module.fused_recurrent_kda_fwd_kernel is foreign


@pytest.mark.parametrize('case',['subclass','instance_run'])
def test_kda_recurrent_launch_rejects_foreign_outer_behavior(recurrent_kernels,case):
    op,module,original,_,packed,syncs=recurrent_kernels
    if case=='subclass':
        class Foreign(type(original)):
            def run(self,*args,**kwargs): return 'foreign-result'
        original=Foreign(original.fn,original.values)
        module.fused_recurrent_kda_fwd_kernel=original
    else:
        original.run=lambda *args,**kwargs:'foreign-result'
    with owner():
        with pytest.raises(RuntimeError,match='ownership changed'):op.patch_kda_recurrent_launch(module)
    assert module.fused_recurrent_kda_fwd_kernel is original
    assert module.fused_recurrent_kda_packed_decode_kernel is packed
    assert syncs==[]
