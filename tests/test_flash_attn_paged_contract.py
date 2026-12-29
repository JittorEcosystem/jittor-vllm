"""Public FA2 keyword routing; no numerical or device acceptance here."""
from types import SimpleNamespace

import jittor as jt
import pytest
from jittor_vllm import flash_attn as bundle
from jittor_vllm import flash_attn_paged as paged


class Tensor(jt.Var):
    next_pointer = 100000
    def __init__(self, shape, dtype="bfloat16", device="cuda:0"):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith("cuda")
        self.pointer = Tensor.next_pointer
        Tensor.next_pointer += 10000000
        self.contiguous = True
    def is_contiguous(self):return self.contiguous
    def data_ptr(self):return self.pointer
    def numel(self):
        size = 1
        for n in self.shape:size *= n
        return size
    def element_size(self):return 4 if self.dtype == "int32" else 2


def inputs():
    return dict(q=Tensor((135,8,128)),k=Tensor((2048,16,2,128)),
                v=Tensor((2048,16,2,128)),cu_seqlens_q=Tensor((4,),"int32"),
                seqused_k=Tensor((3,),"int32"),block_table=Tensor((3,83),"int32"),
                max_seqlen_q=129,max_seqlen_k=1328,causal=True,fa_version=2,
                out=Tensor((135,8,128)))


@pytest.fixture(autouse=True)
def enable_cuda(monkeypatch):
    monkeypatch.setattr(jt,'sync_all',lambda *a:None,raising=False)
    monkeypatch.setattr(paged,'_clear_empty_rows',lambda *args:None)
    monkeypatch.setattr(jt.capability,"accelerator",lambda name:
        SimpleNamespace(enabled=True,evidence={"build_backend":"cuda"}))


def test_public_keywords_forward_original_storage(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(paged,"_upstream",lambda:lambda **kw:calls.append(kw))
    result=bundle.flash_attn_varlen_func(**args)
    assert result is args['out']
    for name in ('q','k','v','out','cu_seqlens_q','seqused_k','block_table'):
        assert calls[0][name] is args[name]
    assert calls[0]['causal'] is True
    assert calls[0]['softmax_scale']==128**-.5
    assert calls[0]['window_size']==(-1,-1)


def test_legacy_packed_arguments_still_bind_before_paged_routing(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(paged,"_upstream",lambda:lambda **kw:calls.append(kw))
    q,k,v,cu=(args.pop(n)for n in ('q','k','v','cu_seqlens_q'))
    assert bundle.flash_attn_varlen_func(q,k,v,cu,**args) is args['out']
    assert calls[0]['q'] is q


@pytest.mark.parametrize('case,error',[
    ('both_k_lengths',ValueError),('missing_used',ValueError),
    ('cpu',NotImplementedError),('device',ValueError),('dtype',NotImplementedError),
    ('gqa',ValueError),('metadata',ValueError),('shape',ValueError),
    ('max_length',ValueError),('stride',NotImplementedError),('out_shape',ValueError),
    ('alias',ValueError),('quantization',NotImplementedError),('window',NotImplementedError),
    ('fa3',NotImplementedError),('softcap',NotImplementedError),('lse_type',NotImplementedError),
    ('dropout',NotImplementedError),('unknown',TypeError)])
def test_invalid_or_unimplemented_form_fails_before_kernel(monkeypatch,case,error):
    args=inputs()
    if case=='both_k_lengths':args['cu_seqlens_k']=Tensor((4,),'int32')
    if case=='missing_used':args.pop('seqused_k')
    if case=='cpu':args['q'].is_cuda=False
    if case=='device':args['k'].device='cuda:1'
    if case=='dtype':args['v'].dtype='float32'
    if case=='gqa':args['q'].shape=(135,7,128)
    if case=='metadata':args['seqused_k'].dtype='int64'
    if case=='shape':args['v'].shape=(2048,16,3,128)
    if case=='max_length':args['max_seqlen_k']=2000
    if case=='stride':args['k'].contiguous=False
    if case=='out_shape':args['out'].shape=(1,8,128)
    if case=='alias':args['out'].pointer=args['q'].pointer
    if case=='quantization':args['q_descale']=object()
    if case=='window':args['window_size']=(255,1)
    if case=='fa3':args['fa_version']=3
    if case=='softcap':args['softcap']=30.
    if case=='lse_type':args['return_softmax_lse']=1
    if case=='dropout':args['dropout_p']=.1
    if case=='unknown':args['made_up_option']=1
    def reject():raise AssertionError('invalid call reached kernel import')
    monkeypatch.setattr(paged,'_upstream',reject)
    with pytest.raises(error):bundle.flash_attn_varlen_func(**args)


def test_duplicate_q_keyword_rejected():
    args=inputs()
    with pytest.raises(TypeError,match='multiple values'):
        bundle.flash_attn_varlen_func(query=args['q'],**args)


def test_missing_q_rejected():
    args=inputs();args.pop('q')
    with pytest.raises(TypeError,match='missing required'):
        bundle.flash_attn_varlen_func(**args)


def test_upstream_source_drift_rejected(monkeypatch):
    paged._upstream.cache_clear()
    monkeypatch.setattr(paged,'import_module',lambda name:SimpleNamespace(unified_attention=inputs))
    with pytest.raises(RuntimeError,match='source changed'):paged._upstream()
    paged._upstream.cache_clear()


def test_empty_row_guard_is_scoped_to_causal_and_original_output(monkeypatch):
    args=inputs();calls=[]
    monkeypatch.setattr(paged,'_upstream',lambda:lambda **kw:None)
    monkeypatch.setattr(paged,'_clear_empty_rows',lambda *a:calls.append(a))
    assert bundle.flash_attn_varlen_func(**args) is args['out']
    assert calls==[(args['out'],args['cu_seqlens_q'],args['seqused_k'],129)]
    calls.clear();args['causal']=False
    assert bundle.flash_attn_varlen_func(**args) is args['out'] and not calls


@pytest.mark.parametrize('window',[(0,0),(63,0),(255,0),(-1,0),(2**31-2,0)])
def test_causal_window_forwards_exact_bounds_and_original_storage(monkeypatch,window):
    args=inputs();args['window_size']=window;calls=[]
    monkeypatch.setattr(paged,'_upstream',lambda:lambda **kw:calls.append(kw))
    assert bundle.flash_attn_varlen_func(**args)is args['out']
    assert calls[0]['window_size']==window and calls[0]['causal']is True
    for name in ('q','k','v','out','cu_seqlens_q','seqused_k','block_table'):
        assert calls[0][name]is args[name]


@pytest.mark.parametrize('window,causal,error',[
    ((63,0),False,NotImplementedError),((63,1),True,NotImplementedError),
    ((63,-1),True,NotImplementedError),((-2,0),True,NotImplementedError),
    ((2**31-1,0),True,NotImplementedError),((True,0),True,ValueError),
    ((1.5,0),True,ValueError),((63,),True,ValueError),((63,0,0),True,ValueError)])
def test_window_rejection_precedes_kernel(monkeypatch,window,causal,error):
    args=inputs();args.update(window_size=window,causal=causal)
    monkeypatch.setattr(paged,'_upstream',lambda:pytest.fail('invalid window reached kernel'))
    with pytest.raises(error):bundle.flash_attn_varlen_func(**args)



def test_caller_output_reads_complete_before_external_launch(monkeypatch):
    args=inputs();events=[]
    monkeypatch.setattr(jt,'sync_all',lambda force:events.append(('sync',force)))
    monkeypatch.setattr(paged,'_upstream',lambda:lambda **kw:events.append(('launch',kw['out'])))
    assert bundle.flash_attn_varlen_func(**args)is args['out']
    assert events==[('sync',True),('launch',args['out'])]


def test_lse_route_preserves_inputs_and_sync_before_write(monkeypatch):
    args=inputs();args['return_softmax_lse']=True;events=[]
    monkeypatch.setattr(paged,'_validate_lse_metadata',lambda *a:events.append('validate'))
    monkeypatch.setattr(paged,'_lse_kernel',lambda:lambda **kw:events.append(kw))
    monkeypatch.setattr(paged,'_upstream',lambda:None)
    monkeypatch.setattr(jt,'sync_all',lambda force:events.append('sync'))
    import sys
    lse=Tensor((8,135),'float32')
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(empty=lambda *a,**k:lse,float32='float32'))
    out,result_lse=bundle.flash_attn_varlen_func(**args)
    assert out is args['out'] and result_lse is lse
    assert events[:2]==['validate','sync']
    for name in ('q','k','v','out','cu_seqlens_q','seqused_k','block_table'):
        assert events[2][name]is args[name]
    assert events[2]['lse']is lse


def test_lse_source_drift_rejected_before_import(monkeypatch,tmp_path):
    file=tmp_path/'changed.py';file.write_text('changed')
    paged._lse_kernel.cache_clear()
    monkeypatch.setattr(paged,'import_module',lambda name:SimpleNamespace(__file__=str(file)))
    with pytest.raises(RuntimeError,match='source changed'):paged._lse_kernel()
    paged._lse_kernel.cache_clear()


def test_lse_non_power_of_two_gqa_rejected_before_launch(monkeypatch):
    args=inputs();args['q'].shape=(135,6,128);args['out'].shape=(135,6,128)
    args['return_softmax_lse']=True
    monkeypatch.setattr(paged,'_upstream',lambda:pytest.fail('unsupported GQA reached kernel'))
    with pytest.raises(NotImplementedError,match='power-of-two'):
        bundle.flash_attn_varlen_func(**args)


@pytest.mark.parametrize('case',['offset_start','offset_end','offset_order','query_max',
                                 'used_negative','used_zero','used_max','page_negative','page_range','training'])
def test_lse_metadata_rejected(case):
    import numpy as np
    q,k,v=Tensor((5,4,32)),Tensor((4,16,2,32)),Tensor((4,16,2,32))
    starts=np.array([0,1,5],np.int32);used=np.array([17,2],np.int32)
    pages=np.array([[3,1],[2,0]],np.int32)
    if case=='offset_start':starts[0]=1
    if case=='offset_end':starts[-1]=4
    if case=='offset_order':starts[1]=-1
    if case=='query_max':starts[1]=5
    if case=='used_negative':used[1]=-1
    if case=='used_zero':used[1]=0
    if case=='used_max':used[0]=18
    if case=='page_negative':pages[0,0]=-1
    if case=='page_range':pages[0,0]=4
    if case=='training':q.requires_grad=True
    def tensor(a):return SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:a))
    with pytest.raises(NotImplementedError if case=='training'else ValueError):
        paged._validate_lse_metadata(q,k,v,tensor(starts),tensor(used),tensor(pages),4,17)


@pytest.mark.parametrize('softcap', [50, 50.0])
@pytest.mark.parametrize('causal,window', [(True, (-1, -1)), (False, [-1, -1])])
@pytest.mark.parametrize('return_lse', [False, True])
def test_capped_paged_attention_uses_stable_kernel(monkeypatch, softcap, causal, window, return_lse):
    import sys

    args = inputs()
    events = []
    args.update(softcap=softcap, causal=causal, window_size=window, return_softmax_lse=return_lse)
    monkeypatch.setattr(paged, '_upstream', lambda: lambda **kw: pytest.fail('uncapped kernel'))
    monkeypatch.setattr(paged, '_validate_lse_metadata', lambda *a: events.append('validate'))
    monkeypatch.setattr(paged, '_lse_kernel', lambda: lambda **kw: events.append(kw))
    monkeypatch.setattr(jt, 'sync_all', lambda force: events.append('sync'))
    monkeypatch.setattr(paged, '_clear_empty_rows', lambda *a: pytest.fail('extra output write'))
    lse = Tensor((8, 135), 'float32')
    def allocate(shape, *, dtype, device):
        assert return_lse and shape == lse.shape and dtype == 'float32' and device == args['q'].device
        return lse

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(empty=allocate, float32='float32'))
    result = bundle.flash_attn_varlen_func(**args)
    if return_lse:
        assert result[0] is args['out'] and result[1] is lse
    else:
        assert result is args['out']
    assert len(events) == 3 and events[:2] == ['validate', 'sync']
    launch = events[2]
    assert launch['lse'] is (lse if return_lse else None)
    assert type(launch['softcap']) is float and launch['softcap'] == 50.0
    assert launch['causal'] is causal and launch['window_size'] == (-1, -1)
    for name in ('q', 'k', 'v', 'out', 'cu_seqlens_q', 'seqused_k', 'block_table'):
        assert launch[name] is args[name]


@pytest.mark.parametrize('softcap', [None, 0, 0.0])
def test_plain_uncapped_paged_attention_keeps_upstream_kernel(monkeypatch, softcap):
    args = inputs()
    calls = []
    monkeypatch.setattr(paged, '_upstream', lambda: lambda **kw: calls.append(kw))
    monkeypatch.setattr(paged, '_lse_kernel', lambda: pytest.fail('unexpected derived kernel'))
    assert bundle.flash_attn_varlen_func(**args, softcap=softcap) is args['out']
    assert len(calls) == 1 and calls[0]['softcap'] == 0.0 and 'lse' not in calls[0]


@pytest.mark.parametrize('extra', [
    {'softcap': -50}, {'softcap': 30.0}, {'softcap': float('inf')}, {'softcap': float('nan')},
    {'softcap': '50'}, {'softcap': True}, {'window_size': (255, 0)},
    {'fa_version': 3}, {'dropout_p': .1}, {'alibi_slopes': object()},
])
@pytest.mark.parametrize('return_lse', [False, True])
def test_unsupported_caps_and_combinations_fail_before_output(monkeypatch, extra, return_lse):
    args = inputs()
    args.update(softcap=50, return_softmax_lse=return_lse)
    args.update(extra)
    monkeypatch.setattr(paged, '_upstream', lambda: pytest.fail('unexpected kernel selection'))
    monkeypatch.setattr(jt, 'sync_all', lambda *a: pytest.fail('unexpected synchronization'))
    with pytest.raises(NotImplementedError):
        bundle.flash_attn_varlen_func(**args)


def test_specialized_lse_launcher_wires_2d_pointer_contract(monkeypatch):
    import importlib.util
    from pathlib import Path
    import sys
    import types

    calls = []

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(**kwargs):
                calls.append((grid, kwargs))
            return launch

    triton_mod = types.SimpleNamespace(
        jit=lambda fn: FakeKernel(),
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    tl_mod = types.SimpleNamespace(constexpr=object, int32=object, int64=object)
    fake_modules = {
        'triton': types.ModuleType('triton'),
        'triton.language': types.ModuleType('triton.language'),
        'triton.language.extra': types.ModuleType('triton.language.extra'),
        'triton.language.extra.cuda': types.SimpleNamespace(libdevice=object()),
        'vllm': types.ModuleType('vllm'),
        'vllm.triton_utils': types.SimpleNamespace(tl=tl_mod, triton=triton_mod),
        'vllm.v1': types.ModuleType('vllm.v1'),
        'vllm.v1.attention': types.ModuleType('vllm.v1.attention'),
        'vllm.v1.attention.ops': types.ModuleType('vllm.v1.attention.ops'),
        'vllm.v1.attention.ops.triton_attention_helpers': types.SimpleNamespace(
            compute_kv_seq_mask=object(),
            compute_tile_loop_bounds=object(),
            init_softmax_M=object(),
            resolve_seq_and_query_len=object(),
            softmax_step=object(),
        ),
    }
    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    lse_path = Path(paged.__file__).with_name('cuda_flash_attn_lse.py')
    spec = importlib.util.spec_from_file_location('_isolated_cuda_flash_attn_lse', lse_path)
    lse_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lse_mod)

    class StridedTensor(Tensor):
        def __init__(self, shape, strides, dtype="bfloat16"):
            super().__init__(shape, dtype=dtype)
            self._strides = strides

        def stride(self, dim):
            return self._strides[dim]

    q = StridedTensor((10, 8, 96), (768, 96, 1))
    k = StridedTensor((4, 16, 2, 96), (3072, 192, 96, 1))
    v = StridedTensor((4, 16, 2, 96), (3072, 192, 96, 1))
    out = StridedTensor((10, 8, 96), (768, 96, 1))
    lse = StridedTensor((8, 10), (10, 1), dtype="float32")
    cu_q = StridedTensor((3,), (1,), dtype="int32")
    seq_k = StridedTensor((2,), (1,), dtype="int32")
    table = StridedTensor((2, 8), (12, 1), dtype="int32")

    lse_mod.attention_lse(
        q=q, k=k, v=v, out=out, lse=lse, cu_seqlens_q=cu_q,
        max_seqlen_q=6, seqused_k=seq_k, max_seqlen_k=24,
        softmax_scale=0.125, causal=True, window_size=(63, 0),
        block_table=table, softcap=50.0, q_descale=None,
    )
    assert len(calls) == 1
    grid, kw = calls[0]
    assert grid == (10 // 4 + 2, 2)
    assert kw['lse_ptr'] is lse
    assert kw['USE_SOFTCAP'] is True
    assert kw['SLIDING_WINDOW'] == 64
    assert kw['USE_CAUSAL'] is True
    assert kw['HEAD_SIZE'] == 96 and kw['HEAD_SIZE_PADDED'] == 128
    assert kw['block_table_stride'] == 12
    assert kw['BLOCK_Q'] == 4 and kw['BLOCK_M'] == 16


def test_acl_varlen_missing_core_kernel_falls_back_to_sdpa(monkeypatch):
    import sys
    import types
    import jittor_vllm.buffers as buffers

    sdpa_calls = []

    class FakeArr:
        def __init__(self, shape, dtype="bfloat16"):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype

        def unsqueeze(self, d):
            return self

        def squeeze(self, d):
            return self

        def transpose(self, a, b):
            return self

        def __getitem__(self, item):
            return self

    q = FakeArr((4, 4, 64))
    k = FakeArr((4, 2, 64))
    v = FakeArr((4, 2, 64))
    cu = FakeArr((2,), dtype="int32")

    def fake_sdpa(qi, ki, vi, *, is_causal, scale, enable_gqa):
        sdpa_calls.append((is_causal, scale, enable_gqa))
        return qi

    fake_functional = types.SimpleNamespace(scaled_dot_product_attention=fake_sdpa)
    fake_torch = types.ModuleType('torch')
    fake_torch.nn = types.SimpleNamespace(functional=fake_functional)
    fake_torch.cat = lambda seq, dim=0: seq[0]
    fake_kernels = types.ModuleType('jittor.kernels')

    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'torch.nn', fake_torch.nn)
    monkeypatch.setitem(sys.modules, 'torch.nn.functional', fake_functional)
    monkeypatch.setitem(sys.modules, 'jittor.kernels', fake_kernels)
    monkeypatch.setattr(buffers, '_acl_active', lambda _jt: True)
    monkeypatch.setattr(bundle, 'host_lengths', lambda _t: [0, 4])
    monkeypatch.setattr(jt, 'flags', types.SimpleNamespace(no_grad=1), raising=False)

    res = bundle.flash_attn_varlen_func(
        q, k, v, cu, cu, 4, 4, causal=False,
    )
    assert res is q
    assert sdpa_calls == [(False, 64 ** -0.5, True)]
