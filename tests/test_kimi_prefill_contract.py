"""Metadata-only guards for the Kimi prefill private ABI."""
from types import SimpleNamespace
import math

import jittor as jt
import pytest
from jittor_vllm import custom_ops, kimi_prefill as api


class Tensor(jt.Var):
    def __init__(self,shape,ptr,dtype='bfloat16'):
        self.shape,self.ptr,self.dtype=shape,ptr,dtype
        self.device,self.is_cuda,self.contiguous='cuda:0',True,True
        self.strides=tuple(math.prod(shape[i+1:])for i in range(len(shape)))
    def stride(self,dim=None):return self.strides if dim is None else self.strides[dim]
    def data_ptr(self):return self.ptr
    def numel(self):return math.prod(self.shape)
    def element_size(self):return {'int64':8,'float32':4}.get(self.dtype,2)
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return SimpleNamespace(tolist=lambda:self.values)
    def is_contiguous(self):return self.contiguous


def inputs(tokens=3):
    shapes=[(tokens,2,192),(tokens,2,128),(tokens,64),(tokens,512),(tokens,2,192),(3,8,576),(tokens,)]
    return[Tensor(s,(i+1)*65536,'int64'if i==6 else'bfloat16')for i,s in enumerate(shapes)]


@pytest.mark.parametrize('strided',[False,True])
def test_private_abi_and_original_buffers(monkeypatch,strided):
    args=inputs();calls=[]
    if strided:
        args[1].strides=(128,384,1);args[2].strides=(80,1);args[5].strides=(5256,584,1)
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert api.prefill(*args,8)is None
    assert calls==[tuple(args[1:])+(8,)]
    assert ('fused_kimi_k3_mla_key_concat_kv_cache_insert',api.SCHEMA)in custom_ops._OPERATORS
    assert custom_ops._IMPLEMENTATIONS['fused_kimi_k3_mla_key_concat_kv_cache_insert']is api.prefill
    assert api.SCHEMA==('fused_kimi_k3_mla_key_concat_kv_cache_insert(Tensor! q, Tensor k_nope, '
                        'Tensor k_pe, Tensor kv_c_normed, Tensor! k_out, Tensor! k_cache, '
                        'Tensor slot_mapping, int cache_block_size, Tensor? position_ids=None, '
                        'Tensor? cos_sin_cache=None) -> ()')


@pytest.mark.parametrize('case,error',[
    ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
    ('dtype',NotImplementedError),('mixed',NotImplementedError),('nope_rank',ValueError),
    ('nope_dim',ValueError),('q_shape',ValueError),('pe_shape',ValueError),
    ('latent_shape',ValueError),('latent_stride',ValueError),('out_shape',ValueError),
    ('out_stride',ValueError),('cache_shape',ValueError),('block',ValueError),
    ('bool_block',ValueError),('slot_shape',ValueError),('slot_dtype',ValueError),
    ('slot_stride',ValueError),('nope_stride',NotImplementedError),('pe_stride',NotImplementedError),
    ('negative_stride',NotImplementedError),('cache_inner',NotImplementedError),
    ('cache_rows',NotImplementedError),('cache_blocks',NotImplementedError),
    ('alignment',NotImplementedError),('row_alignment',NotImplementedError),
    ('alias_query',ValueError),('alias_inputs',ValueError),('alias_outputs',ValueError),
    ('rope_pair',ValueError),('rope_unsupported',NotImplementedError)])
def test_invalid_call_refused_before_kernel(monkeypatch,case,error):
    args=inputs();bs=8;pos=cos=None
    monkeypatch.setattr(api,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('invalid call reached CUDA import')
    monkeypatch.setattr(api,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[2].device='cuda:1'
    if case=='dtype':args[1].dtype='float32'
    if case=='mixed':args[2].dtype='float16'
    if case=='nope_rank':args[1].shape=(6,128)
    if case=='nope_dim':args[1].shape=(3,2,64)
    if case=='q_shape':args[0].shape=(3,1,192)
    if case=='pe_shape':args[2].shape=(3,32)
    if case=='latent_shape':args[3].shape=(3,256)
    if case=='latent_stride':args[3].contiguous=False
    if case=='out_shape':args[4].shape=(3,3,192)
    if case=='out_stride':args[4].contiguous=False
    if case=='cache_shape':args[5].shape=(3,8,512)
    if case=='block':bs=4
    if case=='bool_block':bs=True
    if case=='slot_shape':args[6].shape=(4,)
    if case=='slot_dtype':args[6].dtype='int32'
    if case=='slot_stride':args[6].contiguous=False
    if case=='nope_stride':args[1].strides=(512,256,2)
    if case=='pe_stride':args[2].strides=(128,2)
    if case=='negative_stride':args[1].strides=(-256,128,1)
    if case=='cache_inner':args[5].strides=(9216,1152,2)
    if case=='cache_rows':args[5].strides=(4096,512,1)
    if case=='cache_blocks':args[5].strides=(576,576,1)
    if case=='alignment':args[1].ptr+=2
    if case=='row_alignment':args[2].strides=(65,1)
    if case=='alias_query':args[4].ptr=args[0].ptr
    if case=='alias_inputs':args[5].ptr=args[3].ptr
    if case=='alias_outputs':args[4].ptr=args[5].ptr
    if case=='rope_pair':pos=object()
    if case=='rope_unsupported':pos=cos=object()
    with pytest.raises(error):api.prefill(*args,bs,pos,cos)


def test_zero_tokens_never_import_kernel(monkeypatch):
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    def refuse(name):raise AssertionError('zero tokens launched')
    monkeypatch.setattr(api,'import_module',refuse)
    assert api.prefill(*inputs(0),8)is None


@pytest.mark.parametrize('name',['reference','fused'])
def test_ds_mla_owned_schema_registration(name):
    from jittor_vllm import ds_mla_cache as ds, cache_ops
    if name=='fused':
        assert (ds.FUSED_NAME,ds.FUSED_SCHEMA)in custom_ops._OPERATORS
        assert custom_ops._IMPLEMENTATIONS[ds.FUSED_NAME]is ds.fused_insert
        assert ds.FUSED_SCHEMA==('fused_kimi_k3_mla_key_concat_ds_mla_insert(Tensor! q, Tensor k_nope, Tensor k_pe, Tensor kv_c_normed, Tensor! k_out, Tensor! k_cache, Tensor slot_mapping, int cache_block_size, Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()')
    else:
        assert cache_ops._DS_NAME==ds.REFERENCE_NAME
        assert cache_ops._DS_SCHEMA==ds.REFERENCE_SCHEMA
        assert cache_ops.concat_ds_cache is ds.concat_and_cache
        assert ds.REFERENCE_SCHEMA==('concat_and_cache_mla(Tensor kv_c, Tensor k_pe, Tensor! kv_cache, Tensor slot_mapping, str kv_cache_dtype, Tensor scale) -> ()')


@pytest.mark.parametrize('fused',[False,True])
def test_ds_mla_zero_validated_without_kernel_or_sync(monkeypatch,fused):
    from jittor_vllm import ds_mla_cache as ds
    monkeypatch.setattr(ds,'_cuda',lambda tensors:None)
    monkeypatch.setattr(ds,'_metadata',lambda *args:0)
    monkeypatch.setattr(ds,'_values',lambda *args:None)
    monkeypatch.setattr(ds,'_disjoint',lambda *args:None)
    monkeypatch.setattr(ds,'import_module',lambda *args:pytest.fail('empty DS-MLA launched'))
    monkeypatch.setattr(ds.jt,'sync_all',lambda *args:pytest.fail('empty DS-MLA synchronized'),raising=False)
    if fused:
        args=inputs(0);args[5].shape=(3,8,656);args[5].dtype='uint8'
        assert ds.fused_insert(*args,8)is None
    else:
        scale=Tensor((1,),131072,'float32')
        assert ds.concat_and_cache(None,None,None,None,'fp8_ds_mla',scale)is None


def rope_inputs(tokens=3):
    args=inputs(tokens)
    pos=Tensor((tokens,),8*65536,'int64');pos.values=[0,7,31][:tokens]
    table=Tensor((32,64),9*65536,'float32')
    args[6].values=[0,3,9][:tokens]
    return args,pos,table


@pytest.mark.parametrize('layout',['packed','transposed','padded','empty'])
def test_rope_metadata_dispatch_preserves_buffers(monkeypatch,layout):
    args,pos,table=rope_inputs(0 if layout=='empty'else 3);calls=[]
    if layout=='transposed':args[0].strides=(192,576,1)
    if layout=='padded':args[0].strides=(800,256,1)
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch_rope=lambda *xs:calls.append(xs)))
    assert api.prefill(*args,8,pos,table)is None
    assert calls==([]if layout=='empty'else[tuple(args)+(8,pos,table)])


@pytest.mark.parametrize('case,error',[
    ('pos_cpu',NotImplementedError),('table_cpu',NotImplementedError),('device',ValueError),
    ('pos_shape',ValueError),('pos_dtype',ValueError),('pos_stride',ValueError),
    ('table_shape',ValueError),('table_dtype',ValueError),('table_stride',ValueError),
    ('q_inner',NotImplementedError),('q_overlap',ValueError),('q_alignment',NotImplementedError),
    ('q_alias_nope',ValueError),('table_alias_q',ValueError),('pos_alias_out',ValueError),
    ('pos_negative',ValueError),('pos_upper',ValueError),('table_empty',ValueError),
    ('slot_upper',ValueError),('slot_duplicate',ValueError)])
def test_rope_invalid_before_import_or_write(monkeypatch,case,error):
    args,pos,table=rope_inputs()
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:pytest.fail('invalid RoPE launched'))
    if case=='pos_cpu':pos.is_cuda=False
    if case=='table_cpu':table.is_cuda=False
    if case=='device':table.device='cuda:1'
    if case=='pos_shape':pos.shape=(3,1)
    if case=='pos_dtype':pos.dtype='int32'
    if case=='pos_stride':pos.contiguous=False
    if case=='table_shape':table.shape=(32,32)
    if case=='table_dtype':table.dtype='float16'
    if case=='table_stride':table.strides=(80,1)
    if case=='q_inner':args[0].strides=(768,384,2)
    if case=='q_overlap':args[0].strides=(192,192,1)
    if case=='q_alignment':args[0].ptr+=2
    if case=='q_alias_nope':args[0].ptr=args[1].ptr
    if case=='table_alias_q':table.ptr=args[0].ptr
    if case=='pos_alias_out':pos.ptr=args[4].ptr
    if case=='pos_negative':pos.values=[-1,7,31]
    if case=='pos_upper':pos.values=[0,7,32]
    if case=='table_empty':table.shape=(0,64)
    if case=='slot_upper':args[6].values=[0,3,24]
    if case=='slot_duplicate':args[6].values=[0,0,9]
    with pytest.raises(error):api.prefill(*args,8,pos,table)


def _rope_launch_namespace(monkeypatch):
    # Execute the production Python launch/helper only, with a recording kernel.
    # This checks geometry/admission without simulating any numerical CUDA work.
    import ast
    from pathlib import Path
    source=Path(api.__file__).with_name('cuda_kimi_prefill.py').read_text()
    tree=ast.parse(source);selected=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in ('_rope_grid','launch_rope')]
    calls=[];syncs=[]
    class Kernel:
        def __getitem__(self,grid):
            def call(*args):calls.append((grid,args))
            return call
    monkeypatch.setattr(jt,'sync_all',lambda *a:syncs.append(a),raising=False)
    namespace={'jt':jt,'_copy_rope':Kernel()}
    exec(compile(ast.Module(body=selected,type_ignores=[]),'<production_rope_launch>','exec'),namespace)
    return namespace,calls,syncs


@pytest.mark.parametrize('tokens,heads',[(0,65535),(1,0),(3,0),(1,65534),(1,65535),(1,65536),(2,65535),(1<<32,65535)])
def test_rope_grid_launch_boundary_and_original_arguments(monkeypatch,tokens,heads):
    import math
    ns,calls,syncs=_rope_launch_namespace(monkeypatch)
    args=inputs(tokens)
    for i,width in [(0,192),(1,128),(4,192)]:
        args[i].shape=(tokens,heads,width)
        args[i].strides=tuple(math.prod(args[i].shape[j+1:])for j in range(3))
    pos=Tensor((tokens,),30000000,'int64');table=Tensor((32,64),40000000,'float32')
    assert ns['launch_rope'](*args,8,pos,table)is None
    total=tokens*(heads+1)
    if not total:assert not calls and not syncs
    else:
        assert len(calls)==len(syncs)==1
        grid,forwarded=calls[0]
        assert grid==(min(total,65535),)and forwarded[:7]==tuple(args)
        assert forwarded[7:12]==(pos,table,heads,total,8)


@pytest.mark.parametrize('tokens,heads',[(1<<63,0),((1<<62),1),(-1,2),(1,-1)])
def test_rope_grid_overflow_before_sync_or_launch(monkeypatch,tokens,heads):
    ns,calls,syncs=_rope_launch_namespace(monkeypatch)
    args=inputs();args[0].shape=(tokens,heads,192)
    args[1].shape=(tokens,heads,128)
    with pytest.raises(OverflowError):ns['launch_rope'](*args,8,None,None)
    assert not calls and not syncs


@pytest.mark.parametrize('tokens,heads',[(1,65534),(1,65535),(2,65535),(3,0)])
def test_rope_grid_task_bijection_and_single_cache_task(monkeypatch,tokens,heads):
    ns,_,_=_rope_launch_namespace(monkeypatch);(grid,),total=ns['_rope_grid'](tokens,heads)
    seen=set();cache=[0]*tokens
    for pid in range(grid):
        rounds=(total-1-pid)//grid+1
        for iteration in range(rounds):
            task=pid+iteration*grid;token,head=divmod(task,heads+1)
            assert (token,head)not in seen and 0<=token<tokens and 0<=head<=heads
            seen.add((token,head))
            if head==heads:cache[token]+=1
    assert len(seen)==total and cache==[1]*tokens


def test_rope_grid_int64_last_round_does_not_overflow(monkeypatch):
    ns,_,_=_rope_launch_namespace(monkeypatch);maximum=(1<<63)-1
    (grid,),total=ns['_rope_grid'](maximum,0)
    for pid in (0,1,grid-1):
        rounds=(total-1-pid)//grid+1;last=pid+(rounds-1)*grid
        assert 0<=last<total and 0<rounds<maximum
        assert last+grid>=total # A direct task+=grid may overflow; round induction does not.


def test_rope_index_read_and_table_stride_check_order(monkeypatch):
    args=inputs();pos=Tensor((3,),6000000,'int64');pos.values=[-1,0,1]
    table=Tensor((4,64),7000000,'float32')
    def boom():raise RuntimeError('slot copy failed')
    args[6].numpy=boom
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    with pytest.raises(RuntimeError,match='slot copy failed'):
        api.prefill(*args,8,pos,table)

    args2=inputs();pos2=Tensor((3,),6000000,'int64');pos2.values=[0,1,2]
    table2=Tensor((4,64),7000000,'float32')
    seen=[]
    def spy_stride(axis=None):
        seen.append(axis)
        return (64,2) if axis is None else (64 if axis==0 else 2)
    table2.stride=spy_stride
    with pytest.raises(ValueError,match='packed FP32'):
        api.prefill(*args2,8,pos2,table2)
    assert seen==[1]
