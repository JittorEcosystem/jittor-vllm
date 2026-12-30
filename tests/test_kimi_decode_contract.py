"""Kimi decode ABI guards with opaque buffers."""
from types import SimpleNamespace
import jittor as jt
import pytest
from jittor_vllm import kimi_decode as api


class Tensor(jt.Var):
    def __init__(self,shape,ptr,dtype='bfloat16',strides=None):
        self.shape=tuple(shape);self.ptr=ptr;self.dtype=dtype
        self.device='cuda:0';self.is_cuda=True;self.contiguous=True
        st=[];n=1
        for d in self.shape[::-1]:st.insert(0,n);n*=d
        self.strides=tuple(st if strides is None else strides)
    def stride(self,i=None):return self.strides if i is None else self.strides[i]
    def data_ptr(self):return self.ptr
    def numel(self):
        n=1
        for d in self.shape:n*=d
        return n
    def element_size(self):return 8 if self.dtype=='int64'else 4 if self.dtype=='float32'else 2
    def is_contiguous(self):return self.contiguous
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return SimpleNamespace(tolist=lambda:self.values)


def inputs(tokens=3):
    return [Tensor((tokens,4,512),100000),Tensor((tokens,4,64),200000),
            Tensor((tokens,512),300000),Tensor((tokens,64),400000),
            Tensor((tokens,4,576),500000),Tensor((2,8,576),1000000),
            Tensor((tokens,),2000000,'int64')]


@pytest.mark.parametrize('strided',[False,True])
def test_original_buffers_forwarded_without_copy(monkeypatch,strided):
    args=inputs();calls=[]
    if strided:
        args[0].strides=(512,1536,1);args[1].strides=(320,80,1)
        args[3].strides=(80,1);args[5].strides=(5256,584,1)
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch=lambda *a:calls.append(a)))
    assert api.decode_concat_cache(*args,8)is None
    assert calls==[tuple(args)+(8,)]


@pytest.mark.parametrize('case,error',[
 ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
 ('dtype',NotImplementedError),('mixed',NotImplementedError),('query_rank',ValueError),
 ('query_dim',ValueError),('pe_dim',ValueError),('kv_contiguous',ValueError),
 ('kpe_stride',NotImplementedError),('out_shape',ValueError),('out_contiguous',ValueError),
 ('cache_dim',ValueError),('block',ValueError),('cache_overlap',NotImplementedError),
 ('slot_dtype',ValueError),('slot_shape',ValueError),('slot_stride',ValueError),
 ('unaligned_pointer',NotImplementedError),('unaligned_stride',NotImplementedError),
 ('alias_output_cache',ValueError),('alias_output_input',ValueError),
 ('rope_pair',ValueError),('rope_unsupported',NotImplementedError)])
def test_invalid_metadata_never_launches(monkeypatch,case,error):
    args=inputs();block=8;positions=cos=None
    monkeypatch.setattr(api,'_native_cuda',lambda:case!='backend')
    def refuse(name):raise AssertionError('invalid ABI reached CUDA')
    monkeypatch.setattr(api,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[3].device='cuda:1'
    if case=='dtype':
        for x in args[:6]:x.dtype='float32'
    if case=='mixed':args[3].dtype='float16'
    if case=='query_rank':args[0].shape=(12,512)
    if case=='query_dim':args[0].shape=(3,4,1024)
    if case=='pe_dim':args[1].shape=(3,4,32)
    if case=='kv_contiguous':args[2].contiguous=False
    if case=='kpe_stride':args[3].strides=(128,2)
    if case=='out_shape':args[4].shape=(3,3,576)
    if case=='out_contiguous':args[4].contiguous=False
    if case=='cache_dim':args[5].shape=(2,8,512)
    if case=='block':block=4
    if case=='cache_overlap':args[5].strides=(576,576,1)
    if case=='slot_dtype':args[6].dtype='int32'
    if case=='slot_shape':args[6].shape=(4,)
    if case=='slot_stride':args[6].contiguous=False
    if case=='unaligned_pointer':args[0].ptr+=2
    if case=='unaligned_stride':args[1].strides=(4*65,65,1)
    if case=='alias_output_cache':args[4].ptr=args[5].ptr
    if case=='alias_output_input':args[4].ptr=args[0].ptr
    if case=='rope_pair':positions=object()
    if case=='rope_unsupported':positions=cos=object()
    with pytest.raises(error):api.decode_concat_cache(*args,block,positions,cos)


def test_zero_tokens_does_not_launch(monkeypatch):
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    def refuse(name):raise AssertionError('zero tokens launched')
    monkeypatch.setattr(api,'import_module',refuse)
    assert api.decode_concat_cache(*inputs(0),8)is None


def rope_inputs(tokens=3):
    args=inputs(tokens);args[6].values=[0,3,9][:tokens]
    pos=Tensor((tokens,),3000000,'int64');pos.values=[0,7,31][:tokens]
    table=Tensor((32,64),4000000,'float32')
    return args,pos,table


@pytest.mark.parametrize('empty',[False,True])
def test_rope_dispatch_retains_all_buffers(monkeypatch,empty):
    args,pos,table=rope_inputs(0 if empty else 3);calls=[]
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:SimpleNamespace(launch_rope=lambda *a:calls.append(a)))
    assert api.decode_concat_cache(*args,8,pos,table)is None
    assert calls==([]if empty else[tuple(args)+(8,pos,table)])


@pytest.mark.parametrize('case,error',[
    ('pos_cpu',NotImplementedError),('table_cpu',NotImplementedError),('device',ValueError),
    ('pos_shape',ValueError),('pos_dtype',ValueError),('pos_stride',ValueError),
    ('table_shape',ValueError),('table_dtype',ValueError),('table_stride',ValueError),
    ('table_alias_output',ValueError),('pos_alias_cache',ValueError),
    ('pos_negative',ValueError),('pos_upper',ValueError),('table_empty',ValueError),
    ('slot_upper',ValueError),('slot_duplicate',ValueError)])
def test_rope_invalid_before_kernel(monkeypatch,case,error):
    args,pos,table=rope_inputs()
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    monkeypatch.setattr(api,'import_module',lambda name:pytest.fail('invalid RoPE launched'))
    if case=='pos_cpu':pos.is_cuda=False
    if case=='table_cpu':table.is_cuda=False
    if case=='device':pos.device='cuda:1'
    if case=='pos_shape':pos.shape=(3,1)
    if case=='pos_dtype':pos.dtype='int32'
    if case=='pos_stride':pos.contiguous=False
    if case=='table_shape':table.shape=(32,32)
    if case=='table_dtype':table.dtype='float16'
    if case=='table_stride':table.strides=(80,1)
    if case=='table_alias_output':table.ptr=args[4].ptr
    if case=='pos_alias_cache':pos.ptr=args[5].ptr
    if case=='pos_negative':pos.values=[-1,7,31]
    if case=='pos_upper':pos.values=[0,7,32]
    if case=='table_empty':table.shape=(0,64)
    if case=='slot_upper':args[6].values=[0,3,16]
    if case=='slot_duplicate':args[6].values=[0,0,9]
    with pytest.raises(error):api.decode_concat_cache(*args,8,pos,table)


def _rope_launch_namespace(monkeypatch):
    # Execute the production Python launch/helper only, with a recording kernel.
    # This checks geometry/admission without simulating any numerical CUDA work.
    import ast
    from pathlib import Path
    source=Path(api.__file__).with_name('cuda_kimi_decode.py').read_text()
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
    for i,width in [(0,512),(1,64),(4,576)]:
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
    args=inputs();args[0].shape=(tokens,heads,512)
    args[1].shape=(tokens,heads,64)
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
    args=inputs();pos=Tensor((3,),3000000,'int64');pos.values=[-1,0,1]
    table=Tensor((4,64),4000000,'float32')
    def boom():raise RuntimeError('slot copy failed')
    args[6].numpy=boom
    monkeypatch.setattr(api,'_native_cuda',lambda:True)
    with pytest.raises(RuntimeError,match='slot copy failed'):
        api.decode_concat_cache(*args,8,pos,table)

    args2=inputs();pos2=Tensor((3,),3000000,'int64');pos2.values=[0,1,2]
    table2=Tensor((4,64),4000000,'float32',strides=(64,1))
    seen=[]
    def spy_stride(axis=None):
        seen.append(axis)
        return (64,1) if axis is None else (128 if axis==0 else 1)
    table2.stride=spy_stride
    with pytest.raises(ValueError,match='packed FP32'):
        api.decode_concat_cache(*args2,8,pos2,table2)
    assert seen==[0]
