"""Model-local ownership and routing; numerical acceptance uses real CUDA."""
from types import SimpleNamespace
from uuid import uuid4
import hashlib
import inspect
import math

import jittor as jt
import pytest
from jittor.compat.transaction import runtime_hook
from jittor_vllm import dspark_markov as patch


class Bounds:
    def __init__(self,index,invalid):self.index,self.invalid=index,invalid
    def __or__(self,other):return Bounds(self.index,self.invalid or other.invalid)
    def any(self):return self
    def item(self):self.index.bounds_reads+=1;return self.invalid


class Tensor(jt.Var):
    def __init__(self,shape,trace,name,dtype='fp32',device='cuda:0',base=None):
        self.shape,self.trace,self.name=tuple(shape),trace,name
        self.dtype,self.device,self.is_cuda=dtype,device,device.startswith('cuda')
        self.base=base
        self.entries=[0];self.bounds_reads=0
    def numel(self):return math.prod(self.shape)
    def __lt__(self,value):return Bounds(self,any(x<value for x in self.entries))
    def __ge__(self,value):return Bounds(self,any(x>=value for x in self.entries))
    def __getitem__(self,index):
        self.trace.append(('gather_weight',index))
        return Tensor((*index.shape,self.shape[1]),self.trace,'selected')
    def unsqueeze(self,axis):
        assert axis==-1
        return Tensor((*self.shape,1),self.trace,self.name,'fp32',base=self)
    def baddbmm(self,left,right,*,beta,alpha):
        self.trace.append(('baddbmm',beta,alpha,left.shape,right.shape))
        return Tensor(self.shape,self.trace,'corrected')
    def copy_(self,source):
        self.trace.append(('copy_original_view',self.base,source.name)if self.base is not None else('copy_original_logits',self,source.name));return self
    def squeeze(self,axis):
        assert axis==-1
        return Tensor(self.shape[:-1],self.trace,'updated_values',base=self.base)
    def scatter(self,axis,index,source):
        self.trace.append(('scatter',self,axis,index,source));return Tensor(self.shape,self.trace,'scattered')


def fixture(monkeypatch):
    calls=[]
    class Head:
        def apply_bias_gathered(self,markov_embed,logits,values,index,scale=1.0):
            calls.append(('upstream',));return 'upstream'
    module=SimpleNamespace(DSparkMarkovHead=Head,torch=SimpleNamespace(Tensor=Tensor,float32='fp32',int64='i64'))
    monkeypatch.setattr(inspect,'getsource',lambda fn:'frozen-source')
    monkeypatch.setattr(patch,'_SOURCE_SHA256',hashlib.sha256(b'frozen-source').hexdigest())
    monkeypatch.setattr(patch,'_native_cuda',lambda:True)
    obj=Head();obj.markov_w2=SimpleNamespace(weight=Tensor((7,3),calls,'weight'))
    args=[Tensor((2,3),calls,'embed'),Tensor((2,7),calls,'logits'),Tensor((2,4),calls,'values'),Tensor((2,4),calls,'index','i64')]
    return module,obj,args,calls


@pytest.mark.parametrize('scale',[1.0,.5,-.75])
def test_owned_patch_keeps_values_write_and_logits_identity(monkeypatch,scale):
    module,obj,args,calls=fixture(monkeypatch);cls=module.DSparkMarkovHead;original=cls.apply_bias_gathered;members=dict(vars(Tensor))
    with runtime_hook(('dspark',uuid4().hex))as owner:
        assert patch.patch_markov_head(module)
        assert not patch.patch_markov_head(module)
        assert obj.apply_bias_gathered(*args,scale)is args[1]
        assert args[3].bounds_reads==1
        assert calls[0]==('gather_weight',args[3])
        assert calls[1]==('baddbmm',1.0,scale,(2,4,3),(2,3,1))
        assert calls[2]==('copy_original_view',args[2],'corrected')
        assert calls[3][:4]==('scatter',args[1],1,args[3])
        assert calls[4]==('copy_original_logits',args[1],'scattered')
        assert calls[3][4].base is args[2]
        assert dict(vars(Tensor))==members
        owner.rollback()
    assert cls.apply_bias_gathered is original and not hasattr(cls,patch._MARKER)


@pytest.mark.parametrize('case',['backend','cpu','device','dtype','index_dtype','shape','rank','foreign','nan_scale','tensor_scale','zero_grad'])
def test_outside_confirmed_cuda_scope_retains_original(monkeypatch,case):
    module,obj,args,calls=fixture(monkeypatch);scale=1.0
    if case=='backend':monkeypatch.setattr(patch,'_native_cuda',lambda:False)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[0].device='cuda:1'
    if case=='dtype':args[0].dtype='bf16'
    if case=='index_dtype':args[3].dtype='i32'
    if case=='shape':args[2].shape=(3,4)
    if case=='rank':args[0].shape=(2,3,1)
    if case=='foreign':args[0]=object()
    if case=='nan_scale':scale=float('nan')
    if case=='tensor_scale':scale=object()
    if case=='zero_grad':
        scale=0.0;monkeypatch.setattr(patch,'jt',SimpleNamespace(Var=Tensor,flags=SimpleNamespace(no_grad=False)))
    with runtime_hook(('dspark-outside',uuid4().hex))as owner:
        assert patch.patch_markov_head(module)
        assert obj.apply_bias_gathered(*args,scale)=='upstream'
        assert calls==[('upstream',)]
        owner.rollback()


def test_zero_scale_inference_does_not_read_nonfinite_operands(monkeypatch):
    module,obj,args,calls=fixture(monkeypatch)
    monkeypatch.setattr(patch,'jt',SimpleNamespace(Var=Tensor,flags=SimpleNamespace(no_grad=True)))
    with runtime_hook(('dspark-zero',uuid4().hex))as owner:
        assert patch.patch_markov_head(module)
        assert obj.apply_bias_gathered(*args,0.0)is args[1]
        assert len(calls)==2 and calls[0][:4]==('scatter',args[1],1,args[3])
        assert calls[1]==('copy_original_logits',args[1],'scattered')
        owner.rollback()


@pytest.mark.parametrize('case',['signature','source'])
def test_source_drift_rejected_before_mutation(monkeypatch,case):
    module,obj,args,calls=fixture(monkeypatch);cls=module.DSparkMarkovHead
    if case=='source':monkeypatch.setattr(inspect,'getsource',lambda fn:'changed-source')
    else:
        def changed(self,markov_embed,logits,values,index,scale,extra):pass
        cls.apply_bias_gathered=changed
    original=cls.apply_bias_gathered
    with pytest.raises(RuntimeError,match='source/signature'):patch.patch_markov_head(module)
    assert cls.apply_bias_gathered is original and not hasattr(cls,patch._MARKER)


def test_available_native_inplace_method_is_not_replaced(monkeypatch):
    module,obj,args,calls=fixture(monkeypatch);original=module.DSparkMarkovHead.apply_bias_gathered
    module.torch.Tensor=type('NativeTensor',(),{'baddbmm_':object()})
    assert not patch.patch_markov_head(module)
    assert module.DSparkMarkovHead.apply_bias_gathered is original


def test_jittor_var_subclass_with_baddbmm_still_uses_owned_patch(monkeypatch):
    module,obj,args,calls=fixture(monkeypatch);original=module.DSparkMarkovHead.apply_bias_gathered
    module.torch.Tensor=type('JittorTensor',(Tensor,),{'baddbmm_':object()})
    with runtime_hook(('dspark-jittor-baddbmm',uuid4().hex))as owner:
        assert patch.patch_markov_head(module)
        assert module.DSparkMarkovHead.apply_bias_gathered is not original
        owner.rollback()
    assert module.DSparkMarkovHead.apply_bias_gathered is original


@pytest.mark.parametrize('index',[-1,7,8,-(2**63),2**63-1])
@pytest.mark.parametrize('scale',[0.0,1.0,-.75])
def test_invalid_index_rejected_before_gather_or_any_write(monkeypatch,index,scale):
    module,obj,args,calls=fixture(monkeypatch);args[3].entries=[0,index]
    monkeypatch.setattr(patch,'jt',SimpleNamespace(Var=Tensor,flags=SimpleNamespace(no_grad=True)))
    with runtime_hook(('dspark-invalid',uuid4().hex))as owner:
        assert patch.patch_markov_head(module)
        with pytest.raises(RuntimeError,match='index out of bounds'):
            obj.apply_bias_gathered(*args,scale)
        assert args[3].bounds_reads==1
        assert calls==[]  # no weight gather, baddbmm, copy or scatter
        owner.rollback()


def test_empty_index_has_no_invalid_reduction(monkeypatch):
    module,obj,args,calls=fixture(monkeypatch)
    args[2].shape=args[3].shape=(2,0);args[3].entries=[]
    monkeypatch.setattr(patch,'jt',SimpleNamespace(Var=Tensor,flags=SimpleNamespace(no_grad=True)))
    with runtime_hook(('dspark-empty',uuid4().hex))as owner:
        assert patch.patch_markov_head(module)
        assert obj.apply_bias_gathered(*args,0.)is args[1]
        assert args[3].bounds_reads==0
        owner.rollback()
