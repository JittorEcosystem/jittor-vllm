import os
from pathlib import Path
import pytest,numpy as np,torch
from vllm import _custom_ops


@pytest.mark.parametrize('kind,scenario,k,renorm,scale',[
 ('bf16','random',6,True,1.),('fp16','random',8,False,1.5),
 ('fp32','random',16,True,1.5),('fp32','ties',6,True,1.),
 ('bf16','no_bias',6,False,1.),('fp32','threshold',6,True,1.),
 ('bf16','padding',6,True,1.5),('fp32','nan_logits',6,False,1.)])
def test_probe(kind,scenario,k,renorm,scale):
 dtype={'bf16':torch.bfloat16,'fp16':torch.float16,'fp32':torch.float32}[kind]
 rng=np.random.default_rng(20261122);values=rng.normal(0,2,(4,128)).astype(np.float32)
 bias=rng.normal(0,.25,128).astype(np.float32)
 if scenario=='ties':values.fill(0);bias.fill(0)
 if scenario=='threshold':values[:]=np.resize(np.array([-100,-20,-10,0,20,20.01,100],np.float32),values.shape);bias.fill(0)
 if scenario=='nan_logits':values[1,:]=np.nan;bias.fill(0)
 logits=torch.tensor(values,device='cuda',dtype=dtype)
 b=None if scenario=='no_bias'else torch.tensor(bias,device='cuda')
 pad=torch.tensor([False,True,False,True],device='cuda')if scenario=='padding'else None
 w=torch.empty((4,k),device='cuda',dtype=torch.float32);ids=torch.empty((4,k),device='cuda',dtype=torch.int32);src=torch.empty_like(ids)
 pointers=[t.data_ptr()for t in (w,ids,src)]
 for step in range(2):
  if step:
   values=np.roll(values,3,axis=1).copy()
   logits.copy_(torch.tensor(values,device='cuda',dtype=dtype))
  assert _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,renorm,scale,b,is_padding=pad)is None
  assert pointers==[t.data_ptr()for t in(w,ids,src)]
  assert all(t.is_cuda for t in (w,ids,src,logits))
  wa=w.cpu().numpy();ia=ids.cpu().numpy();sa=src.cpu().numpy()
  assert np.isfinite(wa).all()
  np.testing.assert_array_equal(sa,np.arange(4,dtype=np.int32)[:,None]+np.arange(k,dtype=np.int32)[None,:]*4)
  if scenario=='ties':np.testing.assert_array_equal(ia,np.tile(np.arange(k),(4,1)))
  if pad is not None:
   np.testing.assert_array_equal(ia[[1,3]],-np.ones((2,k),np.int32));assert (wa[[1,3]]==0).all()
  for label,data in [('weights',wa),('ids',ia),('source',sa)]:
   np.save(Path(os.environ['B1_OUT'])/f'{kind}_{scenario}_{k}_{renorm}_{scale}_s{step}_{label}.npy',data,allow_pickle=False)


def test_int64_ids_and_nonfinite_bias_guard():
 logits=torch.zeros((2,128),device='cuda',dtype=torch.float32)
 bias=torch.zeros(128,device='cuda',dtype=torch.float32)
 w=torch.full((2,4),-7.,device='cuda',dtype=torch.float32)
 ids=torch.full((2,4),-7,device='cuda',dtype=torch.int64)
 src=torch.full((2,4),-7,device='cuda',dtype=torch.int32)
 ptrs=[t.data_ptr()for t in(w,ids,src)]
 assert _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,True,1.,bias)is None
 expected_ids=np.tile(np.arange(4,dtype=np.int64),(2,1))
 expected_src=np.arange(2,dtype=np.int32)[:,None]+np.arange(4,dtype=np.int32)[None,:]*2
 actual=[w.cpu().numpy(),ids.cpu().numpy(),src.cpu().numpy()]
 np.testing.assert_array_equal(actual[0],np.full((2,4),.25,np.float32))
 np.testing.assert_array_equal(actual[1],expected_ids);np.testing.assert_array_equal(actual[2],expected_src)
 assert ptrs==[t.data_ptr()for t in(w,ids,src)]
 for label,data in zip(['weights','ids','source'],actual):
  np.save(Path(os.environ['B1_OUT'])/f'int64_ties_{label}.npy',data,allow_pickle=False)
 # Native's add-bias then subtract-bias rounding is observable at large bias.
 large=torch.full((128,),1e7,device='cuda',dtype=torch.float32)
 assert _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,False,1.,large)is None
 actual=[w.cpu().numpy(),ids.cpu().numpy(),src.cpu().numpy()]
 np.testing.assert_array_equal(actual[0],np.ones((2,4),np.float32))
 np.testing.assert_array_equal(actual[1],expected_ids);np.testing.assert_array_equal(actual[2],expected_src)
 assert ptrs==[t.data_ptr()for t in(w,ids,src)]
 for label,data in zip(['weights','ids','source'],actual):
  np.save(Path(os.environ['B1_OUT'])/f'int64_large_bias_{label}.npy',data,allow_pickle=False)
 if os.environ['B1_ROLE']=='jittor':
  # Adapter's explicit unsupported nonfinite-bias scope, not a Native claim.
  bad=np.zeros(128,np.float32);bad[0]=np.nan
  with pytest.raises(NotImplementedError,match='finite correction bias'):
   _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,True,1.,torch.tensor(bad,device='cuda'))
  for t,expected in zip((w,ids,src),actual):np.testing.assert_array_equal(t.cpu().numpy(),expected)
  assert ptrs==[t.data_ptr()for t in(w,ids,src)]


@pytest.mark.parametrize('k,renormalize', [(8, True), (12, False)])
def test_frozen_native_near_tie_scores_and_expert_members(k, renormalize):
    # Original independent failing2x128 fixture, exact FP32 bits, no epsilon.
    values = np.zeros((2,128), np.float32)
    values[:,116:] = np.arange(1065353216,1065353228,dtype=np.uint32).view(np.float32)
    bias = torch.zeros(128,device='cuda',dtype=torch.float32)
    logits = torch.tensor(values,device='cuda',dtype=torch.float32)
    w = torch.empty((2,k),device='cuda',dtype=torch.float32)
    ids = torch.empty((2,k),device='cuda',dtype=torch.int32)
    src = torch.empty_like(ids)
    score_bits = np.repeat(np.arange(1066577754,1066577758,dtype=np.uint32),3)
    for step in range(2):
        if step:
            logits.copy_(torch.tensor(np.roll(values,3,axis=1).copy(),device='cuda'))
        assert _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,
            renormalize,1.,bias) is None
        # Reorder ties after the exact roll: Native prefers smaller IDs.
        scores = {int((116+i+3*step)%128):int(v) for i,v in enumerate(score_bits)}
        expected_ids = sorted(scores,key=lambda expert:(-scores[expert],expert))[:k]
        np.testing.assert_array_equal(ids.cpu().numpy(),np.tile(expected_ids,(2,1)))
        if not renormalize:
            expected_bits = np.array([scores[expert] for expert in expected_ids],np.uint32)
            np.testing.assert_array_equal(w.cpu().numpy().view(np.uint32),
                                          np.tile(expected_bits,(2,1)))
        for label,t in [('weights',w),('ids',ids),('source',src)]:
            np.save(Path(os.environ['B1_OUT'])/f'near_tie_k{k}_r{renormalize}_s{step}_{label}.npy',
                    t.cpu().numpy(),allow_pickle=False)


_HASH_CONFIGS = [
    ('fp32',1,1,True),('fp32',128,1,True),('fp32',128,16,True),
    ('fp32',256,6,True),('fp32',384,6,True),('fp32',512,6,True),
    ('fp32',256,6,False),('fp32',384,8,True),('fp32',576,16,True),
    ('fp16',128,6,True),('fp16',256,6,True),('fp16',384,8,False),
    ('bf16',128,6,True),('bf16',256,6,True),('bf16',384,16,True)]


@pytest.mark.parametrize('kind,experts,k,renorm',_HASH_CONFIGS)
@pytest.mark.parametrize('table_kind,id_kind',[('int32','int32'),('int32','int64'),('int64','int32'),('int64','int64')])
def test_hash_frozen_abi_storage(kind,experts,k,renorm,table_kind,id_kind):
    _hash_case(kind,experts,k,renorm,table_kind,id_kind,'mixed',1.5)


@pytest.mark.parametrize('experts',[128,256,384])
@pytest.mark.parametrize('scenario,scale',[
    ('threshold',1.5),('underflow',1.),('nan',1.),('infinity',1.),
    ('all_pad',1.),('mixed',0.),('mixed',-1.5),('mixed',3.4028234663852886e38)])
def test_hash_frozen_math(experts,scenario,scale):
    _hash_case('fp32',experts,6,True,'int64','int64',scenario,scale)


def _hash_case(kind,experts,k,renorm,table_kind,id_kind,scenario,scale):
    dtype={'fp32':torch.float32,'fp16':torch.float16,'bf16':torch.bfloat16}[kind]
    rng=np.random.default_rng(20261209)
    values=rng.normal(0,5,(4,experts)).astype(np.float32)
    if scenario=='threshold':values[:]=np.resize(np.array([19.999998,20.,20.000002,-100.,-17.,-1.,0.,1.,100.],np.float32),values.shape)
    if scenario=='underflow':values.fill(-100.)
    if scenario=='nan':values[0,:]=np.nan;values[2,::2]=np.nan
    if scenario=='infinity':values[0,::2]=np.inf;values[2,::2]=-np.inf
    # Preserve order and repeated experts, both within and across owner lanes.
    table_np=(np.resize(np.array([experts-1,0,0,4,8,1,64,2,128,3,4,5,6,7,8,9]),(7,k))%experts).astype(np.int64)
    tokens_np=np.array([6,0,4,2],np.int64)
    pad_np=np.ones(4,bool) if scenario=='all_pad' else np.array([False,True,False,False])
    logits=torch.tensor(values,device='cuda',dtype=dtype)
    table=torch.tensor(table_np,device='cuda',dtype=getattr(torch,table_kind))
    tokens=torch.tensor(tokens_np,device='cuda',dtype=getattr(torch,table_kind))
    padding=torch.tensor(pad_np,device='cuda')
    # Offset, contiguous views and saved aliases; guard prefix/suffix bytes.
    wb=torch.full((4*k+8,),-7.,device='cuda',dtype=torch.float32)
    ib=torch.full((4*k+8,),-7,device='cuda',dtype=getattr(torch,id_kind))
    sb=torch.tensor(np.arange(4*k+8,dtype=np.int32)*13-101,device='cuda')
    w=wb[4:-4].reshape(4,k);ids=ib[4:-4].reshape(4,k);src=sb[4:-4].reshape(4,k)
    aliases=[t.reshape(-1) for t in (w,ids,src)]
    ptrs=[t.data_ptr() for t in (w,ids,src,logits,table,tokens,padding)]
    source_before=sb.cpu().numpy().copy()
    bias=torch.tensor(np.linspace(-100,100,experts,dtype=np.float32),device='cuda')
    for step in range(2):
        if step:
            logits.copy_(torch.tensor(np.roll(values,3,axis=1).copy(),device='cuda',dtype=dtype))
            # Hash ignores all bias values, including NaN, not merely zeros.
            bias.copy_(torch.full((experts,),float('nan'),device='cuda',dtype=torch.float32))
        input_before=[t.cpu().float().numpy().copy() if t is logits else t.cpu().numpy().copy() for t in (logits,table,tokens,padding,bias)]
        before=[t.cpu().numpy().copy() for t in (w,ids,src)]
        old=[t.clone() for t in (w,ids,src)]
        pending=[t+1 for t in (w,ids,src)]
        assert _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,renorm,scale,
            bias,input_tokens=tokens,hash_indices_table=table,is_padding=padding) is None
        assert ptrs==[t.data_ptr() for t in (w,ids,src,logits,table,tokens,padding)]
        got=[t.cpu().numpy() for t in (w,ids,src)]
        expected_ids=table_np[tokens_np].copy();expected_ids[pad_np]=-1
        np.testing.assert_array_equal(got[1],expected_ids)
        np.testing.assert_array_equal(sb.cpu().numpy(),source_before)
        for a,t,prev,reader in zip(aliases,old,before,pending):
            np.testing.assert_array_equal(t.cpu().numpy(),prev)
            np.testing.assert_array_equal(reader.cpu().numpy(),prev+1)
        for a,data in zip(aliases,got):np.testing.assert_array_equal(a.cpu().numpy(),data.reshape(-1))
        for tensor,expected in zip((logits,table,tokens,padding,bias),input_before):
            now=tensor.cpu().float().numpy() if tensor is logits else tensor.cpu().numpy()
            np.testing.assert_array_equal(now,expected)
        np.testing.assert_array_equal(got[0][pad_np],np.zeros((int(pad_np.sum()),k),np.float32))
        for backing in (wb,ib):
            np.testing.assert_array_equal(backing[:4].cpu().numpy(),np.full(4,-7))
            np.testing.assert_array_equal(backing[-4:].cpu().numpy(),np.full(4,-7))
        label=f'hash_{kind}_E{experts}_k{k}_r{renorm}_{table_kind}_{id_kind}_{scenario}_{scale}_s{step}'
        for name,data in zip(('weights','ids','source'),got):
            np.save(Path(os.environ['B1_OUT'])/f'{label}_{name}.npy',data,allow_pickle=False)


@pytest.mark.parametrize('experts',[128,256,384])
def test_hash_bias_invariance_without_padding(experts):
    values=np.resize(np.array([-100.,-17.,0.,1.,20.,100.],np.float32),(2,experts))
    logits=torch.tensor(values,device='cuda');table=torch.tensor([[5,0,3,3,2,1]],device='cuda',dtype=torch.int64)
    tokens=torch.zeros(2,device='cuda',dtype=torch.int64)
    w=torch.full((2,6),-7.,device='cuda');ids=torch.full((2,6),-8,device='cuda',dtype=torch.int32)
    src=torch.tensor(np.arange(12,dtype=np.int32).reshape(2,6)-99,device='cuda');before=src.cpu().numpy().copy()
    first=None
    for step,bias in enumerate((None,torch.full((experts,),123.,device='cuda'),torch.full((experts,),float('nan'),device='cuda'))):
        _custom_ops.topk_hash_softplus_sqrt(w,ids,src,logits,True,1.5,bias,input_tokens=tokens,hash_indices_table=table)
        current=[x.cpu().numpy().copy() for x in (w,ids,src)]
        if first is None:first=current
        for x,y in zip(first,current):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(current[2],before)
        for label,data in zip(('weights','ids','source'),current):
            np.save(Path(os.environ['B1_OUT'])/f'hash_nopad_bias_E{experts}_s{step}_{label}.npy',data,allow_pickle=False)
