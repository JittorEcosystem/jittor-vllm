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
