"""Frozen CUDA dispatcher probes; no claim of complete prefix support."""
from pathlib import Path
import os
import numpy as np
import pytest
import torch
from vllm.v1.attention.ops.chunked_prefill_paged_decode import chunked_prefill_paged_decode


@pytest.mark.parametrize('dtype_name', ['float16', 'bfloat16'])
@pytest.mark.parametrize('head,kv_heads,mixed', [(24, 1, True), (128, 4, False)])
@torch.inference_mode()
def test_original_kernels_frozen_output_storage_and_inputs(dtype_name, head, kv_heads, mixed):
    rng = np.random.default_rng(20261124)
    dtype = getattr(torch, dtype_name)
    heads, block = 4, 32
    qlens = [3, 1] if mixed else [1, 1]
    contexts = [5, 33]
    seqs = np.array([q+c for q,c in zip(qlens, contexts)], np.int32)
    starts = np.array([0, qlens[0], sum(qlens)], np.int32)
    table = np.array([[2, 0], [3, 1]], np.int32)
    def tensor(a, dt=dtype): return torch.tensor(a, device='cuda', dtype=dt)
    def array(x): return x.float().cpu().numpy().copy()
    q = tensor(rng.normal(0, .1, (sum(qlens), heads, head)).astype(np.float32))
    all_k = [tensor(rng.normal(0, .1, (int(s), kv_heads, head)).astype(np.float32)) for s in seqs]
    all_v = [tensor(rng.normal(0, .1, (int(s), kv_heads, head)).astype(np.float32)) for s in seqs]
    k_arrays, v_arrays = [array(x) for x in all_k], [array(x) for x in all_v]
    cache_k = np.zeros((4, block, kv_heads, head), np.float32)
    cache_v = np.zeros_like(cache_k)
    for row, seq in enumerate(seqs):
        for pos in range(int(seq)):
            physical = table[row, pos//block]
            cache_k[physical, pos%block] = k_arrays[row][pos]
            cache_v[physical, pos%block] = v_arrays[row][pos]
    kc = tensor(cache_k.reshape(4, block, kv_heads, head//8, 8).transpose(0,2,3,1,4).copy())
    vc = tensor(cache_v.transpose(0,2,3,1).copy())
    k = tensor(np.concatenate([a[c:] for a,c in zip(k_arrays, contexts)]))
    v = tensor(np.concatenate([a[c:] for a,c in zip(v_arrays, contexts)]))
    bt, qs, sl = tensor(table, torch.int32), tensor(starts, torch.int32), tensor(seqs, torch.int32)
    scale = tensor(np.array(1., np.float32), torch.float32)
    backing = torch.full((sum(qlens)+2, heads, head), -7., device='cuda', dtype=dtype)
    output = backing[1:-1]
    alias = output.view(output.shape)
    inputs = {'q':q, 'k':k, 'v':v, 'kc':kc, 'vc':vc, 'table':bt, 'starts':qs, 'seqs':sl, 'scale':scale}
    frozen = {name:array(x) for name,x in inputs.items()}
    ptrs = [x.data_ptr() for x in (backing, output, alias, *inputs.values())]
    expected = np.empty((sum(qlens), heads, head), np.float32)
    offset = 0
    for row, qlen in enumerate(qlens):
        for j in range(qlen):
            visible = contexts[row]+j+1
            for h in range(heads):
                kh = h//(heads//kv_heads)
                scores = k_arrays[row][:visible, kh] @ frozen['q'][offset+j,h] / np.sqrt(head)
                probs = np.exp(scores-scores.max()); probs /= probs.sum()
                expected[offset+j,h] = probs @ v_arrays[row][:visible,kh]
        offset += qlen
    previous = array(backing)
    outdir = Path(os.environ['B1_OUT']) if os.environ.get('B1_OUT') else None
    stem = f'prefix_{dtype_name}_{head}_{kv_heads}_{int(mixed)}'
    if outdir:
        for name,a in frozen.items(): np.save(outdir/(stem+'_before_'+name+'.npy'),a,allow_pickle=False)
        np.save(outdir/(stem+'_oracle.npy'),expected,allow_pickle=False)
    for step in range(2):
        # Freeze inputs before this point: no host read may flush the old clone
        # between constructing the reader and calling the original kernels.
        old = backing.clone()
        result = chunked_prefill_paged_decode(q,k,v,output,'auto',kc,vc,bt,qs,sl,
                     int(seqs.max()),max(qlens),scale,scale,sliding_window=0)
        consumer = alias + 1
        torch.cuda.synchronize()
        actual, complete, prior = array(alias), array(backing), array(old)
        after = {name:array(x) for name,x in inputs.items()}
        if outdir:
            for name,a in {'output':actual,'backing':complete,'old':prior,'consumer':array(consumer),**after}.items():
                np.save(outdir/(stem+f'_s{step}_'+name+'.npy'),a,allow_pickle=False)
        assert result is None
        assert ptrs == [x.data_ptr() for x in (backing,output,alias,*inputs.values())]
        for name,a in after.items(): np.testing.assert_array_equal(a,frozen[name])
        np.testing.assert_array_equal(complete[[0,-1]],previous[[0,-1]])
        np.testing.assert_array_equal(prior,previous)
        np.testing.assert_allclose(actual,expected,atol=1e-3 if dtype_name=='bfloat16' else 1e-4,rtol=0)
        np.testing.assert_allclose(array(consumer),actual+1,atol=.008 if dtype_name=='bfloat16' else .001,rtol=0)
        previous = complete
