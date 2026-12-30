"""Nonquantized EP1 vLLM permute/unpermute ABI using public CUDA primitives."""
from importlib import import_module
import jittor as jt

from ._guards import check_disjoint_outputs, core_nn_op, dtype_name, native_cuda

# Bound admission for both APIs and the largest accepted scratch capacity.
_MAX_TOKENS = 5000
_MAX_EXPANDED_ROWS = _MAX_TOKENS * 8


def supported():
    return native_cuda(jt)


def workspace_size(num_expanded_rows,n_expert):
    if (type(num_expanded_rows) is not int or not 0<=num_expanded_rows<=_MAX_EXPANDED_ROWS
            or type(n_expert) is not int or not 1<=n_expert<=256):
        raise ValueError('MoE permutation workspace query exceeds validated domain')
    # This implementation uses public stable sort, whose temporary allocation
    # is owned by Framework. It needs no caller-supplied byte workspace.
    return 0


def _tensor(t,dtype,shape,device):
    if not isinstance(t,jt.Var) or not t.is_cuda:
        raise NotImplementedError('MoE permutation requires native CUDA tensors')
    if t.device!=device or dtype_name(t)!=dtype or tuple(t.shape)!=shape:
        raise ValueError('MoE permutation tensor shape/dtype/device mismatch')
    if not t.is_contiguous():
        raise NotImplementedError('MoE permutation currently requires contiguous tensors')


def _no_overlap(outputs,inputs):
    check_disjoint_outputs(outputs, inputs, 'MoE permutation outputs must not overlap reads or each other')


def _permute(input,topk_ids,token_expert_indices,expert_map,n_expert,n_local_expert,topk,
             permuted_input,expert_first_token_offset,inv_permuted_idx,permuted_idx,extras=None):
    if not supported():raise NotImplementedError('MoE permutation requires native CUDA')
    if type(n_local_expert) is not int:
        raise TypeError('MoE local expert count must be an integer')
    if expert_map is not None or n_local_expert!=n_expert:
        raise NotImplementedError('MoE permutation currently supports EP1 without expert_map')
    if (type(n_expert) is not int or not 1<=n_expert<=256 or type(topk) is not int
            or topk not in (2,4,6,8) or topk>n_expert):
        raise ValueError('MoE permutation expert/topk domain is invalid')
    if not isinstance(input,jt.Var) or len(input.shape)!=2:
        raise ValueError('MoE permutation input must be [tokens,hidden]')
    tokens,width=map(int,input.shape);expanded=tokens*topk
    if not 1<=tokens<=_MAX_TOKENS or not 8<=width<=8192 or width%8:
        raise NotImplementedError(f'MoE permutation requires 1..{_MAX_TOKENS} rows and aligned hidden<=8192')
    dev=input.device
    specs=[(input,'bfloat16',(tokens,width)),(topk_ids,'int32',(tokens,topk)),
           (token_expert_indices,'int32',(tokens,topk)),(permuted_input,'bfloat16',(expanded,width)),
           (expert_first_token_offset,'int64',(n_expert+1,)),(inv_permuted_idx,'int32',(tokens,topk)),
           (permuted_idx,'int32',(expanded,))]
    for t,dt,shape in specs:_tensor(t,dt,shape,dev)
    outputs=[permuted_input,expert_first_token_offset,inv_permuted_idx,permuted_idx]
    if extras is not None:
        workspace,experts,rows,for_sort=extras
        if not isinstance(workspace,jt.Var) or len(workspace.shape)!=1:
            raise ValueError('MoE sort workspace must be a byte vector')
        _tensor(workspace,'int8',tuple(workspace.shape),dev)
        for t in (experts,rows,for_sort):_tensor(t,'int32',(tokens,topk),dev)
        # Native EP1 leaves topk_ids_for_sort and extra capacities untouched.
        outputs += [workspace,experts,rows,for_sort]
    _no_overlap(outputs,[input,topk_ids,token_expert_indices])
    import torch
    if bool(((topk_ids<0)|(topk_ids>=n_expert)).any().item()):
        raise ValueError('MoE expert route is out of range')
    canonical=torch.arange(expanded,dtype=torch.int32,device=dev)
    if not bool((token_expert_indices.reshape(-1)==canonical).all().item()):
        raise NotImplementedError('MoE permutation requires canonical expanded token indices')
    core_fn = core_nn_op('moe_permute', jt)
    if (core_fn is not None
            and not getattr(input, 'requires_grad', False)
            and not getattr(topk_ids, 'requires_grad', False)):
        perm_x, offsets, inv_idx, order = core_fn(
            input, topk_ids, n_expert, stable=True,
        )
        permuted_input.copy_(perm_x)
        expert_first_token_offset.copy_(offsets)
        inv_permuted_idx.copy_(inv_idx)
        permuted_idx.copy_(order)
        if extras is not None:
            sorted_ids = topk_ids.reshape(-1)[order]
            extras[1].copy_(sorted_ids.reshape(tokens, topk))
            extras[2].copy_(order.reshape(tokens, topk))
        return None
    sorted_ids,order=torch.sort(topk_ids.reshape(-1),stable=True)
    order=order.to(torch.int32)
    offsets=torch.searchsorted(sorted_ids,torch.arange(n_expert+1,dtype=torch.int32,device=dev)).to(torch.int64)
    inverse=torch.sort(order)[1].to(torch.int32)
    rows=(order//topk).to(torch.int32)
    # External row stores must not overtake pending clones/consumers of any
    # caller-owned output. Public copy_ handles the subsequent metadata writes.
    jt.sync_all(True)
    import_module('jittor_vllm.moe_ops').shuffle_rows(input,rows,permuted_input)
    expert_first_token_offset.copy_(offsets)
    inv_permuted_idx.copy_(inverse.reshape(tokens,topk))
    permuted_idx.copy_(order)
    if extras is not None:
        extras[1].copy_(sorted_ids.reshape(tokens,topk))
        extras[2].copy_(order.reshape(tokens,topk))
    return None


def permute(input,topk_ids,token_expert_indices,expert_map,n_expert,n_local_expert,topk,
            permuted_input,expert_first_token_offset,inv_permuted_idx,permuted_idx):
    return _permute(input,topk_ids,token_expert_indices,expert_map,n_expert,n_local_expert,topk,
                    permuted_input,expert_first_token_offset,inv_permuted_idx,permuted_idx)


def permute_with_scratch(input,topk_ids,token_expert_indices,expert_map,n_expert,n_local_expert,topk,
                         permuted_input,expert_first_token_offset,inv_permuted_idx,permuted_idx,
                         sort_workspace,permuted_experts_id,sorted_row_idx,topk_ids_for_sort):
    return _permute(input,topk_ids,token_expert_indices,expert_map,n_expert,n_local_expert,topk,
                    permuted_input,expert_first_token_offset,inv_permuted_idx,permuted_idx,
                    (sort_workspace,permuted_experts_id,sorted_row_idx,topk_ids_for_sort))


def unpermute(permuted_hidden_states,topk_weights,inv_permuted_idx,expert_first_token_offset,topk,hidden_states):
    if not supported():raise NotImplementedError('MoE unpermute requires native CUDA')
    if (not isinstance(hidden_states,jt.Var) or len(hidden_states.shape)!=2
            or type(topk) is not int or topk not in (2,4,6,8)):
        raise ValueError('MoE unpermute requires output matrix and topk2/4/6/8')
    tokens,width=map(int,hidden_states.shape);expanded=tokens*topk;dev=hidden_states.device
    if not 1<=tokens<=_MAX_TOKENS or not 8<=width<=8192 or width%8:
        raise NotImplementedError('MoE unpermute shape exceeds validated domain')
    _tensor(hidden_states,'bfloat16',(tokens,width),dev)
    _tensor(permuted_hidden_states,'bfloat16',(expanded,width),dev)
    _tensor(topk_weights,'float32',(tokens,topk),dev)
    _tensor(inv_permuted_idx,'int32',(expanded,),dev)
    reads=[permuted_hidden_states,topk_weights,inv_permuted_idx]
    if expert_first_token_offset is not None:
        if not isinstance(expert_first_token_offset,jt.Var) or len(expert_first_token_offset.shape)!=1:
            raise ValueError('MoE offsets must be a vector')
        _tensor(expert_first_token_offset,'int64',tuple(expert_first_token_offset.shape),dev)
        reads.append(expert_first_token_offset)
        offsets=[int(x) for x in expert_first_token_offset.detach().cpu().numpy().tolist()]
        if not offsets or offsets[0]!=0 or offsets[-1]!=expanded or any(a>b for a,b in zip(offsets,offsets[1:])):
            raise NotImplementedError('MoE unpermute requires complete EP1 monotone offsets')
    _no_overlap([hidden_states],reads)
    if bool(((inv_permuted_idx<0)|(inv_permuted_idx>=expanded)).any().item()):
        raise ValueError('MoE inverse row index is out of range')
    core_fn = core_nn_op('moe_unpermute', jt)
    if core_fn is not None:
        hidden_states.copy_(core_fn(permuted_hidden_states, topk_weights, inv_permuted_idx))
        return None
    jt.sync_all(True)
    import_module('jittor_vllm.cuda_moe_unpermute').launch(permuted_hidden_states,topk_weights,inv_permuted_idx,hidden_states,topk)
    return None


_COMMON='Tensor input, Tensor topk_ids, Tensor token_expert_indices, Tensor? expert_map, int n_expert, int n_local_expert, int topk, Tensor! permuted_input, Tensor! expert_first_token_offset, Tensor! inv_permuted_idx, Tensor! permuted_idx'
OPERATORS=(
 ('moe_permute_unpermute_supported','moe_permute_unpermute_supported() -> bool',supported),
 ('moe_permute_sort_workspace_size','moe_permute_sort_workspace_size(int num_expanded_rows, int n_expert) -> int',workspace_size),
 ('moe_permute','moe_permute('+_COMMON+') -> ()',permute),
 ('moe_permute_with_scratch','moe_permute_with_scratch('+_COMMON+', Tensor! sort_workspace, Tensor! permuted_experts_id, Tensor! sorted_row_idx, Tensor! topk_ids_for_sort) -> ()',permute_with_scratch),
 ('moe_unpermute','moe_unpermute(Tensor permuted_hidden_states, Tensor topk_weights, Tensor inv_permuted_idx, Tensor? expert_first_token_offset, int topk, Tensor! hidden_states) -> ()',unpermute))
