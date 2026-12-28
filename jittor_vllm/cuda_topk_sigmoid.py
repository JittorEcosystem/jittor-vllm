"""CUDA sigmoid router for vLLM 0.29.0's private ABI.

Reference: csrc/libtorch_stable/moe/topk_softmax_kernels.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
5e0eae8dbd76f04f9ddabb587dab1cfc2fdae48cf1966775bb9cf0b8ad6b432a.
Preserve Native's distinct specialized/workspace selection sentinels.
"""
from vllm.triton_utils import triton

from .cuda_topk_softmax import _SPECIALIZED, _route


def launch(weights, ids, sources, logits, renormalize, bias, scaling, padding):
    rows, experts = (int(n) for n in logits.shape)
    k = int(weights.shape[1])
    _route[(rows,)](
        weights, ids, sources, logits,
        logits if bias is None else bias, logits if padding is None else padding,
        rows, experts, k, scaling, RENORM=renormalize, HAS_BIAS=bias is not None,
        HAS_PADDING=padding is not None, SLOW=experts not in _SPECIALIZED,
        IS_SIGMOID=True,
        EXPERT_TILE=triton.next_power_of_2(experts), K_TILE=triton.next_power_of_2(k))
