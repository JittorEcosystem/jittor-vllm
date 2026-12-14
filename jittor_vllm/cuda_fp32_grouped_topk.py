# Copyright (c) 2025, The vLLM team.
# Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Triton implementation of pinned Native grouped routing semantics.

Reference vLLM 98dff2a81d747d1dba01a47f939f48c3526d4206:
 csrc/libtorch_stable/moe/grouped_topk_kernels.cu SHA256
 6b025758e54dda2db992cd685ff12f32998085f133feadb081f2af7d108ddc2e
 csrc/libtorch_stable/moe/moeTopKFuncs.cuh SHA256
 b79785b6663ce7d23847675513398138a8ce972b1320701447b09d5ac1be5669
Upstream derives from NVIDIA TensorRT-LLM v1.3.0rc2 noAuxTcKernels.cu.
Inputs are finite and bounded. Single-group routing canonicalizes signed
zeros for selection. Small multigroup routing preserves CUB bit ordering.
"""
from vllm.triton_utils import tl, triton
from triton.language.extra.cuda import libdevice


def launch(scores, bias, weights, indices, groups, topk_group, topk, renormalize, scaling, scoring):
    if groups == 1:
        rows, experts = map(int, scores.shape)
        # With K <= 16 both Native scoring modes use tuned block tiers above
        # 768 experts. Smaller tiers switch to block for short batches at E >= 256.
        warp = experts <= 768 and (experts < 256 or rows > 1024)
        _route_single[(rows,)](
            scores, bias, weights, indices, E=experts, BLOCK=triton.next_power_of_2(experts),
            K=topk, RENORM=renormalize, SCALE=scaling, SIGMOID=scoring == 1,
            WARP=warp, num_warps=4)
        return
    _route[(int(scores.shape[0]),)](
        scores, bias, weights, indices, E=int(scores.shape[1]), G=groups,
        TG=topk_group, K=topk, RENORM=renormalize, SCALE=scaling,
        SIGMOID=scoring == 1, num_warps=4)


@triton.jit
def _key(value, index):
    bits = value.to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits & 0x80000000) != 0, 0xffffffff, 0x80000000).to(tl.uint32)
    return (ordered.to(tl.uint64) << 32) | (65535 - index).to(tl.uint64)


@triton.jit
def _value(key):
    ordered = (key >> 32).to(tl.uint32)
    bits = ordered ^ tl.where((ordered & 0x80000000) != 0, 0x80000000, 0xffffffff).to(tl.uint32)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _route(X, B, W, I, E: tl.constexpr, G: tl.constexpr, TG: tl.constexpr, K: tl.constexpr,
           RENORM: tl.constexpr, SCALE: tl.constexpr, SIGMOID: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, E)
    score = tl.load(X + row * E + e).to(tl.float32)
    if SIGMOID:
        score = 0.5 * libdevice.tanh(0.5 * score) + 0.5
    choice = score + tl.load(B + e).to(tl.float32)
    keys = _key(choice, e)
    grouped = tl.reshape(keys, (G, E // G))
    first = tl.max(grouped, 1)
    second = tl.max(tl.where(grouped == first[:, None], 0, grouped), 1)
    group_score = _value(first) + _value(second)
    g = tl.arange(0, G)
    group_keys = _key(group_score, g)
    selected = tl.full((G,), False, tl.int1)
    for _ in range(TG):
        best = tl.max(group_keys, 0)
        selected |= group_keys == best
        group_keys = tl.where(group_keys == best, 0, group_keys)
    allowed = tl.reshape(tl.broadcast_to(selected[:, None], (G, E // G)), (E,))
    keys = tl.where(allowed, keys, 0)
    # Native sums a warp of selected scores (remaining lanes are +0).
    rank = tl.arange(0, 32)
    chosen = tl.full((32,), 0., tl.float32)
    ids = tl.full((32,), 0, tl.int32)
    for r in range(K):
        best = tl.max(keys, 0)
        winner = (65535 - (best & 0xffff)).to(tl.int32)
        # Integer extraction preserves -0 in an unbiased SF0 score.
        bits = tl.sum(tl.where(e == winner, score.to(tl.uint32, bitcast=True), 0), 0)
        value = bits.to(tl.float32, bitcast=True)
        chosen = tl.where(rank == r, value, chosen)
        ids = tl.where(rank == r, winner, ids)
        keys = tl.where(e == winner, 0, keys)
    result = (chosen.to(tl.float64) * tl.full((), SCALE, tl.float64)).to(tl.float32)
    if RENORM:
        denominator = tl.sum(chosen, 0).to(tl.float64) + tl.full((), 1e-20, tl.float64)
        result = (result.to(tl.float64) / denominator).to(tl.float32)
    tl.store(W + row * K + rank, result, rank < K)
    tl.store(I + row * K + rank, ids, rank < K)


@triton.jit
def _route_single(X, B, W, I, E: tl.constexpr, BLOCK: tl.constexpr, K: tl.constexpr,
                  RENORM: tl.constexpr, SCALE: tl.constexpr, SIGMOID: tl.constexpr,
                  WARP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, BLOCK)
    score = tl.load(X + row * E + e, e < E, other=0.).to(tl.float32)
    if SIGMOID:
        score = 0.5 * libdevice.tanh(0.5 * score) + 0.5
    bias = tl.load(B + e, e < E, other=0.).to(tl.float32)
    choice = score + bias
    # Native preprocess_score canonicalizes signed zero only for selection.
    # Every real key has a positive low word, so zero excludes padding.
    choice = tl.where(choice == 0., 0., choice)
    if WARP:
        # Native warp routing subtracts bias from the rounded FP32 selection
        # score. Only the block kernel retains a separate unbiased score.
        score = choice - bias
    keys = tl.where(e < E, _key(choice, e), 0)
    rank = tl.arange(0, 32)
    chosen = tl.full((32,), 0., tl.float32)
    ids = tl.full((32,), 0, tl.int32)
    for r in range(K):
        best = tl.max(keys, 0)
        winner = (65535 - (best & 0xffff)).to(tl.int32)
        bits = tl.sum(tl.where(e == winner, score.to(tl.uint32, bitcast=True), 0), 0)
        chosen = tl.where(rank == r, bits.to(tl.float32, bitcast=True), chosen)
        ids = tl.where(rank == r, winner, ids)
        keys = tl.where(e == winner, 0, keys)

    # Native single_group_topk::write_outputs scales after FP32 reduction.
    scale = tl.full((), SCALE, tl.float32)
    if RENORM:
        scale = tl.div_rn(scale, tl.sum(chosen, 0) + 1e-20)
    tl.store(W + row * K + rank, chosen * scale, rank < K)
    tl.store(I + row * K + rank, ids, rank < K)
