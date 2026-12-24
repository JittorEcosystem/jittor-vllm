"""CANN 8.5 native 256-expert MoE engine (BF16_NZ & W8A8_NZ) for Ascend 910B3.

Supports:
  - JT_ACL_MOE_MODE=bf16_nz : Lossless BF16 FRACTAL_NZ GroupedMatmul
      (MoeInitRoutingV2 -> GroupedMatmulWeightNz -> SwiGlu -> GroupedMatmulWeightNz -> MoeTokenUnpermute)
  - JT_ACL_MOE_MODE=w8a8_nz : Dynamic W8A8 INT8 FRACTAL_NZ GroupedMatmul (2x less weight HBM, fits TP=2!)
      (MoeInitRoutingQuantV2 -> GroupedMatmulWeightNz[INT8xINT8] -> SwiGlu+DynamicQuant -> GroupedMatmulWeightNz[INT8xINT8] -> MoeTokenUnpermute)
  - Fast CANN aclnnMoeGatingTopKSoftmaxV2 for softmax+topk+renorm router.
"""
from __future__ import annotations

import os
import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active
from .acl_fp8 import acl_fp8_to_bf16


def acl_moe_mode() -> str:
    m = (os.environ.get("JITTOR_ACL_MOE_MODE") or os.environ.get("JT_ACL_MOE_MODE", "")).strip().lower()
    if m in ("bf16_nz", "w8a8_nz"):
        return m
    # Default: w8a8_nz if TP<=2 (saves 16 GB HBM so 35B-A3B fits easily on 2 cards), else bf16_nz
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size
        tp = get_tensor_model_parallel_world_size()
    except Exception:
        tp = 1
    return "w8a8_nz" if tp <= 2 else "bf16_nz"


_HDR = r"""
#include <aclnnop/aclnn_moe_gating_top_k_softmax_v2.h>
#include <aclnnop/aclnn_moe_init_routing_v2.h>
#include <aclnnop/aclnn_moe_init_routing_quant_v2.h>
#include <aclnnop/aclnn_grouped_matmul_weight_nz.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_dynamic_quant.h>
#include <aclnnop/aclnn_moe_token_unpermute.h>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
"""

_GATING_SRC_CACHE = {}
_MOE_BF16_SRC_CACHE = {}
_MOE_W8A8_SRC_CACHE = {}


def acl_moe_gating_topk_softmax(logits: jt.Var, top_k: int, renormalize: bool = True):
    if str(logits.dtype) != "float32":
        logits = logits.float32()
    if not logits._storage_is_contiguous():
        logits = logits.contiguous()
    T, E = int(logits.shape[0]), int(logits.shape[1])
    ren = 1 if renormalize else 0
    key = (int(top_k), ren)
    src = _GATING_SRC_CACHE.get(key)
    if src is None:
        src = f"""
            int64_t T = in0->shape[0], E = in0->shape[1], K = {int(top_k)};
            int64_t sx[2] = {{T, E}}, stx[2] = {{E, 1}};
            int64_t sy[2] = {{T, K}}, sty[2] = {{K, 1}};
            aclTensor* tx = aclCreateTensor(sx, 2, ACL_FLOAT, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
            aclTensor* ty = aclCreateTensor(sy, 2, ACL_FLOAT, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
            aclTensor* ti = aclCreateTensor(sy, 2, ACL_INT32, sty, 0, ACL_FORMAT_ND, sy, 2, out1_p);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize(
                tx, nullptr, K, {ren}, false, ty, ti, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoeGatingTopKSoftmaxV2GetWS failed: " << st;
            void* wp = ws ? mallocWorkSpace(ws) : nullptr;
            st = aclnnMoeGatingTopKSoftmaxV2(wp, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoeGatingTopKSoftmaxV2 failed: " << st;
            aclDestroyTensor(tx); aclDestroyTensor(ty); aclDestroyTensor(ti);
        """
        _GATING_SRC_CACHE[key] = src
    return jt.code([(T, int(top_k)), (T, int(top_k))], ["float32", "int32"], [logits], cuda_header=_HDR, cuda_src=src, backend="acl")


def _to_nz_3d_bf16(w_ekn: jt.Var) -> jt.Var:
    # [E, K, N] bf16 -> FRACTAL_NZ [E, N//16, K//16, 16, 16]
    E, K, N = int(w_ekn.shape[0]), int(w_ekn.shape[1]), int(w_ekn.shape[2])
    assert K % 16 == 0 and N % 16 == 0, f"BF16 NZ requires K,N % 16 == 0, got {(E,K,N)}"
    return w_ekn.reshape(E, K // 16, 16, N // 16, 16).permute(0, 3, 1, 2, 4).contiguous()


def _to_nz_3d_int8(w_ekn: jt.Var) -> jt.Var:
    # [E, K, N] int8 -> FRACTAL_NZ [E, N//32, K//16, 16, 32]
    E, K, N = int(w_ekn.shape[0]), int(w_ekn.shape[1]), int(w_ekn.shape[2])
    assert K % 16 == 0 and N % 32 == 0, f"INT8 NZ requires K%16==0, N%32==0, got {(E,K,N)}"
    return w_ekn.reshape(E, K // 16, 16, N // 32, 32).permute(0, 3, 1, 2, 4).contiguous()


def pack_fp8_experts_to_nz(
    w_u8_enk: jt.Var,
    scale_inv: jt.Var,
    mode: str = "bf16_nz",
    block_size=(128, 128),
    chunk_experts: int = 32,
):
    """Convert block-FP8 expert weights [E, N, K] -> FRACTAL_NZ [E, K, N] on NPU in chunks."""
    if len(w_u8_enk.shape) != 3 or len(scale_inv.shape) != 3:
        raise NotImplementedError(
            f"ACL MoE NZ packing only supports 3D block-FP8 weights and scales, "
            f"got w={tuple(w_u8_enk.shape)} scale={tuple(scale_inv.shape)}"
        )
    E, N, K = int(w_u8_enk.shape[0]), int(w_u8_enk.shape[1]), int(w_u8_enk.shape[2])
    bn, bk = int(block_size[0]), int(block_size[1])
    if int(scale_inv.shape[0]) != E or int(scale_inv.shape[1]) != (N + bn - 1) // bn or int(scale_inv.shape[2]) != (K + bk - 1) // bk:
        raise NotImplementedError(
            f"ACL MoE scale shape mismatch: w={tuple(w_u8_enk.shape)} scale={tuple(scale_inv.shape)} block_size={(bn, bk)}"
        )
    if E > 1 and N % bn != 0:
        raise NotImplementedError(
            f"ACL MoE batched FP8 dequant requires N % bn == 0 to avoid cross-expert scale mixing, got N={N}, bn={bn}"
        )
    if K % 32 != 0 or (N % 32 != 0 if mode != "bf16_nz" else N % 16 != 0):
        raise NotImplementedError(f"ACL MoE NZ requires aligned N/K, got N={N}, K={K}, mode={mode}")
    if mode == "bf16_nz":
        out_nz = jt.empty((E, N // 16, K // 16, 16, 16), dtype="bfloat16")
        for s in range(0, E, chunk_experts):
            e = min(E, s + chunk_experts)
            c = e - s
            # Dequantize chunk [c, N, K] as 2D [c*N, K] (scale_inv is [c, ceil(N/bn), ceil(K/bk)])
            w2d = w_u8_enk[s:e].reshape(c * N, K)
            sc2d = scale_inv[s:e].reshape(c * int(scale_inv.shape[1]), int(scale_inv.shape[2]))
            bf = acl_fp8_to_bf16(w2d, sc2d, block_size=(bn, bk)).reshape(c, N, K)
            bf_ekn = bf.permute(0, 2, 1).contiguous()
            out_nz[s:e] = _to_nz_3d_bf16(bf_ekn)
            jt.sync_all()
        return out_nz, None
    else:
        # w8a8_nz: per-channel symmetric int8 along K for each [E, K, N]
        out_nz = jt.empty((E, N // 32, K // 16, 16, 32), dtype="int8")
        out_sc = jt.empty((E, N), dtype="bfloat16")
        for s in range(0, E, chunk_experts):
            e = min(E, s + chunk_experts)
            c = e - s
            w2d = w_u8_enk[s:e].reshape(c * N, K)
            sc2d = scale_inv[s:e].reshape(c * int(scale_inv.shape[1]), int(scale_inv.shape[2]))
            bf = acl_fp8_to_bf16(w2d, sc2d, block_size=(bn, bk)).reshape(c, N, K).float32()
            # Symmetric per-channel quant along K (axis=2): sc [c, N]
            _m = jt.abs(bf).max(dim=2)
            amax = jt.maximum(_m[0] if isinstance(_m, tuple) else _m, 1e-8)
            sc = amax / 127.0
            q_enk = jt.clamp(jt.round(bf / sc.unsqueeze(2)), -127.0, 127.0).int8()
            q_ekn = q_enk.permute(0, 2, 1).contiguous()
            out_nz[s:e] = _to_nz_3d_int8(q_ekn)
            out_sc[s:e] = sc.bfloat16()
            jt.sync_all()
        return out_nz, out_sc


def acl_fused_moe_bf16_nz(
    x: jt.Var,
    w13_nz: jt.Var,
    w2_nz: jt.Var,
    topk_weights: jt.Var,
    topk_ids: jt.Var,
    num_experts: int,
    intermediate_size: int,
) -> jt.Var:
    """Single-dispatch CANN 8.5 BF16_NZ MoE: InitRoutingV2 -> GMM1 -> SwiGlu -> GMM2 -> Unpermute."""
    if not x._storage_is_contiguous():
        x = x.contiguous()
    if str(topk_ids.dtype) != "int32":
        topk_ids = topk_ids.int32()
    if not topk_ids._storage_is_contiguous():
        topk_ids = topk_ids.contiguous()
    probs_bf16 = topk_weights.bfloat16() if str(topk_weights.dtype) != "bfloat16" else topk_weights
    if not probs_bf16._storage_is_contiguous():
        probs_bf16 = probs_bf16.contiguous()

    if str(x.dtype).removeprefix("torch.") != "bfloat16" or len(x.shape) != 2:
        raise TypeError(f"acl_fused_moe_bf16_nz requires 2D bfloat16 x, got {x.dtype} {tuple(x.shape)}")
    if len(w13_nz.shape) != 5 or len(w2_nz.shape) != 5 or str(w13_nz.dtype) != "bfloat16" or str(w2_nz.dtype) != "bfloat16":
        raise TypeError(f"acl_fused_moe_bf16_nz requires 5D bfloat16 NZ weights")
    T, H = int(x.shape[0]), int(x.shape[1])
    K = int(topk_ids.shape[1])
    if len(topk_ids.shape) != 2 or int(topk_ids.shape[0]) != T or tuple(int(d) for d in probs_bf16.shape) != (T, K):
        raise ValueError(f"ACL MoE routing shape mismatch: x={tuple(x.shape)} ids={tuple(topk_ids.shape)} probs={tuple(probs_bf16.shape)}")
    TK = T * K
    E = int(num_experts)
    I = int(intermediate_size)
    if T == 0:
        return jt.empty((0, H), dtype="bfloat16")

    # 1. InitRoutingV2 -> ex_x [TK, H] bf16, ex_row [TK] i32, ex_cnt [E] i32
    key = (E, H, I, K)
    srcs = _MOE_BF16_SRC_CACHE.get(key)
    if srcs is None:
        src_route = f"""
            int64_t T = in0->shape[0], H = {H}, K = {K}, TK = T * K, E = {E};
            int64_t sx[2] = {{T, H}}, stx[2] = {{H, 1}};
            int64_t si[2] = {{T, K}}, sti[2] = {{K, 1}};
            int64_t sex[2] = {{TK, H}}, stex[2] = {{H, 1}};
            int64_t ser[1] = {{TK}}, ster[1] = {{1}};
            int64_t sec[1] = {{E}}, stec[1] = {{1}};
            aclTensor* tx = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
            aclTensor* ti = aclCreateTensor(si, 2, ACL_INT32, sti, 0, ACL_FORMAT_ND, si, 2, in1_p);
            aclTensor* tex = aclCreateTensor(sex, 2, ACL_BF16, stex, 0, ACL_FORMAT_ND, sex, 2, out0_p);
            aclTensor* ter = aclCreateTensor(ser, 1, ACL_INT32, ster, 0, ACL_FORMAT_ND, ser, 1, out1_p);
            aclTensor* tec = aclCreateTensor(sec, 1, ACL_INT32, stec, 0, ACL_FORMAT_ND, sec, 1, out2_p);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnMoeInitRoutingV2GetWorkspaceSize(
                tx, ti, TK, 0, E, 0, 2, false, tex, ter, tec, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "InitRoutingV2GetWS failed: " << st;
            st = aclnnMoeInitRoutingV2(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "InitRoutingV2 failed: " << st;
            aclDestroyTensor(tx); aclDestroyTensor(ti); aclDestroyTensor(tex); aclDestroyTensor(ter); aclDestroyTensor(tec);
        """
        # Fused GMM1 -> SwiGlu -> GMM2 -> Unpermute in ONE jt.code!
        # inputs: in0=ex_x [TK, H], in1=ex_row [TK], in2=gl [E] i64, in3=probs [T, K] bf16, in4=w13_nz, in5=w2_nz
        # outputs: out0=y [T, H], out1=g1 [TK, 2I], out2=act [TK, I], out3=g2 [TK, H]
        src_body = f"""
            int64_t TK = in0->shape[0], T = in3->shape[0], H = {H}, I = {I}, I2 = {2*I}, E = {E}, K = {K};
            int64_t sx[2] = {{TK, H}}, stx[2] = {{H, 1}};
            int64_t sw1[3] = {{E, H, I2}}, stw1[3] = {{H * I2, I2, 1}};
            int64_t sw1s[5] = {{in4->shape[0], in4->shape[1], in4->shape[2], in4->shape[3], in4->shape[4]}};
            int64_t sg1[2] = {{TK, I2}}, stg1[2] = {{I2, 1}};
            int64_t sac[2] = {{TK, I}}, stac[2] = {{I, 1}};
            int64_t sw2[3] = {{E, I, H}}, stw2[3] = {{I * H, H, 1}};
            int64_t sw2s[5] = {{in5->shape[0], in5->shape[1], in5->shape[2], in5->shape[3], in5->shape[4]}};
            int64_t sgl[1] = {{E}}, stgl[1] = {{1}};
            int64_t ser[1] = {{TK}}, ster[1] = {{1}};
            int64_t spr[2] = {{T, K}}, stpr[2] = {{K, 1}};
            int64_t sy[2] = {{T, H}}, sty[2] = {{H, 1}};

            aclTensor* tex = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
            aclTensor* tw1 = aclCreateTensor(sw1, 3, ACL_BF16, stw1, 0, ACL_FORMAT_FRACTAL_NZ, sw1s, 5, in4_p);
            aclTensor* tgl = aclCreateTensor(sgl, 1, ACL_INT64, stgl, 0, ACL_FORMAT_ND, sgl, 1, in2_p);
            aclTensor* tg1 = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, out1_p);
            aclTensor* x1a[1] = {{tex}}; aclTensor* w1a[1] = {{tw1}}; aclTensor* o1a[1] = {{tg1}};
            aclTensorList* xl1 = aclCreateTensorList(x1a, 1);
            aclTensorList* wl1 = aclCreateTensorList(w1a, 1);
            aclTensorList* ol1 = aclCreateTensorList(o1a, 1);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl1, wl1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol1, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM1 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM1 failed: " << st;
            aclDestroyTensorList(xl1); aclDestroyTensorList(wl1); aclDestroyTensorList(ol1);

            aclTensor* tg1_s = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, out1_p);
            aclTensor* tac = aclCreateTensor(sac, 2, ACL_BF16, stac, 0, ACL_FORMAT_ND, sac, 2, out2_p);
            ws = 0; ex = nullptr;
            st = aclnnSwiGluGetWorkspaceSize(tg1_s, -1, tac, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE SwiGlu GetWS failed: " << st;
            st = aclnnSwiGlu(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoE SwiGlu failed: " << st;
            aclDestroyTensor(tg1_s);

            aclTensor* tw2 = aclCreateTensor(sw2, 3, ACL_BF16, stw2, 0, ACL_FORMAT_FRACTAL_NZ, sw2s, 5, in5_p);
            aclTensor* tg2 = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, out3_p);
            aclTensor* x2a[1] = {{tac}}; aclTensor* w2a[1] = {{tw2}}; aclTensor* o2a[1] = {{tg2}};
            aclTensorList* xl2 = aclCreateTensorList(x2a, 1);
            aclTensorList* wl2 = aclCreateTensorList(w2a, 1);
            aclTensorList* ol2 = aclCreateTensorList(o2a, 1);
            ws = 0; ex = nullptr;
            st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl2, wl2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol2, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM2 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM2 failed: " << st;
            aclDestroyTensorList(xl2); aclDestroyTensorList(wl2); aclDestroyTensorList(ol2);
            aclDestroyTensor(tgl);

            aclTensor* tg2_u = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, out3_p);
            aclTensor* ter = aclCreateTensor(ser, 1, ACL_INT32, ster, 0, ACL_FORMAT_ND, ser, 1, in1_p);
            aclTensor* tpr = aclCreateTensor(spr, 2, ACL_BF16, stpr, 0, ACL_FORMAT_ND, spr, 2, in3_p);
            aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
            ws = 0; ex = nullptr;
            st = aclnnMoeTokenUnpermuteGetWorkspaceSize(tg2_u, ter, tpr, false, nullptr, ty, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE Unpermute GetWS failed: " << st;
            st = aclnnMoeTokenUnpermute(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoE Unpermute failed: " << st;
            aclDestroyTensor(tg2_u); aclDestroyTensor(ter); aclDestroyTensor(tpr); aclDestroyTensor(ty);
        """
        srcs = (src_route, src_body)
        _MOE_BF16_SRC_CACHE[key] = srcs
    src_route, src_body = srcs
    ex_x, ex_row, ex_cnt = jt.code(
        [(TK, H), (TK,), (E,)], ["bfloat16", "int32", "int32"], [x, topk_ids],
        cuda_header=_HDR, cuda_src=src_route, backend="acl",
    )
    gl = ex_cnt.int64()
    y, _, _, _ = jt.code(
        [(T, H), (TK, 2 * I), (TK, I), (TK, H)],
        ["bfloat16", "bfloat16", "bfloat16", "bfloat16"],
        [ex_x, ex_row, gl, probs_bf16, w13_nz, w2_nz],
        cuda_header=_HDR, cuda_src=src_body, backend="acl",
    )
    return y


def acl_fused_moe_w8a8_nz(
    x: jt.Var,
    w13_i8_nz: jt.Var,
    w13_sc_bf16: jt.Var,
    w2_i8_nz: jt.Var,
    w2_sc_bf16: jt.Var,
    topk_weights: jt.Var,
    topk_ids: jt.Var,
    num_experts: int,
    intermediate_size: int,
) -> jt.Var:
    """Single-dispatch CANN 8.5 W8A8_NZ MoE: InitRoutingQuantV2 -> GMM1(i8) -> SwiGlu -> DynQuant -> GMM2(i8) -> Unpermute."""
    if not x._storage_is_contiguous():
        x = x.contiguous()
    if str(topk_ids.dtype) != "int32":
        topk_ids = topk_ids.int32()
    if not topk_ids._storage_is_contiguous():
        topk_ids = topk_ids.contiguous()
    probs_bf16 = topk_weights.bfloat16() if str(topk_weights.dtype) != "bfloat16" else topk_weights
    if not probs_bf16._storage_is_contiguous():
        probs_bf16 = probs_bf16.contiguous()

    if str(x.dtype).removeprefix("torch.") != "bfloat16" or len(x.shape) != 2:
        raise TypeError(f"acl_fused_moe_w8a8_nz requires 2D bfloat16 x, got {x.dtype} {tuple(x.shape)}")
    if len(w13_i8_nz.shape) != 5 or len(w2_i8_nz.shape) != 5 or str(w13_i8_nz.dtype) != "int8" or str(w2_i8_nz.dtype) != "int8":
        raise TypeError(f"acl_fused_moe_w8a8_nz requires 5D int8 NZ weights")
    T, H = int(x.shape[0]), int(x.shape[1])
    K = int(topk_ids.shape[1])
    if len(topk_ids.shape) != 2 or int(topk_ids.shape[0]) != T or tuple(int(d) for d in probs_bf16.shape) != (T, K):
        raise ValueError(f"ACL MoE routing shape mismatch: x={tuple(x.shape)} ids={tuple(topk_ids.shape)} probs={tuple(probs_bf16.shape)}")
    TK = T * K
    E = int(num_experts)
    I = int(intermediate_size)
    if (tuple(int(d) for d in w13_sc_bf16.shape) != (E, 2 * I) or tuple(int(d) for d in w2_sc_bf16.shape) != (E, H)
            or str(w13_sc_bf16.dtype) != "bfloat16" or str(w2_sc_bf16.dtype) != "bfloat16"):
        raise ValueError(f"ACL MoE W8A8 scale shape/dtype mismatch: w13_sc={tuple(w13_sc_bf16.shape)} {w13_sc_bf16.dtype}, w2_sc={tuple(w2_sc_bf16.shape)} {w2_sc_bf16.dtype}")
    if T == 0:
        return jt.empty((0, H), dtype="bfloat16")

    key = (E, H, I, K)
    srcs = _MOE_W8A8_SRC_CACHE.get(key)
    if srcs is None:
        src_route = f"""
            int64_t T = in0->shape[0], H = {H}, K = {K}, TK = T * K, E = {E};
            int64_t sx[2] = {{T, H}}, stx[2] = {{H, 1}};
            int64_t si[2] = {{T, K}}, sti[2] = {{K, 1}};
            int64_t sex[2] = {{TK, H}}, stex[2] = {{H, 1}};
            int64_t ser[1] = {{TK}}, ster[1] = {{1}};
            int64_t sec[1] = {{E}}, stec[1] = {{1}};
            int64_t sdq[1] = {{TK}}, stdq[1] = {{1}};
            aclTensor* tx = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
            aclTensor* ti = aclCreateTensor(si, 2, ACL_INT32, sti, 0, ACL_FORMAT_ND, si, 2, in1_p);
            aclTensor* tex = aclCreateTensor(sex, 2, ACL_INT8, stex, 0, ACL_FORMAT_ND, sex, 2, out0_p);
            aclTensor* ter = aclCreateTensor(ser, 1, ACL_INT32, ster, 0, ACL_FORMAT_ND, ser, 1, out1_p);
            aclTensor* tec = aclCreateTensor(sec, 1, ACL_INT32, stec, 0, ACL_FORMAT_ND, sec, 1, out2_p);
            aclTensor* tdq = aclCreateTensor(sdq, 1, ACL_FLOAT, stdq, 0, ACL_FORMAT_ND, sdq, 1, out3_p);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnMoeInitRoutingQuantV2GetWorkspaceSize(
                tx, ti, nullptr, nullptr, TK, 0, E, 0, 2, false, 1,
                tex, ter, tec, nullptr, tdq, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "InitRoutingQuantV2GetWS failed: " << st;
            st = aclnnMoeInitRoutingQuantV2(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "InitRoutingQuantV2 failed: " << st;
            aclDestroyTensor(tx); aclDestroyTensor(ti); aclDestroyTensor(tex);
            aclDestroyTensor(ter); aclDestroyTensor(tec); aclDestroyTensor(tdq);
        """
        # inputs: in0=ex_x_i8 [TK,H], in1=ex_row [TK], in2=gl [E] i64, in3=xsc [TK] f32,
        #         in4=probs [T,K] bf16, in5=w13_nz, in6=w13_sc, in7=w2_nz, in8=w2_sc
        # outputs: out0=y [T,H] bf16, out1=g1 [TK,2I] bf16, out2=act_bf [TK,I] bf16,
        #          out3=act_i8 [TK,I] i8, out4=act_sc [TK] f32, out5=g2 [TK,H] bf16
        src_body = f"""
            int64_t TK = in0->shape[0], T = in4->shape[0], H = {H}, I = {I}, I2 = {2*I}, E = {E}, K = {K};
            int64_t sx[2] = {{TK, H}}, stx[2] = {{H, 1}};
            int64_t sw1[3] = {{E, H, I2}}, stw1[3] = {{H * I2, I2, 1}};
            int64_t sw1s[5] = {{in5->shape[0], in5->shape[1], in5->shape[2], in5->shape[3], in5->shape[4]}};
            int64_t ss1[2] = {{E, I2}}, sts1[2] = {{I2, 1}};
            int64_t sg1[2] = {{TK, I2}}, stg1[2] = {{I2, 1}};
            int64_t sac[2] = {{TK, I}}, stac[2] = {{I, 1}};
            int64_t sw2[3] = {{E, I, H}}, stw2[3] = {{I * H, H, 1}};
            int64_t sw2s[5] = {{in7->shape[0], in7->shape[1], in7->shape[2], in7->shape[3], in7->shape[4]}};
            int64_t ss2[2] = {{E, H}}, sts2[2] = {{H, 1}};
            int64_t sgl[1] = {{E}}, stgl[1] = {{1}};
            int64_t ser[1] = {{TK}}, ster[1] = {{1}};
            int64_t spr[2] = {{T, K}}, stpr[2] = {{K, 1}};
            int64_t sy[2] = {{T, H}}, sty[2] = {{H, 1}};

            aclTensor* tex = aclCreateTensor(sx, 2, ACL_INT8, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
            aclTensor* tw1 = aclCreateTensor(sw1, 3, ACL_INT8, stw1, 0, ACL_FORMAT_FRACTAL_NZ, sw1s, 5, in5_p);
            aclTensor* tsc1 = aclCreateTensor(ss1, 2, ACL_BF16, sts1, 0, ACL_FORMAT_ND, ss1, 2, in6_p);
            aclTensor* txsc = aclCreateTensor(ser, 1, ACL_FLOAT, ster, 0, ACL_FORMAT_ND, ser, 1, in3_p);
            aclTensor* tgl = aclCreateTensor(sgl, 1, ACL_INT64, stgl, 0, ACL_FORMAT_ND, sgl, 1, in2_p);
            aclTensor* tg1 = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, out1_p);
            aclTensor* x1a[1] = {{tex}}; aclTensor* w1a[1] = {{tw1}}; aclTensor* s1a[1] = {{tsc1}};
            aclTensor* xs1a[1] = {{txsc}}; aclTensor* o1a[1] = {{tg1}};
            aclTensorList* xl1 = aclCreateTensorList(x1a, 1);
            aclTensorList* wl1 = aclCreateTensorList(w1a, 1);
            aclTensorList* sl1 = aclCreateTensorList(s1a, 1);
            aclTensorList* xsl1 = aclCreateTensorList(xs1a, 1);
            aclTensorList* ol1 = aclCreateTensorList(o1a, 1);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl1, wl1, nullptr, sl1, nullptr, nullptr, nullptr, xsl1,
                tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol1, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM1 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM1 failed: " << st;
            aclDestroyTensorList(xl1); aclDestroyTensorList(wl1); aclDestroyTensorList(sl1);
            aclDestroyTensorList(xsl1); aclDestroyTensorList(ol1);

            aclTensor* tg1_s = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, out1_p);
            aclTensor* tac_bf = aclCreateTensor(sac, 2, ACL_BF16, stac, 0, ACL_FORMAT_ND, sac, 2, out2_p);
            ws = 0; ex = nullptr;
            st = aclnnSwiGluGetWorkspaceSize(tg1_s, -1, tac_bf, &ws, &ex);
            CHECK(st == ACL_SUCCESS);
            st = aclnnSwiGlu(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS);
            aclDestroyTensor(tg1_s);

            aclTensor* tac_i8 = aclCreateTensor(sac, 2, ACL_INT8, stac, 0, ACL_FORMAT_ND, sac, 2, out3_p);
            aclTensor* tac_sc = aclCreateTensor(ser, 1, ACL_FLOAT, ster, 0, ACL_FORMAT_ND, ser, 1, out4_p);
            ws = 0; ex = nullptr;
            st = aclnnDynamicQuantGetWorkspaceSize(tac_bf, nullptr, tac_i8, tac_sc, &ws, &ex);
            CHECK(st == ACL_SUCCESS);
            st = aclnnDynamicQuant(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS);
            aclDestroyTensor(tac_bf);

            aclTensor* tw2 = aclCreateTensor(sw2, 3, ACL_INT8, stw2, 0, ACL_FORMAT_FRACTAL_NZ, sw2s, 5, in7_p);
            aclTensor* tsc2 = aclCreateTensor(ss2, 2, ACL_BF16, sts2, 0, ACL_FORMAT_ND, ss2, 2, in8_p);
            aclTensor* tg2 = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, out5_p);
            aclTensor* x2a[1] = {{tac_i8}}; aclTensor* w2a[1] = {{tw2}}; aclTensor* s2a[1] = {{tsc2}};
            aclTensor* xs2a[1] = {{tac_sc}}; aclTensor* o2a[1] = {{tg2}};
            aclTensorList* xl2 = aclCreateTensorList(x2a, 1);
            aclTensorList* wl2 = aclCreateTensorList(w2a, 1);
            aclTensorList* sl2 = aclCreateTensorList(s2a, 1);
            aclTensorList* xsl2 = aclCreateTensorList(xs2a, 1);
            aclTensorList* ol2 = aclCreateTensorList(o2a, 1);
            ws = 0; ex = nullptr;
            st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl2, wl2, nullptr, sl2, nullptr, nullptr, nullptr, xsl2,
                tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol2, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM2 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM2 failed: " << st;
            aclDestroyTensorList(xl2); aclDestroyTensorList(wl2); aclDestroyTensorList(sl2);
            aclDestroyTensorList(xsl2); aclDestroyTensorList(ol2);
            aclDestroyTensor(tgl);

            aclTensor* tg2_u = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, out5_p);
            aclTensor* ter = aclCreateTensor(ser, 1, ACL_INT32, ster, 0, ACL_FORMAT_ND, ser, 1, in1_p);
            aclTensor* tpr = aclCreateTensor(spr, 2, ACL_BF16, stpr, 0, ACL_FORMAT_ND, spr, 2, in4_p);
            aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
            ws = 0; ex = nullptr;
            st = aclnnMoeTokenUnpermuteGetWorkspaceSize(tg2_u, ter, tpr, false, nullptr, ty, &ws, &ex);
            CHECK(st == ACL_SUCCESS);
            st = aclnnMoeTokenUnpermute(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
            CHECK(st == ACL_SUCCESS);
            aclDestroyTensor(tg2_u); aclDestroyTensor(ter); aclDestroyTensor(tpr); aclDestroyTensor(ty);
        """
        srcs = (src_route, src_body)
        _MOE_W8A8_SRC_CACHE[key] = srcs
    src_route, src_body = srcs
    ex_x, ex_row, ex_cnt, x_sc = jt.code(
        [(TK, H), (TK,), (E,), (TK,)], ["int8", "int32", "int32", "float32"], [x, topk_ids],
        cuda_header=_HDR, cuda_src=src_route, backend="acl",
    )
    gl = ex_cnt.int64()
    y, _, _, _, _, _ = jt.code(
        [(T, H), (TK, 2 * I), (TK, I), (TK, I), (TK,), (TK, H)],
        ["bfloat16", "bfloat16", "bfloat16", "int8", "float32", "bfloat16"],
        [ex_x, ex_row, gl, x_sc, probs_bf16, w13_i8_nz, w13_sc_bf16, w2_i8_nz, w2_sc_bf16],
        cuda_header=_HDR, cuda_src=src_body, backend="acl",
    )
    return y


def patch_fp8_moe_acl(module):
    """Patch Fp8MoEMethod on ACL to load uint8 FP8 weights and run CANN 8.5 NZ MoE."""
    if getattr(module, "_jittor_acl_fp8_moe_patched", False):
        return False
    if not _acl_active(jt):
        return False
    cls = getattr(module, "Fp8MoEMethod", None)
    if cls is None:
        return False

    orig_init = cls.__init__
    orig_create = cls.create_weights
    orig_process = cls.process_weights_after_loading
    orig_apply = cls.apply

    def _init(self, quant_config, layer):
        super(cls, self).__init__(layer.moe_config)
        self.quant_config = quant_config
        self.weight_block_size = self.quant_config.weight_block_size
        self.block_quant = self.weight_block_size is not None
        self.weight_scale_name = "weight_scale_inv" if self.block_quant else "weight_scale"
        self.weight_scale_refine = None
        self.moe_block_shape = self.weight_block_size
        self.fp8_backend = None
        self.experts_cls = None
        self.moe_kernel = None

    def _create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        import torch
        from vllm.model_executor.utils import set_weight_attrs
        FusedMoeWeightScaleSupported = module.FusedMoeWeightScaleSupported
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.weight_block_size = self.weight_block_size if self.block_quant else None
        layer._acl_hidden_size = int(hidden_size)
        layer._acl_inter_size = int(intermediate_size_per_partition)

        w13_weight = torch.nn.Parameter(
            torch.empty(num_experts, self.moe.w13_num_shards * intermediate_size_per_partition, hidden_size, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size_per_partition, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        if self.block_quant:
            bn, bk = self.weight_block_size[0], self.weight_block_size[1]
            w13_scale_data = torch.ones(
                num_experts,
                self.moe.w13_num_shards * ((intermediate_size_per_partition + bn - 1) // bn),
                (hidden_size + bk - 1) // bk,
                dtype=torch.float32,
            )
            w2_scale_data = torch.ones(
                num_experts,
                (hidden_size + bn - 1) // bn,
                (intermediate_size_per_partition + bk - 1) // bk,
                dtype=torch.float32,
            )
        else:
            w13_scale_data = torch.ones(num_experts, self.moe.w13_num_shards, dtype=torch.float32)
            w2_scale_data = torch.ones(num_experts, dtype=torch.float32)

        w13_sc = torch.nn.Parameter(w13_scale_data, requires_grad=False)
        w2_sc = torch.nn.Parameter(w2_scale_data, requires_grad=False)
        layer.register_parameter(f"w13_{self.weight_scale_name}", w13_sc)
        layer.register_parameter(f"w2_{self.weight_scale_name}", w2_sc)
        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = (
            FusedMoeWeightScaleSupported.BLOCK.value
            if self.block_quant
            else FusedMoeWeightScaleSupported.TENSOR.value
        )
        set_weight_attrs(w13_sc, scale_attrs)
        set_weight_attrs(w2_sc, scale_attrs)
        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def _process_weights_after_loading(self, layer):
        import torch
        mode = acl_moe_mode()
        w13_u8 = layer.w13_weight._var if hasattr(layer.w13_weight, "_var") else layer.w13_weight
        w2_u8 = layer.w2_weight._var if hasattr(layer.w2_weight, "_var") else layer.w2_weight
        sc13 = getattr(layer, f"w13_{self.weight_scale_name}")
        sc2 = getattr(layer, f"w2_{self.weight_scale_name}")
        sc13_v = sc13._var if hasattr(sc13, "_var") else sc13
        sc2_v = sc2._var if hasattr(sc2, "_var") else sc2
        if not self.block_quant or int(getattr(self.moe, "w13_num_shards", 2)) != 2:
            raise NotImplementedError(
                f"ACL FusedMoE FP8 path currently requires block_quant=True and dual gate/up shards, "
                f"got block_quant={self.block_quant}, w13_num_shards={getattr(self.moe, 'w13_num_shards', None)}"
            )
        if getattr(self.moe, "ep_size", 1) != 1:
            raise NotImplementedError(f"ACL FusedMoE FP8 path does not yet support EP (ep_size={self.moe.ep_size})")
        bs = tuple(self.weight_block_size)

        w13_nz, w13_sc = pack_fp8_experts_to_nz(w13_u8, sc13_v, mode=mode, block_size=bs)
        w2_nz, w2_sc = pack_fp8_experts_to_nz(w2_u8, sc2_v, mode=mode, block_size=bs)

        layer._acl_moe_mode = mode
        layer._acl_w13_nz = w13_nz
        layer._acl_w13_sc = w13_sc
        layer._acl_w2_nz = w2_nz
        layer._acl_w2_sc = w2_sc

        # Free raw FP8 weights & scales immediately to reclaim HBM!
        dev = layer.w13_weight.device
        layer.w13_weight.data = torch.empty((0,), dtype=torch.uint8, device=dev)
        layer.w2_weight.data = torch.empty((0,), dtype=torch.uint8, device=dev)
        sc13.data = torch.empty((0,), dtype=torch.float32, device=dev)
        sc2.data = torch.empty((0,), dtype=torch.float32, device=dev)
        jt.gc()

    def _apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        import torch
        xv = x._var if hasattr(x, "_var") else x
        twv = topk_weights._var if hasattr(topk_weights, "_var") else topk_weights
        tiv = topk_ids._var if hasattr(topk_ids, "_var") else topk_ids
        mode = getattr(layer, "_acl_moe_mode", "bf16_nz")
        E = int(layer.num_experts)
        I = int(layer._acl_inter_size)
        if mode == "w8a8_nz":
            out = acl_fused_moe_w8a8_nz(
                xv, layer._acl_w13_nz, layer._acl_w13_sc,
                layer._acl_w2_nz, layer._acl_w2_sc,
                twv, tiv, E, I,
            )
        else:
            out = acl_fused_moe_bf16_nz(
                xv, layer._acl_w13_nz, layer._acl_w2_nz,
                twv, tiv, E, I,
            )
        return torch.Tensor(out)

    set_attr(cls, "__init__", _init)
    set_attr(cls, "is_monolithic", property(lambda self: False))
    set_attr(cls, "topk_indices_dtype", property(lambda self: None))
    set_attr(cls, "create_weights", _create_weights)
    set_attr(cls, "process_weights_after_loading", _process_weights_after_loading)
    set_attr(cls, "apply", _apply)
    set_attr(module, "_jittor_acl_fp8_moe_patched", True)
    return True


def patch_fused_topk_acl(module):
    """Accelerate standard softmax+topk+renorm router with CANN aclnnMoeGatingTopKSoftmaxV2."""
    if getattr(module, "_jittor_acl_topk_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig = getattr(module, "fused_topk", None)
    if orig is None:
        return False

    def acl_fused_topk(
        hidden_states,
        gating_output,
        topk: int,
        renormalize: bool,
        indices_type=None,
        scoring_func: str = "softmax",
        **kwargs,
    ):
        import torch
        gv = gating_output._var if hasattr(gating_output, "_var") else gating_output
        if scoring_func != "softmax" or kwargs or int(gv.shape[0]) == 0:
            return orig(hidden_states, gating_output, topk, renormalize, indices_type=indices_type, scoring_func=scoring_func, **kwargs)
        wt, idx = acl_moe_gating_topk_softmax(gv, int(topk), bool(renormalize))
        t_wt = torch.Tensor(wt)
        t_idx = torch.Tensor(idx)
        if indices_type is not None and t_idx.dtype != indices_type:
            t_idx = t_idx.to(dtype=indices_type)
        return t_wt, t_idx, t_idx

    set_attr(module, "fused_topk", acl_fused_topk)
    set_attr(module, "_jittor_acl_topk_patched", True)
    return True



def patch_shared_experts_acl(module):
    """Disable multi-stream SharedExperts overlap on ACL.

    ACL executes on a single compute stream; using an aux stream injects per-layer
    torch.cuda.Event.record() calls that call jt.sync_all(False) mid-StepCapture,
    breaking full-step ACLGraph capture and adding 80+ syncs per step.
    """
    cls = getattr(module, "SharedExperts", None)
    if cls is None or getattr(cls, "_jittor_acl_se_patched", False):
        return False
    if not _acl_active(jt):
        return False

    orig_init = cls.__init__
    orig_order = cls._determine_shared_experts_order
    SharedExpertsOrder = getattr(module, "SharedExpertsOrder", None)

    def acl_se_init(self, *args, **kwargs):
        import vllm.envs as envs
        prev = getattr(envs, "VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
        envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM = True
        try:
            orig_init(self, *args, **kwargs)
        finally:
            envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM = prev
        self._stream = None

    def acl_se_order(self, hidden_states):
        res = orig_order(self, hidden_states)
        if SharedExpertsOrder is not None and res == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED:
            return SharedExpertsOrder.NO_OVERLAP
        return res

    set_attr(cls, "__init__", acl_se_init)
    set_attr(cls, "_determine_shared_experts_order", acl_se_order)
    set_attr(cls, "_jittor_acl_se_patched", True)
    return True


PATCHES = {
    "vllm.model_executor.layers.fused_moe.runner.shared_experts": patch_shared_experts_acl,
    "vllm.model_executor.layers.quantization.fp8": patch_fp8_moe_acl,
    "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce": patch_fused_topk_acl,
    "vllm.model_executor.layers.fused_moe.router.fused_topk_router": patch_fused_topk_acl,
}
