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
#include <aclnnop/aclnn_grouped_matmul_swiglu_quant_weight_nz.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_dynamic_quant.h>
#include <aclnnop/aclnn_moe_token_unpermute.h>
#include <aclnnop/aclnn_cast.h>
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
    scale_dtype: str = "bfloat16",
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
        sc_dt = "float32" if scale_dtype == "float32" else "bfloat16"
        out_sc = jt.empty((E, N), dtype=sc_dt)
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
            out_sc[s:e] = sc if sc_dt == "float32" else sc.bfloat16()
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
    x = x.contiguous()
    if str(topk_ids.dtype) != "int32":
        topk_ids = topk_ids.int32()
    topk_ids = topk_ids.contiguous()
    probs_bf16 = topk_weights.bfloat16() if str(topk_weights.dtype) != "bfloat16" else topk_weights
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

    # 1-shot fused InitRoutingV2 -> Cast(i32->i64) -> GMM1 -> SwiGlu -> GMM2 -> Unpermute
    # in ONE jt.code op with a single 512B-aligned scratch buffer (~2.0x faster on T=1 decode).
    key = ("bf16_oneshot", E, H, I, K)
    src_all = _MOE_BF16_SRC_CACHE.get(key)
    if src_all is None:
        src_all = f"""
            int64_t T = in0->shape[0], H = {H}, I = {I}, I2 = {2*I}, E = {E}, K = {K}, TK = T * K;
            auto stream = acl_current_stream();
            auto a512 = [](size_t n) -> size_t {{ return (n + 511) & ~size_t(511); }};
            uint8_t* base = reinterpret_cast<uint8_t*>(out1_p);
            size_t off = 0;
            void* ex_x_p   = base + off; off += a512(size_t(TK) * H * 2);
            void* ex_row_p = base + off; off += a512(size_t(TK) * 4);
            void* cnt32_p  = base + off; off += a512(size_t(E) * 4);
            void* cnt64_p  = base + off; off += a512(size_t(E) * 8);
            void* g1_p     = base + off; off += a512(size_t(TK) * I2 * 2);
            void* act_p    = base + off; off += a512(size_t(TK) * I * 2);
            void* g2_p     = base + off; off += a512(size_t(TK) * H * 2);
            CHECK(off <= static_cast<size_t>(out1->num)) << "MoE BF16 scratch too small";

            int64_t sy[2] = {{T, H}}, sty[2] = {{H, 1}};
            int64_t si[2] = {{T, K}}, sti[2] = {{K, 1}};
            int64_t sx[2] = {{TK, H}}, stx[2] = {{H, 1}};
            int64_t ser[1] = {{TK}}, ster[1] = {{1}};
            int64_t sgl[1] = {{E}}, stgl[1] = {{1}};
            int64_t sw1[3] = {{E, H, I2}}, stw1[3] = {{H * I2, I2, 1}};
            int64_t sw1s[5] = {{in3->shape[0], in3->shape[1], in3->shape[2], in3->shape[3], in3->shape[4]}};
            int64_t sg1[2] = {{TK, I2}}, stg1[2] = {{I2, 1}};
            int64_t sac[2] = {{TK, I}}, stac[2] = {{I, 1}};
            int64_t sw2[3] = {{E, I, H}}, stw2[3] = {{I * H, H, 1}};
            int64_t sw2s[5] = {{in4->shape[0], in4->shape[1], in4->shape[2], in4->shape[3], in4->shape[4]}};

            aclTensor* tx = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, in0_p);
            aclTensor* ti = aclCreateTensor(si, 2, ACL_INT32, sti, 0, ACL_FORMAT_ND, si, 2, in1_p);
            aclTensor* tex = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, ex_x_p);
            aclTensor* ter = aclCreateTensor(ser, 1, ACL_INT32, ster, 0, ACL_FORMAT_ND, ser, 1, ex_row_p);
            aclTensor* tec = aclCreateTensor(sgl, 1, ACL_INT32, stgl, 0, ACL_FORMAT_ND, sgl, 1, cnt32_p);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            auto st = aclnnMoeInitRoutingV2GetWorkspaceSize(
                tx, ti, TK, 0, E, 0, 2, false, tex, ter, tec, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "InitRoutingV2GetWS failed: " << st;
            st = aclnnMoeInitRoutingV2(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "InitRoutingV2 failed: " << st;
            aclDestroyTensor(tx); aclDestroyTensor(ti);

            aclTensor* tgl = aclCreateTensor(sgl, 1, ACL_INT64, stgl, 0, ACL_FORMAT_ND, sgl, 1, cnt64_p);
            ws = 0; ex = nullptr;
            st = aclnnCastGetWorkspaceSize(tec, ACL_INT64, tgl, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE CastGetWS failed: " << st;
            st = aclnnCast(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE Cast failed: " << st;
            aclDestroyTensor(tec);

            aclTensor* tw1 = aclCreateTensor(sw1, 3, ACL_BF16, stw1, 0, ACL_FORMAT_FRACTAL_NZ, sw1s, 5, in3_p);
            aclTensor* tg1 = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, g1_p);
            aclTensor* x1a[1] = {{tex}}; aclTensor* w1a[1] = {{tw1}}; aclTensor* o1a[1] = {{tg1}};
            aclTensorList* xl1 = aclCreateTensorList(x1a, 1);
            aclTensorList* wl1 = aclCreateTensorList(w1a, 1);
            aclTensorList* ol1 = aclCreateTensorList(o1a, 1);
            ws = 0; ex = nullptr;
            st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl1, wl1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol1, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM1 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM1 failed: " << st;
            aclDestroyTensorList(xl1); aclDestroyTensorList(wl1); aclDestroyTensorList(ol1);

            aclTensor* tg1_s = aclCreateTensor(sg1, 2, ACL_BF16, stg1, 0, ACL_FORMAT_ND, sg1, 2, g1_p);
            aclTensor* tac = aclCreateTensor(sac, 2, ACL_BF16, stac, 0, ACL_FORMAT_ND, sac, 2, act_p);
            ws = 0; ex = nullptr;
            st = aclnnSwiGluGetWorkspaceSize(tg1_s, -1, tac, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE SwiGlu GetWS failed: " << st;
            st = aclnnSwiGlu(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE SwiGlu failed: " << st;
            aclDestroyTensor(tg1_s);

            aclTensor* tw2 = aclCreateTensor(sw2, 3, ACL_BF16, stw2, 0, ACL_FORMAT_FRACTAL_NZ, sw2s, 5, in4_p);
            aclTensor* tg2 = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, g2_p);
            aclTensor* x2a[1] = {{tac}}; aclTensor* w2a[1] = {{tw2}}; aclTensor* o2a[1] = {{tg2}};
            aclTensorList* xl2 = aclCreateTensorList(x2a, 1);
            aclTensorList* wl2 = aclCreateTensorList(w2a, 1);
            aclTensorList* ol2 = aclCreateTensorList(o2a, 1);
            ws = 0; ex = nullptr;
            st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl2, wl2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                tgl, nullptr, nullptr, nullptr, 3, 0, 1, 0, nullptr, 0, ol2, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM2 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE BF16 GMM2 failed: " << st;
            aclDestroyTensorList(xl2); aclDestroyTensorList(wl2); aclDestroyTensorList(ol2);
            aclDestroyTensor(tgl);

            aclTensor* tg2_u = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, g2_p);
            aclTensor* tpr = aclCreateTensor(si, 2, ACL_BF16, sti, 0, ACL_FORMAT_ND, si, 2, in2_p);
            aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
            ws = 0; ex = nullptr;
            st = aclnnMoeTokenUnpermuteGetWorkspaceSize(tg2_u, ter, tpr, false, nullptr, ty, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE Unpermute GetWS failed: " << st;
            st = aclnnMoeTokenUnpermute(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE Unpermute failed: " << st;
            aclDestroyTensor(tg2_u); aclDestroyTensor(ter); aclDestroyTensor(tpr); aclDestroyTensor(ty);
        """
        _MOE_BF16_SRC_CACHE[key] = src_all

    def _a512(n: int) -> int:
        return (n + 511) & ~511

    sc_bytes = (
        _a512(TK * H * 2) + _a512(TK * 4) + _a512(E * 4) + _a512(E * 8)
        + _a512(TK * (2 * I) * 2) + _a512(TK * I * 2) + _a512(TK * H * 2)
    )
    y, _ = jt.code(
        [(T, H), (sc_bytes,)],
        ["bfloat16", "uint8"],
        [x, topk_ids, probs_bf16, w13_nz, w2_nz],
        cuda_header=_HDR, cuda_src=src_all, backend="acl",
    )
    return y


def acl_fused_moe_w8a8_nz(
    x: jt.Var,
    w13_i8_nz: jt.Var,
    w13_sc: jt.Var,
    w2_i8_nz: jt.Var,
    w2_sc_bf16: jt.Var,
    topk_weights: jt.Var,
    topk_ids: jt.Var,
    num_experts: int,
    intermediate_size: int,
) -> jt.Var:
    """1-shot CANN 8.5 W8A8_NZ MoE: InitRoutingQuantV2(cumsum) -> SwigluQuantWeightNZ -> GMM2(cumsum) -> Unpermute."""
    x = x.contiguous()
    if str(topk_ids.dtype) != "int32":
        topk_ids = topk_ids.int32()
    topk_ids = topk_ids.contiguous()
    probs_bf16 = (topk_weights.bfloat16() if str(topk_weights.dtype) != "bfloat16" else topk_weights).contiguous()

    if str(x.dtype).removeprefix("torch.") != "bfloat16" or len(x.shape) != 2:
        raise TypeError(f"acl_fused_moe_w8a8_nz requires 2D bfloat16 x, got {x.dtype} {tuple(x.shape)}")
    if len(w13_i8_nz.shape) != 5 or len(w2_i8_nz.shape) != 5 or str(w13_i8_nz.dtype) != "int8" or str(w2_i8_nz.dtype) != "int8":
        raise TypeError("acl_fused_moe_w8a8_nz requires 5D int8 NZ weights")
    T, H = int(x.shape[0]), int(x.shape[1])
    K = int(topk_ids.shape[1])
    if len(topk_ids.shape) != 2 or int(topk_ids.shape[0]) != T or tuple(int(d) for d in probs_bf16.shape) != (T, K):
        raise ValueError(f"ACL MoE routing shape mismatch: x={tuple(x.shape)} ids={tuple(topk_ids.shape)} probs={tuple(probs_bf16.shape)}")
    TK = T * K
    E = int(num_experts)
    I = int(intermediate_size)
    if tuple(int(d) for d in w13_sc.shape) != (E, 2 * I) or tuple(int(d) for d in w2_sc_bf16.shape) != (E, H):
        raise ValueError(f"ACL MoE W8A8 scale shape mismatch: w13_sc={tuple(w13_sc.shape)}, w2_sc={tuple(w2_sc_bf16.shape)}")
    w13_sc_f32 = (w13_sc.float32() if str(w13_sc.dtype) != "float32" else w13_sc).contiguous()
    w2_sc_bf = (w2_sc_bf16.bfloat16() if str(w2_sc_bf16.dtype) != "bfloat16" else w2_sc_bf16).contiguous()
    if T == 0:
        return jt.empty((0, H), dtype="bfloat16")

    key = ("w8a8_opt_a", E, H, I, K)
    src_all = _MOE_W8A8_SRC_CACHE.get(key)
    if src_all is None:
        src_all = f"""
            int64_t T = in0->shape[0], H = {H}, I = {I}, I2 = {2*I}, E = {E}, K = {K}, M = T * K;
            auto stream = acl_current_stream();
            auto a512 = [](size_t n) -> size_t {{ return (n + 511) & ~size_t(511); }};
            uint8_t* base = reinterpret_cast<uint8_t*>(out1_p);
            size_t off = 0;
            void* exp_x_p    = base + off; off += a512(size_t(M) * H * 1);
            void* row_idx_p  = base + off; off += a512(size_t(M) * 4);
            void* cnt_i32_p  = base + off; off += a512(size_t(E) * 4);
            void* cnt_i64_p  = base + off; off += a512(size_t(E) * 8);
            void* dyn_sc1_p  = base + off; off += a512(size_t(M) * 4);
            void* gmm1_out_p = base + off; off += a512(size_t(M) * I * 1);
            void* gmm1_sc_p  = base + off; off += a512(size_t(M) * 4);
            void* gmm2_out_p = base + off; off += a512(size_t(M) * H * 2);
            CHECK(off <= static_cast<size_t>(out1->num)) << "MoE W8A8 scratch too small";

            int64_t sy[2] = {{T, H}}, sty[2] = {{H, 1}};
            int64_t si[2] = {{T, K}}, sti[2] = {{K, 1}};
            int64_t sx[2] = {{M, H}}, stx[2] = {{H, 1}};
            int64_t sm[1] = {{M}}, stm[1] = {{1}};
            int64_t se[1] = {{E}}, ste[1] = {{1}};
            aclTensor* tx = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, in0_p);
            aclTensor* tidx = aclCreateTensor(si, 2, ACL_INT32, sti, 0, ACL_FORMAT_ND, si, 2, in1_p);
            aclTensor* tex = aclCreateTensor(sx, 2, ACL_INT8, stx, 0, ACL_FORMAT_ND, sx, 2, exp_x_p);
            aclTensor* trow = aclCreateTensor(sm, 1, ACL_INT32, stm, 0, ACL_FORMAT_ND, sm, 1, row_idx_p);
            aclTensor* tcnt32 = aclCreateTensor(se, 1, ACL_INT32, ste, 0, ACL_FORMAT_ND, se, 1, cnt_i32_p);
            aclTensor* tdyn1 = aclCreateTensor(sm, 1, ACL_FLOAT, stm, 0, ACL_FORMAT_ND, sm, 1, dyn_sc1_p);
            uint64_t ws = 0; aclOpExecutor* ex = nullptr;
            // expertTokensCountOrCumsumFlag = 1 (cumsum!)
            auto st = aclnnMoeInitRoutingQuantV2GetWorkspaceSize(
                tx, tidx, nullptr, nullptr, M, 0, E, 0, 1, false, 1,
                tex, trow, tcnt32, nullptr, tdyn1, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "InitRoutingQuantV2GetWS failed: " << st;
            st = aclnnMoeInitRoutingQuantV2(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "InitRoutingQuantV2 failed: " << st;
            aclDestroyTensor(tx); aclDestroyTensor(tidx);

            aclTensor* tcnt64 = aclCreateTensor(se, 1, ACL_INT64, ste, 0, ACL_FORMAT_ND, se, 1, cnt_i64_p);
            ws = 0; ex = nullptr;
            st = aclnnCastGetWorkspaceSize(tcnt32, ACL_INT64, tcnt64, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 Cast GetWS failed: " << st;
            st = aclnnCast(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 Cast failed: " << st;
            aclDestroyTensor(tcnt32);

            int64_t sw1[3] = {{E, H, I2}}, stw1[3] = {{H * I2, I2, 1}};
            int64_t sw1s[5] = {{in3->shape[0], in3->shape[1], in3->shape[2], in3->shape[3], in3->shape[4]}};
            int64_t ssc1[2] = {{E, I2}}, stsc1[2] = {{I2, 1}};
            int64_t sg1[2] = {{M, I}}, stg1[2] = {{I, 1}};
            aclTensor* tw1 = aclCreateTensor(sw1, 3, ACL_INT8, stw1, 0, ACL_FORMAT_FRACTAL_NZ, sw1s, 5, in3_p);
            aclTensor* tw1s = aclCreateTensor(ssc1, 2, ACL_FLOAT, stsc1, 0, ACL_FORMAT_ND, ssc1, 2, in4_p);
            aclTensor* tg1 = aclCreateTensor(sg1, 2, ACL_INT8, stg1, 0, ACL_FORMAT_ND, sg1, 2, gmm1_out_p);
            aclTensor* tg1s = aclCreateTensor(sm, 1, ACL_FLOAT, stm, 0, ACL_FORMAT_ND, sm, 1, gmm1_sc_p);
            ws = 0; ex = nullptr;
            st = aclnnGroupedMatmulSwigluQuantWeightNZGetWorkspaceSize(
                tex, tw1, nullptr, nullptr, tw1s, tdyn1, tcnt64, tg1, tg1s, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE SwigluQuantWeightNZ GetWS failed: " << st;
            st = aclnnGroupedMatmulSwigluQuantWeightNZ(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE SwigluQuantWeightNZ failed: " << st;
            aclDestroyTensor(tex); aclDestroyTensor(tw1); aclDestroyTensor(tw1s); aclDestroyTensor(tdyn1);

            int64_t sw2[3] = {{E, I, H}}, stw2[3] = {{I * H, H, 1}};
            int64_t sw2s[5] = {{in5->shape[0], in5->shape[1], in5->shape[2], in5->shape[3], in5->shape[4]}};
            int64_t ssc2[2] = {{E, H}}, stsc2[2] = {{H, 1}};
            aclTensor* tw2 = aclCreateTensor(sw2, 3, ACL_INT8, stw2, 0, ACL_FORMAT_FRACTAL_NZ, sw2s, 5, in5_p);
            aclTensor* tw2s = aclCreateTensor(ssc2, 2, ACL_BF16, stsc2, 0, ACL_FORMAT_ND, ssc2, 2, in6_p);
            aclTensor* tg2 = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, gmm2_out_p);
            aclTensor* x2a[1] = {{tg1}}; aclTensor* w2a[1] = {{tw2}}; aclTensor* s2a[1] = {{tw2s}};
            aclTensor* xs2a[1] = {{tg1s}}; aclTensor* o2a[1] = {{tg2}};
            aclTensorList* xl2 = aclCreateTensorList(x2a, 1);
            aclTensorList* wl2 = aclCreateTensorList(w2a, 1);
            aclTensorList* sl2 = aclCreateTensorList(s2a, 1);
            aclTensorList* xsl2 = aclCreateTensorList(xs2a, 1);
            aclTensorList* ol2 = aclCreateTensorList(o2a, 1);
            ws = 0; ex = nullptr;
            // groupListType = 0 (cumsum)
            st = aclnnGroupedMatmulWeightNzGetWorkspaceSize(
                xl2, wl2, nullptr, sl2, nullptr, nullptr, nullptr, xsl2,
                tcnt64, nullptr, nullptr, nullptr, 3, 0, 0, 0, nullptr, 0, ol2, nullptr, nullptr, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM2 GetWS failed: " << st;
            st = aclnnGroupedMatmulWeightNz(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 GMM2 failed: " << st;
            aclDestroyTensorList(xl2); aclDestroyTensorList(wl2); aclDestroyTensorList(sl2);
            aclDestroyTensorList(xsl2); aclDestroyTensorList(ol2); aclDestroyTensor(tcnt64);

            aclTensor* tg2_u = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, gmm2_out_p);
            aclTensor* tpr = aclCreateTensor(si, 2, ACL_BF16, sti, 0, ACL_FORMAT_ND, si, 2, in2_p);
            aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
            ws = 0; ex = nullptr;
            st = aclnnMoeTokenUnpermuteGetWorkspaceSize(tg2_u, trow, tpr, false, nullptr, ty, &ws, &ex);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 Unpermute GetWS failed: " << st;
            st = aclnnMoeTokenUnpermute(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
            CHECK(st == ACL_SUCCESS) << "MoE W8A8 Unpermute failed: " << st;
            aclDestroyTensor(tg2_u); aclDestroyTensor(trow); aclDestroyTensor(tpr); aclDestroyTensor(ty);
        """
        _MOE_W8A8_SRC_CACHE[key] = src_all

    def _a512(n: int) -> int:
        return (n + 511) & ~511

    sc_bytes = (
        _a512(TK * H) + _a512(TK * 4) + _a512(E * 4) + _a512(E * 8)
        + _a512(TK * 4) + _a512(TK * I) + _a512(TK * 4) + _a512(TK * H * 2)
    )
    y, _ = jt.code(
        [(T, H), (sc_bytes,)],
        ["bfloat16", "uint8"],
        [x, topk_ids, probs_bf16, w13_i8_nz, w13_sc_f32, w2_i8_nz, w2_sc_bf],
        cuda_header=_HDR, cuda_src=src_all, backend="acl",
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

        w13_nz, w13_sc = pack_fp8_experts_to_nz(w13_u8, sc13_v, mode=mode, block_size=bs, scale_dtype="float32")
        w2_nz, w2_sc = pack_fp8_experts_to_nz(w2_u8, sc2_v, mode=mode, block_size=bs, scale_dtype="bfloat16")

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
        del w13_u8, w2_u8, sc13_v, sc2_v, sc13, sc2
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



_MOE_GATED_SHARED_ASCENDC_SRC = r"""
using namespace AscendC;

// Fused out[r, :] = routed[r, :] + sigmoid(gate[r]) * shared[r, :] (all BF16).
// Splits by (row, tile_of_1024) so N=16, H=2048 runs in 1 single wave of 32 cores!
extern "C" __global__ __aicore__ void acl_moe_add_gated_shared_kernel(
    GM_ADDR routed_gm,
    GM_ADDR shared_gm,
    GM_ADDR gate_gm,
    GM_ADDR out_gm,
    int32_t N,
    int32_t H,
    int32_t ntiles_h,
    int32_t add_routed
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total = N * ntiles_h;
    int32_t per = (total + nblk - 1) / nblk;
    int32_t s = bid * per;
    int32_t e = s + per;
    if (e > total) e = total;
    if (s >= e) return;

    int32_t tile = (H + ntiles_h - 1) / ntiles_h;
    int32_t tile_pad = ((tile + 15) / 16) * 16;

    GlobalTensor<bfloat16_t> gr, gs, gg, go;
    if (add_routed) gr.SetGlobalBuffer((__gm__ bfloat16_t*)routed_gm);
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)shared_gm);
    gg.SetGlobalBuffer((__gm__ bfloat16_t*)gate_gm);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_s0, ub_s1, ub_r0, ub_r1, ub_o0, ub_o1, ub_sf, ub_rf, ub_gbf, ub_gf;
    pipe.InitBuffer(ub_s0,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_s1,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_r0,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_r1,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_o0,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_o1,  tile_pad * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_sf,  tile_pad * sizeof(float));
    pipe.InitBuffer(ub_rf,  tile_pad * sizeof(float));
    pipe.InitBuffer(ub_gbf, 16 * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_gf,  16 * sizeof(float));

    LocalTensor<bfloat16_t> ls[2] = {ub_s0.Get<bfloat16_t>(), ub_s1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lr[2] = {ub_r0.Get<bfloat16_t>(), ub_r1.Get<bfloat16_t>()};
    LocalTensor<bfloat16_t> lo[2] = {ub_o0.Get<bfloat16_t>(), ub_o1.Get<bfloat16_t>()};
    LocalTensor<float> lsf = ub_sf.Get<float>();
    LocalTensor<float> lrf = ub_rf.Get<float>();
    LocalTensor<bfloat16_t> lgbf = ub_gbf.Get<bfloat16_t>();
    LocalTensor<float> lgf = ub_gf.Get<float>();

    const event_t ev_in[2]  = {EVENT_ID0, EVENT_ID1};
    const event_t ev_out[2] = {EVENT_ID2, EVENT_ID3};
    bool aligned_all = (H % 16 == 0) && (tile % 16 == 0) && (H % ntiles_h == 0);

    #define MOE_LOAD_TILE(IDX, BUF) do {         int32_t _r = (IDX) / ntiles_h;         int32_t _d0 = ((IDX) % ntiles_h) * tile;         int32_t _len = (H - _d0 < tile) ? (H - _d0) : tile;         int64_t _off = (int64_t)_r * H + _d0;         if (aligned_all) {             DataCopy(ls[BUF], gs[_off], tile);             if (add_routed) DataCopy(lr[BUF], gr[_off], tile);         } else {             DataCopyExtParams _cp{(uint16_t)1, (uint32_t)(_len * sizeof(bfloat16_t)), 0, 0, 0};             DataCopyPadExtParams<bfloat16_t> _pad{false, 0, 0, (bfloat16_t)0};             DataCopyPad(ls[BUF], gs[_off], _cp, _pad);             if (add_routed) DataCopyPad(lr[BUF], gr[_off], _cp, _pad);         }         SetFlag<HardEvent::MTE2_V>(ev_in[BUF]);     } while (0)

    MOE_LOAD_TILE(s, 0);
    SetFlag<HardEvent::MTE3_V>(ev_out[0]);
    SetFlag<HardEvent::MTE3_V>(ev_out[1]);

    int32_t cached_r = -1;
    float cached_sig = 0.0f;

    for (int32_t idx = s; idx < e; ++idx) {
        int32_t cur = (idx - s) & 1;
        int32_t nxt = cur ^ 1;
        if (idx + 1 < e) {
            if (idx > s) WaitFlag<HardEvent::V_MTE2>(ev_in[nxt]);
            MOE_LOAD_TILE(idx + 1, nxt);
        }
        int32_t r = idx / ntiles_h;
        int32_t d0 = (idx % ntiles_h) * tile;
        int32_t len = (H - d0 < tile) ? (H - d0) : tile;
        int32_t len_pad = ((len + 15) / 16) * 16;

        if (r != cached_r) {
            bfloat16_t g_raw = gg.GetValue(r);
            lgbf.SetValue(0, g_raw);
            SetFlag<HardEvent::S_V>(EVENT_ID4);
            WaitFlag<HardEvent::S_V>(EVENT_ID4);
            Cast(lgf, lgbf, RoundMode::CAST_NONE, 16);
            PipeBarrier<PIPE_V>();
            Muls(lgf, lgf, -1.0f, 16);
            PipeBarrier<PIPE_V>();
            Exp(lgf, lgf, 16);
            PipeBarrier<PIPE_V>();
            Adds(lgf, lgf, 1.0f, 16);
            SetFlag<HardEvent::V_S>(EVENT_ID4);
            WaitFlag<HardEvent::V_S>(EVENT_ID4);
            cached_sig = 1.0f / lgf.GetValue(0);
            cached_r = r;
        }

        WaitFlag<HardEvent::MTE2_V>(ev_in[cur]);
        Cast(lsf, ls[cur], RoundMode::CAST_NONE, len_pad);
        if (add_routed) Cast(lrf, lr[cur], RoundMode::CAST_NONE, len_pad);
        SetFlag<HardEvent::V_MTE2>(ev_in[cur]);
        PipeBarrier<PIPE_V>();
        if (add_routed) {
            Axpy<float, float>(lrf, lsf, cached_sig, len_pad);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev_out[cur]);
            Cast(lo[cur], lrf, RoundMode::CAST_RINT, len_pad);
        } else {
            Muls(lsf, lsf, cached_sig, len_pad);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(ev_out[cur]);
            Cast(lo[cur], lsf, RoundMode::CAST_RINT, len_pad);
        }
        SetFlag<HardEvent::V_MTE3>(ev_out[cur]);
        WaitFlag<HardEvent::V_MTE3>(ev_out[cur]);
        int64_t off = (int64_t)r * H + d0;
        if (aligned_all) {
            DataCopy(go[off], lo[cur], tile);
        } else {
            DataCopyExtParams cp_out{(uint16_t)1, (uint32_t)(len * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(go[off], lo[cur], cp_out);
        }
        SetFlag<HardEvent::MTE3_V>(ev_out[cur]);
    }
    WaitFlag<HardEvent::MTE3_V>(ev_out[0]);
    WaitFlag<HardEvent::MTE3_V>(ev_out[1]);
    WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s - 1) & 1]);
    if (e - s >= 2) WaitFlag<HardEvent::V_MTE2>(ev_in[(e - s) & 1]);
    #undef MOE_LOAD_TILE
    PipeBarrier<PIPE_ALL>();
}

extern "C" void acl_moe_add_gated_shared_launch(
    void* routed, void* shared, void* gate, void* out,
    int32_t N, int32_t H, int32_t ntiles_h, int32_t add_routed,
    uint32_t nblk, void* stream
) {
    acl_moe_add_gated_shared_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)routed, (GM_ADDR)shared, (GM_ADDR)gate, (GM_ADDR)out,
        N, H, ntiles_h, add_routed);
}
"""

_MOE_GATED_HDR = (r"""
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
namespace jittor { namespace {
using MoeGatedSharedFn = void (*)(void*, void*, void*, void*, int32_t, int32_t, int32_t, int32_t, uint32_t, void*);
static const string& jt_moe_gated_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static MoeGatedSharedFn jt_moe_gated_fn() {
    static MoeGatedSharedFn fn = reinterpret_cast<MoeGatedSharedFn>(
        acl_compile_ascendc_kernel("acl_asc_qwen4_moe_gated_v1b", jt_moe_gated_src(), "acl_moe_add_gated_shared_launch"));
    return fn;
}
static inline uint32_t jt_moe_gated_nblk(int32_t total) {
    int32_t cores = acl_ascendc_vector_cores();
    int32_t n = total < cores ? total : cores;
    return static_cast<uint32_t>(n > 0 ? n : 1);
}
}}
""").replace("__SRC__", _MOE_GATED_SHARED_ASCENDC_SRC)


def acl_moe_add_gated_shared(routed, shared, gate_logit):
    """Fused BF16 routed + sigmoid(gate_logit) * shared in 1 AscendC kernel."""
    rv = routed._var if hasattr(routed, "_var") else routed
    sv = shared._var if hasattr(shared, "_var") else shared
    gv = gate_logit._var if hasattr(gate_logit, "_var") else gate_logit
    if not rv._storage_is_contiguous():
        rv = rv.contiguous()
    if not sv._storage_is_contiguous():
        sv = sv.contiguous()
    if not gv._storage_is_contiguous():
        gv = gv.contiguous()
    N, H = int(sv.shape[0]), int(sv.shape[1])
    if N == 0:
        return routed.new_empty(routed.shape) if hasattr(routed, "new_empty") else jt.empty((0, H), dtype=sv.dtype)
    src = f"""
        auto fn = jt_moe_gated_fn();
        CHECK(fn != nullptr) << "acl_moe_add_gated_shared compile failed";
        int32_t N = static_cast<int32_t>(in1->shape[0]);
        int32_t H = static_cast<int32_t>(in1->shape[1]);
        int32_t cores = acl_ascendc_vector_cores();
        int32_t nt = (H <= 2048 && N >= cores) ? 1 : ((H + 1023) / 1024);
        fn(in0_p, in1_p, in2_p, out0_p, N, H, nt, 1,
           jt_moe_gated_nblk(N * nt), acl_current_stream());
        acl_ascendc_maybe_sync();
    """
    out = jt.code(
        [(N, H)], ["bfloat16"], [rv, sv, gv],
        cuda_header=_MOE_GATED_HDR, cuda_src=src, backend="acl",
    )[0]
    if hasattr(routed, "_var"):
        import torch
        return torch.Tensor(out)
    return out


_DEFER_GATE_STACK: list[list] = []


def patch_shared_experts_acl(module):
    """Disable multi-stream SharedExperts overlap on ACL and support fused gate+add."""
    cls = getattr(module, "SharedExperts", None)
    if cls is None or getattr(cls, "_jittor_acl_se_patched", False):
        return False
    if not _acl_active(jt):
        return False

    orig_init = cls.__init__
    orig_order = cls._determine_shared_experts_order
    orig_forward = cls.forward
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
        layer = getattr(self, "_layer", None)
        _VERIFIED_GATED_MLPS = (
            "Qwen2MoeMLP",
            "Qwen3MoeMLP",
            "Qwen3NextMLP",
            "Qwen3_5MoeMLP",
            "Qwen4MoeMLP",
            "Qwen4ExpMLP",
        )
        down_proj = getattr(layer, "down_proj", None) if layer is not None else None
        self._acl_has_deferrable_gate = (
            layer is not None
            and type(layer).__name__ in _VERIFIED_GATED_MLPS
            and getattr(layer, "expert_gate", None) is not None
            and hasattr(layer, "gate_up_proj")
            and hasattr(layer, "act_fn")
            and down_proj is not None
            and not getattr(down_proj, "reduce_results", False)
            and type(layer).forward.__name__ == "forward"
        )

    def acl_se_order(self, hidden_states):
        res = orig_order(self, hidden_states)
        if SharedExpertsOrder is not None and res == SharedExpertsOrder.MULTI_STREAM_OVERLAPPED:
            return SharedExpertsOrder.NO_OVERLAP
        return res

    def acl_se_forward(self, shared_experts_input, order):
        if (_DEFER_GATE_STACK
                and _DEFER_GATE_STACK[-1][0] is self
                and getattr(self, "_acl_has_deferrable_gate", False)
                and os.environ.get("JITTOR_VLLM_ACL_FUSED_SHARED_GATE", "1") != "0"):
            experts_order = self._determine_shared_experts_order(shared_experts_input)
            if order != experts_order:
                return None
            m = self._layer
            gate_up = m.gate_up_proj(shared_experts_input)
            if isinstance(gate_up, tuple):
                gate_up = gate_up[0]
            h = m.act_fn(gate_up)
            raw_out = m.down_proj(h)
            if isinstance(raw_out, tuple):
                raw_out = raw_out[0]
            gate_logit = m.expert_gate(shared_experts_input)
            if isinstance(gate_logit, tuple):
                gate_logit = gate_logit[0]
            self._output[self._output_idx] = raw_out
            _DEFER_GATE_STACK[-1][1] = gate_logit
            return None
        return orig_forward(self, shared_experts_input, order)

    set_attr(cls, "__init__", acl_se_init)
    set_attr(cls, "_determine_shared_experts_order", acl_se_order)
    set_attr(cls, "forward", acl_se_forward)
    set_attr(cls, "_jittor_acl_se_patched", True)
    return True


def patch_moe_runner_acl(module):
    """Fuse shared_expert sigmoid(gate) * shared + routed into 1 AscendC kernel on ACL."""
    cls = getattr(module, "MoERunner", None)
    if cls is None or getattr(cls, "_jittor_acl_moe_runner_patched", False):
        return False
    if not _acl_active(jt):
        return False
    orig_fwd = cls.forward
    _unpack = getattr(module, "_unpack", None)
    if _unpack is None:
        return False

    def acl_moe_runner_forward(
        self,
        hidden_states,
        router_logits,
        input_ids=None,
        shared_experts_input=None,
    ):
        se = getattr(self, "shared_experts", None)
        can_fuse = (
            os.environ.get("JITTOR_VLLM_ACL_FUSED_SHARED_GATE", "1") != "0"
            and se is not None
            and getattr(se, "_acl_has_deferrable_gate", False)
            and not getattr(self, "_fused_output_is_reduced", True)
            and float(getattr(self, "routed_scaling_factor", 1.0)) == 1.0
            and not self.moe_config.is_sequence_parallel
            and not self.do_naive_dispatch_combine
            and int(self.moe_config.pcp_size) == 1
            and not getattr(self, "has_routed_output_transform", False)
            and not any(frame[0] is se for frame in _DEFER_GATE_STACK)
        )
        if not can_fuse:
            # If re-entering the same SharedExperts owner while an outer frame is active,
            # push a disabled sentinel so the nested call cannot hijack or overwrite the outer logit.
            _need_sentinel = (se is not None and any(frame[0] is se for frame in _DEFER_GATE_STACK))
            if _need_sentinel:
                _DEFER_GATE_STACK.append([None, None])
            try:
                return orig_fwd(
                    self,
                    hidden_states,
                    router_logits,
                    input_ids=input_ids,
                    shared_experts_input=shared_experts_input,
                )
            finally:
                if _need_sentinel:
                    _DEFER_GATE_STACK.pop()
        import torch
        if shared_experts_input is None:
            hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)
        hidden_states, og_pre, og_post = self._maybe_pad_hidden_states(shared_experts_input, hidden_states)
        frame = [se, None]
        _DEFER_GATE_STACK.append(frame)
        try:
            result = self._forward_entry(
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids,
                self._encode_layer_name(),
                self.moe_config.hidden_dim_unpadded if self._quant_method.has_unpadded_output else 0,
            )
            gate_logit = frame[1]
        finally:
            _DEFER_GATE_STACK.pop()

        shared_output, fused_output = _unpack(result)
        if og_pre is not None:
            fused_output = fused_output[..., :og_pre]
        fused_output_is_reduced = self._fused_output_is_reduced
        fused_output, fused_output_is_reduced = self._maybe_reduce_routed_output_before_transform(
            fused_output, fused_output_is_reduced
        )
        shared_output = self._maybe_reduce_shared_expert_output(shared_output, fused_output_is_reduced)
        shared_output, fused_output = self._maybe_apply_routed_scale_to_output(shared_output, fused_output)
        fused_output = self.apply_routed_output_transform(fused_output)

        if shared_output is not None:
            if (gate_logit is not None
                    and shared_output.dtype == torch.bfloat16
                    and fused_output.dtype == torch.bfloat16
                    and gate_logit.dtype == torch.bfloat16
                    and shared_output.ndim == 2
                    and fused_output.shape == shared_output.shape
                    and gate_logit.ndim == 2
                    and gate_logit.shape[0] == shared_output.shape[0]
                    and gate_logit.shape[1] == 1):
                result = acl_moe_add_gated_shared(fused_output, shared_output, gate_logit)
            elif gate_logit is not None:
                import torch.nn.functional as F
                result = F.sigmoid(gate_logit) * shared_output + fused_output
            else:
                result = shared_output + fused_output
        else:
            result = fused_output
        result = self._maybe_reduce_final_output(result, og_post, fused_output_is_reduced)
        return self._maybe_add_zero_expert_output(result)

    set_attr(cls, "forward", acl_moe_runner_forward)
    set_attr(cls, "_jittor_acl_moe_runner_patched", True)
    return True


PATCHES = {
    "vllm.model_executor.layers.fused_moe.runner.shared_experts": patch_shared_experts_acl,
    "vllm.model_executor.layers.fused_moe.runner.moe_runner": patch_moe_runner_acl,
    "vllm.model_executor.layers.quantization.fp8": patch_fp8_moe_acl,
    "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce": patch_fused_topk_acl,
    "vllm.model_executor.layers.fused_moe.router.fused_topk_router": patch_fused_topk_acl,
}
