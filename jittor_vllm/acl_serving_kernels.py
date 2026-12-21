"""Ascend ACL serving-specific kernels owned by jittor-vllm.

Contains the three serving-only Ascend C / ACL ops migrated out of Jittor core:
1. Fused AdaLN indexed gate / RMSNorm + scale-shift kernels (MiniMax-H3 / Omni-DiT).
2. Fused Q/K RMSNorm + partial/full NeoX RoPE Ascend C kernel.
3. In-place 5D and 4D paged KV cache scatter kernels.

Uses only public ``jittor`` APIs (``jt.code(..., backend="acl")``) so this module
satisfies ``tests/relocatable_contract.py``.
"""

import math
import jittor as jt
from .buffers import _acl_active

_ELEM_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
}
_DT_INDEX = {"float32": 0, "float16": 1, "bfloat16": 2}
_SOC_NAME_CACHE = [None]


def _dtype_name(dtype) -> str:
    raw = getattr(dtype, "name", None)
    if not isinstance(raw, str):
        raw = str(dtype)
    return raw.replace("torch.", "").split(".")[-1]


def _soc_name() -> str:
    cached = _SOC_NAME_CACHE[0]
    if cached is not None:
        return cached
    name = ""
    try:
        import torch
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            name = str(torch.cuda.get_device_name(0) or "")
    except Exception:
        name = ""
    _SOC_NAME_CACHE[0] = name
    return name


def _on_acl_device(v) -> bool:
    if not isinstance(v, jt.Var):
        return False
    pb = getattr(v, "placement_backend", 0)
    return pb == 2 or (pb == -1 and _acl_active(jt))


def _is_contiguous_var(v) -> bool:
    fn = getattr(v, "is_contiguous", None)
    if callable(fn):
        return bool(fn())
    return True


def _is_inference_only(*vs) -> bool:
    if bool(getattr(jt.flags, "no_grad", 0)):
        return True
    return all(v.is_stop_grad() for v in vs if isinstance(v, jt.Var))


# ===========================================================================
# 1. Ascend C Fused AdaLN / Indexed Gated-RMSNorm
# ===========================================================================
_ADALN_HEADER = '\n#include <cstdint>\n#include <cstring>\n#include "acl_fused_ascendc.h"\n#include "acl_jittor.h"\n#include "acl_runtime.h"\n\nnamespace jittor {\nnamespace {\n\nusing JtAdalnGateFn = void (*)(\n    const void*, const void*, const void*, const void*, void*,\n    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);\n\nusing JtAdalnRmsFn = void (*)(\n    const void*, const void*, const void*, const void*, const void*, void*,\n    uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, void*);\n\nusing JtAdalnGateRmsFn = void (*)(\n    const void*, const void*, const void*, const void*, const void*, const void*, const void*,\n    void*, void*,\n    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t, void*);\n\nstatic const string& jt_adaln_ascendc_src() {\n    static const string src =\n        string("#") + "include \\"kernel_operator.h\\"\\n"\n        + string("#") + "include <acl/acl.h>\\n"\n        + string("#") + "include <cstdint>\\n"\n        + R"ASCENDC(\nusing namespace AscendC;\n\n__aicore__ inline int64_t jt_read_idx(GM_ADDR idx_ptr, uint32_t r, uint32_t T, uint32_t idx_is_i64) {\n    if (T <= 1u) return 0;\n    int64_t v = idx_is_i64\n        ? reinterpret_cast<const __gm__ int64_t*>(idx_ptr)[r]\n        : static_cast<int64_t>(reinterpret_cast<const __gm__ int32_t*>(idx_ptr)[r]);\n    if (v < 0) v = 0;\n    if (static_cast<uint64_t>(v) >= static_cast<uint64_t>(T)) v = static_cast<int64_t>(T - 1u);\n    return v;\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_load_row_to_f32(\n    TQue<QuePosition::VECIN, 1>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t row_off, uint32_t H)\n{\n    GlobalTensor<T> g;\n    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base) + row_off, H);\n    LocalTensor<T> l = q.AllocTensor<T>();\n    DataCopy(l, g, H);\n    q.EnQue(l);\n    l = q.DeQue<T>();\n    Cast(dst, l, RoundMode::CAST_NONE, H);\n    q.FreeTensor(l);\n}\n\ntemplate <>\n__aicore__ inline void jt_load_row_to_f32<float>(\n    TQue<QuePosition::VECIN, 1>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t row_off, uint32_t H)\n{\n    GlobalTensor<float> g;\n    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base) + row_off, H);\n    LocalTensor<float> l = q.AllocTensor<float>();\n    DataCopy(l, g, H);\n    q.EnQue(l);\n    l = q.DeQue<float>();\n    Muls(dst, l, 1.0f, H);\n    q.FreeTensor(l);\n}\n\n__aicore__ inline float jt_row_rsqrt(\n    LocalTensor<float>& sq, LocalTensor<float>& red,\n    LocalTensor<float>& t1, LocalTensor<float>& t2,\n    uint32_t H, float inv_h, float eps, event_t ev_v_s)\n{\n    const uint32_t full64 = H >> 6;\n    const uint32_t tail = H & 63u;\n    if (full64 > 0u) {\n        WholeReduceSum<float>(red, sq, 64, static_cast<int32_t>(full64), 1, 1, 8);\n        if (full64 <= 64u) {\n            WholeReduceSum<float>(t2, red, static_cast<int32_t>(full64), 1, 1, 1, 8);\n        } else {\n            const uint32_t f2 = full64 >> 6;\n            const uint32_t r2 = full64 & 63u;\n            WholeReduceSum<float>(t1, red, 64, static_cast<int32_t>(f2), 1, 1, 8);\n            WholeReduceSum<float>(t2, t1, static_cast<int32_t>(f2), 1, 1, 1, 8);\n            if (r2 > 0u) {\n                WholeReduceSum<float>(t1, red[f2 << 6], static_cast<int32_t>(r2), 1, 1, 1, 8);\n                Add(t2, t2, t1, 8);\n            }\n        }\n    }\n    if (tail > 0u) {\n        WholeReduceSum<float>(t1, sq[full64 << 6], static_cast<int32_t>(tail), 1, 1, 1, 8);\n        if (full64 > 0u) {\n            Add(t2, t2, t1, 8);\n        } else {\n            Muls(t2, t1, 1.0f, 8);\n        }\n    }\n    Muls(t2, t2, inv_h, 8);\n    Adds(t2, t2, eps, 8);\n    Sqrt(t2, t2, 8);\n    SetFlag<HardEvent::V_S>(ev_v_s);\n    WaitFlag<HardEvent::V_S>(ev_v_s);\n    return 1.0f / t2.GetValue(0);\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_adaln_gate_impl(\n    GM_ADDR x_ptr, GM_ADDR g_ptr, GM_ADDR o_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,\n    uint32_t R, uint32_t H, uint32_t T_g, uint32_t idx_is_i64)\n{\n    const uint32_t blocks = GetBlockNum();\n    const uint32_t bid = GetBlockIdx();\n    const uint32_t r_base = R / blocks;\n    const uint32_t r_rem = R % blocks;\n    const uint32_t r_begin = bid * r_base + (bid < r_rem ? bid : r_rem);\n    const uint32_t r_end = r_begin + r_base + (bid < r_rem ? 1u : 0u);\n    if (r_begin >= r_end) return;\n\n    const uint32_t elem_bytes = sizeof(T);\n    const uint32_t qdepth = (H * elem_bytes <= 8192u) ? 2u : 1u;\n\n    TPipe pipe;\n    TQue<QuePosition::VECIN, 2> qx, qo;\n    TQue<QuePosition::VECIN, 1> qg;\n    TQue<QuePosition::VECOUT, 2> qy;\n    TBuf<QuePosition::VECCALC> bgf, bxf, bof;\n    pipe.InitBuffer(qx, qdepth, H * elem_bytes);\n    pipe.InitBuffer(qo, qdepth, H * elem_bytes);\n    pipe.InitBuffer(qg, 1, H * elem_bytes);\n    pipe.InitBuffer(qy, qdepth, H * elem_bytes);\n    pipe.InitBuffer(bgf, H * 4u);\n    pipe.InitBuffer(bxf, H * 4u);\n    pipe.InitBuffer(bof, H * 4u);\n\n    LocalTensor<float> gf = bgf.Get<float>();\n    LocalTensor<float> xf = bxf.Get<float>();\n    LocalTensor<float> of = bof.Get<float>();\n    int64_t last_idx = -1;\n\n    for (uint32_t r = r_begin; r < r_end; ++r) {\n        const int64_t idx = jt_read_idx(idx_ptr, r, T_g, idx_is_i64);\n        if (idx != last_idx) {\n            jt_load_row_to_f32<T>(qg, gf, g_ptr, idx * static_cast<int64_t>(H), H);\n            last_idx = idx;\n        }\n        const int64_t off = static_cast<int64_t>(r) * static_cast<int64_t>(H);\n        GlobalTensor<T> gx, go, gy;\n        gx.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x_ptr) + off, H);\n        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(o_ptr) + off, H);\n        gy.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y_ptr) + off, H);\n\n        LocalTensor<T> lx = qx.AllocTensor<T>();\n        LocalTensor<T> lo = qo.AllocTensor<T>();\n        DataCopy(lx, gx, H);\n        DataCopy(lo, go, H);\n        qx.EnQue(lx);\n        qo.EnQue(lo);\n\n        lx = qx.DeQue<T>();\n        lo = qo.DeQue<T>();\n        LocalTensor<T> ly = qy.AllocTensor<T>();\n        if constexpr (sizeof(T) == 4) {\n            Mul(of, gf, lo, H);\n            Add(ly, lx, of, H);\n        } else {\n            Cast(xf, lx, RoundMode::CAST_NONE, H);\n            Cast(of, lo, RoundMode::CAST_NONE, H);\n            Mul(of, gf, of, H);\n            Add(xf, xf, of, H);\n            Cast(ly, xf, RoundMode::CAST_RINT, H);\n        }\n        qx.FreeTensor(lx);\n        qo.FreeTensor(lo);\n        qy.EnQue(ly);\n\n        ly = qy.DeQue<T>();\n        DataCopy(gy, ly, H);\n        qy.FreeTensor(ly);\n    }\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_adaln_rms_impl(\n    GM_ADDR x_ptr, GM_ADDR w_ptr, GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,\n    uint32_t R, uint32_t H, uint32_t T_sh, uint32_t T_sc, float eps, uint32_t idx_is_i64)\n{\n    const uint32_t blocks = GetBlockNum();\n    const uint32_t bid = GetBlockIdx();\n    const uint32_t r_base = R / blocks;\n    const uint32_t r_rem = R % blocks;\n    const uint32_t r_begin = bid * r_base + (bid < r_rem ? bid : r_rem);\n    const uint32_t r_end = r_begin + r_base + (bid < r_rem ? 1u : 0u);\n    if (r_begin >= r_end) return;\n\n    const uint32_t elem_bytes = sizeof(T);\n    const uint32_t qdepth = (H * elem_bytes <= 8192u) ? 2u : 1u;\n\n    TPipe pipe;\n    TQue<QuePosition::VECIN, 2> qx;\n    TQue<QuePosition::VECIN, 1> qaux;\n    TQue<QuePosition::VECOUT, 2> qy;\n    TBuf<QuePosition::VECCALC> bwf, bscf, bshf, bxf, bsq, bred, bt1, bt2;\n    pipe.InitBuffer(qx, qdepth, H * elem_bytes);\n    pipe.InitBuffer(qaux, 1, H * elem_bytes);\n    pipe.InitBuffer(qy, qdepth, H * elem_bytes);\n    pipe.InitBuffer(bwf, H * 4u);\n    pipe.InitBuffer(bscf, H * 4u);\n    pipe.InitBuffer(bshf, H * 4u);\n    pipe.InitBuffer(bxf, H * 4u);\n    pipe.InitBuffer(bsq, H * 4u);\n    pipe.InitBuffer(bred, 256u * 4u);\n    pipe.InitBuffer(bt1, 64u * 4u);\n    pipe.InitBuffer(bt2, 64u * 4u);\n\n    LocalTensor<float> wf = bwf.Get<float>();\n    LocalTensor<float> scf = bscf.Get<float>();\n    LocalTensor<float> shf = bshf.Get<float>();\n    LocalTensor<float> xf = bxf.Get<float>();\n    LocalTensor<float> sq = bsq.Get<float>();\n    LocalTensor<float> red = bred.Get<float>();\n    LocalTensor<float> t1 = bt1.Get<float>();\n    LocalTensor<float> t2 = bt2.Get<float>();\n\n    const event_t ev_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));\n    const float inv_h = 1.0f / static_cast<float>(static_cast<int32_t>(H));\n\n    jt_load_row_to_f32<T>(qaux, wf, w_ptr, 0, H);\n    int64_t last_sc = -1;\n    int64_t last_sh = -1;\n\n    for (uint32_t r = r_begin; r < r_end; ++r) {\n        const int64_t isc = jt_read_idx(idx_ptr, r, T_sc, idx_is_i64);\n        if (isc != last_sc) {\n            jt_load_row_to_f32<T>(qaux, scf, sc_ptr, isc * static_cast<int64_t>(H), H);\n            Adds(scf, scf, 1.0f, H);\n            Mul(scf, scf, wf, H);\n            last_sc = isc;\n        }\n        const int64_t ish = jt_read_idx(idx_ptr, r, T_sh, idx_is_i64);\n        if (ish != last_sh) {\n            jt_load_row_to_f32<T>(qaux, shf, sh_ptr, ish * static_cast<int64_t>(H), H);\n            last_sh = ish;\n        }\n\n        const int64_t off = static_cast<int64_t>(r) * static_cast<int64_t>(H);\n        GlobalTensor<T> gx, gy;\n        gx.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x_ptr) + off, H);\n        gy.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y_ptr) + off, H);\n\n        LocalTensor<T> lx = qx.AllocTensor<T>();\n        DataCopy(lx, gx, H);\n        qx.EnQue(lx);\n\n        lx = qx.DeQue<T>();\n        if constexpr (sizeof(T) == 4) {\n            Muls(xf, lx, 1.0f, H);\n        } else {\n            Cast(xf, lx, RoundMode::CAST_NONE, H);\n        }\n        qx.FreeTensor(lx);\n\n        Mul(sq, xf, xf, H);\n        const float rstd = jt_row_rsqrt(sq, red, t1, t2, H, inv_h, eps, ev_v_s);\n\n        Muls(xf, xf, rstd, H);\n        Mul(xf, xf, scf, H);\n        Add(xf, xf, shf, H);\n\n        LocalTensor<T> ly = qy.AllocTensor<T>();\n        if constexpr (sizeof(T) == 4) {\n            Muls(ly, xf, 1.0f, H);\n        } else {\n            Cast(ly, xf, RoundMode::CAST_RINT, H);\n        }\n        qy.EnQue(ly);\n\n        ly = qy.DeQue<T>();\n        DataCopy(gy, ly, H);\n        qy.FreeTensor(ly);\n    }\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_adaln_gate_rms_impl(\n    GM_ADDR res_ptr, GM_ADDR g_ptr, GM_ADDR br_ptr, GM_ADDR w_ptr,\n    GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr,\n    GM_ADDR res_out_ptr, GM_ADDR mod_out_ptr,\n    uint32_t R, uint32_t H, uint32_t T_g, uint32_t T_sh, uint32_t T_sc,\n    float eps, uint32_t idx_is_i64)\n{\n    const uint32_t blocks = GetBlockNum();\n    const uint32_t bid = GetBlockIdx();\n    const uint32_t r_base = R / blocks;\n    const uint32_t r_rem = R % blocks;\n    const uint32_t r_begin = bid * r_base + (bid < r_rem ? bid : r_rem);\n    const uint32_t r_end = r_begin + r_base + (bid < r_rem ? 1u : 0u);\n    if (r_begin >= r_end) return;\n\n    const uint32_t elem_bytes = sizeof(T);\n    const uint32_t qdepth = (H * elem_bytes <= 6144u) ? 2u : 1u;\n\n    TPipe pipe;\n    TQue<QuePosition::VECIN, 2> qr, qb;\n    TQue<QuePosition::VECIN, 1> qaux;\n    TQue<QuePosition::VECOUT, 2> qro, qmo;\n    TBuf<QuePosition::VECCALC> bgf, bscf, bshf, bxf, bbf, bred, bt1, bt2;\n    pipe.InitBuffer(qr, qdepth, H * elem_bytes);\n    pipe.InitBuffer(qb, qdepth, H * elem_bytes);\n    pipe.InitBuffer(qaux, 1, H * elem_bytes);\n    pipe.InitBuffer(qro, qdepth, H * elem_bytes);\n    pipe.InitBuffer(qmo, qdepth, H * elem_bytes);\n    pipe.InitBuffer(bgf, H * 4u);\n    pipe.InitBuffer(bscf, H * 4u);\n    pipe.InitBuffer(bshf, H * 4u);\n    pipe.InitBuffer(bxf, H * 4u);\n    pipe.InitBuffer(bbf, H * 4u);\n    pipe.InitBuffer(bred, 256u * 4u);\n    pipe.InitBuffer(bt1, 64u * 4u);\n    pipe.InitBuffer(bt2, 64u * 4u);\n\n    LocalTensor<float> gf = bgf.Get<float>();\n    LocalTensor<float> scf = bscf.Get<float>();\n    LocalTensor<float> shf = bshf.Get<float>();\n    LocalTensor<float> xf = bxf.Get<float>();\n    LocalTensor<float> bf = bbf.Get<float>();\n    LocalTensor<float> red = bred.Get<float>();\n    LocalTensor<float> t1 = bt1.Get<float>();\n    LocalTensor<float> t2 = bt2.Get<float>();\n\n    const event_t ev_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));\n    const float inv_h = 1.0f / static_cast<float>(static_cast<int32_t>(H));\n\n    int64_t last_g = -1;\n    int64_t last_sc = -1;\n    int64_t last_sh = -1;\n\n    for (uint32_t r = r_begin; r < r_end; ++r) {\n        const int64_t ig = jt_read_idx(idx_ptr, r, T_g, idx_is_i64);\n        if (ig != last_g) {\n            jt_load_row_to_f32<T>(qaux, gf, g_ptr, ig * static_cast<int64_t>(H), H);\n            last_g = ig;\n        }\n        const int64_t isc = jt_read_idx(idx_ptr, r, T_sc, idx_is_i64);\n        if (isc != last_sc) {\n            jt_load_row_to_f32<T>(qaux, scf, sc_ptr, isc * static_cast<int64_t>(H), H);\n            jt_load_row_to_f32<T>(qaux, bf, w_ptr, 0, H);\n            Adds(scf, scf, 1.0f, H);\n            Mul(scf, scf, bf, H);\n            last_sc = isc;\n        }\n        const int64_t ish = jt_read_idx(idx_ptr, r, T_sh, idx_is_i64);\n        if (ish != last_sh) {\n            jt_load_row_to_f32<T>(qaux, shf, sh_ptr, ish * static_cast<int64_t>(H), H);\n            last_sh = ish;\n        }\n\n        const int64_t off = static_cast<int64_t>(r) * static_cast<int64_t>(H);\n        GlobalTensor<T> gr, gb, gro, gmo;\n        gr.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(res_ptr) + off, H);\n        gb.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(br_ptr) + off, H);\n        gro.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(res_out_ptr) + off, H);\n        gmo.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mod_out_ptr) + off, H);\n\n        LocalTensor<T> lr = qr.AllocTensor<T>();\n        LocalTensor<T> lb = qb.AllocTensor<T>();\n        DataCopy(lr, gr, H);\n        DataCopy(lb, gb, H);\n        qr.EnQue(lr);\n        qb.EnQue(lb);\n\n        lr = qr.DeQue<T>();\n        lb = qb.DeQue<T>();\n        if constexpr (sizeof(T) == 4) {\n            Mul(bf, gf, lb, H);\n            Add(xf, lr, bf, H);\n        } else {\n            Cast(xf, lr, RoundMode::CAST_NONE, H);\n            Cast(bf, lb, RoundMode::CAST_NONE, H);\n            Mul(bf, gf, bf, H);\n            Add(xf, xf, bf, H);\n        }\n        qr.FreeTensor(lr);\n        qb.FreeTensor(lb);\n\n        LocalTensor<T> lro = qro.AllocTensor<T>();\n        if constexpr (sizeof(T) == 4) {\n            Muls(lro, xf, 1.0f, H);\n        } else {\n            Cast(lro, xf, RoundMode::CAST_RINT, H);\n            Cast(xf, lro, RoundMode::CAST_NONE, H);\n        }\n        qro.EnQue(lro);\n\n        Mul(bf, xf, xf, H);\n        const float rstd = jt_row_rsqrt(bf, red, t1, t2, H, inv_h, eps, ev_v_s);\n\n        Muls(xf, xf, rstd, H);\n        Mul(xf, xf, scf, H);\n        Add(xf, xf, shf, H);\n\n        LocalTensor<T> lmo = qmo.AllocTensor<T>();\n        if constexpr (sizeof(T) == 4) {\n            Muls(lmo, xf, 1.0f, H);\n        } else {\n            Cast(lmo, xf, RoundMode::CAST_RINT, H);\n        }\n        qmo.EnQue(lmo);\n\n        lro = qro.DeQue<T>();\n        lmo = qmo.DeQue<T>();\n        DataCopy(gro, lro, H);\n        DataCopy(gmo, lmo, H);\n        qro.FreeTensor(lro);\n        qmo.FreeTensor(lmo);\n    }\n}\n\nextern "C" __global__ __aicore__ void jt_adaln_indexed_gate_kernel(\n    GM_ADDR x_ptr, GM_ADDR g_ptr, GM_ADDR o_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,\n    uint32_t R, uint32_t H, uint32_t T_g, uint32_t dtype_code, uint32_t idx_is_i64)\n{\n    if (dtype_code == 2u) {\n        jt_adaln_gate_impl<bfloat16_t>(x_ptr, g_ptr, o_ptr, idx_ptr, y_ptr, R, H, T_g, idx_is_i64);\n    } else if (dtype_code == 1u) {\n        jt_adaln_gate_impl<half>(x_ptr, g_ptr, o_ptr, idx_ptr, y_ptr, R, H, T_g, idx_is_i64);\n    } else {\n        jt_adaln_gate_impl<float>(x_ptr, g_ptr, o_ptr, idx_ptr, y_ptr, R, H, T_g, idx_is_i64);\n    }\n}\n\nextern "C" __global__ __aicore__ void jt_adaln_rms_scale_shift_kernel(\n    GM_ADDR x_ptr, GM_ADDR w_ptr, GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr, GM_ADDR y_ptr,\n    uint32_t R, uint32_t H, uint32_t T_sh, uint32_t T_sc, float eps, uint32_t dtype_code, uint32_t idx_is_i64)\n{\n    if (dtype_code == 2u) {\n        jt_adaln_rms_impl<bfloat16_t>(x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, y_ptr, R, H, T_sh, T_sc, eps, idx_is_i64);\n    } else if (dtype_code == 1u) {\n        jt_adaln_rms_impl<half>(x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, y_ptr, R, H, T_sh, T_sc, eps, idx_is_i64);\n    } else {\n        jt_adaln_rms_impl<float>(x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, y_ptr, R, H, T_sh, T_sc, eps, idx_is_i64);\n    }\n}\n\nextern "C" __global__ __aicore__ void jt_adaln_gate_rms_scale_shift_kernel(\n    GM_ADDR res_ptr, GM_ADDR g_ptr, GM_ADDR br_ptr, GM_ADDR w_ptr,\n    GM_ADDR sh_ptr, GM_ADDR sc_ptr, GM_ADDR idx_ptr,\n    GM_ADDR res_out_ptr, GM_ADDR mod_out_ptr,\n    uint32_t R, uint32_t H, uint32_t T_g, uint32_t T_sh, uint32_t T_sc,\n    float eps, uint32_t dtype_code, uint32_t idx_is_i64)\n{\n    if (dtype_code == 2u) {\n        jt_adaln_gate_rms_impl<bfloat16_t>(res_ptr, g_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, res_out_ptr, mod_out_ptr, R, H, T_g, T_sh, T_sc, eps, idx_is_i64);\n    } else if (dtype_code == 1u) {\n        jt_adaln_gate_rms_impl<half>(res_ptr, g_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, res_out_ptr, mod_out_ptr, R, H, T_g, T_sh, T_sc, eps, idx_is_i64);\n    } else {\n        jt_adaln_gate_rms_impl<float>(res_ptr, g_ptr, br_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, res_out_ptr, mod_out_ptr, R, H, T_g, T_sh, T_sc, eps, idx_is_i64);\n    }\n}\n\nextern "C" void jt_adaln_indexed_gate_launch(\n    const void* x_ptr, const void* g_ptr, const void* o_ptr, const void* idx_ptr, void* y_ptr,\n    uint32_t R, uint32_t H, uint32_t T_g, uint32_t dtype_code, uint32_t idx_is_i64,\n    uint32_t bd, void* stream)\n{\n    jt_adaln_indexed_gate_kernel<<<bd, nullptr, (aclrtStream)stream>>>(\n        (GM_ADDR)x_ptr, (GM_ADDR)g_ptr, (GM_ADDR)o_ptr, (GM_ADDR)idx_ptr, (GM_ADDR)y_ptr,\n        R, H, T_g, dtype_code, idx_is_i64);\n}\n\nextern "C" void jt_adaln_rms_scale_shift_launch(\n    const void* x_ptr, const void* w_ptr, const void* sh_ptr, const void* sc_ptr,\n    const void* idx_ptr, void* y_ptr,\n    uint32_t R, uint32_t H, uint32_t T_sh, uint32_t T_sc, float eps,\n    uint32_t dtype_code, uint32_t idx_is_i64, uint32_t bd, void* stream)\n{\n    jt_adaln_rms_scale_shift_kernel<<<bd, nullptr, (aclrtStream)stream>>>(\n        (GM_ADDR)x_ptr, (GM_ADDR)w_ptr, (GM_ADDR)sh_ptr, (GM_ADDR)sc_ptr,\n        (GM_ADDR)idx_ptr, (GM_ADDR)y_ptr,\n        R, H, T_sh, T_sc, eps, dtype_code, idx_is_i64);\n}\n\nextern "C" void jt_adaln_gate_rms_scale_shift_launch(\n    const void* res_ptr, const void* g_ptr, const void* br_ptr, const void* w_ptr,\n    const void* sh_ptr, const void* sc_ptr, const void* idx_ptr,\n    void* res_out_ptr, void* mod_out_ptr,\n    uint32_t R, uint32_t H, uint32_t T_g, uint32_t T_sh, uint32_t T_sc, float eps,\n    uint32_t dtype_code, uint32_t idx_is_i64, uint32_t bd, void* stream)\n{\n    jt_adaln_gate_rms_scale_shift_kernel<<<bd, nullptr, (aclrtStream)stream>>>(\n        (GM_ADDR)res_ptr, (GM_ADDR)g_ptr, (GM_ADDR)br_ptr, (GM_ADDR)w_ptr,\n        (GM_ADDR)sh_ptr, (GM_ADDR)sc_ptr, (GM_ADDR)idx_ptr,\n        (GM_ADDR)res_out_ptr, (GM_ADDR)mod_out_ptr,\n        R, H, T_g, T_sh, T_sc, eps, dtype_code, idx_is_i64);\n}\n)ASCENDC";\n    return src;\n}\n\nstatic JtAdalnGateFn jt_get_adaln_gate_fn() {\n    static JtAdalnGateFn fn = reinterpret_cast<JtAdalnGateFn>(\n        acl_compile_ascendc_kernel("acl_asc_adaln_v3", jt_adaln_ascendc_src(), "jt_adaln_indexed_gate_launch"));\n    return fn;\n}\n\nstatic JtAdalnRmsFn jt_get_adaln_rms_fn() {\n    static JtAdalnRmsFn fn = reinterpret_cast<JtAdalnRmsFn>(\n        acl_compile_ascendc_kernel("acl_asc_adaln_v3", jt_adaln_ascendc_src(), "jt_adaln_rms_scale_shift_launch"));\n    return fn;\n}\n\nstatic JtAdalnGateRmsFn jt_get_adaln_gate_rms_fn() {\n    static JtAdalnGateRmsFn fn = reinterpret_cast<JtAdalnGateRmsFn>(\n        acl_compile_ascendc_kernel("acl_asc_adaln_v3", jt_adaln_ascendc_src(), "jt_adaln_gate_rms_scale_shift_launch"));\n    return fn;\n}\n\n} // namespace\n} // namespace jittor\n'

_GATE_SRC = '\n    auto fn = jt_get_adaln_gate_fn();\n    CHECK(fn != nullptr) << "AscendC adaln indexed_gate compile failed";\n    uint32_t R = static_cast<uint32_t>(in0->shape[0]);\n    uint32_t H = static_cast<uint32_t>(in0->shape[1]);\n    uint32_t T_g = static_cast<uint32_t>(in1->shape[0]);\n    uint32_t dt_code = (in0->dtype() == ns_bfloat16) ? 2u : (in0->dtype() == ns_float16 ? 1u : 0u);\n    uint32_t idx_i64 = (in3->dtype() == ns_int64) ? 1u : 0u;\n    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());\n    if (cores < 1u) cores = 1u;\n    uint32_t bd = (R < cores) ? R : cores;\n    fn(in0_p, in1_p, in2_p, in3_p, out0_p, R, H, T_g, dt_code, idx_i64, bd, acl_current_stream());\n    acl_ascendc_maybe_sync();\n'

_RMS_SRC_TMPL = '\n    auto fn = jt_get_adaln_rms_fn();\n    CHECK(fn != nullptr) << "AscendC adaln rms_scale_shift compile failed";\n    uint32_t R = static_cast<uint32_t>(in0->shape[0]);\n    uint32_t H = static_cast<uint32_t>(in0->shape[1]);\n    uint32_t T_sh = static_cast<uint32_t>(in2->shape[0]);\n    uint32_t T_sc = static_cast<uint32_t>(in3->shape[0]);\n    uint32_t dt_code = (in0->dtype() == ns_bfloat16) ? 2u : (in0->dtype() == ns_float16 ? 1u : 0u);\n    uint32_t idx_i64 = (in4->dtype() == ns_int64) ? 1u : 0u;\n    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());\n    if (cores < 1u) cores = 1u;\n    uint32_t bd = (R < cores) ? R : cores;\n    fn(in0_p, in1_p, in2_p, in3_p, in4_p, out0_p, R, H, T_sh, T_sc, {eps_lit}f, dt_code, idx_i64, bd, acl_current_stream());\n    acl_ascendc_maybe_sync();\n'

_GATE_RMS_SRC_TMPL = '\n    auto fn = jt_get_adaln_gate_rms_fn();\n    CHECK(fn != nullptr) << "AscendC adaln gate_rms_scale_shift compile failed";\n    uint32_t R = static_cast<uint32_t>(in0->shape[0]);\n    uint32_t H = static_cast<uint32_t>(in0->shape[1]);\n    uint32_t T_g = static_cast<uint32_t>(in1->shape[0]);\n    uint32_t T_sh = static_cast<uint32_t>(in4->shape[0]);\n    uint32_t T_sc = static_cast<uint32_t>(in5->shape[0]);\n    uint32_t dt_code = (in0->dtype() == ns_bfloat16) ? 2u : (in0->dtype() == ns_float16 ? 1u : 0u);\n    uint32_t idx_i64 = (in6->dtype() == ns_int64) ? 1u : 0u;\n    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());\n    if (cores < 1u) cores = 1u;\n    uint32_t bd = (R < cores) ? R : cores;\n    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, in6_p, out0_p, out1_p,\n       R, H, T_g, T_sh, T_sc, {eps_lit}f, dt_code, idx_i64, bd, acl_current_stream());\n    acl_ascendc_maybe_sync();\n'

_RMS_SRCS = {}
_GATE_RMS_SRCS = {}


def _eligible_2d_acl(x, *tables, indices=None) -> bool:
    if not _acl_active(jt) or _soc_name().startswith("Ascend310"):
        return False
    if not isinstance(x, jt.Var) or not _on_acl_device(x):
        return False
    if len(x.shape) != 2:
        return False
    R, H = int(x.shape[0]), int(x.shape[1])
    if R <= 0 or H <= 0:
        return False
    dt = _dtype_name(x.dtype)
    eb = _ELEM_BYTES.get(dt)
    if eb is None or ((H * eb) & 31) != 0:
        return False
    max_h = 6144 if eb == 2 else 4096
    if H > max_h:
        return False
    for t in tables:
        if not isinstance(t, jt.Var) or not _on_acl_device(t):
            return False
    if indices is not None:
        if not isinstance(indices, jt.Var) or not _on_acl_device(indices):
            return False
        if len(indices.shape) != 1 or int(indices.shape[0]) != R:
            return False
        if _dtype_name(indices.dtype) not in ("int32", "int64"):
            return False
    return _is_inference_only(x, *tables)


def _cast_contig(t, dt: str):
    if _dtype_name(t.dtype) != dt:
        t = t.cast(dt)
    return t.contiguous()


def indexed_gate_acl(x, gate, other, indices):
    if not _eligible_2d_acl(x, gate, other, indices=indices):
        return None
    if len(gate.shape) != 2 or len(other.shape) != 2:
        return None
    if int(gate.shape[0]) <= 0 or int(gate.shape[1]) != int(x.shape[1]) or tuple(other.shape) != tuple(x.shape):
        return None
    dt = _dtype_name(x.dtype)
    xc = x.contiguous()
    gc = _cast_contig(gate, dt)
    oc = _cast_contig(other, dt)
    ic = indices.contiguous()
    return jt.code(
        shapes=[xc.shape],
        dtypes=[xc.dtype],
        inputs=[xc, gc, oc, ic],
        cuda_header=_ADALN_HEADER,
        cuda_src=_GATE_SRC,
        backend="acl",
    )[0]


def rms_norm_indexed_scale_shift_acl(x, weight, shift, scale, indices, eps):
    if not _eligible_2d_acl(x, weight, shift, scale, indices=indices):
        return None
    H = int(x.shape[1])
    if len(weight.shape) != 1 or int(weight.shape[0]) != H:
        return None
    if len(shift.shape) != 2 or int(shift.shape[0]) <= 0 or int(shift.shape[1]) != H:
        return None
    if len(scale.shape) != 2 or int(scale.shape[0]) <= 0 or int(scale.shape[1]) != H:
        return None
    dt = _dtype_name(x.dtype)
    xc = x.contiguous()
    wc = _cast_contig(weight, dt)
    shc = _cast_contig(shift, dt)
    scc = _cast_contig(scale, dt)
    ic = indices.contiguous()
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return None
    src = _RMS_SRCS.get(eps_f)
    if src is None:
        src = _RMS_SRC_TMPL.format(eps_lit=f"{eps_f:.9e}")
        _RMS_SRCS[eps_f] = src
    return jt.code(
        shapes=[xc.shape],
        dtypes=[xc.dtype],
        inputs=[xc, wc, shc, scc, ic],
        cuda_header=_ADALN_HEADER,
        cuda_src=src,
        backend="acl",
    )[0]


def indexed_gate_rms_norm_scale_shift_acl(
    residual, gate, branch, weight, shift, scale, indices, eps
):
    if not _eligible_2d_acl(residual, gate, branch, weight, shift, scale, indices=indices):
        return None
    H = int(residual.shape[1])
    if len(weight.shape) != 1 or int(weight.shape[0]) != H:
        return None
    if len(gate.shape) != 2 or int(gate.shape[0]) <= 0 or int(gate.shape[1]) != H:
        return None
    if len(branch.shape) != 2 or tuple(branch.shape) != tuple(residual.shape):
        return None
    if len(shift.shape) != 2 or int(shift.shape[0]) <= 0 or int(shift.shape[1]) != H:
        return None
    if len(scale.shape) != 2 or int(scale.shape[0]) <= 0 or int(scale.shape[1]) != H:
        return None
    dt = _dtype_name(residual.dtype)
    rc = residual.contiguous()
    gc = _cast_contig(gate, dt)
    bc = _cast_contig(branch, dt)
    wc = _cast_contig(weight, dt)
    shc = _cast_contig(shift, dt)
    scc = _cast_contig(scale, dt)
    ic = indices.contiguous()
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return None
    src = _GATE_RMS_SRCS.get(eps_f)
    if src is None:
        src = _GATE_RMS_SRC_TMPL.format(eps_lit=f"{eps_f:.9e}")
        _GATE_RMS_SRCS[eps_f] = src
    out = jt.code(
        shapes=[rc.shape, rc.shape],
        dtypes=[rc.dtype, rc.dtype],
        inputs=[rc, gc, bc, wc, shc, scc, ic],
        cuda_header=_ADALN_HEADER,
        cuda_src=src,
        backend="acl",
    )
    return out[0], out[1]


def acl_adaln_ops():
    """Return ``(indexed_gate, rms_norm_indexed_scale_shift, indexed_gate_rms_norm_scale_shift)``."""
    return (
        indexed_gate_acl,
        rms_norm_indexed_scale_shift_acl,
        indexed_gate_rms_norm_scale_shift_acl,
    )


# ===========================================================================
# 2. Ascend C Fused Q/K RMSNorm + NeoX RoPE
# ===========================================================================
_QK_ROPE_HEADER = '\n#include <cstdint>\n#include <cstring>\n#include "acl_fused_ascendc.h"\n#include "acl_jittor.h"\n#include "acl_runtime.h"\n\nnamespace jittor {\nnamespace {\n\nusing JtQkNormRopeFn = void (*)(\n    const void*, const void*, const void*, const void*,\n    const void*, const void*,\n    void*, void*,\n    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,\n    float, uint32_t, uint32_t, uint32_t, void*);\n\nstatic const string& jt_qk_norm_rope_ascendc_src() {\n    static const string src =\n        string("#") + "include \\"kernel_operator.h\\"\\n"\n        + string("#") + "include <acl/acl.h>\\n"\n        + string("#") + "include <cstdint>\\n"\n        + R"ASCENDC(\nusing namespace AscendC;\n\ntemplate <typename T, int32_t DEPTH>\n__aicore__ inline void jt_qr_load_to_f32(\n    TQue<QuePosition::VECIN, DEPTH>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t off, uint32_t N)\n{\n    GlobalTensor<T> g;\n    g.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(base) + off, N);\n    LocalTensor<T> l = q.template AllocTensor<T>();\n    DataCopy(l, g, N);\n    q.EnQue(l);\n    l = q.template DeQue<T>();\n    Cast(dst, l, RoundMode::CAST_NONE, N);\n    q.FreeTensor(l);\n}\n\ntemplate <int32_t DEPTH>\n__aicore__ inline void jt_qr_load_to_f32_f32(\n    TQue<QuePosition::VECIN, DEPTH>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t off, uint32_t N)\n{\n    GlobalTensor<float> g;\n    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base) + off, N);\n    LocalTensor<float> l = q.template AllocTensor<float>();\n    DataCopy(l, g, N);\n    q.EnQue(l);\n    l = q.template DeQue<float>();\n    Muls(dst, l, 1.0f, N);\n    q.FreeTensor(l);\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_qr_load_aux_f32(\n    TQue<QuePosition::VECIN, 1>& q, LocalTensor<float>& dst, GM_ADDR base, int64_t off, uint32_t N)\n{\n    if constexpr (sizeof(T) == 4) {\n        jt_qr_load_to_f32_f32<1>(q, dst, base, off, N);\n    } else {\n        jt_qr_load_to_f32<T, 1>(q, dst, base, off, N);\n    }\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_qr_process_heads(\n    TQue<QuePosition::VECIN, 2>& qin,\n    TQue<QuePosition::VECOUT, 2>& qout,\n    LocalTensor<float>& xf,\n    LocalTensor<float>& wf,\n    LocalTensor<float>& cos_f,\n    LocalTensor<float>& sin_f,\n    LocalTensor<float>& sq,\n    LocalTensor<float>& rb,\n    LocalTensor<float>& rc,\n    LocalTensor<float>& rsum,\n    LocalTensor<float>& rtmp,\n    GM_ADDR in_ptr,\n    GM_ADDR out_ptr,\n    int64_t tok_base_off,\n    uint32_t H,\n    uint32_t chunk_h,\n    uint32_t D,\n    uint32_t half,\n    float inv_d,\n    float eps,\n    uint32_t has_weight,\n    uint32_t do_norm,\n    event_t ev_v_s)\n{\n    const uint32_t full64 = D >> 6;\n    const uint32_t tail = D & 63u;\n    const uint8_t rep_stride = static_cast<uint8_t>(D >> 3);\n    const BinaryRepeatParams wp(1, 1, 1, rep_stride, rep_stride, 0);\n    const BinaryRepeatParams rp(1, 1, 1, rep_stride, rep_stride, rep_stride);\n    const UnaryRepeatParams up(1, 1, rep_stride, rep_stride);\n\n    for (uint32_t h0 = 0u; h0 < H; h0 += chunk_h) {\n        const uint32_t ch = (h0 + chunk_h <= H) ? chunk_h : (H - h0);\n        const uint8_t ch8 = static_cast<uint8_t>(ch);\n        const uint32_t elems = ch * D;\n        const int64_t off = tok_base_off + static_cast<int64_t>(h0) * static_cast<int64_t>(D);\n\n        GlobalTensor<T> gin;\n        gin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(in_ptr) + off, elems);\n        LocalTensor<T> lin = qin.AllocTensor<T>();\n        DataCopy(lin, gin, elems);\n        qin.EnQue(lin);\n        lin = qin.DeQue<T>();\n        if constexpr (sizeof(T) == 4) {\n            Muls(xf, lin, 1.0f, elems);\n        } else {\n            Cast(xf, lin, RoundMode::CAST_NONE, elems);\n        }\n        qin.FreeTensor(lin);\n\n        if (do_norm != 0u) {\n            // Vectorized per-head RMSNorm across all `ch` heads simultaneously.\n            Mul(sq, xf, xf, elems);\n            if (full64 > 0u) {\n                WholeReduceSum<float>(rsum, sq, 64, static_cast<int32_t>(ch), 1, 1, static_cast<int32_t>(rep_stride));\n                for (uint32_t c = 1u; c < full64; ++c) {\n                    WholeReduceSum<float>(rtmp, sq[c << 6], 64, static_cast<int32_t>(ch), 1, 1, static_cast<int32_t>(rep_stride));\n                    Add(rsum, rsum, rtmp, 64);\n                }\n            }\n            if (tail > 0u) {\n                WholeReduceSum<float>(rtmp, sq[full64 << 6], static_cast<int32_t>(tail), static_cast<int32_t>(ch), 1, 1, static_cast<int32_t>(rep_stride));\n                if (full64 > 0u) {\n                    Add(rsum, rsum, rtmp, 64);\n                } else {\n                    Muls(rsum, rtmp, 1.0f, 64);\n                }\n            }\n            Muls(rsum, rsum, inv_d, 64);\n            Adds(rsum, rsum, eps, 64);\n            Sqrt(rsum, rsum, 64);\n            Duplicate(rtmp, 1.0f, 64);\n            Div(rsum, rtmp, rsum, 64);\n            SetFlag<HardEvent::V_S>(ev_v_s);\n            WaitFlag<HardEvent::V_S>(ev_v_s);\n            for (uint32_t i = 0u; i < ch; ++i) {\n                const float inv_rms = rsum.GetValue(i);\n                Muls(xf[i * D], xf[i * D], inv_rms, D);\n            }\n            if (has_weight != 0u) {\n                for (uint32_t c = 0u; c < full64; ++c) {\n                    const uint32_t co = c << 6;\n                    Mul(xf[co], xf[co], wf[co], 64, ch8, wp);\n                }\n                if (tail > 0u) {\n                    const uint32_t co = full64 << 6;\n                    Mul(xf[co], xf[co], wf[co], static_cast<uint64_t>(tail), ch8, wp);\n                }\n            }\n        }\n\n        // Vectorized NeoX RoPE across all `ch` heads simultaneously (leaves [rdim..D) untouched).\n        for (uint32_t seg_off = 0u; seg_off < half; seg_off += 64u) {\n            const uint64_t seg = (seg_off + 64u <= half) ? 64ull : static_cast<uint64_t>(half - seg_off);\n            const uint32_t hi_off = half + seg_off;\n            LocalTensor<float> x1 = xf[seg_off];\n            LocalTensor<float> x2 = xf[hi_off];\n            Mul(sq[seg_off], x1, cos_f[seg_off], seg, ch8, wp);\n            Mul(rb[seg_off], x2, sin_f[seg_off], seg, ch8, wp);\n            Sub(rc[seg_off], sq[seg_off], rb[seg_off], seg, ch8, rp);\n            Mul(sq[seg_off], x2, cos_f[hi_off], seg, ch8, wp);\n            Mul(rb[seg_off], x1, sin_f[hi_off], seg, ch8, wp);\n            Add(x2, sq[seg_off], rb[seg_off], seg, ch8, rp);\n            Muls(x1, rc[seg_off], 1.0f, seg, ch8, up);\n        }\n\n        LocalTensor<T> lout = qout.AllocTensor<T>();\n        if constexpr (sizeof(T) == 4) {\n            Muls(lout, xf, 1.0f, elems);\n        } else {\n            Cast(lout, xf, RoundMode::CAST_RINT, elems);\n        }\n        qout.EnQue(lout);\n        lout = qout.DeQue<T>();\n        GlobalTensor<T> gout;\n        gout.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out_ptr) + off, elems);\n        DataCopy(gout, lout, elems);\n        qout.FreeTensor(lout);\n    }\n}\n\ntemplate <typename T>\n__aicore__ inline void jt_qk_norm_rope_impl(\n    GM_ADDR q_ptr, GM_ADDR k_ptr, GM_ADDR qw_ptr, GM_ADDR kw_ptr,\n    GM_ADDR cos_ptr, GM_ADDR sin_ptr,\n    GM_ADDR q_out_ptr, GM_ADDR k_out_ptr,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk,\n    uint32_t D, uint32_t rdim, float eps, uint32_t has_weight, uint32_t do_norm)\n{\n    const uint32_t blocks = GetBlockNum();\n    const uint32_t bid = GetBlockIdx();\n    const uint32_t t_base = N_tok / blocks;\n    const uint32_t t_rem = N_tok % blocks;\n    const uint32_t t_begin = bid * t_base + (bid < t_rem ? bid : t_rem);\n    const uint32_t t_end = t_begin + t_base + (bid < t_rem ? 1u : 0u);\n    if (t_begin >= t_end) return;\n\n    const uint32_t half = rdim >> 1;\n    const uint32_t max_h = (Hq > Hk) ? Hq : Hk;\n    // Keep chunk_elems <= 4096 floats (16 KB) and chunk_h <= 64 (one vector width).\n    uint32_t chunk_h = 4096u / D;\n    if (chunk_h == 0u) chunk_h = 1u;\n    if (chunk_h > 64u) chunk_h = 64u;\n    if (chunk_h > max_h) chunk_h = max_h;\n    const uint32_t chunk_elems = chunk_h * D;\n    const uint32_t elem_bytes = sizeof(T);\n    const uint32_t aux_elems = (D > rdim) ? D : rdim;\n    const uint32_t qdepth = (chunk_elems * elem_bytes <= 8192u) ? 2u : 1u;\n\n    TPipe pipe;\n    TQue<QuePosition::VECIN, 2> qin;\n    TQue<QuePosition::VECOUT, 2> qout;\n    TQue<QuePosition::VECIN, 1> qaux;\n    TBuf<QuePosition::VECCALC> bxf, bsq, brb, brc, bqw, bkw, bcos, bsin, brsum, brtmp;\n    pipe.InitBuffer(qin, qdepth, chunk_elems * elem_bytes);\n    pipe.InitBuffer(qout, qdepth, chunk_elems * elem_bytes);\n    pipe.InitBuffer(qaux, 1, aux_elems * elem_bytes);\n    pipe.InitBuffer(bxf, chunk_elems * 4u);\n    pipe.InitBuffer(bsq, chunk_elems * 4u);\n    pipe.InitBuffer(brb, chunk_elems * 4u);\n    pipe.InitBuffer(brc, chunk_elems * 4u);\n    pipe.InitBuffer(bqw, D * 4u);\n    pipe.InitBuffer(bkw, D * 4u);\n    pipe.InitBuffer(bcos, rdim * 4u);\n    pipe.InitBuffer(bsin, rdim * 4u);\n    pipe.InitBuffer(brsum, 64u * 4u);\n    pipe.InitBuffer(brtmp, 64u * 4u);\n\n    LocalTensor<float> xf = bxf.Get<float>();\n    LocalTensor<float> sq = bsq.Get<float>();\n    LocalTensor<float> rb = brb.Get<float>();\n    LocalTensor<float> rc = brc.Get<float>();\n    LocalTensor<float> qwf = bqw.Get<float>();\n    LocalTensor<float> kwf = bkw.Get<float>();\n    LocalTensor<float> cos_f = bcos.Get<float>();\n    LocalTensor<float> sin_f = bsin.Get<float>();\n    LocalTensor<float> rsum = brsum.Get<float>();\n    LocalTensor<float> rtmp = brtmp.Get<float>();\n\n    if (do_norm != 0u && has_weight != 0u) {\n        jt_qr_load_aux_f32<T>(qaux, qwf, qw_ptr, 0, D);\n        if (Hk > 0u) {\n            jt_qr_load_aux_f32<T>(qaux, kwf, kw_ptr, 0, D);\n        }\n    }\n\n    const float inv_d = 1.0f / static_cast<float>(static_cast<int32_t>(D));\n    const event_t ev_v_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));\n\n    for (uint32_t tok = t_begin; tok < t_end; ++tok) {\n        const uint32_t cos_row = (N_cos == N_tok) ? tok : (tok % N_cos);\n        const int64_t cs_off = static_cast<int64_t>(cos_row) * static_cast<int64_t>(rdim);\n        jt_qr_load_aux_f32<T>(qaux, cos_f, cos_ptr, cs_off, rdim);\n        jt_qr_load_aux_f32<T>(qaux, sin_f, sin_ptr, cs_off, rdim);\n\n        const int64_t q_off = static_cast<int64_t>(tok) * static_cast<int64_t>(Hq) * static_cast<int64_t>(D);\n        jt_qr_process_heads<T>(\n            qin, qout, xf, qwf, cos_f, sin_f, sq, rb, rc, rsum, rtmp,\n            q_ptr, q_out_ptr, q_off, Hq, chunk_h, D, half, inv_d, eps, has_weight, do_norm, ev_v_s);\n\n        if (Hk > 0u) {\n            const int64_t k_off = static_cast<int64_t>(tok) * static_cast<int64_t>(Hk) * static_cast<int64_t>(D);\n            jt_qr_process_heads<T>(\n                qin, qout, xf, kwf, cos_f, sin_f, sq, rb, rc, rsum, rtmp,\n                k_ptr, k_out_ptr, k_off, Hk, chunk_h, D, half, inv_d, eps, has_weight, do_norm, ev_v_s);\n        }\n    }\n}\n\nextern "C" __global__ __aicore__ void jt_qk_norm_rope_bf16(\n    GM_ADDR q, GM_ADDR k, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s, GM_ADDR qo, GM_ADDR ko,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,\n    float eps, uint32_t has_weight, uint32_t do_norm) {\n    jt_qk_norm_rope_impl<bfloat16_t>(q, k, qw, kw, c, s, qo, ko, N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);\n}\n\nextern "C" __global__ __aicore__ void jt_qk_norm_rope_fp16(\n    GM_ADDR q, GM_ADDR k, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s, GM_ADDR qo, GM_ADDR ko,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,\n    float eps, uint32_t has_weight, uint32_t do_norm) {\n    jt_qk_norm_rope_impl<half>(q, k, qw, kw, c, s, qo, ko, N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);\n}\n\nextern "C" __global__ __aicore__ void jt_qk_norm_rope_f32(\n    GM_ADDR q, GM_ADDR k, GM_ADDR qw, GM_ADDR kw, GM_ADDR c, GM_ADDR s, GM_ADDR qo, GM_ADDR ko,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,\n    float eps, uint32_t has_weight, uint32_t do_norm) {\n    jt_qk_norm_rope_impl<float>(q, k, qw, kw, c, s, qo, ko, N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);\n}\n\nextern "C" void jt_qk_norm_rope_bf16_launch(\n    const void* q, const void* k, const void* qw, const void* kw, const void* c, const void* s,\n    void* qo, void* ko,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,\n    float eps, uint32_t has_weight, uint32_t do_norm, uint32_t blocks, void* stream) {\n    jt_qk_norm_rope_bf16<<<blocks, nullptr, static_cast<aclrtStream>(stream)>>>(\n        reinterpret_cast<uint8_t*>(const_cast<void*>(q)), reinterpret_cast<uint8_t*>(const_cast<void*>(k)),\n        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),\n        reinterpret_cast<uint8_t*>(const_cast<void*>(c)), reinterpret_cast<uint8_t*>(const_cast<void*>(s)),\n        reinterpret_cast<uint8_t*>(qo), reinterpret_cast<uint8_t*>(ko),\n        N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);\n}\n\nextern "C" void jt_qk_norm_rope_fp16_launch(\n    const void* q, const void* k, const void* qw, const void* kw, const void* c, const void* s,\n    void* qo, void* ko,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,\n    float eps, uint32_t has_weight, uint32_t do_norm, uint32_t blocks, void* stream) {\n    jt_qk_norm_rope_fp16<<<blocks, nullptr, static_cast<aclrtStream>(stream)>>>(\n        reinterpret_cast<uint8_t*>(const_cast<void*>(q)), reinterpret_cast<uint8_t*>(const_cast<void*>(k)),\n        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),\n        reinterpret_cast<uint8_t*>(const_cast<void*>(c)), reinterpret_cast<uint8_t*>(const_cast<void*>(s)),\n        reinterpret_cast<uint8_t*>(qo), reinterpret_cast<uint8_t*>(ko),\n        N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);\n}\n\nextern "C" void jt_qk_norm_rope_f32_launch(\n    const void* q, const void* k, const void* qw, const void* kw, const void* c, const void* s,\n    void* qo, void* ko,\n    uint32_t N_tok, uint32_t N_cos, uint32_t Hq, uint32_t Hk, uint32_t D, uint32_t rdim,\n    float eps, uint32_t has_weight, uint32_t do_norm, uint32_t blocks, void* stream) {\n    jt_qk_norm_rope_f32<<<blocks, nullptr, static_cast<aclrtStream>(stream)>>>(\n        reinterpret_cast<uint8_t*>(const_cast<void*>(q)), reinterpret_cast<uint8_t*>(const_cast<void*>(k)),\n        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),\n        reinterpret_cast<uint8_t*>(const_cast<void*>(c)), reinterpret_cast<uint8_t*>(const_cast<void*>(s)),\n        reinterpret_cast<uint8_t*>(qo), reinterpret_cast<uint8_t*>(ko),\n        N_tok, N_cos, Hq, Hk, D, rdim, eps, has_weight, do_norm);\n}\n)ASCENDC";\n    return src;\n}\n\nstatic JtQkNormRopeFn jt_qk_norm_rope_get_fn(int dt_idx) {\n    static JtQkNormRopeFn fns[3] = {nullptr, nullptr, nullptr};\n    static bool attempted[3] = {false, false, false};\n    if (dt_idx < 0 || dt_idx >= 3) return nullptr;\n    if (attempted[dt_idx]) return fns[dt_idx];\n    attempted[dt_idx] = true;\n    static const char* kSyms[3] = {\n        "jt_qk_norm_rope_f32_launch",\n        "jt_qk_norm_rope_fp16_launch",\n        "jt_qk_norm_rope_bf16_launch",\n    };\n    void* sym = acl_compile_ascendc_kernel("qk_norm_rope_v2", jt_qk_norm_rope_ascendc_src(), kSyms[dt_idx]);\n    fns[dt_idx] = reinterpret_cast<JtQkNormRopeFn>(sym);\n    return fns[dt_idx];\n}\n\n} // namespace\n} // namespace jittor\n'


def _acl_supported_on_910b() -> bool:
    if not _acl_active(jt):
        return False
    soc = _soc_name()
    return (not soc) or soc.startswith("Ascend910B")


def _normalize_cos_sin(cos, sin, B: int, S: int, rdim: int, dt: str):
    if not (_on_acl_device(cos) and _on_acl_device(sin)):
        return None
    if _dtype_name(cos.dtype) != dt or _dtype_name(sin.dtype) != dt:
        return None
    if not (_is_contiguous_var(cos) and _is_contiguous_var(sin)):
        return None
    cs_shape = tuple(int(d) for d in cos.shape)
    if tuple(int(d) for d in sin.shape) != cs_shape:
        return None
    if not cs_shape or cs_shape[-1] != rdim:
        return None
    lead = 1
    for d in cs_shape[:-1]:
        lead *= d
    if lead != S and lead != B * S:
        return None
    return cos.reshape((lead, rdim)), sin.reshape((lead, rdim)), lead


def _check_head_dims(D: int, rdim: int, dt: str) -> bool:
    align_d = 8 if dt == "float32" else 16
    return (
        D > 0
        and D <= 512
        and (D % align_d) == 0
        and rdim > 0
        and rdim <= D
        and (rdim % 16) == 0
    )


def acl_fused_qk_norm_rope(
    q,
    k,
    q_weight,
    k_weight,
    cos,
    sin,
    eps: float = 1e-6,
    rotary_dim=None,
):
    """Fused Q & K RMSNorm (weighted or unweighted) + NeoX RoPE in 1 Ascend C kernel."""
    if not _acl_supported_on_910b():
        return None
    if not (_on_acl_device(q) and _on_acl_device(k)):
        return None
    if not (_is_contiguous_var(q) and _is_contiguous_var(k)):
        return None
    if q.ndim not in (3, 4) or k.ndim != q.ndim:
        return None
    dt = _dtype_name(q.dtype)
    if dt not in _DT_INDEX or _dtype_name(k.dtype) != dt:
        return None
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        return None

    has_weight = (q_weight is not None) or (k_weight is not None)
    if has_weight:
        if q_weight is None or k_weight is None:
            return None
        if not (_on_acl_device(q_weight) and _on_acl_device(k_weight)):
            return None
        if _dtype_name(q_weight.dtype) != dt or _dtype_name(k_weight.dtype) != dt:
            return None
        if not (_is_contiguous_var(q_weight) and _is_contiguous_var(k_weight)):
            return None

    if not _is_inference_only(q, k, q_weight, k_weight, cos, sin):
        return None

    q_shape = tuple(int(d) for d in q.shape)
    k_shape = tuple(int(d) for d in k.shape)
    if q.ndim == 3:
        B, S, Hq, D = 1, q_shape[0], q_shape[1], q_shape[2]
        if k_shape[0] != S or k_shape[2] != D:
            return None
        Hk = k_shape[1]
    else:
        B, S, Hq, D = q_shape
        if k_shape[0] != B or k_shape[1] != S or k_shape[3] != D:
            return None
        Hk = k_shape[2]
    N_tok = B * S
    if N_tok <= 0 or Hq <= 0 or Hk <= 0:
        return None
    if has_weight:
        if tuple(int(d) for d in q_weight.shape) != (D,) or tuple(int(d) for d in k_weight.shape) != (D,):
            return None

    rdim = int(cos.shape[-1]) if rotary_dim is None else int(rotary_dim)
    if not _check_head_dims(D, rdim, dt):
        return None
    cs = _normalize_cos_sin(cos, sin, B, S, rdim, dt)
    if cs is None:
        return None
    cos_2d, sin_2d, _ = cs

    dt_idx = _DT_INDEX[dt]
    qw_in = q_weight if has_weight else q
    kw_in = k_weight if has_weight else k
    has_w_int = 1 if has_weight else 0
    eps_lit = f"{eps_f:.9e}f"

    src = f"""
    // aclop
    auto fn = jittor::jt_qk_norm_rope_get_fn({dt_idx});
    CHECK(fn != nullptr) << "qk_norm_rope AscendC kernel failed to load";
    const uint32_t N_tok = static_cast<uint32_t>(in0->shape[0]);
    const uint32_t Hq = static_cast<uint32_t>(in0->shape[1]);
    const uint32_t D = static_cast<uint32_t>(in0->shape[2]);
    const uint32_t Hk = static_cast<uint32_t>(in1->shape[1]);
    const uint32_t N_cos = static_cast<uint32_t>(in4->shape[0]);
    const uint32_t rdim = static_cast<uint32_t>(in4->shape[1]);
    const uint32_t max_cores = jittor::acl_ascendc_vector_cores();
    const uint32_t blocks = (N_tok < max_cores) ? N_tok : max_cores;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p, in5_p, out0_p, out1_p,
       N_tok, N_cos, Hq, Hk, D, rdim, {eps_lit}, {has_w_int}u, 1u, blocks, acl_current_stream());
    jittor::acl_ascendc_maybe_sync();
"""
    q_3d = q.reshape((N_tok, Hq, D))
    k_3d = k.reshape((N_tok, Hk, D))
    q_out_3d, k_out_3d = jt.code(
        [(N_tok, Hq, D), (N_tok, Hk, D)],
        [q.dtype, k.dtype],
        [q_3d, k_3d, qw_in, kw_in, cos_2d, sin_2d],
        cuda_header=_QK_ROPE_HEADER,
        cuda_src=src,
        backend="acl",
    )
    return q_out_3d.reshape(q_shape), k_out_3d.reshape(k_shape)


# ===========================================================================
# 3. In-place 5D / 4D Paged KV Cache Scatter
# ===========================================================================
_KV_SCATTER_5D_HEADER = r"""
#include <acl/acl.h>
#include <aclnnop/aclnn_index_copy.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
#include "aclops/utils.h"

namespace jittor {
namespace {

using JtVllmKvScatter16bFn = void (*)(
    void*, void*, void*, void*,
    uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);

static const char* jtvllm_kv_scatter_16b_source() {
    static const std::string src =
        std::string("#") + "include \"kernel_operator.h\"\n"
        + std::string("#") + "include <acl/acl.h>\n"
        + std::string("#") + "include <cstdint>\n"
        + R"ASCENDC(
using namespace AscendC;

extern "C" __global__ __aicore__ void jt_kv_cache_scatter_16b_kernel(
    GM_ADDR kv_ptr, GM_ADDR slots_ptr, GM_ADDR k_ptr, GM_ADDR v_ptr,
    uint64_t total_slots, uint32_t num_tokens, uint32_t row_elems, uint32_t is_int64)
{
    uint32_t blocks = GetBlockNum();
    uint32_t bid = GetBlockIdx();
    const uint32_t total_tasks = num_tokens * 2u;
    const uint32_t t_base = total_tasks / blocks;
    const uint32_t t_rem = total_tasks % blocks;
    const uint32_t t_begin = bid * t_base + (bid < t_rem ? bid : t_rem);
    const uint32_t t_end = t_begin + t_base + (bid < t_rem ? 1u : 0u);
    if (t_begin >= t_end) return;

    constexpr uint32_t TILE = 4096u;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> b0, b1;
    pipe.InitBuffer(b0, TILE * 2u);
    pipe.InitBuffer(b1, TILE * 2u);
    LocalTensor<uint16_t> buf[2] = {b0.Get<uint16_t>(), b1.Get<uint16_t>()};

    event_t e23[2] = {
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3)),
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3))
    };
    event_t e32[2] = {
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2)),
        static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2))
    };
    SetFlag<HardEvent::MTE3_MTE2>(e32[0]);
    SetFlag<HardEvent::MTE3_MTE2>(e32[1]);

    uint32_t ping = 0u;
    for (uint32_t task = t_begin; task < t_end; ++task) {
        const uint32_t tok = task >> 1u;
        const uint32_t plane = task & 1u;
        int64_t slot = is_int64
            ? ((__gm__ const int64_t*)slots_ptr)[tok]
            : static_cast<int64_t>(((__gm__ const int32_t*)slots_ptr)[tok]);
        if (slot < 0 || static_cast<uint64_t>(slot) >= total_slots) continue;
        GM_ADDR src_base = (plane == 0u) ? k_ptr : v_ptr;
        const uint64_t src_row = static_cast<uint64_t>(tok) * static_cast<uint64_t>(row_elems);
        const uint64_t dst_row =
            (static_cast<uint64_t>(plane) * total_slots + static_cast<uint64_t>(slot))
            * static_cast<uint64_t>(row_elems);
        for (uint32_t off = 0u; off < row_elems; off += TILE) {
            uint32_t len = (row_elems - off) < TILE ? (row_elems - off) : TILE;
            WaitFlag<HardEvent::MTE3_MTE2>(e32[ping]);
            GlobalTensor<uint16_t> mx;
            mx.SetGlobalBuffer((__gm__ uint16_t*)src_base + src_row + off, len);
            DataCopy(buf[ping], mx, len);
            SetFlag<HardEvent::MTE2_MTE3>(e23[ping]);
            WaitFlag<HardEvent::MTE2_MTE3>(e23[ping]);
            GlobalTensor<uint16_t> my;
            my.SetGlobalBuffer((__gm__ uint16_t*)kv_ptr + dst_row + off, len);
            DataCopy(my, buf[ping], len);
            SetFlag<HardEvent::MTE3_MTE2>(e32[ping]);
            ping ^= 1u;
        }
    }
    WaitFlag<HardEvent::MTE3_MTE2>(e32[0]);
    WaitFlag<HardEvent::MTE3_MTE2>(e32[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(e23[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(e23[1]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(e32[0]);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(e32[1]);
}

extern "C" void jt_kv_cache_scatter_16b_launch(
    void* kv_ptr, void* slots_ptr, void* k_ptr, void* v_ptr,
    uint64_t total_slots, uint32_t num_tokens, uint32_t row_elems,
    uint32_t is_int64, uint32_t bd, void* stream)
{
    jt_kv_cache_scatter_16b_kernel<<<bd, nullptr, (aclrtStream)stream>>>(
        (GM_ADDR)kv_ptr, (GM_ADDR)slots_ptr, (GM_ADDR)k_ptr, (GM_ADDR)v_ptr,
        total_slots, num_tokens, row_elems, is_int64);
}
)ASCENDC";
    return src.c_str();
}

static JtVllmKvScatter16bFn jtvllm_get_kv_scatter_16b_launcher() {
    if (std::strncmp(acl_soc_name(), "Ascend310", 9) == 0)
        return nullptr;
    static JtVllmKvScatter16bFn cached = reinterpret_cast<JtVllmKvScatter16bFn>(
        acl_compile_ascendc_kernel(
            "kv_scatter_16b_v1",
            jtvllm_kv_scatter_16b_source(),
            "jt_kv_cache_scatter_16b_launch"));
    return cached;
}

static aclTensor* jtvllm_make_contig_tensor(
    const std::vector<int64_t>& dims, aclDataType dt, void* ptr)
{
    std::vector<int64_t> strides(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * dims[i + 1];
    return aclCreateTensor(
        dims.data(), dims.size(), dt, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, dims.data(), dims.size(), ptr);
}

static void jtvllm_run_kv_scatter_5d(Var* in0, Var* in1, Var* in2, Var* in3, Var* out0) {
    CHECK(in0->is_contiguous());
    CHECK(in0->size == out0->size);
    CHECK(in0->shape.size() == 5 && in0->shape[0] == 2);
    aclrtStream stream = acl_current_stream();
    if (out0->mem_ptr != in0->mem_ptr) {
        auto copied = aclrtMemcpyAsync(
            out0->mem_ptr, out0->size, in0->mem_ptr, in0->size,
            ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        CHECK(copied == ACL_SUCCESS) << "KV scatter 5D base copy failed: " << copied;
    }
    int64_t total_slots = static_cast<int64_t>(in0->shape[1]) * static_cast<int64_t>(in0->shape[2]);
    int64_t kvh = static_cast<int64_t>(in0->shape[3]);
    int64_t hd = static_cast<int64_t>(in0->shape[4]);
    int64_t num_tokens = in1->num;
    int64_t row_elems = kvh * hd;
    bool is_16b = (out0->dtype() == ns_bfloat16 || out0->dtype() == ns_float16);
    bool is_i64 = (in1->dtype() == ns_int64);
    bool is_i32 = (in1->dtype() == ns_int32);
    if (is_16b && (is_i64 || is_i32) && num_tokens > 0 && total_slots > 0
        && row_elems >= 16 && (row_elems & 15) == 0
        && in1->is_contiguous() && in2->is_contiguous() && in3->is_contiguous()
        && in2->dtype() == out0->dtype() && in3->dtype() == out0->dtype())
    {
        if (JtVllmKvScatter16bFn launcher = jtvllm_get_kv_scatter_16b_launcher()) {
            uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
            if (cores < 1u) cores = 1u;
            uint32_t tasks = static_cast<uint32_t>(num_tokens) * 2u;
            uint32_t bd = (tasks < cores) ? tasks : cores;
            launcher(
                out0->mem_ptr, in1->mem_ptr, in2->mem_ptr, in3->mem_ptr,
                static_cast<uint64_t>(total_slots),
                static_cast<uint32_t>(num_tokens),
                static_cast<uint32_t>(row_elems),
                is_i64 ? 1u : 0u,
                bd, stream);
            acl_ascendc_maybe_sync();
            return;
        }
    }
    std::vector<int64_t> flatDims{total_slots, kvh, hd};
    std::vector<int64_t> idxDims{num_tokens};
    std::vector<int64_t> srcDims{num_tokens, kvh, hd};
    aclDataType dt = get_dtype(out0->dtype());
    aclDataType idt = get_dtype(in1->dtype());
    void* k_ptr = out0->mem_ptr;
    void* v_ptr = static_cast<char*>(out0->mem_ptr) + (out0->size / 2);
    aclTensor* kFlat = jtvllm_make_contig_tensor(flatDims, dt, k_ptr);
    aclTensor* vFlat = jtvllm_make_contig_tensor(flatDims, dt, v_ptr);
    aclTensor* idxT = jtvllm_make_contig_tensor(idxDims, idt, in1->mem_ptr);
    aclTensor* kSrc = jtvllm_make_contig_tensor(srcDims, dt, in2->mem_ptr);
    aclTensor* vSrc = jtvllm_make_contig_tensor(srcDims, dt, in3->mem_ptr);
    CHECK(kFlat && vFlat && idxT && kSrc && vSrc);
    uint64_t ws = 0;
    aclOpExecutor* exec = nullptr;
    auto ret = aclnnInplaceIndexCopyGetWorkspaceSize(kFlat, 0, idxT, kSrc, &ws, &exec);
    CHECK(ret == ACL_SUCCESS) << "KV scatter 5D K workspace failed: " << ret;
    if (ws > 0) mallocWorkSpace(ws);
    ret = aclnnInplaceIndexCopy(ws > 0 ? workspaceAddr : nullptr, ws, exec, stream);
    CHECK(ret == ACL_SUCCESS) << "KV scatter 5D K launch failed: " << ret;
    ws = 0;
    exec = nullptr;
    ret = aclnnInplaceIndexCopyGetWorkspaceSize(vFlat, 0, idxT, vSrc, &ws, &exec);
    CHECK(ret == ACL_SUCCESS) << "KV scatter 5D V workspace failed: " << ret;
    if (ws > 0) mallocWorkSpace(ws);
    ret = aclnnInplaceIndexCopy(ws > 0 ? workspaceAddr : nullptr, ws, exec, stream);
    CHECK(ret == ACL_SUCCESS) << "KV scatter 5D V launch failed: " << ret;
    aclDestroyTensor(kFlat);
    aclDestroyTensor(vFlat);
    aclDestroyTensor(idxT);
    aclDestroyTensor(kSrc);
    aclDestroyTensor(vSrc);
    acl_ascendc_maybe_sync();
}

} // namespace
} // namespace jittor
"""

_KV_SCATTER_5D_SRC = r"""
    // aclop
    jittor::jtvllm_run_kv_scatter_5d(in0, in1, in2, in3, out0);
"""

_KV_SCATTER_4D_HEADER = r"""
namespace jittor {}
#include "aclops/aclops.h"
"""

_KV_SCATTER_4D_SRC = r"""
    // aclop
    IndexPutImplOpRunner op;
    op.add(in0, true);
    op.add(in1, true);
    op.add(in2, true);
    op.add(in3, true);
    op.add(in4, true);
    op.add(out0, false);
    op.run();
"""


def acl_kv_cache_scatter_5d(kv_cache, slot_mapping, key, value, *, emit_token=False):
    """In-place 5D paged KV cache update via Ascend C / aclnnInplaceIndexCopy."""
    inputs = [kv_cache, slot_mapping.contiguous(), key.contiguous(), value.contiguous()]
    if emit_token:
        return jt.code(
            inputs=inputs,
            outputs=[kv_cache, jt.empty((1,), "int8")],
            cuda_header=_KV_SCATTER_5D_HEADER,
            cuda_src=_KV_SCATTER_5D_SRC,
            backend="acl",
        )
    return jt.code(
        inputs=inputs,
        outputs=[kv_cache],
        cuda_header=_KV_SCATTER_5D_HEADER,
        cuda_src=_KV_SCATTER_5D_SRC,
        backend="acl",
    )[0]


def acl_kv_cache_scatter_4d(kv_cache, rows, b_idx, h_idx, o_idx):
    """In-place 4D paged KV cache update via ACL IndexPutImpl."""
    return jt.code(
        inputs=[kv_cache, rows.contiguous(), b_idx, h_idx, o_idx],
        outputs=[kv_cache],
        cuda_header=_KV_SCATTER_4D_HEADER,
        cuda_src=_KV_SCATTER_4D_SRC,
        backend="acl",
    )[0]


__all__ = [
    "acl_adaln_ops",
    "acl_fused_qk_norm_rope",
    "acl_kv_cache_scatter_5d",
    "acl_kv_cache_scatter_4d",
]
