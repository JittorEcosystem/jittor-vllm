"""Fused 40-AIV Ascend C kernel for Qwen3.5/3.8 Qwen3NextAttention._project_qkv_gate.

Fuses:
  qkv split (q, gate, k, v)
  + Q GemmaRMSNorm (1 + qw)
  + K GemmaRMSNorm (1 + kw)
  + Partial NeoX M-RoPE (1D or 2D interleaved/chunked 3D positions)
into a single ACLGraph-capturable 40-AIV kernel launch per Full-Attention layer.
"""
from __future__ import annotations

import os
import jittor as jt
from jittor.compat.transaction import set_attr
from .buffers import _acl_active

_ASCENDC_SRC = r'''
using namespace AscendC;

// General D=256, ROT=64 (HALF=32) fused QK GemmaRMSNorm + Partial NeoX M-RoPE + Gate/V split.
extern "C" __global__ __aicore__ void acl_fused_qk_norm_rope_gate_d256_r64_kernel(
    GM_ADDR qkv_gm,
    GM_ADDR qw_gm,
    GM_ADDR kw_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR pos_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR gate_out_gm,
    int32_t T,
    int32_t HQ,
    int32_t HKV,
    int32_t pos_ndim,
    int32_t S1,
    int32_t S2,
    int32_t mrope_interleaved,
    float eps
) {
    constexpr int D = 256;
    constexpr int ROT = 64;
    constexpr int HALF = 32;
    int32_t total_heads = HQ + HKV;
    int64_t qkv_stride = (int64_t)(2 * HQ + 2 * HKV) * D;
    int64_t q_stride = (int64_t)HQ * D;
    int64_t kv_stride = (int64_t)HKV * D;

    int32_t bid = GetBlockIdx();
    int32_t nblk = GetBlockNum();
    int32_t total_work = T * total_heads;
    int32_t per = (total_work + nblk - 1) / nblk;
    int32_t w_start = bid * per;
    int32_t w_end = w_start + per;
    if (w_end > total_work) w_end = total_work;
    if (w_start >= w_end) return;

    GlobalTensor<bfloat16_t> g_qkv, g_qw, g_kw, g_qout, g_kout, g_vout, g_gout;
    GlobalTensor<float> g_cs;
    GlobalTensor<int64_t> g_pos;
    g_qkv.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_gm);
    g_qw.SetGlobalBuffer((__gm__ bfloat16_t*)qw_gm);
    g_kw.SetGlobalBuffer((__gm__ bfloat16_t*)kw_gm);
    g_cs.SetGlobalBuffer((__gm__ float*)cos_sin_gm);
    g_pos.SetGlobalBuffer((__gm__ int64_t*)pos_gm);
    g_qout.SetGlobalBuffer((__gm__ bfloat16_t*)q_out_gm);
    g_kout.SetGlobalBuffer((__gm__ bfloat16_t*)k_out_gm);
    g_vout.SetGlobalBuffer((__gm__ bfloat16_t*)v_out_gm);
    g_gout.SetGlobalBuffer((__gm__ bfloat16_t*)gate_out_gm);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub_qw_bf, ub_kw_bf, ub_qw, ub_kw;
    TBuf<TPosition::VECCALC> ub_in1, ub_in2, ub_x, ub_sq, ub_tmp, ub_out_bf;
    TBuf<TPosition::VECCALC> ub_cs0, ub_cs1, ub_cs2, ub_cos, ub_sin, ub_rot1, ub_rot2;
    TBuf<TPosition::VECCALC> ub_red;

    pipe.InitBuffer(ub_qw_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_kw_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_qw, D * sizeof(float));
    pipe.InitBuffer(ub_kw, D * sizeof(float));
    pipe.InitBuffer(ub_in1, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_in2, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_x, D * sizeof(float));
    pipe.InitBuffer(ub_sq, D * sizeof(float));
    pipe.InitBuffer(ub_tmp, D * sizeof(float));
    pipe.InitBuffer(ub_out_bf, D * sizeof(bfloat16_t));
    pipe.InitBuffer(ub_cs0, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs1, ROT * sizeof(float));
    pipe.InitBuffer(ub_cs2, ROT * sizeof(float));
    pipe.InitBuffer(ub_cos, HALF * sizeof(float));
    pipe.InitBuffer(ub_sin, HALF * sizeof(float));
    pipe.InitBuffer(ub_rot1, HALF * sizeof(float));
    pipe.InitBuffer(ub_rot2, HALF * sizeof(float));
    pipe.InitBuffer(ub_red, 64 * sizeof(float));

    LocalTensor<bfloat16_t> qw_bf = ub_qw_bf.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> kw_bf = ub_kw_bf.Get<bfloat16_t>();
    LocalTensor<float> qw = ub_qw.Get<float>();
    LocalTensor<float> kw = ub_kw.Get<float>();
    LocalTensor<bfloat16_t> in1 = ub_in1.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> in2 = ub_in2.Get<bfloat16_t>();
    LocalTensor<float> xf = ub_x.Get<float>();
    LocalTensor<float> sq = ub_sq.Get<float>();
    LocalTensor<float> tmp = ub_tmp.Get<float>();
    LocalTensor<bfloat16_t> out_bf = ub_out_bf.Get<bfloat16_t>();
    LocalTensor<float> cs0 = ub_cs0.Get<float>();
    LocalTensor<float> cs1 = ub_cs1.Get<float>();
    LocalTensor<float> cs2 = ub_cs2.Get<float>();
    LocalTensor<float> vcos = ub_cos.Get<float>();
    LocalTensor<float> vsin = ub_sin.Get<float>();
    LocalTensor<float> rot1 = ub_rot1.Get<float>();
    LocalTensor<float> rot2 = ub_rot2.Get<float>();
    LocalTensor<float> red = ub_red.Get<float>();

    DataCopy(qw_bf, g_qw[0], D);
    DataCopy(kw_bf, g_kw[0], D);
    PipeBarrier<PIPE_ALL>();
    Cast(qw, qw_bf, RoundMode::CAST_NONE, D);
    Cast(kw, kw_bf, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(qw, qw, 1.0f, D);
    Adds(kw, kw, 1.0f, D);
    PipeBarrier<PIPE_V>();

    int32_t cached_t = -1;
    const float inv_d = 1.0f / 256.0f;

    for (int32_t w = w_start; w < w_end; ++w) {
        int32_t t = w / total_heads;
        int32_t h = w - t * total_heads;

        if (t != cached_t) {
            int64_t p0 = g_pos.GetValue(t);
            int64_t p1 = p0;
            int64_t p2 = p0;
            if (pos_ndim == 2) {
                p1 = g_pos.GetValue((int64_t)T + t);
                p2 = g_pos.GetValue((int64_t)2 * T + t);
            }
            if (p0 == p1 && p1 == p2) {
                DataCopy(cs0, g_cs[p0 * ROT], ROT);
                PipeBarrier<PIPE_ALL>();
                DataCopy(vcos, cs0[0], HALF);
                DataCopy(vsin, cs0[HALF], HALF);
                PipeBarrier<PIPE_V>();
            } else {
                DataCopy(cs0, g_cs[p0 * ROT], ROT);
                DataCopy(cs1, g_cs[p1 * ROT], ROT);
                DataCopy(cs2, g_cs[p2 * ROT], ROT);
                PipeBarrier<PIPE_ALL>();
                for (int32_t c = 0; c < HALF; ++c) {
                    float cv, sv;
                    if (mrope_interleaved) {
                        if ((c % 3 == 1) && (c < S1 * 3)) {
                            cv = cs1.GetValue(c);
                            sv = cs1.GetValue(HALF + c);
                        } else if ((c % 3 == 2) && (c < S2 * 3)) {
                            cv = cs2.GetValue(c);
                            sv = cs2.GetValue(HALF + c);
                        } else {
                            cv = cs0.GetValue(c);
                            sv = cs0.GetValue(HALF + c);
                        }
                    } else {
                        int32_t s0 = HALF - S1 - S2;
                        if (c < s0) {
                            cv = cs0.GetValue(c);
                            sv = cs0.GetValue(HALF + c);
                        } else if (c < s0 + S1) {
                            cv = cs1.GetValue(c);
                            sv = cs1.GetValue(HALF + c);
                        } else {
                            cv = cs2.GetValue(c);
                            sv = cs2.GetValue(HALF + c);
                        }
                    }
                    vcos.SetValue(c, cv);
                    vsin.SetValue(c, sv);
                }
                PipeBarrier<PIPE_ALL>();
            }
            cached_t = t;
        }

        int64_t row_off = (int64_t)t * qkv_stride;
        bool is_q = (h < HQ);
        if (is_q) {
            int64_t q_off = row_off + (int64_t)(2 * h) * D;
            DataCopy(in1, g_qkv[q_off], D);
            DataCopy(in2, g_qkv[q_off + D], D);
        } else {
            int32_t kh = h - HQ;
            int64_t k_off = row_off + (int64_t)(2 * HQ + kh) * D;
            int64_t v_off = row_off + (int64_t)(2 * HQ + HKV + kh) * D;
            DataCopy(in1, g_qkv[k_off], D);
            DataCopy(in2, g_qkv[v_off], D);
        }
        PipeBarrier<PIPE_ALL>();

        if (is_q) {
            DataCopy(g_gout[(int64_t)t * q_stride + (int64_t)h * D], in2, D);
        } else {
            int32_t kh = h - HQ;
            DataCopy(g_vout[(int64_t)t * kv_stride + (int64_t)kh * D], in2, D);
        }

        Cast(xf, in1, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();
        Mul(sq, xf, xf, D);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(red, sq, 64, 4, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        float sum_sq = red.GetValue(0) + red.GetValue(1) + red.GetValue(2) + red.GetValue(3);
        float inv_rms = 1.0f / sqrt(sum_sq * inv_d + eps);
        Muls(xf, xf, inv_rms, D);
        PipeBarrier<PIPE_V>();
        if (is_q) {
            Mul(xf, xf, qw, D);
        } else {
            Mul(xf, xf, kw, D);
        }
        PipeBarrier<PIPE_V>();
        // Match exact PyTorch GemmaRMSNorm -> BF16 -> RoPE rounding boundary
        Cast(out_bf, xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_V>();
        Cast(xf, out_bf, RoundMode::CAST_NONE, D);
        PipeBarrier<PIPE_V>();

        LocalTensor<float> x0 = xf[0];
        LocalTensor<float> x1 = xf[HALF];
        Mul(rot1, x0, vcos, HALF);
        Mul(rot2, x1, vsin, HALF);
        Mul(tmp[0], x1, vcos, HALF);
        Mul(tmp[HALF], x0, vsin, HALF);
        PipeBarrier<PIPE_V>();
        Sub(x0, rot1, rot2, HALF);
        Add(x1, tmp[0], tmp[HALF], HALF);
        PipeBarrier<PIPE_V>();

        Cast(out_bf, xf, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        if (is_q) {
            DataCopy(g_qout[(int64_t)t * q_stride + (int64_t)h * D], out_bf, D);
        } else {
            int32_t kh = h - HQ;
            DataCopy(g_kout[(int64_t)t * kv_stride + (int64_t)kh * D], out_bf, D);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void acl_fused_qk_norm_rope_gate_d256_r64_launch(
    void* qkv, void* qw, void* kw, void* cs, void* pos,
    void* qout, void* kout, void* vout, void* gout,
    int32_t T, int32_t HQ, int32_t HKV, int32_t pos_ndim,
    int32_t S1, int32_t S2, int32_t mrope_interleaved,
    float eps, uint32_t nblk, void* stream
) {
    acl_fused_qk_norm_rope_gate_d256_r64_kernel<<<nblk, nullptr, stream>>>(
        (GM_ADDR)qkv, (GM_ADDR)qw, (GM_ADDR)kw, (GM_ADDR)cs, (GM_ADDR)pos,
        (GM_ADDR)qout, (GM_ADDR)kout, (GM_ADDR)vout, (GM_ADDR)gout,
        T, HQ, HKV, pos_ndim, S1, S2, mrope_interleaved, eps
    );
}
'''

_HOST_HEADER = (r"""
#include "acl_fused_ascendc.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
namespace jittor { namespace {
using QkRopeFn = void (*)(
    void*, void*, void*, void*, void*,
    void*, void*, void*, void*,
    int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t,
    float, uint32_t, void*);
static const string& jt_qk_rope_src() {
    static const string s =
        string("#") + "include \"kernel_operator.h\"\n"
        + string("#") + "include <cstdint>\n"
        + string("#") + "include <cmath>\n"
        + R"ASCENDC(__SRC__)ASCENDC";
    return s;
}
static QkRopeFn jt_qk_rope_fn() {
    static QkRopeFn fn = reinterpret_cast<QkRopeFn>(
        acl_compile_ascendc_kernel("acl_asc_qk_rope_v2", jt_qk_rope_src(), "acl_fused_qk_norm_rope_gate_d256_r64_launch"));
    return fn;
}
}}
""".replace("__SRC__", _ASCENDC_SRC))

_SRC_TMPL = """
    auto fn = jt_qk_rope_fn();
    CHECK(fn != nullptr) << "AscendC fused_qk_norm_rope_gate compile failed";
    int32_t T = static_cast<int32_t>(in0->shape[0]);
    int32_t pos_ndim = static_cast<int32_t>(in4->shape.size());
    int32_t total_work = T * ({hq} + {hkv});
    uint32_t cores = static_cast<uint32_t>(acl_ascendc_vector_cores());
    if (cores < 1u) cores = 1u;
    uint32_t nblk = (static_cast<uint32_t>(total_work) < cores) ? static_cast<uint32_t>(total_work) : cores;
    if (nblk < 1u) nblk = 1u;
    fn(in0_p, in1_p, in2_p, in3_p, in4_p,
       out0_p, out1_p, out2_p, out3_p,
       T, {hq}, {hkv}, pos_ndim, {s1}, {s2}, {interleaved},
       {eps_lit}f, nblk, acl_current_stream());
    acl_ascendc_maybe_sync();
"""

_SRC_CACHE = {}


def acl_fused_qk_rmsnorm_rope_gate(
    qkv: jt.Var,
    qw: jt.Var,
    kw: jt.Var,
    cos_sin_f32: jt.Var,
    positions: jt.Var,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    eps: float = 1e-6,
    mrope_section=(11, 11, 10),
    mrope_interleaved: bool = True,
):
    assert head_dim == 256 and rotary_dim == 64
    T = int(qkv.shape[0])
    s1 = int(mrope_section[1]) if mrope_section else 0
    s2 = int(mrope_section[2]) if mrope_section else 0
    inter = 1 if mrope_interleaved else 0
    key = (int(num_heads), int(num_kv_heads), s1, s2, inter, float(eps))
    src = _SRC_CACHE.get(key)
    if src is None:
        src = _SRC_TMPL.format(
            hq=int(num_heads), hkv=int(num_kv_heads),
            s1=s1, s2=s2, interleaved=inter, eps_lit=f"{float(eps):.9g}",
        )
        _SRC_CACHE[key] = src
    if not qkv._storage_is_contiguous():
        qkv = qkv.contiguous()
    if str(positions.dtype).removeprefix("torch.") != "int64":
        positions = positions.int64()
    if not positions._storage_is_contiguous():
        positions = positions.contiguous()
    return jt.code(
        [(T, num_heads * head_dim), (T, num_kv_heads * head_dim),
         (T, num_kv_heads * head_dim), (T, num_heads * head_dim)],
        ["bfloat16", "bfloat16", "bfloat16", "bfloat16"],
        [qkv, qw, kw, cos_sin_f32, positions],
        cuda_header=_HOST_HEADER,
        cuda_src=src,
        backend="acl",
    )
