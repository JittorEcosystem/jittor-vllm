"""vLLM's decoder-layer primitives, routed to Jittor's fused kernels.

vLLM writes each of these layers twice: a ``forward_native`` that spells the
maths out in elementwise operations, and a ``forward_cuda`` that calls its
compiled kernel. Neither is what we want -- the compiled kernel is absent, and
the spelled-out version turns one fused pass into a dozen graph nodes, several
times per decoder layer.

So both are pointed at the matching :mod:`jittor.nn` primitive, which picks its
own fused path and falls back to the same maths when it cannot. Patching both
matters: which one vLLM calls depends on a compilation setting, and the answer
should not.

Each patch keeps vLLM's guard conditions and defers to the original method when
they do not hold, so a configuration these primitives do not cover still runs.
"""

import math
import os
import sys

import jittor as jt
from jittor.compat.transaction import set_attr

from .cuda_rms_norm import HAS_KERNEL_FRONTEND, cuda_rms_norm, kernel_api
from .buffers import _acl_active, _native_cuda_active

_VLLM_NORM_DTYPES = ("bfloat16", "torch.bfloat16", "float32", "torch.float32")
_BF16 = ("bfloat16", "torch.bfloat16")
_PATCHED = "_jittor_fused_forward"



_ACL_RMSNORM_HDR = """
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_add_rms_norm.h>
#include <aclnnop/aclnn_add.h>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
"""

_ACL_RMSNORM_SRC_CACHE: dict[tuple[str, float, bool, bool], str] = {}


def _acl_rmsnorm_src(dt: str, eps: float, has_res: bool, add_one: bool) -> str:
    key = (dt, float(eps), bool(has_res), bool(add_one))
    src = _ACL_RMSNORM_SRC_CACHE.get(key)
    if src is not None:
        return src
    acl_dt = "ACL_BF16" if dt == "bfloat16" else "ACL_FLOAT16"
    eps_lit = f"{float(eps):.12g}"
    if not has_res:
        if add_one:
            src = f"""
                int64_t T = in0->shape[0], D = in0->shape[1];
                int64_t sx[2] = {{T, D}}, stx[2] = {{D, 1}};
                int64_t sw[1] = {{D}}, stw[1] = {{1}};
                int64_t sr[2] = {{T, 1}}, str[2] = {{1, 1}};
                auto stream = acl_current_stream();
                aclTensor* tw_in = aclCreateTensor(sw, 1, {acl_dt}, stw, 0, ACL_FORMAT_ND, sw, 1, in1_p);
                aclTensor* tw = aclCreateTensor(sw, 1, {acl_dt}, stw, 0, ACL_FORMAT_ND, sw, 1, out2_p);
                float one_v = 1.0f;
                aclScalar* s_one = aclCreateScalar(&one_v, ACL_FLOAT);
                uint64_t ws = 0; aclOpExecutor* ex = nullptr;
                auto st = aclnnAddsGetWorkspaceSize(tw_in, s_one, s_one, tw, &ws, &ex);
                CHECK(st == ACL_SUCCESS) << "aclnnAddsGetWorkspaceSize failed: " << st;
                st = aclnnAdds(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
                CHECK(st == ACL_SUCCESS) << "aclnnAdds failed: " << st;
                aclDestroyScalar(s_one); aclDestroyTensor(tw_in);
                aclTensor* tx = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
                aclTensor* ty = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, out0_p);
                aclTensor* trs = aclCreateTensor(sr, 2, ACL_FLOAT, str, 0, ACL_FORMAT_ND, sr, 2, out1_p);
                ws = 0; ex = nullptr;
                st = aclnnRmsNormGetWorkspaceSize(tx, tw, {eps_lit}, ty, trs, &ws, &ex);
                CHECK(st == ACL_SUCCESS) << "aclnnRmsNormGetWorkspaceSize failed: " << st;
                st = aclnnRmsNorm(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
                CHECK(st == ACL_SUCCESS) << "aclnnRmsNorm failed: " << st;
                aclDestroyTensor(tx); aclDestroyTensor(tw); aclDestroyTensor(ty); aclDestroyTensor(trs);
            """
        else:
            src = f"""
                int64_t T = in0->shape[0], D = in0->shape[1];
                int64_t sx[2] = {{T, D}}, stx[2] = {{D, 1}};
                int64_t sw[1] = {{D}}, stw[1] = {{1}};
                int64_t sr[2] = {{T, 1}}, str[2] = {{1, 1}};
                auto stream = acl_current_stream();
                aclTensor* tx = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
                aclTensor* tw = aclCreateTensor(sw, 1, {acl_dt}, stw, 0, ACL_FORMAT_ND, sw, 1, in1_p);
                aclTensor* ty = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, out0_p);
                aclTensor* trs = aclCreateTensor(sr, 2, ACL_FLOAT, str, 0, ACL_FORMAT_ND, sr, 2, out1_p);
                uint64_t ws = 0; aclOpExecutor* ex = nullptr;
                auto st = aclnnRmsNormGetWorkspaceSize(tx, tw, {eps_lit}, ty, trs, &ws, &ex);
                CHECK(st == ACL_SUCCESS) << "aclnnRmsNormGetWorkspaceSize failed: " << st;
                st = aclnnRmsNorm(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
                CHECK(st == ACL_SUCCESS) << "aclnnRmsNorm failed: " << st;
                aclDestroyTensor(tx); aclDestroyTensor(tw); aclDestroyTensor(ty); aclDestroyTensor(trs);
            """
    else:
        if add_one:
            src = f"""
                int64_t T = in0->shape[0], D = in0->shape[1];
                int64_t sx[2] = {{T, D}}, stx[2] = {{D, 1}};
                int64_t sw[1] = {{D}}, stw[1] = {{1}};
                int64_t sr[2] = {{T, 1}}, str[2] = {{1, 1}};
                auto stream = acl_current_stream();
                aclTensor* tw_in = aclCreateTensor(sw, 1, {acl_dt}, stw, 0, ACL_FORMAT_ND, sw, 1, in2_p);
                aclTensor* tw = aclCreateTensor(sw, 1, {acl_dt}, stw, 0, ACL_FORMAT_ND, sw, 1, out3_p);
                float one_v = 1.0f;
                aclScalar* s_one = aclCreateScalar(&one_v, ACL_FLOAT);
                uint64_t ws = 0; aclOpExecutor* ex = nullptr;
                auto st = aclnnAddsGetWorkspaceSize(tw_in, s_one, s_one, tw, &ws, &ex);
                CHECK(st == ACL_SUCCESS) << "aclnnAddsGetWorkspaceSize failed: " << st;
                st = aclnnAdds(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
                CHECK(st == ACL_SUCCESS) << "aclnnAdds failed: " << st;
                aclDestroyScalar(s_one); aclDestroyTensor(tw_in);
                aclTensor* tx = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
                aclTensor* tr = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, in1_p);
                aclTensor* ty = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, out0_p);
                aclTensor* txo = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, out1_p);
                aclTensor* trs = aclCreateTensor(sr, 2, ACL_FLOAT, str, 0, ACL_FORMAT_ND, sr, 2, out2_p);
                ws = 0; ex = nullptr;
                st = aclnnAddRmsNormGetWorkspaceSize(tx, tr, tw, {eps_lit}, ty, trs, txo, &ws, &ex);
                CHECK(st == ACL_SUCCESS) << "aclnnAddRmsNormGetWorkspaceSize failed: " << st;
                st = aclnnAddRmsNorm(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
                CHECK(st == ACL_SUCCESS) << "aclnnAddRmsNorm failed: " << st;
                aclDestroyTensor(tx); aclDestroyTensor(tr); aclDestroyTensor(tw);
                aclDestroyTensor(ty); aclDestroyTensor(txo); aclDestroyTensor(trs);
            """
        else:
            src = f"""
                int64_t T = in0->shape[0], D = in0->shape[1];
                int64_t sx[2] = {{T, D}}, stx[2] = {{D, 1}};
                int64_t sw[1] = {{D}}, stw[1] = {{1}};
                int64_t sr[2] = {{T, 1}}, str[2] = {{1, 1}};
                auto stream = acl_current_stream();
                aclTensor* tx = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
                aclTensor* tr = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, in1_p);
                aclTensor* tw = aclCreateTensor(sw, 1, {acl_dt}, stw, 0, ACL_FORMAT_ND, sw, 1, in2_p);
                aclTensor* ty = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, out0_p);
                aclTensor* txo = aclCreateTensor(sx, 2, {acl_dt}, stx, 0, ACL_FORMAT_ND, sx, 2, out1_p);
                aclTensor* trs = aclCreateTensor(sr, 2, ACL_FLOAT, str, 0, ACL_FORMAT_ND, sr, 2, out2_p);
                uint64_t ws = 0; aclOpExecutor* ex = nullptr;
                auto st = aclnnAddRmsNormGetWorkspaceSize(tx, tr, tw, {eps_lit}, ty, trs, txo, &ws, &ex);
                CHECK(st == ACL_SUCCESS) << "aclnnAddRmsNormGetWorkspaceSize failed: " << st;
                st = aclnnAddRmsNorm(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, stream);
                CHECK(st == ACL_SUCCESS) << "aclnnAddRmsNorm failed: " << st;
                aclDestroyTensor(tx); aclDestroyTensor(tr); aclDestroyTensor(tw);
                aclDestroyTensor(ty); aclDestroyTensor(txo); aclDestroyTensor(trs);
            """
    _ACL_RMSNORM_SRC_CACHE[key] = src
    return src


def _acl_native_rms_norm(x, weight, eps: float, residual=None, add_one: bool = False):
    """Run CANN 8.5 native aclnnRmsNorm / aclnnAddRmsNorm on ACL for BF16/FP16 inference."""
    from .buffers import _acl_active
    try:
        eps_f = float(eps)
    except Exception:
        return None
    if (not _acl_active(jt)
            or os.environ.get("JITTOR_VLLM_ACL_RMSNORM", "1") == "0"
            or not jt.flags.no_grad
            or not math.isfinite(eps_f) or eps_f < 0.0
            or not isinstance(x, jt.Var)
            or not isinstance(weight, jt.Var)
            or x.ndim < 2):
        return None
    dt = str(x.dtype).removeprefix("torch.")
    if dt not in ("bfloat16", "float16"):
        return None
    orig_shape = tuple(int(d) for d in x.shape)
    D = orig_shape[-1]
    if D <= 0 or tuple(int(d) for d in weight.shape) != (D,):
        return None
    if residual is not None:
        if (not isinstance(residual, jt.Var)
                or str(residual.dtype).removeprefix("torch.") != dt
                or tuple(int(d) for d in residual.shape) != orig_shape):
            return None
    w_dt = str(weight.dtype).removeprefix("torch.")
    w_in = weight if w_dt == dt else weight.cast(dt)
    w_in = w_in.contiguous()
    T = 1
    for dim in orig_shape[:-1]:
        T *= dim
    if T == 0:
        empty = jt.empty(orig_shape, dtype=dt)
        return (empty, jt.empty(orig_shape, dtype=dt)) if residual is not None else empty
    x2d = x.reshape((T, D)).contiguous()
    src = _acl_rmsnorm_src(dt, float(eps), residual is not None, add_one)
    if residual is None:
        if add_one:
            y2d, _, _ = jt.code(
                [(T, D), (T, 1), (D,)], [dt, "float32", dt],
                [x2d, w_in],
                cuda_header=_ACL_RMSNORM_HDR, cuda_src=src, backend="acl",
            )
        else:
            y2d, _ = jt.code(
                [(T, D), (T, 1)], [dt, "float32"],
                [x2d, w_in],
                cuda_header=_ACL_RMSNORM_HDR, cuda_src=src, backend="acl",
            )
        return y2d if len(orig_shape) == 2 else y2d.reshape(orig_shape)
    r2d = residual.reshape((T, D)).contiguous()
    if add_one:
        y2d, xo2d, _, _ = jt.code(
            [(T, D), (T, D), (T, 1), (D,)], [dt, dt, "float32", dt],
            [x2d, r2d, w_in],
            cuda_header=_ACL_RMSNORM_HDR, cuda_src=src, backend="acl",
        )
    else:
        y2d, xo2d, _ = jt.code(
            [(T, D), (T, D), (T, 1)], [dt, dt, "float32"],
            [x2d, r2d, w_in],
            cuda_header=_ACL_RMSNORM_HDR, cuda_src=src, backend="acl",
        )
    if len(orig_shape) != 2:
        return y2d.reshape(orig_shape), xo2d.reshape(orig_shape)
    return y2d, xo2d


def patch_rms_norm(module):
    """Route RMSNorm, with and without the residual, through jt.nn."""

    layer = getattr(module, "RMSNorm", None)
    if layer is None or getattr(layer, _PATCHED, False):
        return False
    original = layer.forward_native

    invariant = os.environ.get("VLLM_BATCH_INVARIANT") == "1"

    def forward(self, x, residual=None):
        # variance_size_override normalises over part of the last axis, and a
        # layer may hold no weight at all; neither is what jt.nn.rms_norm means.
        if (self.variance_size_override is None
                and getattr(self, "has_weight", True)
                and getattr(self, "pass_weight", True)):
            # The norm kernel only reads the parameter. ``.data`` in the
            # torch shim is deliberately a detached tensor view, so touching
            # it here creates a fresh Var on every decoder layer and token.
            # Keep the registered parameter itself for the read-only kernel.
            weight = self.weight
            if (HAS_KERNEL_FRONTEND and str(x.dtype) in _VLLM_NORM_DTYPES and weight.dtype == x.dtype
                    and _native_cuda_active(jt) and jt.flags.no_grad
                    and tuple(weight.shape) == (int(x.shape[-1]),)
                    and (residual is None or (residual.dtype == x.dtype
                         and tuple(residual.shape) == tuple(x.shape)))
                    and x.numel() and int(x.shape[-1]) % 8 == 0
                    and len(x.shape) in (2, 3, 4)):
                if invariant and residual is None:
                    from vllm.model_executor.determinism.batch_invariant import _rms_norm_kernel
                    width = int(x.shape[-1])
                    flat = x.reshape(-1, width).contiguous()
                    spec = kernel_api.TensorSpec(flat.shape, flat.dtype)
                    out = kernel_api.triton_call(
                        _rms_norm_kernel, flat, weight, spec, width, width, width,
                        self.variance_epsilon, grid=(int(flat.shape[0]),),
                        BLOCK_SIZE=1024, HAS_WEIGHT=True)
                    return out.reshape(x.shape)
                return cuda_rms_norm(x, weight, self.variance_epsilon, residual, invariant)
            if str(x.dtype) in _BF16 and weight.dtype == x.dtype and _native_cuda_active(jt):
                if residual is None:
                    return jt.nn.rms_norm(x, weight, self.variance_epsilon,
                                          round_before_weight=False)
                return jt.nn.fused_add_rms_norm(
                    x, residual, weight, self.variance_epsilon,
                    round_before_weight=False)
            acl_out = _acl_native_rms_norm(
                x, weight, self.variance_epsilon, residual=residual, add_one=False,
            )
            if acl_out is not None:
                return acl_out
            if residual is None:
                return jt.nn.rms_norm(x, weight, self.variance_epsilon)
            return jt.nn.fused_add_rms_norm(
                x, residual, weight, self.variance_epsilon)
        return original(self, x, residual)

    set_attr(layer, "forward_native", forward)
    set_attr(layer, "forward_cuda", forward)
    set_attr(layer, _PATCHED, True)
    return True


_ROPE_INV_FREQ_SRC = """
__global__ static void inv_freq(@ARGS_DEF) {
    @PRECALC
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < in0_shape0)
        out0_p[i] = 1.0f / powf(in1_p[0], in0_p[i]);
}
inv_freq<<<(in0_shape0 + 127) / 128, 128>>>(@ARGS);
"""


def patch_rotary_embedding(module):
    """Route rotary position embedding through jt.nn."""

    layer = getattr(module, "RotaryEmbedding", None)
    if layer is None or getattr(layer, _PATCHED, False):
        return False
    original = layer.forward_native

    def forward(self, positions, query, key=None):
        if key is not None:
            # The helper aligns the cache with the query's device and dtype.
            # Older vLLM only mutates the attribute and returns nothing; newer
            # versions hand the aligned cache back to avoid re-reading it.
            cache = self._match_cos_sin_cache_dtype(query)
            if cache is None:
                cache = self.cos_sin_cache
            # vLLM accepts explicit Head axes as well as packed token rows.
            # jt.nn interprets the last axis as heads * head_size; passing
            # [B,S,H,D] unchanged would turn H into extra token positions.
            # Preserve the position grid; only collapse explicit Head axes,
            # leaving existing packed-layout dispatch and rounding unchanged.
            token_count = int(positions.numel())

            def packed(value):
                if token_count and value.numel() != token_count * int(value.shape[-1]):
                    return value.reshape(tuple(positions.shape) + (-1,))
                return value

            packed_query, packed_key = packed(query), packed(key)
            rotated_query, rotated_key = jt.nn.rotary_embedding(
                positions, packed_query, packed_key, cache,
                head_size=self.head_size, rotary_dim=self.rotary_dim,
                is_neox=self.is_neox_style)
            if packed_query is not query:
                rotated_query = rotated_query.reshape(query.shape)
            if packed_key is not key:
                rotated_key = rotated_key.reshape(key.shape)
            return rotated_query, rotated_key
        return original(self, positions, query, key)

    original_inv_freq = getattr(layer, "_compute_inv_freq", None)
    if original_inv_freq is not None and HAS_KERNEL_FRONTEND:
        def inverse_frequency(self, base):
            if (type(self) is not layer or str(self.dtype) not in _VLLM_NORM_DTYPES
                    or not _native_cuda_active(jt)):
                return original_inv_freq(self, base)
            # vLLM initializes its default CUDA RoPE table with FP32 power.
            # A double power rounded to float differs before sine and cosine.
            with jt.no_grad():
                # A text-only multimodal model constructs the discarded vision
                # tower under torch.device("meta"). Respect that context just
                # like the adjacent arange in vLLM's cache constructor.
                indices = module.torch.arange(0, self.rotary_dim, 2, dtype=module.torch.float)
                if not indices.is_cuda:
                    return original_inv_freq(self, base)
                exponent = indices / self.rotary_dim
                base_tensor = jt.array([base], dtype="float32")
                return jt.code(exponent.shape, jt.float32, [exponent, base_tensor],
                               cuda_src=_ROPE_INV_FREQ_SRC)

        set_attr(layer, "_compute_inv_freq", inverse_frequency)

    set_attr(layer, "forward_native", forward)
    set_attr(layer, "forward_cuda", forward)
    set_attr(layer, _PATCHED, True)
    return True


_ACL_SWIGLU_HDR = r"""
#include <aclnnop/aclnn_swi_glu.h>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"
"""

_ACL_SWIGLU_SRC = {
    "bfloat16": """
        int64_t M = in0->shape[0], D2 = in0->shape[1], D = out0->shape[1];
        int64_t sx[2] = {M, D2}, stx[2] = {D2, 1};
        int64_t sy[2] = {M, D}, sty[2] = {D, 1};
        aclTensor* tx = aclCreateTensor(sx, 2, ACL_BF16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
        aclTensor* ty = aclCreateTensor(sy, 2, ACL_BF16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
        uint64_t ws = 0; aclOpExecutor* ex = nullptr;
        auto st = aclnnSwiGluGetWorkspaceSize(tx, -1, ty, &ws, &ex);
        CHECK(st == ACL_SUCCESS) << "aclnnSwiGluGetWorkspaceSize failed: " << st;
        st = aclnnSwiGlu(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
        CHECK(st == ACL_SUCCESS) << "aclnnSwiGlu failed: " << st;
        aclDestroyTensor(tx); aclDestroyTensor(ty);
    """,
    "float16": """
        int64_t M = in0->shape[0], D2 = in0->shape[1], D = out0->shape[1];
        int64_t sx[2] = {M, D2}, stx[2] = {D2, 1};
        int64_t sy[2] = {M, D}, sty[2] = {D, 1};
        aclTensor* tx = aclCreateTensor(sx, 2, ACL_FLOAT16, stx, 0, ACL_FORMAT_ND, sx, 2, in0_p);
        aclTensor* ty = aclCreateTensor(sy, 2, ACL_FLOAT16, sty, 0, ACL_FORMAT_ND, sy, 2, out0_p);
        uint64_t ws = 0; aclOpExecutor* ex = nullptr;
        auto st = aclnnSwiGluGetWorkspaceSize(tx, -1, ty, &ws, &ex);
        CHECK(st == ACL_SUCCESS) << "aclnnSwiGluGetWorkspaceSize failed: " << st;
        st = aclnnSwiGlu(ws ? mallocWorkSpace(ws) : nullptr, ws, ex, acl_current_stream());
        CHECK(st == ACL_SUCCESS) << "aclnnSwiGlu failed: " << st;
        aclDestroyTensor(tx); aclDestroyTensor(ty);
    """,
}


def acl_swiglu(x):
    """Run CANN 8.5 native aclnnSwiGlu on ACL for BF16/FP16 tensors (~2.2x faster at M=16..2048)."""
    from .buffers import _acl_active
    import os as _os
    if (not _acl_active(jt)
            or _os.environ.get("JITTOR_VLLM_ACL_SWIGLU", "1") == "0"
            or not isinstance(x, jt.Var)
            or x.ndim < 2):
        return jt.nn.silu_and_mul(x)
    dt = str(x.dtype).removeprefix("torch.")
    src = _ACL_SWIGLU_SRC.get(dt)
    if src is None:
        return jt.nn.silu_and_mul(x)
    orig_shape = tuple(int(d) for d in x.shape)
    d2 = orig_shape[-1]
    if d2 <= 0 or (d2 & 1) != 0:
        return jt.nn.silu_and_mul(x)
    d = d2 // 2
    m = 1
    for dim in orig_shape[:-1]:
        m *= dim
    if m == 0:
        return jt.empty(orig_shape[:-1] + (d,), dtype=dt)
    x2d = x.reshape((m, d2)).contiguous()
    y2d = jt.code(
        (m, d), dt, [x2d],
        cuda_header=_ACL_SWIGLU_HDR, cuda_src=src, backend="acl",
    )
    return y2d if len(orig_shape) == 2 else y2d.reshape(orig_shape[:-1] + (d,))


def _silu_and_mul_forward_cuda(x):
    # vLLM's private CUDA operator writes an inference output without an
    # autograd formula. Keep its native forward's differentiable route intact.
    with jt.no_grad():
        return acl_swiglu(x)


def patch_activations(module):
    """Route the gated activation through jt.nn, and the rest to plain torch.

    Keep CUDA methods with a real private binding; route other unavailable
    activation kernels to their plain Torch expression. SiluAndMul uses the
    existing fused Jittor primitive once per decoder layer.
    """

    changed = False
    gated = getattr(module, "SiluAndMul", None)
    if gated is not None and not getattr(gated, _PATCHED, False):
        set_attr(gated, "forward_cuda", staticmethod(_silu_and_mul_forward_cuda))
        set_attr(gated, _PATCHED, True)
        changed = True
    new_gelu = getattr(module, 'NewGELU', None)
    packed_clamp = getattr(module, 'SiluAndMulWithClamp', None)

    swiglu_oai = getattr(module, 'SwigluOAIAndMul', None)
    for activation in vars(module).values():
        # Only the activations this module defines. Classes it merely imports
        # belong to their own module's patch, and taking their CUDA path away
        # from here disables fused paths that have nothing to do with
        # activations -- measurably, on the decode step.
        if (isinstance(activation, type)
                and getattr(activation, "__module__", None) == module.__name__
                # NewGELU now has a real private CUDA binding; preserve its
                # output-buffer and Native dtype-rounding path instead of the old
                # low-precision plain-Torch compatibility fallback.
                and activation is not new_gelu
                # Preserve the packed clamp binding's low-dtype rounding.
                and activation is not packed_clamp

                # This class shares the real interleaved MoE output binding.
                and activation is not swiglu_oai
                and hasattr(activation, "forward_native")
                and hasattr(activation, "forward_cuda")
                and not getattr(activation, _PATCHED, False)):
            set_attr(activation, "forward_cuda", activation.forward_native)
            set_attr(activation, _PATCHED, True)
            changed = True
    return changed


_FLOAT_DTYPES = ("float32", "torch.float32", "float16", "torch.float16",
                 "bfloat16", "torch.bfloat16")


def _is_float_dtype(dtype):
    return str(dtype) in _FLOAT_DTYPES


def _out_dtype(dtype):
    name = str(dtype)
    if "bfloat16" in name:
        return jt.bfloat16
    if "float16" in name:
        return jt.float16
    return jt.float32


_QK_ONE_SRC = """
__global__ static void qk_one(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float smem[];
    int D = in1_shape0;
    int H = in0_shape1 / D;
    int t = blockIdx.x / H;
    int h = blockIdx.x % H;
    int d = threadIdx.x;
    int base = h * D;
    float val = (float)@in0(t, base + d);
    float* red = smem + D;
    red[d] = val * val;
    __syncthreads();
    for (int step = D >> 1; step > 0; step >>= 1) {
        if (d < step) red[d] += red[d + step];
        __syncthreads();
    }
    float nv = val * rsqrtf(red[0] / D + __EPS__) * (float)@in1(d);
    smem[d] = nv;
    __syncthreads();
    int rotary = in2_shape1;
    int half = rotary >> 1;
    if (d < half) {
        float x1 = smem[d], x2 = smem[d + half];
        long p = (long)@in3(t);
        float c = (float)@in2(p, d), s = (float)@in2(p, half + d);
        @out0(t, base + d) = (out0_type)(x1 * c - x2 * s);
        @out0(t, base + d + half) = (out0_type)(x2 * c + x1 * s);
    } else if (d >= rotary) {
        @out0(t, base + d) = (out0_type)(nv);
    }
}
qk_one<<<in0_shape0 * (in0_shape1 / in1_shape0), in1_shape0, 2 * in1_shape0 * sizeof(float)>>>(@ARGS);
"""


def _qk_norm_rope(positions, query, key, q_weight, k_weight, cache,
                  head_dim, rotary_dim, is_neox, eps):
    """RMS-normalise each head of q and of k, then rotate, one pass each.

    The reference path runs two RMSNorm kernels plus the rotary module's
    gather-and-multiply chain; this kernel does each half in one launch.
    ``None`` means the caller should keep that reference path.
    """
    if os.environ.get("JITTOR_VLLM_QK_FUSED", "1") == "0":
        return None
    if not _native_cuda_active(jt):
        return None
    if not (is_neox and rotary_dim == head_dim and head_dim <= 256):
        return None
    if head_dim & (head_dim - 1):
        return None
    if not _is_float_dtype(query.dtype):
        return None
    source = _QK_ONE_SRC.replace("__EPS__", repr(float(eps)))
    rotated = []
    for packed, weight in ((query, q_weight), (key, k_weight)):
        rotated.append(jt.code(list(packed.shape), _out_dtype(query.dtype),
                               [packed, weight, cache, positions],
                               cuda_src=source))
    return rotated[0], rotated[1]


_QKV_SRC = """
__global__ static void qkv_fused(@ARGS_DEF) {
    @PRECALC
    extern __shared__ float smem[];
    const int D = __D__;
    const int HQ = __HQ__;
    const int HK = __HK__;
    const int ROT = __ROT__;
    int slots = HQ + 2 * HK;
    int t = blockIdx.x / slots;
    int h = blockIdx.x % slots;
    int d = threadIdx.x;
    bool is_q = h < HQ;
    bool is_k = h >= HQ && h < HQ + HK;
    int kh = is_k ? h - HQ : h - HQ - HK;
    int src = (is_q ? h : (is_k ? HQ + kh : HQ + HK + kh)) * D;
    float val = (float)@in0(t, src + d);
    if (h >= HQ + HK) {
        @out2(t, kh * D + d) = (out2_type)(val);
        return;
    }
    float* red = smem + D;
    #ifdef VLLM_VECTOR_WIDTH
    // Native Q/K RMSNorm assigns one aligned 16-byte vector to each lane.
    // Keep that accumulation order when folding the standalone op into RoPE.
    using Reduce = cub::BlockReduce<float, 1024>;
    __shared__ typename Reduce::TempStorage scratch;
    float part = 0.0f;
    if (d < D / VLLM_VECTOR_WIDTH) {
        #pragma unroll
        for (int i = 0; i < VLLM_VECTOR_WIDTH; ++i) {
            float v = float(@in0(t, src + VLLM_VECTOR_WIDTH * d + i));
            part = fmaf(v, v, part);
        }
    }
    float total = Reduce(scratch).Sum(part, D / VLLM_VECTOR_WIDTH);
    if (d == 0) red[0] = total;
    __syncthreads();
    #else
    red[d] = val * val;
    __syncthreads();
    for (int step = D >> 1; step > 0; step >>= 1) {
        if (d < step) red[d] += red[d + step];
        __syncthreads();
    }
    #endif
    float nv = val * rsqrtf(red[0] / D + __EPS__)
               * (is_q ? (float)@in1(d) : (float)@in2(d));
    // The reference path writes the normalised value in the model dtype and
    // the rotation reads it back; rounding here keeps the same low bits.
    nv = (float)(in0_type)(nv);
    smem[d] = nv;
    __syncthreads();
    int half = ROT >> 1;
    long p = (long)@in3(t);
    if (d < half) {
        float x1 = smem[d], x2 = smem[d + half];
        float c = (float)@in4(p, d), s = (float)@in4(p, half + d);
        #if VLLM_VECTOR_WIDTH == 4
        float left = fmaf(x1, c, -(x2 * s)), right = fmaf(x1, s, x2 * c);
        #else
        float left = x1 * c - x2 * s, right = x2 * c + x1 * s;
        #endif
        if (is_q) {
            @out0(t, h * D + d) = (out0_type)left;
            @out0(t, h * D + d + half) = (out0_type)right;
        } else {
            @out1(t, kh * D + d) = (out1_type)left;
            @out1(t, kh * D + d + half) = (out1_type)right;
        }
    } else if (d >= ROT) {
        if (is_q) @out0(t, h * D + d) = (out0_type)(nv);
        else @out1(t, kh * D + d) = (out1_type)(nv);
    }
}
qkv_fused<<<in0_shape0 * (__HQ__ + 2 * __HK__), __D__, 2 * __D__ * sizeof(float)>>>(@ARGS);
"""



_QKV_BF16_VEC_HEADER = "#include <cuda_bf16.h>\n"

_QKV_BF16_VEC_SRC = r"""
__global__ static void qkv_fused_bf16_vec(@ARGS_DEF) {
    @PRECALC
    constexpr int D = 128;
    constexpr int HQ = __HQ__;
    constexpr int HK = __HK__;
    constexpr int SLOTS = HQ + 2 * HK;
    // 128 threads = 8 half-warps of 16 threads. Each half-warp handles 1 full
    // 128-dim head via 16 coalesced uint4 (8 BF16) loads = 256 bytes.
    const int hw = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const unsigned mask16 = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
    const int64_t total_heads = (int64_t)in0_shape0 * SLOTS;
    const int64_t ghead = (int64_t)blockIdx.x * 8 + hw;
    if (ghead >= total_heads) return;

    const int tok = (int)(ghead / SLOTS);
    const int h = (int)(ghead - (int64_t)tok * SLOTS);
    const uint4* qkv_v = reinterpret_cast<const uint4*>(&@in0(tok, h * D));
    const uint4 raw = qkv_v[lane16];

    if (h >= HQ + HK) {
        const int vh = h - HQ - HK;
        reinterpret_cast<uint4*>(&@out2(tok, vh * D))[lane16] = raw;
        return;
    }

    const bool is_q = h < HQ;
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float vals[8];
    float part = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(p2[j]);
        vals[2 * j] = f.x;
        vals[2 * j + 1] = f.y;
        part = fmaf(f.x, f.x, part);
        part = fmaf(f.y, f.y, part);
    }
    part += __shfl_xor_sync(mask16, part, 8, 16);
    part += __shfl_xor_sync(mask16, part, 4, 16);
    part += __shfl_xor_sync(mask16, part, 2, 16);
    part += __shfl_xor_sync(mask16, part, 1, 16);
    const float inv = rsqrtf(part / 128.0f + __EPS__);

    const uint4 w_raw = reinterpret_cast<const uint4*>(
        is_q ? &@in1(0) : &@in2(0))[lane16];
    const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
    float nv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(wp2[j]);
        const __nv_bfloat162 r2 = __floats2bfloat162_rn(
            vals[2 * j] * inv * wf.x, vals[2 * j + 1] * inv * wf.y);
        const float2 rf = __bfloat1622float2(r2);
        nv[2 * j] = rf.x;
        nv[2 * j + 1] = rf.y;
    }

    // NeoX rotation: lane 0..7 holds [0..63], lane 8..15 holds [64..127].
    // Partner values exchange in 1 register shuffle with zero shared memory!
    const long pos = (long)@in3(tok);
    const int half_lane = lane16 & 7;
    const uint4 c_raw = reinterpret_cast<const uint4*>(&@in4(pos, 0))[half_lane];
    const uint4 s_raw = reinterpret_cast<const uint4*>(&@in4(pos, 64))[half_lane];
    const __nv_bfloat162* cp2 = reinterpret_cast<const __nv_bfloat162*>(&c_raw);
    const __nv_bfloat162* sp2 = reinterpret_cast<const __nv_bfloat162*>(&s_raw);

    uint4 out_raw;
    __nv_bfloat162* op2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    const bool is_left = lane16 < 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 cf = __bfloat1622float2(cp2[j]);
        const float2 sf = __bfloat1622float2(sp2[j]);
        const float x0 = nv[2 * j], x1 = nv[2 * j + 1];
        const float p0 = __shfl_xor_sync(mask16, x0, 8, 16);
        const float p1 = __shfl_xor_sync(mask16, x1, 8, 16);
        const float y0 = is_left ? (x0 * cf.x - p0 * sf.x) : (x0 * cf.x + p0 * sf.x);
        const float y1 = is_left ? (x1 * cf.y - p1 * sf.y) : (x1 * cf.y + p1 * sf.y);
        op2[j] = __floats2bfloat162_rn(y0, y1);
    }
    if (is_q) {
        reinterpret_cast<uint4*>(&@out0(tok, h * D))[lane16] = out_raw;
    } else {
        const int kh = h - HQ;
        reinterpret_cast<uint4*>(&@out1(tok, kh * D))[lane16] = out_raw;
    }
}
if (in0_shape0 > 0) qkv_fused_bf16_vec<<<(in0_shape0 * (__HQ__ + 2 * __HK__) + 7) / 8, 128>>>(@ARGS);
"""


def _qkv_norm_rope(qkv, q_weight, k_weight, positions, cache,
                   head_dim, q_heads, kv_heads, rotary_dim, is_neox, eps):
    """Split packed qkv and normalise/rotate q and k in one kernel."""
    if os.environ.get("JITTOR_VLLM_QKV_FUSED", "1") == "0":
        return None
    if not _native_cuda_active(jt):
        return None
    if not (is_neox and rotary_dim == head_dim and head_dim <= 256):
        return None
    if head_dim & (head_dim - 1):
        return None
    if not _is_float_dtype(qkv.dtype):
        return None
    tokens = int(qkv.shape[0])
    expected = (q_heads + 2 * kv_heads) * head_dim
    if int(qkv.shape[-1]) != expected:
        return None
    if (is_neox and tokens > 0 and head_dim == 128 and rotary_dim == 128
            and str(qkv.dtype).endswith("bfloat16")
            and str(q_weight.dtype).endswith("bfloat16")
            and str(k_weight.dtype).endswith("bfloat16")
            and str(cache.dtype).endswith("bfloat16")
            and os.environ.get("JITTOR_VLLM_VEC_QKV", "1") != "0"):
        def _align16(t):
            contig_fn = getattr(t, "is_contiguous", None)
            off_fn = getattr(t, "storage_offset", None)
            if contig_fn is not None and off_fn is not None:
                if not contig_fn() or (int(off_fn()) & 7) != 0:
                    return t.clone()
                return t
            if isinstance(t, jt.Var):
                torch_mod = sys.modules.get("torch")
                tensor_cls = getattr(torch_mod, "Tensor", None) if torch_mod is not None else None
                if isinstance(tensor_cls, type) and issubclass(tensor_cls, jt.Var):
                    if not tensor_cls.is_contiguous(t) or (int(tensor_cls.storage_offset(t)) & 7) != 0:
                        return t.clone()
                    return t
            return t.clone()
        qkv = _align16(qkv)
        q_weight = _align16(q_weight)
        k_weight = _align16(k_weight)
        cache = _align16(cache)
        source = (_QKV_BF16_VEC_SRC
                  .replace("__HQ__", str(q_heads))
                  .replace("__HK__", str(kv_heads))
                  .replace("__EPS__", repr(float(eps)) + "f"))
        return jt.code([(tokens, q_heads * head_dim),
                        (tokens, kv_heads * head_dim),
                        (tokens, kv_heads * head_dim)],
                       [_out_dtype(qkv.dtype)] * 3,
                       [qkv, q_weight, k_weight, positions, cache],
                       cuda_header=_QKV_BF16_VEC_HEADER, cuda_src=source)
    header = ""
    epsilon = repr(float(eps))
    if (HAS_KERNEL_FRONTEND and str(qkv.dtype) in _VLLM_NORM_DTYPES
            and head_dim % 8 == 0 and _native_cuda_active(jt)):
        width = 4 if str(qkv.dtype).endswith("float32") else 8
        if width == 4:
            epsilon += "f"
        header = f"#include <cub/block/block_reduce.cuh>\n#define VLLM_VECTOR_WIDTH {width}\n"
    source = (_QKV_SRC.replace("__D__", str(head_dim))
                     .replace("__HQ__", str(q_heads))
                     .replace("__HK__", str(kv_heads))
                     .replace("__ROT__", str(rotary_dim))
                     .replace("__EPS__", epsilon))
    return jt.code([(tokens, q_heads * head_dim),
                    (tokens, kv_heads * head_dim),
                    (tokens, kv_heads * head_dim)],
                   [_out_dtype(qkv.dtype)] * 3,
                   [qkv, q_weight, k_weight, positions, cache],
                   cuda_header=header, cuda_src=source)


def patch_qwen3_attention(module):
    """Group Qwen3's paired Q/K RMSNorm calls on accelerator inference."""

    layer = getattr(module, "Qwen3Attention", None)
    if layer is None or getattr(layer, _PATCHED, False):
        return False
    original = layer.forward
    invariant = os.environ.get("VLLM_BATCH_INVARIANT") == "1"
    static_cache_enabled = (
        os.environ.get("JITTOR_VLLM_QK_STATIC_CACHE", "1") != "0"
    )

    def forward(self, positions, hidden_states):
        # Qwen3-VL supplies three M-RoPE position channels.  The fused CUDA
        # path below indexes one scalar position per token; retain vLLM's
        # original attention path for this different position layout.
        if len(positions.shape) != 1 or (HAS_KERNEL_FRONTEND and invariant):
            return original(self, positions, hidden_states)
        state = (self.__dict__.get("_jittor_qk_static_state")
                 if static_cache_enabled else None)
        if state is None:
            q_weight = getattr(getattr(self, "q_norm", None), "weight", None)
            k_weight = getattr(getattr(self, "k_norm", None), "weight", None)
            values = hidden_states, q_weight, k_weight
            accelerator = _acl_active(jt) or _native_cuda_active(jt)
            if not (
                accelerator and jt.flags.use_cuda
                and getattr(jt.flags, "no_grad", 0)
                and all(isinstance(value, jt.Var) for value in values)
                and all(str(value.dtype) in (
                    "float16", "torch.float16",
                    "bfloat16", "torch.bfloat16",
                    "float32", "torch.float32") for value in values)
                and hasattr(self, "head_dim")
                and hasattr(self, "q_size")
                and hasattr(self, "kv_size")
            ):
                return original(self, positions, hidden_states)
            acl_active = _acl_active(jt)
            tp_size = max(
                1,
                int(getattr(self, "total_num_heads", self.num_heads))
                // int(self.num_heads),
            )
            state = (
                q_weight,
                k_weight,
                acl_active,
                tp_size,
                jt.nn.has_qk_rms_norm_rotary(),
            )
            if static_cache_enabled:
                self.__dict__["_jittor_qk_static_state"] = state
        else:
            # CUDA/no-grad are dynamic process state; keep these two cheap
            # guards even though the loaded parameters and model geometry are
            # fixed for the lifetime of a vLLM model runner.
            if not (jt.flags.use_cuda and getattr(jt.flags, "no_grad", 0)):
                return original(self, positions, hidden_states)
        q_weight, k_weight, acl_active, tp_size, grouped_available = state

        qkv, _ = self.qkv_proj(hidden_states)
        rope_cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)
        if rope_cache is None:
            rope_cache = self.rotary_emb.cos_sin_cache
        packed = _qkv_norm_rope(
            qkv, q_weight, k_weight, positions, rope_cache,
            self.head_dim, self.q_size // self.head_dim,
            self.kv_size // self.head_dim,
            self.rotary_emb.rotary_dim, self.rotary_emb.is_neox_style,
            self.q_norm.variance_epsilon)
        if packed is not None:
            q, k, v = packed
            return self.o_proj(self.attn(q, k, v))[0]
        q, k, v = qkv.split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1)
        if HAS_KERNEL_FRONTEND and str(qkv.dtype) in _VLLM_NORM_DTYPES and not acl_active:
            q = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim)).view(q.shape)
            k = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim)).view(k.shape)
            q, k = self.rotary_emb(positions, q, k)
            return self.o_proj(self.attn(q, k, v))[0]
        grouped = None
        # The CUDA kernel covers batched decode and prefill, but TP>2 batch
        # measurements regress from changed lazy-graph/collective scheduling;
        # keep that case on the split path.  ACL also retains its established
        # single-token contract until independently validated at larger sizes.
        single_token = True
        if tp_size > 2:
            single_token = int(positions.numel()) == 1
        if (
            grouped_available
            and (tp_size <= 2 or single_token)
        ):
            cache = (self.__dict__.get("_jittor_qk_rope_cache")
                     if static_cache_enabled else None)
            if cache is None:
                cache = self.rotary_emb._match_cos_sin_cache_dtype(q)
                if cache is None:
                    cache = self.rotary_emb.cos_sin_cache
                if static_cache_enabled:
                    self.__dict__["_jittor_qk_rope_cache"] = cache
            grouped = jt.nn.qk_rms_norm_rotary(
                positions,
                q,
                k,
                q_weight,
                k_weight,
                cache,
                self.head_dim,
                self.rotary_emb.rotary_dim,
                self.rotary_emb.is_neox_style,
                self.q_norm.variance_epsilon,
            )
        if grouped is not None:
            q, k = grouped
            output, _ = self.o_proj(self.attn(q, k, v))
            return output
        rope_cache = self.rotary_emb._match_cos_sin_cache_dtype(q)
        if rope_cache is None:
            rope_cache = self.rotary_emb.cos_sin_cache
        fused = _qk_norm_rope(
            positions, q, k, q_weight, k_weight, rope_cache,
            self.head_dim, self.rotary_emb.rotary_dim,
            self.rotary_emb.is_neox_style, self.q_norm.variance_epsilon)
        if fused is not None:
            q, k = fused
            return self.o_proj(self.attn(q, k, v))[0]
        q_shape, k_shape = q.shape, k.shape
        q = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
        k = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
        q, k = jt.nn.dual_rms_norm(
            q,
            k,
            q_weight,
            k_weight,
            self.q_norm.variance_epsilon,
        )
        q, k = q.view(q_shape), k.view(k_shape)
        q, k = self.rotary_emb(positions, q, k)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output

    set_attr(layer, "forward", forward)
    set_attr(layer, _PATCHED, True)

    return True


#: Module path -> the patch that runs once that module has defined its classes.
def _sampling_is_plain_greedy(sampler, idx_mapping_np, return_logprobs):
    """Every active request is greedy with default parameters.

    Then ``sample`` is an argmax: no penalty, bias, bad-word, min-p, top-k or
    top-p processing runs, and the Triton gumbel sampler would compute the
    argmax through a launch of its own. Only the host mirrors of the request
    state are read, so the check costs a few numpy compares.
    """
    if return_logprobs or idx_mapping_np.size == 0:
        return False
    states = sampler.sampling_states
    active = idx_mapping_np
    if sampler.needs_logits_processing[active].any():
        return False
    if not (states.temperature.np[active] == 0).all():
        return False
    return True


def patch_greedy_sampler(module):
    """Sample plain greedy decode with one argmax instead of the gumbel launch."""
    if os.environ.get("JITTOR_VLLM_GREEDY_SAMPLER", "1") == "0":
        return False
    cls = getattr(module, "Sampler", None)
    if cls is None or getattr(cls, _PATCHED, False):
        return False
    original = cls.sample

    def sample(self, logits, expanded_idx_mapping, idx_mapping,
               idx_mapping_np, pos, input_ids, expanded_local_pos,
               return_logprobs=False):
        if _sampling_is_plain_greedy(self, idx_mapping_np, return_logprobs):
            return logits.argmax(dim=-1).to(jt.int64), logits
        return original(self, logits, expanded_idx_mapping, idx_mapping,
                        idx_mapping_np, pos, input_ids, expanded_local_pos,
                        return_logprobs)

    set_attr(cls, "sample", sample)
    set_attr(cls, _PATCHED, True)
    return True


def patch_invariant_logprobs(module):
    """Honor vLLM's alternate log-softmax when the Torch shim runs the sampler."""
    cls = getattr(module, "Sampler", None)
    if (cls is None or os.environ.get("VLLM_BATCH_INVARIANT") != "1"
            or getattr(cls, "_jittor_invariant_logprobs", False)
            or not HAS_KERNEL_FRONTEND or not _native_cuda_active(jt)):
        return False
    from vllm.model_executor.determinism.batch_invariant import _log_softmax_kernel

    def compute_logprobs(logits):
        x = logits.float().contiguous()
        width = int(x.shape[-1])
        flat = x.reshape(-1, width)
        output = kernel_api.triton_call(
            _log_softmax_kernel, flat, kernel_api.TensorSpec(flat.shape, flat.dtype),
            width, width, width, grid=(int(flat.shape[0]),), BLOCK_SIZE=1024)
        return output.reshape(x.shape)

    set_attr(cls, "compute_logprobs", staticmethod(compute_logprobs))
    set_attr(cls, "_jittor_invariant_logprobs", True)
    return True


PATCHES = {
    "vllm.v1.sample.sampler": patch_invariant_logprobs,
    "vllm.model_executor.layers.layernorm": patch_rms_norm,
    "vllm.model_executor.layers.rotary_embedding.base": patch_rotary_embedding,
    "vllm.model_executor.layers.activation": patch_activations,
    "vllm.model_executor.models.qwen3": patch_qwen3_attention,
    "vllm.v1.worker.gpu.sample.sampler": patch_greedy_sampler,
}
