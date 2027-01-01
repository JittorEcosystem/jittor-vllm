"""vLLM's compiled operator namespace, answered from Jittor's own kernels.

vLLM ships its kernels as a C extension and reaches them through
``torch.ops._C``. A source checkout running on this backend has no such
extension, but the layers still bind the operators by name while constructing
the model -- ``self.op = torch.ops._C.silu_and_mul`` -- so the namespace has to
be populated before a model is built, not merely when one runs.

The operators registered here are the ones an unquantised model reaches: a
gated activation, RMS normalisation with and without a residual, and rotary
embedding, and repetition penalties. They use public Jittor primitives; the
attention-state merge uses pinned vLLM Triton math with Native empty-state behavior.
These compute real values rather than placeholders. Capability probes answer
no; unsupported computation symbols remain importable for eager fusion matcher
discovery, but explicitly reject execution instead of fabricating a result.

Everything here is expressed against public Jittor APIs only, so this package
can move out of the repository as a plugin without following any private
detail with it.
"""

import os
import math

import jittor as jt

from ._guards import core_nn_op, dtype_name, native_cuda

from .hadacore import SCHEMA as _HADACORE_SCHEMA, transform as _hadacore_transform

from .vocab_embedding import SCHEMA as _VOCAB_SCHEMA, embedding as _vocab_embedding

from .int8_group_quant import SCHEMA as _INT8_GROUP_SCHEMA, quantize as _int8_group_quant

from .attention_merge import merge_attn_states as _merge_attn_states
from .dsa_prefill_topk import SCHEMA as _DSA_PREFILL_TOPK_SCHEMA, prefill as _dsa_prefill_topk
from .persistent_topk import SCHEMA as _PERSISTENT_TOPK_SCHEMA, persistent as _persistent_topk
from .dsa_decode_topk import SCHEMA as _DSA_TOPK_SCHEMA, decode as _dsa_decode_topk
from .kimi_decode import decode_concat_cache as _kimi_decode
from .kimi_context_concat import SCHEMA as _KIMI_CONTEXT_SCHEMA, concat as _kimi_context_concat
from .ds_mla_cache import FUSED_NAME as _DS_FUSED_NAME, FUSED_SCHEMA as _DS_FUSED_SCHEMA, fused_insert as _ds_fused_insert
from .ds_mla_cache import DECODE_NAME as _DS_DECODE_NAME, DECODE_SCHEMA as _DS_DECODE_SCHEMA, decode_insert as _ds_decode_insert
from .kimi_prefill import SCHEMA as _KIMI_PREFILL_SCHEMA, prefill as _kimi_prefill
from .packed_clamp import SCHEMA as _PACKED_CLAMP_SCHEMA, silu_and_mul_with_clamp as _packed_clamp

from .swiglu_oai import SCHEMA as _SWIGLU_OAI_SCHEMA, swigluoai_and_mul as _swigluoai_and_mul

# vLLM's own schema text, kept verbatim so the registered signature says the
# same thing the compiled extension would have said.
_OPERATORS = (
    (_DS_FUSED_NAME, _DS_FUSED_SCHEMA),
    (_DS_DECODE_NAME, _DS_DECODE_SCHEMA),
    ("hadacore_transform", _HADACORE_SCHEMA),
    ("vocab_parallel_embedding", _VOCAB_SCHEMA),
    ("top_k_per_row_prefill", _DSA_PREFILL_TOPK_SCHEMA),
    ("persistent_topk", _PERSISTENT_TOPK_SCHEMA),
    ("top_k_per_row_decode", _DSA_TOPK_SCHEMA),
    ("fused_kimi_k3_mla_kv_concat", _KIMI_CONTEXT_SCHEMA),
    ("fused_kimi_k3_mla_key_concat_kv_cache_insert", _KIMI_PREFILL_SCHEMA),
    ("per_token_group_quant_int8", _INT8_GROUP_SCHEMA),
    ("fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
     "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(Tensor ql_nope, Tensor q_pe, "
     "Tensor kv_c_normed, Tensor k_pe, Tensor! mqa_q, Tensor! k_cache, Tensor slot_mapping, "
     "int cache_block_size, Tensor? position_ids=None, Tensor? cos_sin_cache=None) -> ()"),
    ("silu_and_mul", "silu_and_mul(Tensor! out, Tensor input) -> ()"),
    ("silu_and_mul_with_clamp", _PACKED_CLAMP_SCHEMA),

    ("swigluoai_and_mul", _SWIGLU_OAI_SCHEMA),
    ("gelu_new", "gelu_new(Tensor! out, Tensor input) -> ()"),
    ("gelu_and_mul", "gelu_and_mul(Tensor! out, Tensor input) -> ()"),
    ("gelu_tanh_and_mul", "gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()"),
    ("rms_norm",
     "rms_norm(Tensor! out, Tensor input, Tensor? weight, float epsilon) -> ()"),
    ("fused_add_rms_norm",
     "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
     "float epsilon) -> ()"),
    ("rotary_embedding",
     "rotary_embedding(Tensor positions, Tensor! query, Tensor!? key, "
     "int head_size, Tensor cos_sin_cache, bool is_neox, "
     "int rope_dim_offset=0, bool inverse=False) -> ()"),
    ("get_cuda_view_from_cpu_tensor",
     "get_cuda_view_from_cpu_tensor(Tensor input) -> Tensor"),
    ("apply_repetition_penalties_",
     "apply_repetition_penalties_(Tensor! logits, Tensor prompt_mask, "
     "Tensor output_mask, Tensor repetition_penalties) -> ()"),
    ("weak_ref_tensor", "weak_ref_tensor(Tensor input) -> Tensor"),
    ("merge_attn_states",
     "merge_attn_states(Tensor! output, Tensor!? output_lse, Tensor prefix_output, "
     "Tensor prefix_lse, Tensor suffix_output, Tensor suffix_lse, "
     "int? prefill_tokens_with_context, Tensor? output_scale=None) -> ()"),
)

# Asked once at start-up, before any quantised path is chosen. Stubbing the
# extension as importable is what makes vLLM ask at all; answering no is what
# keeps it on the path the operators above implement.
_CAPABILITY_PROBES = (
    "cutlass_scaled_mm_supports_fp8",
    "cutlass_scaled_mm_supports_fp4",
    "cutlass_scaled_mm_supports_block_fp8",
    "cutlass_group_gemm_supported",
    "cutlass_sparse_scaled_mm_supported",
    "cutlass_blockwise_scaled_grouped_mm_supported",
    "cutlass_mla_supported",
)

_UNSUPPORTED_COMPUTE_OPS = (
    # Eager unquantized Qwen only imports these matcher symbols. FP8 execution
    # is intentionally unsupported; registration keeps the fusion pass
    # importable and its quantized path out of capability selection.
    "static_scaled_fp8_quant",
    "dynamic_scaled_fp8_quant",
    "dynamic_per_token_scaled_fp8_quant",
    "per_token_group_fp8_quant",
    "scaled_fp4_quant",
    "scaled_fp4_quant.out",
    "rms_norm_static_fp8_quant",
    "rms_norm_dynamic_per_token_quant",
    "rms_norm_per_block_quant",
    "fused_add_rms_norm_static_fp8_quant",
    "silu_and_mul_nvfp4_quant",
    "silu_and_mul_per_block_quant",
    "silu_and_mul_quant",
    "fused_qk_norm_rope",
    "cutlass_scaled_mm",
)


def _unsupported_compute(name):
    def reject(*args, **kwargs):
        raise NotImplementedError(
            "vLLM operator _C.%s is not implemented on the Jittor backend; "
            "the symbol is available for import only" % name)
    return reject


def _silu_and_mul(out, x):
    out.assign(jt.nn.silu_and_mul(x))


_GELU_NEW_CUDA_SRC = r"""
__global__ static void gelu_new_legacy_kernel(
        const in0_type* __restrict__ x,
        out0_type* __restrict__ y,
        int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (; idx < total; idx += stride) {
        const float xf = static_cast<float>(x[idx]);
        const float x2 = static_cast<float>(in0_type(xf * xf));
        const float x3 = static_cast<float>(in0_type(x2 * xf));
        const float c = static_cast<float>(in0_type(0.044715f * x3));
        const float s = static_cast<float>(in0_type(xf + c));
        const float inner = static_cast<float>(in0_type(0.79788456f * s));
        const float t = static_cast<float>(in0_type(tanhf(inner)));
        const float half_x = static_cast<float>(in0_type(0.5f * xf));
        const float one_plus_t = static_cast<float>(in0_type(1.0f + t));
        y[idx] = out0_type(half_x * one_plus_t);
    }
}
{
    const int64_t total = out0->num;
    if (total > 0) {
        const int threads = 256;
        const int64_t raw_blocks = (total + threads - 1) / threads;
        const unsigned blocks = static_cast<unsigned>(raw_blocks < 4096LL ? raw_blocks : 4096LL);
        gelu_new_legacy_kernel<<<blocks, threads>>>(in0_p, out0_p, total);
        CHECK(0 == cudaGetLastError());
    }
}
"""


def _gelu_new(out, x):
    """vLLM legacy NewGELU: preserve dtype rounding and original output."""
    if not native_cuda(jt) or any(not isinstance(t, jt.Var) or not t.is_cuda for t in (out, x)):
        raise NotImplementedError('vLLM gelu_new requires native CUDA tensors')
    dtype = dtype_name(x)
    if dtype not in ('float32', 'float16', 'bfloat16'):
        raise NotImplementedError('vLLM gelu_new supports FP32/FP16/BF16')
    if out.device != x.device or out.dtype != x.dtype or tuple(out.shape) != tuple(x.shape):
        raise ValueError('gelu_new output must match input device, dtype and shape')
    if not x.is_contiguous() or not out.is_contiguous():
        raise NotImplementedError('vLLM gelu_new requires contiguous input/output')
    # Legacy gelu_new rounds every low-precision intermediate to the input dtype
    # (matching vLLM activation_kernels.cu::gelu_new_kernel), whereas
    # jt.nn.gelu(..., approximate='tanh') accumulates FP16/BF16 in FP32.
    if dtype in ('float16', 'bfloat16'):
        shape = tuple(int(d) for d in x.shape)
        if not shape:
            result = jt.code(
                (1,),
                dtype,
                [x.reshape((1,))],
                cuda_src=_GELU_NEW_CUDA_SRC,
            ).reshape(())
        else:
            result = jt.code(
                shape,
                dtype,
                [x],
                cuda_src=_GELU_NEW_CUDA_SRC,
            )
        out.copy_(result)
        return
    out.copy_(jt.nn.gelu(x, approximate='tanh'))


def _cpu_gelu_quick(out, input):
    x = input
    if x.device.type != "cpu":
        raise ValueError("gelu_quick requires CPU tensors")
    if x.shape != out.shape or x.device != out.device or x.dtype != out.dtype:
        raise ValueError("gelu_quick output must match input device, dtype and shape")
    if not x.is_floating_point():
        raise ValueError("gelu_quick requires floating-point input")
    out.copy_(x * jt.sigmoid(1.702 * x))


def _gelu_and_mul(out, x):
    core_fn = core_nn_op("gelu_and_mul", jt)
    if core_fn is not None:
        out.assign(core_fn(x))
        return
    d = int(x.shape[-1]) // 2
    out.assign(jt.nn.gelu(x[..., :d]) * x[..., d:])


def _gelu_tanh_and_mul(out, x):
    core_fn = core_nn_op("gelu_and_mul", jt)
    if core_fn is not None:
        out.assign(core_fn(x, approximate="tanh"))
        return
    d = int(x.shape[-1]) // 2
    out.assign(jt.nn.gelu(x[..., :d], approximate="tanh") * x[..., d:])


def _rms_norm_value(x, weight, epsilon):
    if weight is None:
        import torch
        weight = torch.ones(int(x.shape[-1]), dtype=x.dtype, device=x.device)
    # The compiled vLLM operator multiplies the affine weight in FP32 before
    # its final low-precision cast. Preserve the existing one-weight path.
    from .buffers import _acl_active
    if _acl_active(jt):
        return jt.nn.rms_norm(x, weight, epsilon)
    if str(x.dtype) in ("float16", "bfloat16", "torch.float16", "torch.bfloat16"):
        normalized = jt.nn.rms_norm(x.cast("float32"), weight.cast("float32"), epsilon)
        return normalized.cast(x.dtype)
    return jt.nn.rms_norm(x, weight, epsilon)


def _rms_norm_cuda_supported(out, x, weight, epsilon):
    """Domain validated for the existing vLLM CUDA reduction, not generic RMS."""
    if (os.environ.get("VLLM_BATCH_INVARIANT") == "1"
            or not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool)
            or not math.isfinite(epsilon) or epsilon <= 0):
        return False
    if not native_cuda(jt):
        return False
    if not all(isinstance(t, jt.Var) and t.is_cuda for t in (out, x)):
        return False
    dtype = dtype_name(x)
    if (dtype not in ("float16", "bfloat16", "float32")
            or out.dtype != x.dtype or out.device != x.device
            or tuple(out.shape) != tuple(x.shape) or not 2 <= len(x.shape) <= 4
            or not x.numel() or not x.is_contiguous() or not out.is_contiguous()):
        return False
    size = int(x.shape[-1])
    if not 4096 < size <= 8192 or size % 8:
        return False
    rows = x.numel() // size
    vector = 4 if dtype == "float32" else 8
    threads = min(size // vector, 1024 if rows < 256 else 256)
    partial_tile = (rows < 256 and dtype in ("float16", "bfloat16")
                    and size in (5120, 7168))
    if threads not in (256, 1024) and not partial_tile:
        return False
    return weight is None or (
        isinstance(weight, jt.Var) and weight.is_cuda and weight.device == x.device
        and weight.dtype == x.dtype and tuple(weight.shape) == (size,)
        and weight.is_contiguous())


def _rms_norm(out, x, weight, epsilon):
    # vLLM's private operator selects weight[i] using the OUTERMOST input
    # dimension. It is not ordinary trailing-dimension broadcasting. Reusing
    # the one-weight primitive also retains the row-loop reduction/rounding.
    # This inference op has no autograd formula; copy_ preserves output aliases.
    with jt.no_grad():
        if _rms_norm_cuda_supported(out, x, weight, epsilon):
            from .cuda_rms_norm import cuda_rms_norm
            if weight is None:
                import torch
                weight = torch.ones(int(x.shape[-1]), dtype=x.dtype, device=x.device)
            # vLLM's compiled op is repeatable for fixed inputs. The general
            # Framework reduction can drift in the validated large-width cases.
            # Reuse our existing non-atomic CUDA kernel only in its checked
            # dense domain, and retain the established storage writeback.
            out.copy_(cuda_rms_norm(x, weight, epsilon))
        elif weight is not None and len(weight.shape) == 2:
            if (len(x.shape) < 2 or tuple(out.shape) != tuple(x.shape)
                    or int(weight.shape[0]) != int(x.shape[0])
                    or int(weight.shape[1]) != int(x.shape[-1])):
                raise RuntimeError("rms_norm batched weight must have shape "
                                   "(input.shape[0], input.shape[-1]) and "
                                   "output must match input")
            if int(x.shape[0]) == 0:
                return
            rows = [_rms_norm_value(x[i], weight[i], epsilon).unsqueeze(0)
                    for i in range(int(x.shape[0]))]
            out.copy_(jt.concat(rows, dim=0))
        else:
            out.copy_(_rms_norm_value(x, weight, epsilon))


def _unweighted_fused_add_cuda_supported(x, residual, epsilon):
    if (not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool)
            or not math.isfinite(epsilon) or epsilon <= 0):
        return False
    return (native_cuda(jt)
            and all(isinstance(t, jt.Var) and t.is_cuda for t in (x, residual))
            and dtype_name(x) in ('float16', 'bfloat16', 'float32')
            and residual.dtype == x.dtype and residual.device == x.device
            and len(x.shape) == 2 and int(x.shape[-1]) > 0 and x.numel() > 0
            and tuple(x.shape) == tuple(residual.shape)
            and x.is_contiguous() and residual.is_contiguous())


def _fused_add_rms_norm(x, residual, weight, epsilon):
    if weight is None and _unweighted_fused_add_cuda_supported(x, residual, epsilon):
        # The vLLM private ABI accepts no affine weight. The public primitive
        # requires a Tensor; a unit vector is its exact affine identity.
        import torch
        unit_weight = torch.ones(int(x.shape[-1]), dtype=x.dtype, device=x.device)
        with jt.no_grad():
            normalised, carried = jt.nn.fused_add_rms_norm(
                x, residual, unit_weight, epsilon)
            # Preserve the optional-weight ABI's caller-owned buffers/readers.
            x.copy_(normalised)
            residual.copy_(carried)
        return
    normalised, carried = jt.nn.fused_add_rms_norm(x, residual, weight, epsilon)
    # Both are written back in place: vLLM reads the normalised activations
    # from `input` and hands `residual` on to the next layer.
    x.copy_(normalised)
    residual.copy_(carried)


def _rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox,
                      rope_dim_offset=0, inverse=False):
    if rope_dim_offset or inverse:
        raise NotImplementedError(
            "rotary_embedding with rope_dim_offset/inverse is not implemented "
            "on this backend")
    rotated_query, rotated_key = jt.nn.rotary_embedding(
        positions, query, key, cos_sin_cache,
        head_size=head_size, is_neox=is_neox,
        rotary_dim=int(cos_sin_cache.shape[-1]))
    query.assign(rotated_query)
    if key is not None:
        key.assign(rotated_key)


def _get_cuda_view_from_cpu_tensor(x):
    """Stage host metadata on CUDA; Jittor has no zero-copy UVA Var."""
    return x.to_device(jt.current_device())


def _apply_repetition_penalties_(logits, prompt_mask, output_mask,
                                 repetition_penalties):
    """Apply vLLM's per-request repetition factor once per seen token."""
    if int(logits.shape[0]) == 0:
        return
    core_fn = core_nn_op("apply_repetition_penalty", jt)
    if core_fn is not None:
        seen = jt.logical_or(prompt_mask, output_mask)
        logits.assign(core_fn(logits, seen, repetition_penalties))
        return
    penalties = repetition_penalties.reshape((-1, 1))
    seen = jt.logical_or(prompt_mask, output_mask)
    # Match the compiled vLLM operator's division, not reciprocal-then-multiply.
    # Presence and frequency penalties remain the caller's responsibility.
    adjusted = jt.where(logits > 0, logits / penalties, logits * penalties)
    logits.assign(jt.where(seen, adjusted, logits))


def _weak_ref_tensor(tensor):
    """Experimental strong alias for vLLM V2 CUDA Graph output lifetimes.

    vLLM's C++ op returns a non-owning alias. Returning the same Jittor Var
    keeps storage alive longer, so this is safe for contents but may increase
    graph-pool memory. Do not enable outside a measured fixed-shape test.
    """
    if os.environ.get("JITTOR_VLLM_EXPERIMENTAL_STRONG_GRAPH_ALIAS") == "1":
        return tensor
    raise NotImplementedError(
        "vLLM V2 CUDA Graph needs weak_ref_tensor; Jittor's strong-alias "
        "experiment is opt-in because its lifetime differs")



_IMPLEMENTATIONS = {
    _DS_FUSED_NAME: _ds_fused_insert,
    _DS_DECODE_NAME: _ds_decode_insert,
    "hadacore_transform": _hadacore_transform,
    "vocab_parallel_embedding": _vocab_embedding,
    "top_k_per_row_prefill": _dsa_prefill_topk,
    "persistent_topk": _persistent_topk,
    "top_k_per_row_decode": _dsa_decode_topk,
    "fused_kimi_k3_mla_kv_concat": _kimi_context_concat,
    "fused_kimi_k3_mla_key_concat_kv_cache_insert": _kimi_prefill,
    "per_token_group_quant_int8": _int8_group_quant,
    "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert": _kimi_decode,
    "silu_and_mul": _silu_and_mul,
    "silu_and_mul_with_clamp": _packed_clamp,
    "swigluoai_and_mul": _swigluoai_and_mul,
    "gelu_new": _gelu_new,
    "gelu_and_mul": _gelu_and_mul,
    "gelu_tanh_and_mul": _gelu_tanh_and_mul,
    "rms_norm": _rms_norm,
    "fused_add_rms_norm": _fused_add_rms_norm,
    "rotary_embedding": _rotary_embedding,
    "get_cuda_view_from_cpu_tensor": _get_cuda_view_from_cpu_tensor,
    "apply_repetition_penalties_": _apply_repetition_penalties_,
    "weak_ref_tensor": _weak_ref_tensor,
    "merge_attn_states": _merge_attn_states,
}


def register(torch_module):
    """Populate ``torch.ops._C`` and return the operator names registered."""

    library = getattr(torch_module, "library", None)
    if library is None or not hasattr(library, "Library"):
        return ()
    from jittor.compat.transaction import current_runtime_hook, TransactionConflict
    hook = current_runtime_hook()
    table = getattr(getattr(torch_module, "ops", None), "__dict__", {}).get("_namespaces")
    namespace_before_creation = table.get("_C") if isinstance(table, dict) else None
    from .cpu_wheel import requested
    operators, implementations = _OPERATORS, _IMPLEMENTATIONS
    if requested():
        from . import cpu_attention, cpu_moe
        operators += cpu_attention.SCHEMAS + cpu_moe.SCHEMAS
        operators += (("gelu_quick", "gelu_quick(Tensor! out, Tensor input) -> ()"),)
        implementations = {
            **implementations, **cpu_attention.IMPLEMENTATIONS, **cpu_moe.IMPLEMENTATIONS,
            "gelu_quick": _cpu_gelu_quick,
        }
    def op_present(mapping, name):
        if name in mapping:
            return True
        if "." not in name:
            return False
        base, overload = name.split(".", 1)
        packet = mapping.get(base)
        if packet is None:
            return False
        overloads = getattr(packet, "_overloads", None)
        if isinstance(overloads, dict):
            return overload in overloads
        return hasattr(packet, overload)

    names = ([name for name, _ in operators]
             + list(_CAPABILITY_PROBES) + list(_UNSUPPORTED_COMPUTE_OPS))
    if hook is None and namespace_before_creation is not None:
        # Outside an install transaction there is no ledger to roll back, and
        # production registration always runs under one (``install`` is an
        # owned runtime hook). A hook-less call is therefore a repeat from a
        # test or from a caller that already armed the adapter: the native
        # operator library refuses to register the same slot twice, so report
        # the declared names instead of redefining them.
        owned = vars(namespace_before_creation).get("_ops", {})
        if all(op_present(owned, name) for name in names):
            return tuple(names)
    if hook is not None and namespace_before_creation is not None:
        existing = vars(namespace_before_creation).get("_ops", {})
        if any(op_present(existing, name) for name in names):
            raise TransactionConflict("vLLM cannot replace an existing _C operator")
    fragment = library.Library("_C", "FRAGMENT")
    owned_ops = None
    # The native compatibility Library records each registry slot itself.
    # Adding a second snapshot here would try to undo the same registration
    # twice. Other Library implementations retain the explicit fallback ledger.
    if hook is not None and getattr(fragment, "_transactional_registry", False) is not True:
        destroy = getattr(fragment, "_destroy", None)
        if callable(destroy):
            hook.record_undo(destroy)
        else:
            namespaces = vars(torch_module.ops).get("_namespaces")
            if not isinstance(namespaces, dict):
                raise RuntimeError("vLLM registration requires an owned operator registry or Library._destroy")
            previous_namespace = namespace_before_creation
            namespace = getattr(torch_module.ops, "_C")
            owned_ops = vars(namespace).get("_ops")
            if not isinstance(owned_ops, dict):
                raise RuntimeError("vLLM operator namespace has no reversible registry")
            if previous_namespace is None:
                def undo_namespace():
                    if namespaces.get("_C") is not namespace or owned_ops:
                        raise TransactionConflict("vLLM operator namespace changed externally")
                    del namespaces["_C"]
                hook.record_undo(undo_namespace)
            if any(op_present(owned_ops, name) for name in names):
                raise TransactionConflict("vLLM cannot replace an existing _C operator")

    recorded_snapshots = {}

    def record_operator(name):
        if owned_ops is None:
            return
        slot = name if name in owned_ops else (name.split(".", 1)[0] if "." in name else name)
        if slot not in owned_ops:
            return
        value = owned_ops[slot]
        attributes = dict(vars(value))
        mappings = {key: dict(item) for key, item in attributes.items() if isinstance(item, dict)}
        if slot in recorded_snapshots:
            recorded_snapshots[slot][:] = [value, attributes, mappings]
            return
        snapshot = [value, attributes, mappings]
        recorded_snapshots[slot] = snapshot
        def undo():
            expected_value, expected_attributes, expected_mappings = snapshot
            current = vars(expected_value)
            if owned_ops.get(slot) is not expected_value or current.keys() != expected_attributes.keys() \
                    or any(current[key] is not item for key, item in expected_attributes.items()) \
                    or any(current[key] != item for key, item in expected_mappings.items()):
                raise TransactionConflict("vLLM operator changed externally: " + slot)
            del owned_ops[slot]
        hook.record_undo(undo)

    def register_one(name, schema, implementation):
        try:
            fragment.define(schema)
            fragment.impl(name, implementation)
        finally:
            record_operator(name)
    registered = []
    for name, schema in operators:
        register_one(name, schema, implementations[name])
        registered.append(name)
    for probe in _CAPABILITY_PROBES:
        register_one(probe, "%s(int cuda_device_capability) -> bool" % probe,
                     lambda *args, **kwargs: False)
        registered.append(probe)
    for name in _UNSUPPORTED_COMPUTE_OPS:
        # No executable ABI is claimed for these import-only symbols. A
        # variadic declaration reaches the explicit refusal for every call.
        register_one(name, "%s(...) -> ()" % name, _unsupported_compute(name))
        registered.append(name)
    return tuple(registered)
