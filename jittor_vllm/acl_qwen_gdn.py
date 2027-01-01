"""Ascend 910B vLLM adapter for Qwen Gated DeltaNet (GDN) linear attention.

Delegates all AscendC decode and chunked WY MIX Cube prefill computation to
Jittor core (:mod:`jittor.kernels`).
"""
from __future__ import annotations

import jittor as jt
from ._guards import host_numpy
try:
    import jittor.kernels as jtk
except Exception:
    jtk = None
from jittor.compat.transaction import set_attr

from .buffers import _acl_active


def _record_gdn_state_side_effect(conv_state, ssm_state):
    """Make in-place GDN state writes visible to ACLGraph replay ordering."""
    from .triton_attn import _CAPTURED_SIDE_EFFECTS, _record_captured_side_effect
    if _CAPTURED_SIDE_EFFECTS is None:
        return None
    c0 = conv_state.reshape((-1,))[:1].float32().sum().int32()
    s0 = ssm_state.reshape((-1,))[:1].float32().sum().int32()
    tok = c0 + s0
    _record_captured_side_effect(tok)
    return tok


def _ensure_standalone_gdn_states(layer):
    """Ensure conv_state and ssm_state are standalone contiguous ACL Vars."""
    cached = getattr(layer, "_acl_standalone_states", None)
    kv = layer.kv_cache
    if cached is not None and cached[0] is kv:
        return cached[1], cached[2]
    conv_raw, ssm_raw = kv[0], kv[1]
    conv_ok = (
        isinstance(conv_raw, jt.Var)
        and conv_raw._storage_is_contiguous()
        and conv_raw.ndim == 3
        and int(conv_raw.shape[1]) == 3
    )
    ssm_ok = isinstance(ssm_raw, jt.Var) and ssm_raw._storage_is_contiguous() and ssm_raw.ndim == 4
    if not conv_ok:
        conv_raw = conv_raw.contiguous() if isinstance(conv_raw, jt.Var) else jt.array(conv_raw)
        jt.sync([conv_raw])
    if not ssm_ok:
        ssm_raw = ssm_raw.contiguous() if isinstance(ssm_raw, jt.Var) else jt.array(ssm_raw)
        jt.sync([ssm_raw])
    layer.kv_cache = (conv_raw, ssm_raw)
    layer._acl_standalone_states = (layer.kv_cache, conv_raw, ssm_raw)
    return conv_raw, ssm_raw


def _get_conv_w_4d(layer) -> jt.Var:
    w4 = getattr(layer, "_acl_conv_w_4d", None)
    if w4 is None:
        w = layer.conv1d.weight
        if w.ndim == 3:
            w = w.reshape((int(w.shape[0]), int(w.shape[2])))
        w4 = w.transpose(0, 1).bfloat16().contiguous().stop_grad()
        jt.sync([w4])
        layer._acl_conv_w_4d = w4
    return w4


def _get_gdn_params_acl(layer):
    p = getattr(layer, "_acl_gdn_params", None)
    if p is None:
        alog = layer.A_log.float32().contiguous().stop_grad()
        dtb = layer.dt_bias.bfloat16().contiguous().stop_grad()
        nw = layer.norm.weight.bfloat16().contiguous().stop_grad()
        eps = float(getattr(layer.norm, "eps", getattr(layer.norm, "variance_epsilon", 1e-6)))
        act = str(getattr(layer.norm, "activation", "silu")).lower()
        gate_sigmoid = 1 if act == "sigmoid" else 0
        jt.sync([alog, dtb, nw])
        p = (alog, dtb, nw, eps, gate_sigmoid)
        layer._acl_gdn_params = p
    return p


def patch_qwen_gdn_acl(module):
    """Route QwenGatedDeltaNetAttention on ACL to Jittor core GDN kernels."""
    if getattr(module, "_jittor_acl_qwen_gdn_patched", False):
        return False
    if not _acl_active(jt):
        return False
    if jtk is None or not all(
        callable(getattr(jtk, name, None))
        for name in ("acl_gdn_decode_fused", "acl_gdn_prefill_chunked", "acl_gdn_build_prefill_plan")
    ):
        return False
    cls = getattr(module, "QwenGatedDeltaNetAttention", None)
    if cls is None:
        return False

    from vllm.forward_context import get_forward_context
    orig_fwd_cuda = getattr(cls, "forward_cuda", None)
    orig_fwd_native = getattr(cls, "forward_native", None)

    def _fallback(self, hidden_states, reason):
        if orig_fwd_cuda is not None:
            return orig_fwd_cuda(self, hidden_states)
        if orig_fwd_native is not None:
            return orig_fwd_native(self, hidden_states)
        raise ValueError(reason)

    def acl_gdn_forward(self, hidden_states):
        if getattr(self, "gqa_interleaved_layout", False):
            return _fallback(
                self, hidden_states,
                "acl_gdn_forward requires non-interleaved QKVZ/BA layout (gqa_interleaved_layout=False)",
            )
        if (int(getattr(self, "head_k_dim", 128)) != 128
                or int(getattr(self, "head_v_dim", 128)) != 128):
            return _fallback(
                self, hidden_states,
                f"acl_gdn_forward requires head_k_dim==head_v_dim==128, got "
                f"({getattr(self, 'head_k_dim', None)}, {getattr(self, 'head_v_dim', None)})",
            )
        if (getattr(self, "in_proj_qkvz", None) is None
                or getattr(self, "in_proj_ba", None) is None):
            return _fallback(
                self, hidden_states,
                "acl_gdn_forward requires merged in_proj_qkvz and in_proj_ba projections",
            )

        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata = attn_metadata_raw.get(self.prefix) if isinstance(attn_metadata_raw, dict) else None

        if attn_metadata is not None:
            _nd = int(attn_metadata.num_decodes)
            _np = int(attn_metadata.num_prefills)
            _nsd = int(getattr(attn_metadata, "num_spec_decodes", 0) or 0)
            _nsdt = int(getattr(attn_metadata, "num_spec_decode_tokens", 0) or 0)
            if (_nsd > 0 or _nsdt > 0
                    or getattr(attn_metadata, "spec_state_indices_tensor", None) is not None
                    or getattr(attn_metadata, "spec_sequence_masks", None) is not None):
                return _fallback(
                    self, hidden_states,
                    f"acl_gdn_forward does not support speculative decode batches: "
                    f"num_spec_decodes={_nsd}, num_spec_decode_tokens={_nsdt}",
                )
            if int(getattr(attn_metadata, "num_decode_tokens", _nd)) != _nd:
                return _fallback(
                    self, hidden_states,
                    f"acl_gdn_forward does not support multi-token decode per request: "
                    f"num_decodes={_nd}, num_decode_tokens={int(attn_metadata.num_decode_tokens)}",
                )
            if _np == 0 and _nd == 0:
                return _fallback(
                    self, hidden_states,
                    "acl_gdn_forward requires at least one non-speculative prefill or decode request",
                )
            _nsi = getattr(attn_metadata, "non_spec_state_indices_tensor", None)
            _pfi = getattr(attn_metadata, "prefill_state_indices", None)
            if _nd > 0 and _nsi is None:
                return _fallback(
                    self, hidden_states,
                    "acl_gdn_forward requires non_spec_state_indices_tensor for decode batches",
                )
            if _np > 0 and _nsi is None and _pfi is None:
                return _fallback(
                    self, hidden_states,
                    "acl_gdn_forward requires state indices for prefill batches",
                )

        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)

        h_k = int(self.num_k_heads // self.tp_size)
        h_v = int(self.num_v_heads // self.tp_size)
        num_tokens = int(hidden_states.shape[0])

        if attn_metadata is None:
            core_out = jt.zeros((num_tokens, h_v * 128), dtype=hidden_states.dtype)
            out, _ = self.out_proj(core_out)
            return out

        conv_state, ssm_state = _ensure_standalone_gdn_states(self)
        conv_w_4d = _get_conv_w_4d(self)
        a_log, dt_bias, norm_w, eps, gate_sigmoid = _get_gdn_params_acl(self)

        if not mixed_qkvz._storage_is_contiguous():
            mixed_qkvz = mixed_qkvz.contiguous()
        if not ba._storage_is_contiguous():
            ba = ba.contiguous()

        num_prefills = int(attn_metadata.num_prefills)
        num_decodes = int(attn_metadata.num_decodes)
        num_actual = int(attn_metadata.num_actual_tokens)
        state_indices = attn_metadata.non_spec_state_indices_tensor

        # Case 1: Pure Decode (ACLGraph-capturable)
        if num_prefills == 0 and num_decodes > 0:
            n_si = int(state_indices.shape[0])
            if n_si == num_tokens:
                idx_dec = state_indices
                qkvz_d, ba_d = mixed_qkvz, ba
            else:
                n_d = min(num_decodes, n_si, num_tokens)
                idx_dec = state_indices[:n_d]
                qkvz_d = mixed_qkvz[:n_d].contiguous() if n_d < num_tokens else mixed_qkvz
                ba_d = ba[:n_d].contiguous() if n_d < num_tokens else ba
            if str(idx_dec.dtype).removeprefix("torch.") != "int32":
                idx_dec = idx_dec.int32()
            if not idx_dec._storage_is_contiguous():
                idx_dec = idx_dec.contiguous()
            core_out = jtk.acl_gdn_decode_fused(
                qkvz_d, ba_d, conv_state, conv_w_4d,
                a_log, dt_bias, norm_w, ssm_state, idx_dec,
                h_k, h_v, eps=eps, gate_sigmoid=gate_sigmoid,
            ).reshape((int(qkvz_d.shape[0]), h_v * 128))
            if int(core_out.shape[0]) < num_tokens:
                pad = jt.zeros((num_tokens - int(core_out.shape[0]), h_v * 128), dtype=core_out.dtype)
                core_out = jt.concat([core_out, pad], dim=0)
            out, _ = self.out_proj(core_out)
            return out

        qkvz_act = mixed_qkvz[:num_actual] if num_actual < num_tokens else mixed_qkvz
        ba_act = ba[:num_actual] if num_actual < num_tokens else ba

        def _get_pf_plan(is_mixed):
            qsl = attn_metadata.prefill_query_start_loc
            qsl_src = qsl if qsl is not None else attn_metadata.non_spec_query_start_loc
            pf_idx = attn_metadata.prefill_state_indices
            idx_src = pf_idx if pf_idx is not None else state_indices
            pf_init = attn_metadata.prefill_has_initial_state
            init_src = pf_init if pf_init is not None else attn_metadata.has_initial_state

            def _t_ver(t):
                if t is None:
                    return None
                vf = getattr(t, "_saved_storage_version", None)
                if callable(vf):
                    try:
                        return tuple(vf())
                    except Exception:
                        pass
                return getattr(t, "_version", None)

            _v_qsl = _t_ver(qsl_src)
            _v_idx = _t_ver(idx_src)
            _v_si = _t_ver(state_indices)
            _v_init = _t_ver(init_src)
            _vers_reliable = (
                (qsl_src is None or _v_qsl is not None)
                and (idx_src is None or _v_idx is not None)
                and (state_indices is None or _v_si is not None)
                and (init_src is None or _v_init is not None)
            )
            fast_key = (
                (
                    id(forward_context),
                    bool(is_mixed),
                    id(qsl_src), _v_qsl,
                    id(idx_src), _v_idx,
                    id(state_indices), _v_si,
                    id(init_src), _v_init,
                    int(num_prefills),
                    int(num_decodes),
                )
                if _vers_reliable
                else None
            )
            cached_plan = getattr(attn_metadata, "_jittor_acl_pf_plan", None)
            if (cached_plan is not None
                    and fast_key is not None
                    and getattr(attn_metadata, "_jittor_acl_pf_fast_key", None) == fast_key):
                seen = getattr(attn_metadata, "_jittor_acl_pf_seen_layers", None)
                if seen is not None and id(self) not in seen:
                    seen.add(id(self))
                    return cached_plan

            def _cpu_tagged(attr_name, tensor, min_len):
                tag = getattr(attn_metadata, attr_name, None)
                if not (isinstance(tag, tuple) and len(tag) == 3 and tag[0] == id(tensor) and len(tag[1]) >= min_len):
                    return None
                if tag[2] is None:
                    return None
                cur_ver = _t_ver(tensor)
                return tag[1] if (cur_ver is not None and tag[2] == cur_ver) else None

            cached_sig = getattr(attn_metadata, "_jittor_acl_pf_plan_sig", None)
            if qsl is not None:
                _c = _cpu_tagged("_jittor_acl_pf_qsl_cpu", qsl, num_prefills + 1)
                cu_list = (
                    list(_c[:num_prefills + 1])
                    if _c is not None
                    else [int(v) for v in host_numpy(qsl).reshape(-1).tolist()][:num_prefills + 1]
                )
            elif is_mixed:
                _c = _cpu_tagged("_jittor_acl_non_spec_qsl_cpu", attn_metadata.non_spec_query_start_loc, num_decodes + num_prefills + 1)
                full_cu = (
                    _c
                    if _c is not None
                    else [int(v) for v in host_numpy(attn_metadata.non_spec_query_start_loc).reshape(-1).tolist()]
                )
                base = full_cu[num_decodes]
                cu_list = [v - base for v in full_cu[num_decodes:num_decodes + num_prefills + 1]]
            else:
                _c = _cpu_tagged("_jittor_acl_non_spec_qsl_cpu", attn_metadata.non_spec_query_start_loc, num_prefills + 1)
                cu_list = (
                    list(_c[:num_prefills + 1])
                    if _c is not None
                    else [int(v) for v in host_numpy(attn_metadata.non_spec_query_start_loc).reshape(-1).tolist()][:num_prefills + 1]
                )

            if pf_idx is not None:
                _cp = _cpu_tagged("_jittor_acl_pf_si_cpu", pf_idx, num_prefills)
                idx_list = (
                    list(_cp[:num_prefills])
                    if _cp is not None
                    else [int(v) for v in host_numpy(pf_idx).reshape(-1).tolist()][:num_prefills]
                )
                if is_mixed:
                    _cd = _cpu_tagged("_jittor_acl_non_spec_si_cpu", state_indices, num_decodes)
                    dec_idx_list = (
                        list(_cd[:num_decodes])
                        if _cd is not None
                        else [int(v) for v in host_numpy(state_indices[:num_decodes]).reshape(-1).tolist()]
                    )
                else:
                    dec_idx_list = None
            elif is_mixed:
                _ca = _cpu_tagged("_jittor_acl_non_spec_si_cpu", state_indices, num_decodes + num_prefills)
                all_idx = (
                    list(_ca[:num_decodes + num_prefills])
                    if _ca is not None
                    else [int(v) for v in host_numpy(state_indices[:num_decodes + num_prefills]).reshape(-1).tolist()]
                )
                dec_idx_list = all_idx[:num_decodes]
                idx_list = all_idx[num_decodes:num_decodes + num_prefills]
            else:
                dec_idx_list = None
                _ca = _cpu_tagged("_jittor_acl_non_spec_si_cpu", state_indices, num_prefills)
                idx_list = (
                    list(_ca[:num_prefills])
                    if _ca is not None
                    else [int(v) for v in host_numpy(state_indices[:num_prefills]).reshape(-1).tolist()]
                )

            if pf_init is not None:
                _ci = _cpu_tagged("_jittor_acl_pf_init_cpu", pf_init, num_prefills)
                init_list = (
                    list(_ci[:num_prefills])
                    if _ci is not None
                    else [1 if bool(v) else 0 for v in host_numpy(pf_init).reshape(-1).tolist()][:num_prefills]
                )
            elif attn_metadata.has_initial_state is not None:
                _need = (num_decodes + num_prefills) if is_mixed else num_prefills
                _ci = _cpu_tagged("_jittor_acl_has_init_cpu", attn_metadata.has_initial_state, _need)
                full_init = (
                    _ci
                    if _ci is not None
                    else [1 if bool(v) else 0 for v in host_numpy(attn_metadata.has_initial_state).reshape(-1).tolist()]
                )
                init_list = full_init[num_decodes:num_decodes + num_prefills] if is_mixed else full_init[:num_prefills]
            else:
                init_list = [0] * num_prefills

            plan_sig = (
                bool(is_mixed),
                tuple(cu_list),
                tuple(idx_list),
                tuple(init_list),
                tuple(dec_idx_list) if dec_idx_list is not None else None,
            )
            if cached_plan is not None and cached_sig == plan_sig:
                attn_metadata._jittor_acl_pf_fast_key = fast_key
                attn_metadata._jittor_acl_pf_seen_layers = {id(self)}
                attn_metadata._jittor_acl_dec_idx_list = dec_idx_list
                return cached_plan

            plan = jtk.acl_gdn_build_prefill_plan(cu_list, idx_list, init_list)
            attn_metadata._jittor_acl_pf_plan = plan
            attn_metadata._jittor_acl_pf_plan_sig = plan_sig
            attn_metadata._jittor_acl_pf_fast_key = fast_key
            attn_metadata._jittor_acl_pf_seen_layers = {id(self)}
            attn_metadata._jittor_acl_dec_idx_list = dec_idx_list
            return plan

        # Case 2: Pure Prefill
        if num_prefills > 0 and num_decodes == 0:
            plan = _get_pf_plan(False)
            core_out = jtk.acl_gdn_prefill_chunked(
                qkvz_act.contiguous(), ba_act.contiguous(),
                conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
                None, None, None, h_k, h_v, eps=eps, plan=plan, gate_sigmoid=gate_sigmoid,
            ).reshape((num_actual, h_v * 128))
            if num_actual < num_tokens:
                core_out = jt.concat([core_out, jt.zeros((num_tokens - num_actual, h_v * 128), dtype=core_out.dtype)], dim=0)
            _record_gdn_state_side_effect(conv_state, ssm_state)
            out, _ = self.out_proj(core_out)
            return out

        # Case 3: Mixed Decode + Prefill
        n_dec_tok = int(attn_metadata.num_decode_tokens)
        idx_dec = state_indices[:num_decodes]
        if str(idx_dec.dtype).removeprefix("torch.") != "int32":
            idx_dec = idx_dec.int32()
        if not idx_dec._storage_is_contiguous():
            idx_dec = idx_dec.contiguous()
        plan = _get_pf_plan(True)
        _mixed_fn = getattr(jtk, "acl_gdn_mixed_forward", None)
        if callable(_mixed_fn) and n_dec_tok == num_decodes:
            dec_idx_list = getattr(attn_metadata, "_jittor_acl_dec_idx_list", None)
            core_out = _mixed_fn(
                qkvz_act.contiguous(), ba_act.contiguous(),
                conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
                n_dec_tok, idx_dec, None, None, None, h_k, h_v,
                eps=eps, plan=plan, gate_sigmoid=gate_sigmoid,
                decode_state_idx_list=dec_idx_list,
            ).reshape((num_actual, h_v * 128))
        else:
            dec_out = jtk.acl_gdn_decode_fused(
                qkvz_act[:n_dec_tok].contiguous(), ba_act[:n_dec_tok].contiguous(),
                conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state, idx_dec,
                h_k, h_v, eps=eps, gate_sigmoid=gate_sigmoid,
            ).reshape((n_dec_tok, h_v * 128))

            pf_out = jtk.acl_gdn_prefill_chunked(
                qkvz_act[n_dec_tok:].contiguous(), ba_act[n_dec_tok:].contiguous(),
                conv_state, conv_w_4d, a_log, dt_bias, norm_w, ssm_state,
                None, None, None, h_k, h_v, eps=eps, plan=plan, gate_sigmoid=gate_sigmoid,
            ).reshape((num_actual - n_dec_tok, h_v * 128))

            core_out = jt.concat([dec_out, pf_out], dim=0)
        if num_actual < num_tokens:
            core_out = jt.concat([core_out, jt.zeros((num_tokens - num_actual, h_v * 128), dtype=core_out.dtype)], dim=0)
        _record_gdn_state_side_effect(conv_state, ssm_state)
        out, _ = self.out_proj(core_out)
        return out

    set_attr(cls, "forward_cuda", acl_gdn_forward)
    set_attr(cls, "forward_native", acl_gdn_forward)
    set_attr(module, "_jittor_acl_qwen_gdn_patched", True)
    return True


PATCHES = {
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": patch_qwen_gdn_acl,
}
