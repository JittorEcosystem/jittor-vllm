"""Static contracts for the optional Ascend Qwen fast paths.

These checks intentionally avoid importing Jittor or CANN.  Device numerical
coverage belongs to the NPU validation jobs, while these tests keep the unsafe
metadata and lifetime regressions visible in host CI.
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / "jittor_vllm" / name).read_text()


def test_gdn_cached_prefill_plan_validates_plan_slots():
    source = read("acl_qwen_gdn.py")
    assert "_check_gdn_prefill_slots(plan[1], conv_state, ssm_state)" in source
    assert "gdn_prefill_chunked_v2(" in source


def test_gdn_prefill_kernel_has_slot_upper_bound():
    source = read("acl_qwen_gdn.py")
    assert "static_cast<uint32_t>(slot) < num_slots" in source
    assert "acl_gdn_conv1d_prefill_v2_kernel" in source
    assert "_record_gdn_state_side_effect" in source


def test_decode_uses_bucketed_table_width():
    source = read("triton_attn.py")
    needle = "max_blocks = int(safe_table.shape[1])"
    assert source.count(needle) >= 2


def test_prefill_mask_has_long_context_buckets():
    source = read("triton_attn.py")
    assert "def _get_acl_causal_mask(size=2048)" in source
    assert "4096 if size <= 4096 else 8192" in source
    assert "max(sl_list or [tokens])" in source


def test_fp8_loader_drops_aliases_before_gc():
    source = read("acl_fp8.py")
    assert "del w_raw, scale_param" in source
    assert "jt.gc()" in source


def test_kv_fallback_clears_partial_pool():
    source = read("acl_platform.py")
    assert "kv_caches.clear()" in source
    assert "Do not enter the original allocator with partially allocated" in source


def test_gdn_replay_plan_includes_current_slot_signature():
    source = read("acl_qwen_gdn.py")
    assert "_jittor_acl_pf_plan_sig" in source
    assert "tuple(idx_list)" in source


def test_gdn_legacy_wrapper_abis_include_num_slots():
    source = read("acl_qwen_gdn.py")
    assert "using GdnConvPreFn" in source
    assert "using GdnChunkHFn" in source
    assert "TotalNC, num_slots, cores" in source


def test_gdn_replay_fields_are_captured_and_rebound():
    source = read("triton_attn.py")
    assert "_GDN_REPLAY_FIELDS" in source
    assert "prefill_state_indices" in source
    assert "prefill_query_start_loc" in source
    assert "prefill_has_initial_state" in source
    assert "for fname in _GDN_REPLAY_FIELDS" in source
