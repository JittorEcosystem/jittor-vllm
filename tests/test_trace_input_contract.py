"""Source and opt-in routing; no frontend or device execution."""
import ast
from importlib import metadata
from pathlib import Path

from jittor_vllm import trace_input as api, trace_replay


def test_all_original_kernel_submitters_have_exact_public_signatures():
    path=Path(metadata.distribution('vllm').locate_file('vllm/v1/worker/gpu/input_batch.py'))
    import hashlib,inspect
    source=path.read_bytes()
    assert hashlib.sha256(source).hexdigest()==trace_replay.SOURCES[api.TARGET]
    originals={x.name:x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef)}
    names=('prepare_prefill_inputs','prepare_pos_seq_lens','expand_idx_mapping',
           'combine_sampled_and_draft_tokens','post_update','post_update_num_computed_tokens')
    for name in names:
        expected=[x.arg for x in originals[name].args.args]
        signature=inspect.signature(getattr(api,name))
        assert list(signature.parameters)==expected
    assert trace_replay.PATCHES[api.TARGET] is trace_replay.patch_inputs


def test_absent_flag_does_not_import_frontend_or_patch_foreign_objects(monkeypatch):
    monkeypatch.delenv(trace_replay.FLAG,raising=False)
    assert api.patch(object()) is False


def test_cuda_selection_does_not_enter_the_cpu_acl_input_profile(monkeypatch):
    monkeypatch.setenv(trace_replay.FLAG,'1')
    monkeypatch.setenv('JT_BACKEND','cuda')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM','cuda')
    assert api.patch(object()) is False


def test_cpu_gemm_does_not_patch_acl_or_unselected_paths(monkeypatch):
    from jittor_vllm.trace_runner import patch_cpu_linear
    monkeypatch.setenv(trace_replay.FLAG,'1')
    monkeypatch.setenv('JT_BACKEND','acl')
    monkeypatch.setenv('JITTOR_VLLM_PLATFORM','acl')
    assert patch_cpu_linear(object()) is False
    monkeypatch.delenv(trace_replay.FLAG)
    assert patch_cpu_linear(object()) is False


def test_block_helper_keyword_signatures_match_original_v2_runner_calls():
    from jittor_vllm import trace_block_table
    import inspect
    source=Path(metadata.distribution('vllm').locate_file('vllm/v1/worker/gpu/block_table.py')).read_bytes()
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef)and n.name=='BlockTables')
    for name,fn in(('gather_block_tables',trace_block_table.gather),('compute_slot_mappings',trace_block_table.slots)):
        original=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name==name)
        assert list(inspect.signature(fn).parameters)==[a.arg for a in original.args.args]
