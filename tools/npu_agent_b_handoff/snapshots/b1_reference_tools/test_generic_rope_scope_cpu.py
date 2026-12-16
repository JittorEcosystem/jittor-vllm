"""Bounded CPU-only validation of exact no-key partial-RoPE declarations."""
import sys
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import basic_batch as basic
import remaining_batch as scope
import projector_packet as packet
import remaining_batch_controller as controller_template
from pooler_batch import COMPUTE_OPS

assert len(scope.NODES) == 1 and len(set(scope.NODES)) == 1
assert all(node in basic.SPECS and node in basic.PARAMS for node in scope.NODES)
assert all(basic.SPECS[node]['sites'] == [175] for node in scope.NODES)
assert all(basic.SPECS[node]['implementation'] == basic.ROPE_COMMON for node in scope.NODES)
assert all(basic.SPECS[node]['compute_ops'] == ('fused_op',) for node in scope.NODES)
for node in scope.NODES:
    spec = basic.SPECS[node]; args = spec['callspec']
    head, seq = args['head_size'], args['seq_len']
    rotary = args['rotary_dim']
    assert args['dtype'] in ('torch.float32','torch.bfloat16')
    assert spec['roles']['input'] == [5, seq, head]
    assert spec['roles']['positions'] == [5, seq]
    assert spec['roles']['cache'] == [8192, rotary]
    assert spec['roles']['output0'] == [5, seq, head]
    assert 'key' not in spec['roles'] and 'output1' not in spec['roles']
    assert spec['none_input_args'] == {'key':'key'} and spec['none_outputs'] == (1,)
    assert spec['role_dtypes']['input'] == args['dtype']
    assert spec['required_assertion_lines'] == [108]
    assert args['use_key'] is False and args['is_neox_style'] is True and rotary == 32
assert sum(basic.SPECS[n]['callspec']['seq_len'] == 11 for n in scope.NODES) == 1
assert sum(basic.SPECS[n]['callspec']['seq_len'] == 8192 for n in scope.NODES) == 0
assert sum(basic.SPECS[n]['callspec']['dtype'] == 'torch.float32' for n in scope.NODES) == 0
assert len(basic.GENERIC_ROPE_NODES) == 12
assert all(basic.SPECS[n]['callspec']['use_key'] is True and
           'key' in basic.SPECS[n]['roles'] and 'output1' in basic.SPECS[n]['roles'] and
           basic.SPECS[n]['required_assertion_lines'] == [108,115]
           for n in basic.GENERIC_ROPE_NODES)
assert not any(name in sys.modules for name in ('jittor', 'torch', 'vllm', 'jittor_core'))

# Exact no-key contract is accepted only when all four original values are None.
node = scope.NODES[0]
spec = basic.SPECS[node]
source = basic.SITE / 'jittor/compat/torch/installers/utilities.py'
none_evidence = dict(
    assert_close_source=dict(path=str(source), sha256=basic.SOURCES[str(source)], line=535),
    assert_close_calls={'108':dict(calls=1, returns=1, same_original_values=True)},
    rope_none_contract={'reference_key':None,'reference_ref_key':None,
                        'target_key':None,'target_out_key':None},
    official_returns=1, early_boundary={'line':539,'source':basic.witness_boundary(spec)}, observed_assertion_lines=[108],
    target_static=dict(calls=1,returns=1,source=str(basic.ROPE_BASE),line=161,
        target_route=dict(source=str(spec['official']),line=106),key_none=True,output_key_none=True,
        same_original_assertion_actual=True,assert_actual_tensor_captured=True,query_rot_is_helper_result=True,
        math_helper=dict(calls=1,returns=1,source=str(basic.ROPE_COMMON),math_site_line=175,
            operation='fused_op',same_original_query_rot=True),
        actual_numpy_boundary=dict(line=539,actual_local='out_query',expected_local='ref_query',
            actual_tensor_captured_at_call=True,actual_is_numpy_array=True,actual_numpy_shape=[5,11,64],
            expected_is_original_reference=True)))
basic.validate_rope_comparisons(none_evidence, node)
fake_query = object()
assert basic.original_output_locals(SimpleNamespace(f_locals={'out_query':fake_query,'out_key':None}),
                                    basic.SPECS[node], (fake_query,None))
assert not basic.original_output_locals(SimpleNamespace(f_locals={'out_query':fake_query,'out_key':fake_query}),
                                        basic.SPECS[node], (fake_query,None))
for field in none_evidence['rope_none_contract']:
    wrong = dict(none_evidence, rope_none_contract=dict(none_evidence['rope_none_contract']))
    wrong['rope_none_contract'][field] = object()
    try: basic.validate_rope_comparisons(wrong, node)
    except RuntimeError: pass
    else: raise AssertionError('non-None key/ref/output was accepted: '+field)

# A missing fresh target event cannot produce a query witness.
def history(rows):
    return ('[Recent launch candidates] backend=acl device=0 stream=0\n'
    ' counters overwritten=0 unavailable_threads=0 unrecorded_origin_captures=0\n' +
            ''.join(f'  seq={seq} stream=0 op=fused_op id=1 python={site}\n' for seq,site in rows))
before = history([(1, '/prior.py:1')])
positive = history([(1, '/prior.py:1'),(2, str(spec['implementation'])+':175')])
assert basic.selected_events(node, before, positive)
for bad in (history([(2, str(spec['implementation'])+':179')]), history([(2, str(basic.ROPE_LAYERS)+':75')]),
            history([(2, str(spec['implementation'])+':175')]).replace('op=fused_op','op=clone')):
    try: basic.selected_events(node, before, bad)
    except RuntimeError: pass
    else: raise AssertionError('witness accepted without exact fresh target arithmetic event')

config = dict(run_id='cpu-scope', batch_device_timeout_seconds=360, nodes=[{'node': n} for n in scope.NODES])
valid = dict(execution_authorized=True, once=True, run_id='cpu-scope', manifest_sha256='a'*64,
    physical_devices=[3], agent_a_release_ack=True, shared_hccl_conflict_cleared=True,
    core_load_attempts=1, core_build_attempts=0, batch_worker_attempts=1, official_nodes=list(scope.NODES),
    official_test_max_calls_per_node=1, batch_device_timeout_seconds=360, count_worker_attempts=0,
    sampler_worker_attempts=0, pooler_worker_attempts=1, models=0, attention=0, hccl_world=0, retries=0,
    stop_policy='CONTINUE_ISOLATED_NODE_FAILURE_AFTER_SAFE_CLOSEOUT', continue_on_isolated_node_failure=True,
    management_queries_max=1)
packet.validate_grant(config, 'a'*64, valid)
controller_template.validate_grant(config, 'a'*64, valid)
for mutate in (lambda g: g.update(batch_worker_attempts=11), lambda g: g.update(physical_devices=[2]),
               lambda g: g.update(manifest_sha256='b'*64)):
    bad = dict(valid); mutate(bad)
    for validator in (packet.validate_grant, controller_template.validate_grant):
        try: validator(config, 'a'*64, bad)
        except AssertionError: pass
        else: raise AssertionError('invalid grant was accepted')
print('PASS: exact one-node source175 arithmetic scope, original None-key shapes, ACL source and grant checks')
