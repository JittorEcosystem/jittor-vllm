"""Actual CPU/frontend BlockTables; no opaque carriers or Triton stubs."""
import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBuffers,InputBatch
from jittor_vllm import trace_replay as profile

pytestmark=pytest.mark.runtime


def tensor(values,dtype=torch.int64):return torch.tensor(values,dtype=dtype,device='cpu')


def table(enabled=True):
    result=BlockTables([4],3,16,[4],torch.device('cpu'),[2],slot_mapping_enabled=[enabled])
    result.append_block_ids(0,([5,8],),True)
    result.append_block_ids(2,([3],),True)
    result.apply_staged_writes()
    return result


def test_original_append_expansion_gather_tails_and_padding():
    blocks=table();blocks.input_block_tables[0].fill_(99)
    result=blocks.gather_block_tables(tensor([2,0]),3)
    assert result[0].tolist()==[[6,7,99,99,99,99,99,99],[10,11,16,17,99,99,99,99],[0]*8]
    assert blocks.block_tables[0].gpu[0].tolist()==[10,11,16,17,0,0,0,0]
    assert blocks.num_blocks.gpu.tolist()==[[4,0,2]]


def test_exact_slot_layout_and_clear_entire_unused_capacity():
    blocks=table();blocks.slot_mappings.fill_(99)
    result=blocks.compute_slot_mappings(tensor([2,0]),tensor([0,2,5],torch.int32),tensor([1,2,0,3,5]),8)
    assert result.tolist()==[[13,14,20,23,33,-1,-1,-1]]
    assert blocks.slot_mappings.tolist()==[[13,14,20,23,33]+[-1]*11]


def test_pending_host_counts_and_rows_publish_together():
    blocks=table();old=blocks.num_blocks.gpu
    blocks.append_block_ids(2,([9],),False)
    assert old.tolist()==[[4,0,2]]
    blocks.apply_staged_writes()
    assert blocks.num_blocks.gpu.tolist()==[[4,0,4]]
    assert old.tolist()==[[4,0,2]]
    actual=blocks.compute_slot_mappings(tensor([2]),tensor([0,1],torch.int32),tensor([5]),1)
    assert actual.tolist()==[[37]]
    blocks.append_block_ids(2,([1],),True);blocks.apply_staged_writes()
    assert blocks.num_blocks.gpu.tolist()==[[4,0,2]]


def test_disabled_slot_mapping_preserves_padding_semantics():
    blocks=table(False)
    assert blocks.compute_slot_mappings(tensor([1]),tensor([0,2],torch.int32),tensor([999,1000]),4).tolist()==[[-1]*4]


def test_original_dummy_methods_execute_without_shortcuts():
    blocks=table();buffers=InputBuffers(3,16,torch.device('cpu'))
    dummy=InputBatch.make_dummy(2,5,buffers,max_query_len=3)
    assert dummy.query_start_loc.tolist()==[0,2,5]
    assert dummy.seq_lens.tolist()==[2,3]
    assert dummy.input_ids.tolist()==[0]*5
    assert blocks.get_dummy_block_tables(2)[0].tolist()==[[0]*8,[0]*8]
    assert blocks.get_dummy_slot_mappings(5).tolist()==[[-1]*5]
    assert blocks.slot_mappings.tolist()==[[-1]*16]


def test_external_output_requires_actual_pointer_and_retains_identity():
    blocks=table();out=torch.full((3,8),77,dtype=torch.int32,device='cpu');ptrs=tensor([out.data_ptr()],torch.uint64)
    actual=blocks.gather_block_tables(tensor([2]),2,out=(out,),out_ptrs=ptrs)
    assert actual[0].tolist()==[[6,7,77,77,77,77,77,77],[0]*8]
    assert out[2].tolist()==[77]*8
    with pytest.raises(ValueError,match='pointer'):blocks.gather_block_tables(tensor([0]),1,out=(out,),out_ptrs=tensor([0],torch.uint64))


@pytest.mark.parametrize('kind',['mapping','starts','positions','padding'])
def test_invalid_slot_inputs_fail_before_mutating_destination(kind):
    blocks=table();blocks.slot_mappings.fill_(93)
    mapping=tensor([0]);starts=tensor([0,1],torch.int32);positions=tensor([1]);padded=1
    if kind=='mapping':mapping=tensor([3])
    elif kind=='starts':starts=tensor([1,1],torch.int32)
    elif kind=='positions':positions=tensor([99])
    elif kind=='padding':padded=17
    with pytest.raises((IndexError,ValueError)):blocks.compute_slot_mappings(mapping,starts,positions,padded)
    assert blocks.slot_mappings.tolist()==[[93]*16]


def test_context_parallel_and_multiple_groups_remain_explicitly_unsupported():
    with pytest.raises(NotImplementedError):BlockTables([4],3,16,[4],torch.device('cpu'),[2],cp_size=2)
    with pytest.raises(NotImplementedError):BlockTables([4,4],3,16,[4,4],torch.device('cpu'),[2,2])
    with pytest.raises(ValueError):BlockTables([3],3,16,[4],torch.device('cpu'),[2])


def test_loaded_source_or_callable_replacement_is_refused(monkeypatch):
    from vllm.v1.worker.gpu import block_table as original
    from jittor_vllm import trace_block_table as api
    monkeypatch.setattr(original,api._MARKER,False)
    monkeypatch.setitem(profile.SOURCES,api.TARGET,'0'*64)
    with pytest.raises(RuntimeError,match='source SHA'):api.patch(original)


def test_exact_independent_native_torch_metadata_reference():
    from pathlib import Path
    import json
    expected=json.loads((Path(__file__).parent/'fixtures/trace_block_native.json').read_text())
    blocks=table();blocks.input_block_tables[0].fill_(99)
    assert blocks.gather_block_tables(tensor(expected['mapping']),3)[0].tolist()==expected['gather']
    result=blocks.compute_slot_mappings(tensor(expected['mapping']),tensor(expected['starts'],torch.int32),tensor(expected['positions']),16)
    assert result.tolist()==expected['slots']


def test_foreign_metadata_cannot_pass_with_forged_attributes():
    from jittor_vllm import trace_block_table as api
    class Foreign:
        device='cpu'
        def sync(self):raise AssertionError('Must reject before calling a foreign object')
    with pytest.raises(TypeError,match='actual frontend'):api.gather(table(),Foreign(),1)


def test_original_pointer_factory_requires_cast_but_typed_upload_does_not(monkeypatch):
    import ast
    from collections.abc import Iterable
    from importlib import metadata
    from pathlib import Path
    from jittor_vllm import trace_block_table as api
    source = Path(metadata.distribution('vllm').locate_file(api.TARGET.replace('.', '/') + '.py'))
    cls = next(node for node in ast.parse(source.read_bytes()).body
               if isinstance(node, ast.ClassDef) and node.name == 'BlockTables')
    function = next(node for node in cls.body
                    if isinstance(node, ast.FunctionDef) and node.name == '_make_ptr_tensor')
    namespace = dict(torch=torch, Iterable=Iterable)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    blocks = table()
    original_cast = torch.Tensor.cast
    casts = []
    def record(value, dtype):
        casts.append((str(value.dtype), str(dtype)))
        return original_cast(value, dtype)
    monkeypatch.setattr(torch.Tensor, 'cast', record)
    original = namespace['_make_ptr_tensor'](blocks, blocks.input_block_tables)
    original.sync()
    assert any('int64' in source and 'uint64' in target for source, target in casts)
    casts.clear()
    actual = blocks._make_ptr_tensor(iter(blocks.input_block_tables))
    assert actual.dtype == torch.uint64 and tuple(actual.shape) == (1,)
    np.testing.assert_array_equal(actual.numpy(), original.numpy())
    assert casts == []


def test_pointer_metadata_full_unsigned_domain_and_owned_lifetime():
    import gc
    from jittor_vllm import trace_block_table as api
    values = [0, 1, 2**32 + 1, 2**63 - 1, 2**63, 2**64 - 1]
    actual = api._pointer_metadata(iter(values), torch.device('cpu'))
    expected = np.asarray(values, dtype=np.uint64)
    values[:] = [3]
    gc.collect()
    assert actual.dtype == torch.uint64 and tuple(actual.shape) == (6,)
    np.testing.assert_array_equal(actual.numpy(), expected)
    empty = api._pointer_metadata([], torch.device('cpu'))
    assert empty.dtype == torch.uint64 and tuple(empty.shape) == (0,)


@pytest.mark.parametrize('value', [-1, 2**64, True, 1.5, '1'])
def test_pointer_metadata_invalid_addresses_are_refused(value):
    from jittor_vllm import trace_block_table as api
    with pytest.raises(ValueError, match='unsigned 64-bit'):
        api._pointer_metadata([value], torch.device('cpu'))


def test_layout_pointer_snapshots_track_reinitialization_and_staged_writes():
    blocks = table()
    held = blocks.input_block_table_ptrs
    old_values = held.numpy().copy()
    assert int(blocks.block_table_ptrs.numpy()[0]) == blocks.block_tables[0].gpu.data_ptr()
    assert int(held.numpy()[0]) == blocks.input_block_tables[0].data_ptr()
    blocks.append_block_ids(0, ([9],), True)
    blocks.apply_staged_writes()
    assert int(blocks.block_table_ptrs.numpy()[0]) == blocks.block_tables[0].gpu.data_ptr()
    blocks.input_block_tables = [torch.zeros_like(blocks.input_block_tables[0])]
    blocks.init_block_table_layout_tensors()
    assert int(blocks.input_block_table_ptrs.numpy()[0]) == blocks.input_block_tables[0].data_ptr()
    np.testing.assert_array_equal(held.numpy(), old_values)


def test_pointer_factory_rejects_foreign_operands_before_data_ptr():
    blocks = table()
    class Foreign:
        def data_ptr(self):
            pytest.fail('must validate the real tensor before reading its address')
    with pytest.raises(TypeError, match='actual frontend'):
        blocks._make_ptr_tensor([Foreign()])


@pytest.mark.parametrize('kernel',[2,3,32,64])
def test_slot_offsets_at_every_block_boundary_keep_exact_layout(kernel):
    blocks=BlockTables([kernel],1,8,[3],torch.device('cpu'),[kernel])
    physical=[3,1,7]
    blocks.append_block_ids(0,(physical,),True);blocks.apply_staged_writes()
    pos=[0,kernel-1,kernel,kernel+1,2*kernel-1,2*kernel,3*kernel-1]
    got=blocks.compute_slot_mappings(tensor([0]),tensor([0,len(pos)],torch.int32),tensor(pos),8)
    expected=[physical[p//kernel]*kernel+p%kernel for p in pos]+[-1]
    assert got.tolist()==[expected]
    assert blocks.slot_mappings.tolist()==[expected]
    assert str(got.device)=='cpu' and got.dtype==torch.int64


def test_slot_remainder_uses_validated_integer_quotient_without_mod():
    import ast,inspect
    from jittor_vllm.trace_block_table import slots
    tree=ast.parse(inspect.getsource(slots))
    assert not any(isinstance(n,ast.Mod) for n in ast.walk(tree))
    offset=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                and any(isinstance(x,ast.Name) and x.id=='offset' for x in n.targets))
    assert ast.unparse(offset)=='pos - block_index * kernel_size'
    # Include values beyond floating point's exact integer range.
    pos=tensor([0,31,32,33,2**53+1,2**63-1])
    for kernel_size in [3,32,63]:
        block_index=pos//kernel_size
        got=eval(compile(ast.Expression(offset),'<slot-offset>','eval'),
                 dict(pos=pos,block_index=block_index,kernel_size=kernel_size))
        assert got.tolist()==[int(p)%kernel_size for p in pos.tolist()]
