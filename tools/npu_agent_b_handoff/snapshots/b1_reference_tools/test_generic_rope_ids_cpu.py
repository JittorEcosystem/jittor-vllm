"""Validate exact no-key partial-RoPE IDs against upstream decorators."""
import ast
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import basic_batch as basic
import remaining_batch as scope

test_file = Path(__file__).resolve().parents[1] / 'upstream/vllm/tests/kernels/core/test_pos_encoding.py'
tree = ast.parse(test_file.read_text())
assignments = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
               for target in node.targets if isinstance(target, ast.Name)}
values = {name: ast.literal_eval(assignments[name]) for name in
          ('IS_NEOX_STYLE', 'USE_KEY', 'HEAD_SIZES', 'ROTARY_DIMS', 'NUM_HEADS', 'BATCH_SIZES', 'SEQ_LENS', 'SEEDS')}
assert values['IS_NEOX_STYLE'] == [True, False]
assert values['USE_KEY'] == [True, False]
assert values['HEAD_SIZES'] == [64, 80, 120, 256]
assert values['ROTARY_DIMS'] == [None, 32]
fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'test_rotary_embedding')
decorator_names = [ast.literal_eval(d.args[0]) for d in fn.decorator_list
                    if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == 'parametrize']
assert decorator_names[0] == 'is_neox_style' and decorator_names[-1] == 'use_key'
assert list(reversed(decorator_names))[:2] == ['use_key', 'device']
expected = []
for dtype_id in (0, 1):
    for head in (64, 80, 120):
        for seq in (11, 8192):
            expected.append(f'tests/kernels/core/test_pos_encoding.py::test_rotary_embedding[False-cuda:0-0-dtype{dtype_id}-32-{head}-17-{seq}-5-_get_flat_tensor_shape-True]')
assert tuple(expected) == basic.FALSE_KEY_ROPE_NODES
assert scope.NODES == (expected[0],)
assert len(set(scope.NODES)) == 1
assert all(basic.SPECS[n]['callspec']['use_key'] is False and
           basic.SPECS[n]['callspec']['is_neox_style'] is True and
           basic.SPECS[n]['callspec']['rotary_dim'] == 32 for n in scope.NODES)
assert basic.SPECS[scope.NODES[0]]['callspec']['dtype'] == 'torch.bfloat16'
assert basic.SPECS[scope.NODES[0]]['callspec']['head_size'] == 64
assert basic.SPECS[scope.NODES[0]]['callspec']['seq_len'] == 11
print('PASS: exact original IDs/decorator order; isolated BF16/head64/seq11 representative')
