"""Pure-AST checks for static versus callspec-active RoPE comparisons."""
import ast
import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import basic_batch as basic

node=basic.FALSE_KEY_ROPE_NODES[0]
false_spec=basic.SPECS[node]
tree=ast.parse(false_spec['official'].read_text())
static,active=basic.validate_rope_comparison_sites(false_spec,tree)
assert static==[108,115] and active==[108]
assert active==false_spec['required_assertion_lines']
assert false_spec['callspec']['use_key'] is False
assert false_spec['none_input_args']=={'key':'key'} and false_spec['none_outputs']==(1,)

true_spec=basic.SPECS[basic.GENERIC_ROPE_NODES[0]]
true_tree=ast.parse(true_spec['official'].read_text())
static_true,active_true=basic.validate_rope_comparison_sites(true_spec,true_tree)
assert static_true==[108,115] and active_true==[108,115]
assert true_spec['callspec']['use_key'] is True

def rejected(spec,source_tree):
    try:basic.validate_rope_comparison_sites(spec,source_tree)
    except RuntimeError:return
    raise AssertionError('invalid static/callspec comparison contract accepted')

bad=copy.deepcopy(false_spec);bad['required_assertion_lines']=[108,115]
rejected(bad,tree)
bad=copy.deepcopy(false_spec);bad['callspec']=dict(bad['callspec'],use_key=True)
rejected(bad,tree)

# Mutate only the parsed AST copy; the pinned official file stays untouched.
def call_at(t,line):
    fn=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='test_rotary_embedding')
    return next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and n.lineno==line and ast.unparse(n.func)=='torch.testing.assert_close')
mutated=copy.deepcopy(tree); call_at(mutated,108).args[0]=ast.Name(id='out_key',ctx=ast.Load())
rejected(false_spec,mutated)
mutated=copy.deepcopy(tree); call_at(mutated,115).args[1]=ast.Name(id='ref_query',ctx=ast.Load())
rejected(false_spec,mutated)
mutated=copy.deepcopy(tree); fn=next(n for n in mutated.body if isinstance(n,ast.FunctionDef) and n.name=='test_rotary_embedding')
fn.body=[n for n in fn.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='use_key')]
rejected(false_spec,mutated)
mutated=copy.deepcopy(tree); branch=next(n for n in ast.walk(mutated) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='use_key');branch.test.id='key'
rejected(false_spec,mutated)
mutated=copy.deepcopy(tree); branch=next(n for n in ast.walk(mutated) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='use_key');branch.orelse[0].test=ast.Name(id='ref_key',ctx=ast.Load())
rejected(false_spec,mutated)
print('PASS: official static [108,115], None-key active [108], keyed active [108,115], seven negative contracts rejected')
