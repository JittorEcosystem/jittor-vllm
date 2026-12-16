"""Run the pinned assert_close body and verify its passive target boundary."""
import ast
import hashlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import basic_batch as basic

source = basic.SITE / 'jittor/compat/torch/installers/utilities.py'
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == basic.SOURCES[str(source)]
tree = ast.parse(raw)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'assert_close')
actual_line = next(n.lineno for n in ast.walk(fn) if isinstance(n, ast.Assign) and ast.unparse(n) == "actual = actual.numpy() if hasattr(actual, 'numpy') else actual")
expected_line = next(n.lineno for n in ast.walk(fn) if isinstance(n, ast.Assign) and ast.unparse(n) == "expected = expected.numpy() if hasattr(expected, 'numpy') else expected")
assert (actual_line, expected_line) == (538, 539)

def compiled_class_function(path, class_name, function_name):
    source_tree = ast.parse(path.read_text())
    cls = next(n for n in source_tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    module_code = compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), 'exec')
    cls_code = next(n for n in module_code.co_consts if isinstance(n, types.CodeType) and n.co_name == class_name)
    return next(n for n in cls_code.co_consts if isinstance(n, types.CodeType) and n.co_name == function_name)

base = basic.SITE / 'vllm/model_executor/layers/rotary_embedding/base.py'
common = basic.ROPE_COMMON
base_tree = ast.parse(base.read_text()); common_tree = ast.parse(common.read_text())
base_cls = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'RotaryEmbedding')
common_cls = next(n for n in common_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ApplyRotaryEmb')
assert next(n.lineno for n in base_cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_static') == 161
assert next(n.lineno for n in common_cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_static') == 146
assert compiled_class_function(base, 'RotaryEmbedding', 'forward_static').co_firstlineno == 160
assert compiled_class_function(common, 'ApplyRotaryEmb', 'forward_static').co_firstlineno == 145

events = []
class Array:
    shape = (5, 11, 64)
class Tensor:
    def __init__(self, role): self.role = role
    def numpy(self):
        events.append(self.role + '.numpy')
        return Array()
class Testing:
    @staticmethod
    def assert_allclose(actual, expected, **kwargs):
        assert type(actual) is Array and type(expected) is Array

np = types.ModuleType('numpy'); np.testing = Testing
sys.modules['numpy'] = np
module = ast.Module(body=[fn], type_ignores=[])
ast.fix_missing_locations(module)
namespace = {}
exec(compile(module, str(source), 'exec'), namespace)
assert_close = namespace['assert_close']
target = Tensor('target')
reference = Tensor('reference')
observed = []
def trace(frame, event, arg):
    if frame.f_code is not assert_close.__code__:
        return None
    if event == 'call':
        assert frame.f_locals['actual'] is target
        assert frame.f_locals['expected'] is reference
        observed.append('call_bound_target_and_reference')
        return trace
    if event == 'line' and frame.f_lineno == 539:
        assert events == ['target.numpy']
        assert type(frame.f_locals['actual']) is Array
        assert frame.f_locals['expected'] is reference
        observed.append(('actual_numpy_done_expected_pending', tuple(frame.f_locals['actual'].shape)))
    return trace

sys.settrace(trace)
try:
    assert_close(target, reference)
finally:
    sys.settrace(None)
assert events == ['target.numpy', 'reference.numpy']
assert observed == ['call_bound_target_and_reference', ('actual_numpy_done_expected_pending', (5, 11, 64))]
print('PASS: pinned assert_close call binds target/reference; line539 is after actual.numpy and before expected.numpy')
