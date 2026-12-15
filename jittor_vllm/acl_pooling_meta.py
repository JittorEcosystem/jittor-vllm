"""Source-qualified vLLM retirement via genuine public storage-free transfer.

For the matched-Meta pooling profile only, Module.to_empty(device="meta")
implements upstream's value-discarding retirement through the real _apply
protocol. No parameter is silently retained on its original storage.
"""
import ast
import inspect
import hashlib
from pathlib import Path
from . import acl_pooling_engine
from .acl_pooling import TARGET_MODULE, SOURCE_SHA256

_MARKER = "_jittor_pooling_meta_transfer"
FRAMEWORK_SHA256 = "d3d5b2f8fc6739fca7bf86e2293ba51b6d779ca3cbdccb7308b2f9d23c5d193a"


def transfer_code(source, filename):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Pooling retirement original source changed")
    tree = ast.parse(source, filename=filename)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "no_init_weights")
    if [ast.unparse(n) for n in fn.decorator_list] != ["contextmanager"]:
        raise RuntimeError("Pooling retirement context decorator changed")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "to"]
    if len(calls) != 2 or any(ast.unparse(n) != "submodule.to('meta')" for n in calls):
        raise RuntimeError("Pooling retirement transfer consumers changed")
    for call in calls:
        call.func.attr = "to_empty"
        call.args = []
        call.keywords = [ast.keyword(arg="device", value=ast.Constant(value="meta"))]
    return compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                   filename, "exec", dont_inherit=True)


def patch(module):
    if not acl_pooling_engine.selected() or getattr(module, _MARKER, False):
        return False
    from .acl_platform import _require_acl
    from .acl_single_rank import _verify_function
    from jittor.compat.transaction import set_attr
    import jittor as jt
    import torch
    from jittor.compat.torch import namespace_owner
    _require_acl()
    if namespace_owner(torch) is not jt:
        raise RuntimeError("Pooling Meta transfer requires the real owned frontend")
    path = Path(inspect.getfile(module)).resolve(strict=True)
    source = path.read_bytes()
    original = inspect.unwrap(module.no_init_weights)
    _verify_function(module, "no_init_weights", source, path, fn=original)
    provider = torch.nn.Module.to_empty
    provider_path = Path(inspect.getfile(provider)).resolve(strict=True)
    if hashlib.sha256(provider_path.read_bytes()).hexdigest() != FRAMEWORK_SHA256:
        raise RuntimeError("Pooling Meta transfer requires the matched Framework implementation")
    import sys
    owner = sys.modules.get(provider.__module__)
    if owner is None or vars(owner).get(provider.__name__) is not provider:
        raise RuntimeError("Pooling Meta transfer provider ownership changed")
    _verify_function(owner, provider.__name__, provider_path.read_bytes(), provider_path, fn=provider)
    namespace = dict(vars(module))
    exec(transfer_code(source, str(path)), namespace)
    set_attr(module, "no_init_weights", namespace["no_init_weights"])
    set_attr(module, _MARKER, True)
    return True


PATCHES = {TARGET_MODULE: patch}
