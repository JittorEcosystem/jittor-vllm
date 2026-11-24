"""Replace existing named Sequential children at the pinned LoRA boundary."""
from functools import wraps
import hashlib
import inspect

import jittor as jt
from jittor.compat.transaction import set_attr

_SOURCE = 'ff06b6c674567c1f3157f96986e0bda4e623cca6b37758b313b5d51c94802cff'
_MARKER = '_jittor_lora_named_replace'


def _native_cuda():
    cap = jt.capability.accelerator('cuda')
    return cap.enabled and cap.evidence.get('build_backend') == 'cuda'


def patch_replace(module):
    if getattr(module, _MARKER, False):
        return False
    original = module.replace_submodule
    if (tuple(inspect.signature(original).parameters) != ('model', 'module_name', 'new_module')
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != _SOURCE):
        raise RuntimeError('vLLM LoRA replacement source/signature changed')

    @wraps(original)
    def replace(model, module_name, new_module):
        if _native_cuda() and isinstance(new_module, module.nn.Module):
            parent_name, _, leaf = module_name.rpartition('.')
            parent = model.get_submodule(parent_name)
            if (isinstance(parent, module.nn.Sequential)
                    and leaf in dict(parent.named_children())):
                # Sequential owns its execution list. Its public registration
                # API updates both iteration and named-parameter traversal;
                # assigning a named Python attribute alone does not.
                parent.add_module(leaf, new_module)
                return new_module
        return original(model, module_name, new_module)

    set_attr(module, 'replace_submodule', replace)
    set_attr(module, _MARKER, True)
    return True


PATCHES = {'vllm.lora.utils': patch_replace}
