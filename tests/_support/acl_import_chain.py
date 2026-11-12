"""CPU-only import-order fixture; never imports a native framework or SDK."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types


def run(root, order, failure):
    sys.path.insert(0, str(root))
    def module(name, **attrs):
        obj = types.ModuleType(name)
        obj.__dict__.update(attrs)
        sys.modules[name] = obj
        return obj
    jt = module("jittor", __path__=[])
    jt.compiler = types.SimpleNamespace(has_acl=True,
        build_config=types.SimpleNamespace(backend="acl"),
        core_build_is_current=lambda: failure != "stale_core")
    jt.core = types.SimpleNamespace(backend_device_count=lambda backend:
                                  0 if failure == "no_devices" else 1)
    jt.capability = types.SimpleNamespace(accelerator=lambda backend:
        types.SimpleNamespace(enabled=failure != "capability",
                              evidence={"build_backend": "acl"}))
    torch = module("torch")
    module("jittor.compat", __path__=[])
    module("jittor.compat.torch", namespace_owner=lambda value:
           jt if value is torch and failure != "owner" else None)
    os.environ.update(JITTOR_VLLM_PLATFORM="acl", JT_BACKEND="acl")
    if failure == "backend":
        os.environ["JT_BACKEND"] = "cuda"
    if failure == "inactive":
        os.environ.pop("JITTOR_VLLM_PLATFORM")
    with tempfile.TemporaryDirectory() as tmp:
        # r16's essential edge: vLLM package initialization asks for a
        # platform before the caller's acl_platform import has returned.
        package = Path(tmp)/"vllm"
        (package/"platforms").mkdir(parents=True)
        (package/"__init__.py").write_text(
            "from .platforms import current_platform\n"
            "PIN_MEMORY = current_platform.is_pin_memory_available()\n")
        (package/"platforms/interface.py").write_text(
            "class Platform:\n    pass\n"
            "class PlatformEnum:\n    OOT = object()\n")
        (package/"platforms/__init__.py").write_text('''
import importlib
from .interface import Platform
from jittor_vllm import register_acl_platform
errors = []
class CpuPlatform(Platform):
    device_type = "cpu"
    def is_pin_memory_available(self): return True
try:
    path = register_acl_platform()
except Exception as error:
    errors.append(type(error).__name__ + ": " + str(error))
    path = None
if path:
    name, attr = path.rsplit(".", 1)
    current_platform = getattr(importlib.import_module(name), attr)()
else:
    current_platform = CpuPlatform()
''')
        sys.path.insert(0, tmp)
        if order == "vllm_first":
            importlib.import_module("vllm")
        public = importlib.import_module("jittor_vllm.acl_platform")
        platforms = importlib.import_module("vllm.platforms")
        current = platforms.current_platform
        result = dict(exact_class=type(current) is public.AclPlatform,
            fields={key: getattr(current, key, None)
                    for key in ("device_type", "physical_backend", "dist_backend")},
            errors=platforms.errors)
        assert jt.__dict__.get("__file__") is None
        assert torch.__dict__.get("__file__") is None
        return result


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])))
