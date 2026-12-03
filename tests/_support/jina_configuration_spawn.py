"""Real cached HF configuration + cloudpickle/spawn source regression probe.

No model, adapter activation, Jittor import, or device execution is needed.
"""
import argparse
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sys


def native_host_guard():
    import importlib.util
    source = Path(importlib.util.find_spec("torch").origin)
    assert "jittor" not in source.read_text().lower(), source
    def audit(event, args):
        if event == "import" and (args[0] == "jittor" or
                args[0].startswith(("jittor.", "jittor_core", "torch_npu"))):
            raise AssertionError("Native Host probe refuses " + args[0])
        if event == "ctypes.dlopen" and args[0] and any(
                part in Path(str(args[0])).name.lower()
                for part in ("ascend", "libacl", "jittor")):
            raise AssertionError("Native Host probe refuses " + str(args[0]))
    sys.addaudithook(audit)


def worker(payload, adapter_root, output):
    native_host_guard()
    import cloudpickle
    sys.path.insert(0, adapter_root)
    from jittor_vllm import acl_jina as api
    config = cloudpickle.loads(payload)
    cls = type(config)
    source = Path(inspect.getfile(cls.__init__)).resolve(strict=True)
    result = {"class": cls.__module__ + "." + cls.__name__,
              "module_present": cls.__module__ in sys.modules,
              "method_source": str(source),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    try:
        inspect.getfile(cls)
    except TypeError as error:
        result["old_inspect_error"] = str(error)
    else:
        raise AssertionError("The original cross-process failure was not reproduced")
    if hasattr(api, "verify_configuration_class"):
        api.verify_configuration_class(config)
        result["verification"] = "PASS"
        original = cls.__init__.__code__
        negatives = {}
        try:
            cls.__init__.__code__ = original.replace(co_name="changed_initializer")
            try:
                api.verify_configuration_class(config)
            except RuntimeError as error:
                negatives["changed_live_code"] = str(error)
            else:
                raise AssertionError("Changed live code admitted")
        finally:
            cls.__init__.__code__ = original
        original_initializer = cls.__init__
        try:
            del cls.__init__
            try:
                api.verify_configuration_class(config)
            except RuntimeError as error:
                negatives["inherited_initializer"] = str(error)
            else:
                raise AssertionError("Inherited initializer admitted")
        finally:
            cls.__init__ = original_initializer
        changed = Path(output).with_suffix(".changed.py")
        changed.write_bytes(source.read_bytes() + b"\n# changed source\n")
        try:
            cls.__init__.__code__ = original.replace(co_filename=str(changed))
            try:
                api.verify_configuration_class(config)
            except RuntimeError as error:
                negatives["changed_source"] = str(error)
            else:
                raise AssertionError("Changed source admitted")
        finally:
            cls.__init__.__code__ = original
        original_name = cls.__name__
        try:
            cls.__name__ = "ForeignConfig"
            try:
                api.verify_configuration_class(config)
            except RuntimeError as error:
                negatives["changed_class_identity"] = str(error)
            else:
                raise AssertionError("Changed class identity admitted")
        finally:
            cls.__name__ = original_name
        original_module = cls.__module__
        try:
            cls.__module__ = "foreign.configuration_xlm_roberta"
            try:
                api.verify_configuration_class(config)
            except RuntimeError as error:
                negatives["changed_module_identity"] = str(error)
            else:
                raise AssertionError("Changed module identity admitted")
        finally:
            cls.__module__ = original_module
        result["negatives"] = negatives
    else:
        result["verification"] = "NOT_AVAILABLE_ON_BASELINE"
    forbidden = [name for name in sys.modules if name == "jittor" or
                 name.startswith(("jittor.", "jittor_core", "torch_npu"))]
    assert not forbidden, forbidden
    result["forbidden_imports"] = forbidden
    result["pid"] = os.getpid()
    result["proc_maps"] = Path("/proc/self/maps").read_text().splitlines()
    Path(output).write_text(json.dumps(result, indent=2) + "\n")


def main():
    import faulthandler
    faulthandler.dump_traceback_later(60, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-root", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    native_host_guard()
    print("loading real cloudpickle/transformers", flush=True)
    import cloudpickle
    from transformers import AutoConfig
    print("loading original cached AutoConfig", flush=True)
    sys.path.insert(0, args.adapter_root)
    from jittor_vllm import acl_jina as api
    config = AutoConfig.from_pretrained(args.model_root, trust_remote_code=True,
        revision=api.MODEL_REVISION, code_revision=api.CODE_REVISION,
        cache_dir=args.cache_root, local_files_only=True)
    print("loaded " + type(config).__module__, flush=True)
    # This is the original vLLM config.py register_pickle_by_value contract,
    # using the actual package loaded by Transformers, not a substitute module.
    import transformers_modules
    cloudpickle.register_pickle_by_value(transformers_modules)
    if hasattr(api, "verify_configuration_class"):
        api.verify_configuration_class(config)
    payload = cloudpickle.dumps(config)
    process = multiprocessing.get_context("spawn").Process(target=worker,
        args=(payload, args.adapter_root, args.output))
    process.start()
    process.join(90)
    if process.is_alive():
        process.terminate()
        process.join()
        raise AssertionError("Host config worker timed out")
    assert process.exitcode == 0, process.exitcode
    result = json.loads(Path(args.output).read_text())
    result["parent_class_inspect"] = inspect.getfile(type(config))
    result["parent_verification"] = "PASS" if hasattr(api, "verify_configuration_class") else "NOT_AVAILABLE_ON_BASELINE"
    result["child_exitcode"] = process.exitcode
    result["python"] = sys.executable
    import torch
    result["torch_version"] = torch.__version__
    result["torch_source"] = torch.__file__
    assert torch.version.cuda is None
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
