"""Pure Host source/origin verification before any ACL Core build or load."""
import hashlib
from importlib import metadata, machinery
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

COMMIT = "bc6d828f36bee3179d493149825b00077a4d4a4a"
ARCHIVE = "https://github.com/chk0410/jittor/archive/" + COMMIT + ".tar.gz"
LOCAL_SOURCE_ARCHIVE_SHA = '3c6f14bf6a0330d2ed677a38ead370b0be2d031797faab73765c5adbdaea9aa9'
LOCAL_WHEELS = {'jittor': '721a378d4fcc2157a79bd43bda7bb6aab59926470568ef34d77d787884e86efb',
 'jittor-compat': '69d0503fda96280ac3575794d268bf530a45271ed6dec864220e253d2a1272c6'}
# Native/Meta source contract plus the bounded RMS Fake/HOP/AOT/FX consumer.
META_SOURCE_SHA256 = {'jittor/compat/torch/installers/compiler.py': '43f48d4db20eca62916c3d1e6b0e3637dcdec70e658785ce6ed4242515961cfa',
 'jittor/_core/module.py': '5929fc1871b8f15c6632fee76ab99f1f5573385ffd53c135677e660c9acd75c3',
 'jittor/compat/torch/cpu_capabilities.py': '3abdc703e1d7eafd715ebaa5bdccb8106f40df6a263652214b8c21d4ef271db0',
 'jittor/compat/torch/frontend.py': '4ca003f26063c5febc1cc21cbaf0926dabe9488d97ab7c46c1c0eee7fa88af4a',
 'jittor/compat/torch/installers/data.py': '75a309c40ce9195ecd10c713701b6fa088071d293d27f314ef75108d42dde749',
 'jittor/compat/torch/installers/factories.py': '43fc26cba8f41a6b7e66b996cfabf8c4fc51354fbfe2bb7a957e855afcfc93bc',
 'jittor/compat/torch/installers/nn/extra_api.py': '505074ead68188cc54ef0a2a7843fc01a65a253fd3fc9dbbef1df5b875ec6ad7',
 'jittor/compat/torch/installers/nn/module_methods.py': 'ce0164059329cdc82cb9241b84052a8e6e9c442a21ab678002d21fa5d99734d9',
 'jittor/compat/torch/installers/numerical/elementwise.py': '35f833cffead50e81e21acb0634547cc4587354bb579d003cc40bafaca833221',
 'jittor/compat/torch/installers/tensor/__init__.py': 'b2f899dd815c1c6359677d7772288cd5b1cc489f74b7115524077843931258fe',
 'jittor/compat/torch/installers/tensor/method_api.py': '5a20d671ff70d1e4b7e03a2fd04852fc001875424c26000711461c17164331c2',
 'jittor/compat/torch/installers/utilities.py': 'd4cd68ebed96694f77c9e172c7ee6ec4b09e275d027a23850497a835d91c6c4b',
 'jittor/compat/torch/library.py': '1d854219b938301a2f674fc0bb0eb8f566d5b552417792d9cf67321877bee11e',
 'jittor/compat/torch/native_api.py': 'e5f56d36e5214e8c858d10835bcb6b05103c2a9cdcf74cc0d015eff88c17009a',
 'jittor/compat/torch/python_dispatch.py': 'c15589d4ae071f519ed0b58113a4ae9a1e98cd8fbcf563e608835a7dae870375',
 'jittor/compat/torch/types.py': '05052ce38a7de91e9c6a848e6a6938765283eceb4e1fc138430ed59a7f5693b1',
 'jittor/src/bindings/pyjt/py_array_op.cc': '2beb384892325f1ed96cfc3a29105fae71f7c50f343e115eaddf83ac5770696c',
 'jittor/src/core/exec_plan.cc': '144ade0489c8eb13ae7f50f2f5bc6435d2f7f39761f1c067d2134edaa3a281ce',
 'jittor/src/core/executor.cc': 'cef7181f7245230b5bc73764cb09a5dd70a491a87d3d3b9cc530d019a71fa89d',
 'jittor/src/core/op.cc': '33da131aad0ab15d368f0d9b5b17e04ce9f70618e3268fd2aa7449ba8a1bef17',
 'jittor/src/core/op.h': 'b7c6f195d8ff8e4174a45022763732f741b0831936d6e638159172a2d5b23d14',
 'jittor/src/core/var.cc': '501ec3bcb39e053d2fa6dd254fa34cfdb14093a06b4de213f5e9780912c5af1c',
 'jittor/src/core/var.h': '699f20f0b3939185962bcfd6298f90aa7fdbe4f1c101640818f44bdeee7f262a',
 'jittor/src/core/var_holder.cc': 'c559ec7a152fc45377b53c323ab1efa4bdba9697f7c7c03e47c1783913b999d4',
 'jittor/src/core/var_holder.h': 'c8124e21c01bddfc08f34a5b70f3a7d6e5c610819b5f60e5a27d94df0ba4f919',
 'jittor/src/mem/allocator.cc': '464abd4d09f3a832ffb61fb0264e0c656c29a581ce38bc84a2f513dc10404c36',
 'jittor/src/ops/composite/array_op.cc': '905c6ac76a13d84f08bb1bc3bd1a555e1e49a183062cd07ce56904fb76677dbd',
 'jittor/src/ops/composite/device_copy_op.cc': '18713f247f09a44350a39cb2f2216b6a9006e9a283714216ae68f70ad712de9d',
 'jittor/src/ops/composite/fetch_op.cc': '36f9fb38e8bdae38780aadf0ae528b1f3f671572ff6732c34e11b02e18d810ae',
 'jittor/compat/torch/auto_functionalize.py': '1d9beb131caa0ede1347b0965c01e8737c9385b53662413b9f9df97794e58bae',
 'jittor/compat/torch/functionalization.py': '811af5672245e58d15c9067796a3948c660003e499eae35e3a85340fab204ae3',
 'jittor/compat/torch/aot_inference.py': '4549974fa76b8097cc0cca8e3496faf07954ab38de2855a2435f4b8e348e2ca4',
 'jittor/compat/torch/aot_opcheck.py': '1bb2c79001bbea0d226c512f7f48b4daf7d70546f2dfdf58c6027d8950fe6d2c',
 'jittor/compat/torch/opcheck.py': 'ac2698cbd7e2d37c53dd0ab948c021e2a454c3cc3487f221ef5a7d203b14d767',
 'jittor/compat/torch/library_schema.py': '7fbd41ebe52e29f8b8f4f456b0e72c344b8a9ed64c175bb322b3f2b4c9d7d99d',
 'jittor/compat/torch/fake_tensor.py': 'd05e704dc57d8f8d40edfab599db4765c93511f868870f22340d5ae62f277385',
 'jittor/compat/torch/tensor_placement.py': 'd3778822d8bcf01a626c5884ed52a69e12c52d693992a0906ae27c93216b64c1',
 'jittor/compat/torch/library_metadata.py': '0bad9ef0e66c2285ba36347e55218114272370a3210c334a093f4261c15d3828',
 'jittor/compat/torch/fx/__init__.py': '5c471a1b95991c181789e9d5f63bed3cc0f66400f5f1d619eb7dc6dd4e898c6f',
 'jittor/compat/torch/fx/graph.py': '1ee15e657528d02a3e7da14ddbcdb5f6ce1e50437cecbddc879593359e2cbeab',
 'jittor/compat/torch/fx/node.py': '9c1da8f73846d717959075f2608adaee4a90267f3ba40576391b2d0b88d382bb',
 'jittor/compat/torch/fx/proxy.py': '7ee9bac14f62348aa3974393a76b07c766c0d9369f79a1462004dbaf00c293d0',
 'jittor/compat/torch/fx/interpreter.py': '51517687d53a3b7b6de313a696da82ba35aca702357c64bb7811fbff0de523e6',
 'jittor/compat/torch/installers/core.py': '007200a6d6177ac42a24589021982dc98c97f601fb72f8ca990afd12087010ef',
 'jittor/compat/torch/installers/tensor/methods.py': 'dfa1b10d87c77b8397cfc2c35a1ba982c299b9b4506d38ee818386800ba625a6',
 'jittor/compat/torch/strided_allocation.py': '3254bd7b8365f341af1d2f922b79c4d554e892cad21a1ca6eb8e5745a1d45a47',
 'jittor/compat/torch/library_autograd.py': '3ac0a875a1133365ae4b4919d8ba465d77ec28108ae1f647bfbe89f12c28cf15',
 'jittor/src/ops/reduce_op.cc': '6cfe8b39aa974a1ddce58f901f8186bbe30f9ab490f299bc78a4517fdb16bc1e'}


def _origin(dist, role):
    from .runtime import PrerequisiteError
    raw = dist.read_text("direct_url.json")
    if not raw:
        raise PrerequisiteError("Missing actual Framework installation origin: " + role)
    origin = json.loads(raw)
    url = origin.get("url", "")
    expected_subdir = "compat" if role == "jittor-compat" else None
    if url == ARCHIVE and origin.get("subdirectory") == expected_subdir:
        return origin
    parsed = urlsplit(url)
    if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
        artifact = Path(unquote(parsed.path))
        if artifact.is_file():
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if digest == LOCAL_WHEELS[role]:
                return origin
            if digest == LOCAL_SOURCE_ARCHIVE_SHA and origin.get("subdirectory") == expected_subdir:
                return origin
    raise PrerequisiteError("Framework/compat origin is not the exact approved Meta candidate: " + role)


def verify():
    from .runtime import PrerequisiteError
    from .acl_scope import FRAMEWORK_COMMIT
    if FRAMEWORK_COMMIT != COMMIT:
        raise PrerequisiteError("Adapter Meta source declaration differs from the installation guard")
    distributions = {role: metadata.distribution(role) for role in ("jittor", "jittor-compat")}
    report = {}
    for role, dist in distributions.items():
        if dist.version != "2.0.2":
            raise PrerequisiteError("Wrong Framework/compat release metadata: " + role)
        report[role] = {"version": dist.version, "origin": _origin(dist, role)}
    root = Path(distributions["jittor"].locate_file("jittor/__init__.py")).resolve(strict=True)
    spec = machinery.PathFinder.find_spec("jittor", sys.path)
    if not spec or not spec.origin or Path(spec.origin).resolve(strict=True) != root:
        raise PrerequisiteError("A different Framework module shadows the formally installed Meta source")
    for relative, expected in META_SOURCE_SHA256.items():
        role = "jittor-compat" if relative.startswith("jittor/compat/") else "jittor"
        path = Path(distributions[role].locate_file(relative)).resolve(strict=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise PrerequisiteError("Installed native/Python Meta source mismatch: " + relative)
    report["critical_source_files_checked"] = len(META_SOURCE_SHA256)
    report["actual_Framework_module"] = str(root)
    report["Core_imported"] = False
    return report
