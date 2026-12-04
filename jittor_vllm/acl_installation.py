"""Pure Host source/origin verification before any ACL Core build or load."""
import hashlib
from importlib import metadata, machinery
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

COMMIT = "31edf1d92ecf90ef70a4f2b483c847116190e15e"
ARCHIVE = "https://github.com/chk0410/jittor/archive/" + COMMIT + ".tar.gz"
LOCAL_SOURCE_ARCHIVE_SHA = 'cf83f167de4c10f73bb3dd26aa6ab93a99751d031c0f40a9a1b2af4a5c1611dc'
LOCAL_WHEELS = {'jittor': '4e099ce4d4885145532e6970378ba3513eb95fe8e999cfbf8da06224d96b5921', 'jittor-compat': 'b656eb692e70114150b98e25bbb054581baf31076f9bf2da6ffeb2c7c82b210d'}
# Native/Meta source contract plus the bounded RMS Fake/HOP/AOT/FX consumer.
META_SOURCE_SHA256 = {'jittor/compat/torch/installers/compiler.py': '0540ffbcab9a4f86b8b9dbaec8406f2d17f300e456d85216caeee93f766b9373',
 'jittor/_core/module.py': 'a67d07ef513c0d0b928cbbd392eab7446db5ec73b9459c3b3bf16351bac1c79a',
 'jittor/compat/torch/cpu_capabilities.py': '3abdc703e1d7eafd715ebaa5bdccb8106f40df6a263652214b8c21d4ef271db0',
 'jittor/compat/torch/frontend.py': '4c5a9769c584c3c204f587c308ce8331b0f94a95d493bfb2aba946e3d30a7b90',
 'jittor/compat/torch/installers/data.py': 'e5800bbc374fa25eb031a727d174ce2b5c854dba79307ce13830e5024732dcc7',
 'jittor/compat/torch/installers/factories.py': 'e9fcb55bd126cead10ac80b309fef33dd7f41b8dc39985b9374413c18e4a14da',
 'jittor/compat/torch/installers/nn/extra_api.py': '4945cd90fe7d8ce8beec09934c7dd28f842056a5d929367ce5a71873d9e70747',
 'jittor/compat/torch/installers/nn/module_methods.py': 'cc5dbefebf878a2175fd4bca904efb5549c0c9d7d63d08fb2898fac4c52412a4',
 'jittor/compat/torch/installers/numerical/elementwise.py': '4321194853968f99cc94c8434991bb60e569c4e707bcc5e3ebf9a3d86e0b98bd',
 'jittor/compat/torch/installers/tensor/__init__.py': 'f0eb1a80d199c57dd6b4b0c055687e6e4257229f5cbf07e01d585b9515dbeb3d',
 'jittor/compat/torch/installers/tensor/method_api.py': 'ffe0459cb9aeee9b6f107f8b0e6c058ca93daaef364a7a0841b04e70cae56cff',
 'jittor/compat/torch/installers/utilities.py': '7cdd2ae07b0f60eafedad02ddd3fa84e18c8b7813e6659d064cc6d886c404e37',
 'jittor/compat/torch/library.py': 'd818968edbda7c30adc66fd34f38c61520052277fd9428c7dc601ece1837148d',
 'jittor/compat/torch/native_api.py': '3a7eb1e154ec24677522ce13ade9803c12bfd4d55835857e5bdf7df20ed47694',
 'jittor/compat/torch/python_dispatch.py': 'c15589d4ae071f519ed0b58113a4ae9a1e98cd8fbcf563e608835a7dae870375',
 'jittor/compat/torch/types.py': '999fd49709b501eff1b83bcaa2776e1207fdd959e5206f412721152d5ef89d2c',
 'jittor/src/bindings/pyjt/py_array_op.cc': '7f6b631818216ca7b21ac4aa8a3dd4e05519855d610b19238631a3bcbf1acbdd',
 'jittor/src/core/exec_plan.cc': '89e6521bda15f94d3447b3c76c3aefd390bbe8f10404e083c4dbc9b6efe06b4e',
 'jittor/src/core/executor.cc': 'b0a204ba93a7f6c983563ce53ee463bc76901a0e517f09d927dd417c23bc97aa',
 'jittor/src/core/op.cc': 'e47b8fbfa44dca8d9bfe21ae3a3e795d25eb1efc672214a86f6296535f42e10d',
 'jittor/src/core/op.h': '1633b917e802be1c05c22c9fde0f6f69157a5babcdd743fa82d3c5853818a4c6',
 'jittor/src/core/var.cc': '2cdaef4ef06a3c1cbd9d84830f5c44643d1c4472c9aecfccfac1fc26b40283a4',
 'jittor/src/core/var.h': 'fed3b853bafb8f95c9be21e98fc04aba1d8a4c1da550a8d44c6e2ba5da0ec7ae',
 'jittor/src/core/var_holder.cc': '6c3d82ec29a157e26fa17cc65f525f0a0e9c303748ca96a719bcaa6a723f179e',
 'jittor/src/core/var_holder.h': '1135098631215627263c5e4cab253b57511a299f7c6eb41a5b037087c88cf9df',
 'jittor/src/mem/allocator.cc': '0d35268783434860a985a5421adab52b140e07f7fea5d3fdfb43ffb337edfe24',
 'jittor/src/ops/composite/array_op.cc': '7371b60ca438f5a0e7a626c1c1d954fadc32fe9eb7ba9d0aa408e00fdf047a51',
 'jittor/src/ops/composite/device_copy_op.cc': '5d389ad36ffa042b93c7b91f2f73699d80b9c05ed5ae3e240deda980104fb941',
 'jittor/src/ops/composite/fetch_op.cc': '36f9fb38e8bdae38780aadf0ae528b1f3f671572ff6732c34e11b02e18d810ae',
 'jittor/compat/torch/auto_functionalize.py': '1d9beb131caa0ede1347b0965c01e8737c9385b53662413b9f9df97794e58bae',
 'jittor/compat/torch/functionalization.py': '811af5672245e58d15c9067796a3948c660003e499eae35e3a85340fab204ae3',
 'jittor/compat/torch/aot_inference.py': '4549974fa76b8097cc0cca8e3496faf07954ab38de2855a2435f4b8e348e2ca4',
 'jittor/compat/torch/aot_opcheck.py': '1bb2c79001bbea0d226c512f7f48b4daf7d70546f2dfdf58c6027d8950fe6d2c',
 'jittor/compat/torch/opcheck.py': 'c32909034c00f70e04eee6f2845a4134bcf2c580a5cfdf9ac8ca5f669a7defba',
 'jittor/compat/torch/library_schema.py': '7fbd41ebe52e29f8b8f4f456b0e72c344b8a9ed64c175bb322b3f2b4c9d7d99d',
 'jittor/compat/torch/fake_tensor.py': 'd05e704dc57d8f8d40edfab599db4765c93511f868870f22340d5ae62f277385',
 'jittor/compat/torch/tensor_placement.py': 'd3778822d8bcf01a626c5884ed52a69e12c52d693992a0906ae27c93216b64c1',
 'jittor/compat/torch/library_metadata.py': '0bad9ef0e66c2285ba36347e55218114272370a3210c334a093f4261c15d3828',
 'jittor/compat/torch/fx/__init__.py': '5c471a1b95991c181789e9d5f63bed3cc0f66400f5f1d619eb7dc6dd4e898c6f',
 'jittor/compat/torch/fx/graph.py': '1ee15e657528d02a3e7da14ddbcdb5f6ce1e50437cecbddc879593359e2cbeab',
 'jittor/compat/torch/fx/node.py': '9c1da8f73846d717959075f2608adaee4a90267f3ba40576391b2d0b88d382bb',
 'jittor/compat/torch/fx/proxy.py': '7ee9bac14f62348aa3974393a76b07c766c0d9369f79a1462004dbaf00c293d0',
 'jittor/compat/torch/fx/interpreter.py': '51517687d53a3b7b6de313a696da82ba35aca702357c64bb7811fbff0de523e6',
 'jittor/compat/torch/installers/core.py': '196e18df64accd4989eef99b9d4747e4b6a63d6633b318dd4f5d2a822c614a77',
 'jittor/compat/torch/installers/tensor/methods.py': 'e1d3b8129563effd7d070e9150922ea47499fedad9a63e2e746411d6e8205c8f',
 'jittor/compat/torch/strided_allocation.py': '3254bd7b8365f341af1d2f922b79c4d554e892cad21a1ca6eb8e5745a1d45a47'}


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
