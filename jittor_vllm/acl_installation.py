"""Pure Host source/origin verification before any ACL Core build or load."""
import hashlib
from importlib import metadata, machinery
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

COMMIT = "955e57ffac13514a4523bb3ee8df35029fc0f1ac"
ARCHIVE = "https://github.com/chk0410/jittor/archive/" + COMMIT + ".tar.gz"
LOCAL_SOURCE_ARCHIVE_SHA = '54c05782577010b96f496a09422dfc920e5bfab1cf06349ab620f2caf68ad69b'
LOCAL_WHEELS = {'jittor': '51030caa1b0e71ba314dd21cf6fbc196be49861312cb29992b644255cb154c0c', 'jittor-compat': '675c4129829971f2da4b1e6b3bd2eb67d62f9d756f92f9b3956d07df8d807f6d'}
# Native/Meta source contract plus the bounded RMS Fake/HOP/AOT/FX consumer.
META_SOURCE_SHA256 = {'jittor/distributed/process_group.py': '3d2a0c1852142c9767fdc37dd8cdb3738b790182bdf72142c72c1b29e6482fe3',
 'jittor/distributed/store.py': '9cde722ec739fb6aa90d93d7cc0e937ec8d194dc9c81fc94143b7c248d8413e3',
 'jittor/compat/torch/installers/distributed.py': '02655f05a1f675885947033f9be2f3934739d31266ea2369c870af9f0e7d6f03',
 'jittor/build/compiler.py': '9b4354ac069ec720b8781147570e910341ed234f1b91d1b8781d2c40e2b93390',
 'jittor/compat/torch/installers/compiler.py': '80f01977e3537e0bdfc488d5798ed84a16028efa68da2f37629f309b16c6f36b',
 'jittor/_core/module.py': '61bda63f3a01921456685a26c714859df79a74611492467d8c850969c9d8eafd',
 'jittor/compat/torch/cpu_capabilities.py': '3abdc703e1d7eafd715ebaa5bdccb8106f40df6a263652214b8c21d4ef271db0',
 'jittor/compat/torch/frontend.py': '8131b5e7311cc1b7af0b04a1b4771c508bde6a67ecf0a1e3b78c179239b6f463',
 'jittor/compat/torch/installers/data.py': '926b6f367a59e1a23f90724846de2d467abf3cac7ec9a15af0523204d040b2c2',
 'jittor/compat/torch/installers/factories.py': '10b27ea11216c86d590d3b921623fbfed68acdf9f788da09b6163f2502e1f905',
 'jittor/compat/torch/installers/nn/extra_api.py': 'da02907450fe6ec08b553399e347ba32a2a4d60ffdab8314ec5575e4b64f6cb7',
 'jittor/compat/torch/installers/nn/module_methods.py': '544e9d6a1cf0df02d461579164d87d02b7858b13342f53b2ef173df96973cb23',
 'jittor/compat/torch/installers/numerical/elementwise.py': '4fef8b5203fa83ebccaa065eaa79d73e9a008d361138f545d1b61f7bfe5111c5',
 'jittor/compat/torch/installers/tensor/__init__.py': '1fb1e530a0d84abb2baada8f360d059b412f4f29e10873a6e04ade39017a6970',
 'jittor/compat/torch/installers/tensor/method_api.py': '3e94634a3304acd95a1e21f8e887db6d3e110601ff3f46fef5a31c7237d495cc',
 'jittor/compat/torch/installers/utilities.py': '5388f460628bde782659d68899e7ac91359a61e300b3009223f9c7b1924ca6ac',
 'jittor/compat/torch/library.py': '97825ba6d01a774422762bf8779600794d6670971f22f867c7d297f4eac3e187',
 'jittor/compat/torch/native_api.py': '2bda680cb8db673e66d5faf97550770d21061e9416cb46791156193865754575',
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
 'jittor/compat/torch/opcheck.py': '3f692988fe1b8fc9562b9670cfb01cf51790318c72a3895ae1313f2fdccfdacb',
 'jittor/compat/torch/library_schema.py': '7fbd41ebe52e29f8b8f4f456b0e72c344b8a9ed64c175bb322b3f2b4c9d7d99d',
 'jittor/compat/torch/fake_tensor.py': '826cc8f2c2a8a459f95eea0b7c61aeba1fe71d71f690d5f680af16bf3e50e540',
 'jittor/compat/torch/tensor_placement.py': 'd3778822d8bcf01a626c5884ed52a69e12c52d693992a0906ae27c93216b64c1',
 'jittor/compat/torch/library_metadata.py': '11dec87208e73060ca1b33c9e3aee34e7c28eeae53e99345e7d9dcd063658ccd',
 'jittor/compat/torch/fx/__init__.py': 'e7afd8660851a9331b9b66f50297533ef81df6d460988643e8f9d09bd0126c24',
 'jittor/compat/torch/fx/graph.py': 'd61fd0ce4f3fd05338b3813c1053d1aa4f507d42d2214b265a4a18bf34052bb6',
 'jittor/compat/torch/fx/node.py': 'ed91fb78af1d6d22b0b31e13d686d5806e62046945e09119e1304378063a9088',
 'jittor/compat/torch/fx/proxy.py': 'd6a383f2613273bfde335ae121f6c8ff8f309bad454d50a214b1310a5493d2c8',
 'jittor/compat/torch/fx/interpreter.py': '51517687d53a3b7b6de313a696da82ba35aca702357c64bb7811fbff0de523e6',
 'jittor/compat/torch/installers/core.py': '71fdabd0b0704b000939630ea28b58e2434f301ef7efa09e9d9a4498a4d61507',
 'jittor/compat/torch/installers/tensor/methods.py': 'e4317fe34995ad372031d23173778a1b6f8af9eb4125851953da5b55ffc6e21d',
 'jittor/compat/torch/strided_allocation.py': '3254bd7b8365f341af1d2f922b79c4d554e892cad21a1ca6eb8e5745a1d45a47',
 'jittor/compat/torch/library_autograd.py': '3ac0a875a1133365ae4b4919d8ba465d77ec28108ae1f647bfbe89f12c28cf15',
 'jittor/src/ops/reduce_op.cc': '6cfe8b39aa974a1ddce58f901f8186bbe30f9ab490f299bc78a4517fdb16bc1e',
 'jittor/backends/acl/kernels/install.py': '77c18d39eac6ef12bf203885fda50c71588857e12c1c40517bba791b47d4b644',
 'jittor/backends/acl/kernels/neural.py': 'd905c2547c5a8b8bbe04a1d858645201ccec1a8e064138228a6602364cd82e4f',
 'jittor/backends/acl/kernels/ops/matmul_op.py': 'a85fc9e36f9817bfb620e71558d7b42954e9f33d0609d9e56da4696eb3bdbc82'}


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
