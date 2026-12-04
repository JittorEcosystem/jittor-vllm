"""Pure Host source/origin verification before any ACL Core build or load."""
import hashlib
from importlib import metadata, machinery
import json
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

COMMIT = "aa9d4c42625d0186d1e4a1197219721b94703f35"
ARCHIVE = "https://github.com/chk0410/jittor/archive/" + COMMIT + ".tar.gz"
LOCAL_SOURCE_ARCHIVE_SHA = "c9351f3cb6fb2c345ca116b02df69adaac03b32658592061f7718882527c6dc3"
LOCAL_WHEELS = {
    "jittor": "949e4aa1db8b1e31b7b44a563492400ddb4d9e486c6b680baf24e23113c6e9b4",
    "jittor-compat": "28381c679b963f6288f1f330223535288c94aac1ad64a5008a5b067e2a27861f",
}
# Meta materialization plus all AA9D launch-capture runtime source changes.
META_SOURCE_SHA256 = {'jittor/compat/torch/installers/compiler.py': '0ead8ce5effbd4a5a7b7354fc36dcf57c97f8e797a2056a96380d84e6ee6fb71',
 'jittor/_core/module.py': 'dad008a7c56ca8d0faee3f83960de8e9ebf930410def426e9918324ed81a4546',
 'jittor/compat/torch/cpu_capabilities.py': '3abdc703e1d7eafd715ebaa5bdccb8106f40df6a263652214b8c21d4ef271db0',
 'jittor/compat/torch/frontend.py': 'c2c8f3a25e82378a1c7e2fa72f1842f553bad90925fdbcf26528366d2c4fddb3',
 'jittor/compat/torch/installers/data.py': '3eab44ee6ccd3e8327a85ef5c976e03e8860bee6e3bf6b7e8777bd66996b9eb3',
 'jittor/compat/torch/installers/factories.py': 'c2ce30f753d1782feb489c2558ffd88dc6a019e98874984e21e8628a0cae7e45',
 'jittor/compat/torch/installers/nn/extra_api.py': 'da9ccc0a5b2a70cb76fe1e7c2a017a4b81031052ed6690fdfff8f02a8b17d957',
 'jittor/compat/torch/installers/nn/module_methods.py': 'd3d5b2f8fc6739fca7bf86e2293ba51b6d779ca3cbdccb7308b2f9d23c5d193a',
 'jittor/compat/torch/installers/numerical/elementwise.py': '9862537deb0bc25c01b3e1c59a86dfd8af2b7bda6e414d6ef425603f8da49195',
 'jittor/compat/torch/installers/tensor/__init__.py': 'de8d90caab5c2686c0ffa7cff9886b0b4a5a9f472b9122948d33b00384d8b676',
 'jittor/compat/torch/installers/tensor/method_api.py': '75a70d6d7fe00e0087893ddb2b188f5dbd2d176aa84a293945c056231e0dfc80',
 'jittor/compat/torch/installers/utilities.py': '812db450739fb0636ed4ac51b6337a9d4f4e9c7e560ffcd0baffd4f1d5160203',
 'jittor/compat/torch/library.py': 'a3aeb140127ddb803657c2046e419bb71983ca7395a19ec8f64fef8ecef83b4c',
 'jittor/compat/torch/native_api.py': '7b311218d0d29bcb5fa2553ccfe616a890bfc31968b3913df8c5ef3f31e4aea0',
 'jittor/compat/torch/python_dispatch.py': 'aab7f641088dd6cb407b11a5a639a7bf51e5e723319aded22fce6445c93c076b',
 'jittor/compat/torch/types.py': '075db8862dddf1858bda5ddf29128a31648e6b257bd4febf7b80cb40556f31ec',
 'jittor/src/bindings/pyjt/py_array_op.cc': '9cb594a355e9ef2f4b2009995f2fb8dfd419636f5895e517634a2f50fd1586e8',
 'jittor/src/core/exec_plan.cc': '379b3306bd8212ba9090390984557f61fb1df8d2bbb709c4f9266a2a1f4ce7fb',
 'jittor/src/core/executor.cc': '1f9e6d1ce58c116980ff1400acd9d337c4cd2c5110a9cdf8dfeb559c7a8de0a0',
 'jittor/src/core/op.cc': '0f7f57162678c440d19332d3fe15bbc399c230771e009738875beacec0442cae',
 'jittor/src/core/op.h': '1633b917e802be1c05c22c9fde0f6f69157a5babcdd743fa82d3c5853818a4c6',
 'jittor/src/core/var.cc': 'd25e5eb87cee8c11bf6bb43051241b17c73e454cabc97a86256b13999b967ffd',
 'jittor/src/core/var.h': '00a613da64e76a463a7cc30590fda67fc683e3a3a5aa8a0d3e5205accab76db4',
 'jittor/src/core/var_holder.cc': '1c4d8f87f5e47503c2d7a496d1164b4e55360d5cdcf5b03e35776a2a4ca5fd2d',
 'jittor/src/core/var_holder.h': '7e132305324e894aa8458fd4cddbb4f68cc20a4622d07bb8dc00df631eec71fa',
 'jittor/src/mem/allocator.cc': '0d35268783434860a985a5421adab52b140e07f7fea5d3fdfb43ffb337edfe24',
 'jittor/src/ops/composite/array_op.cc': 'f606a472fc33be745fef7aef5e796d67d995aabada0dd0b7c11a87ca4d5b34cb',
 'jittor/src/ops/composite/device_copy_op.cc': '5d389ad36ffa042b93c7b91f2f73699d80b9c05ed5ae3e240deda980104fb941',
 'jittor/src/ops/composite/fetch_op.cc': 'bda2e4a6a402e858a2f2018e4af32ee5e9d3f17881f592eae9038524cad668ca',
 'jittor/backends/acl/include/acl_runtime.h': '4d77d9c71e507a203f493bf3d7274b0ee80246719e3348628a078f5766968c51',
 'jittor/backends/acl/include/ascendc_launch_capture_source.h': '6ab2e7ff74f273f6233c3c173369f75a6808e239e9e1d4252dcb4733eaec024c',
 'jittor/backends/acl/kernels/native/base_op_acl.cc': '6dc92e6ef29964dc27beb71064cf5930148e1433cb2928b6e8870c366b7bd8e6',
 'jittor/backends/acl/src/acl_fused_ascendc.cc': 'e85566b27b706bbd3158eb7f118c432fe4f38ecbc567ccaa06d5181b28ea6cd7',
 'jittor/backends/acl/src/backend.cc': '14089318757603d00f89aeb9ad73b0b8c7331564c038a94c4621ade96ec89a07',
 'jittor/_runtime/introspection.py': 'b2dd58b394225a1950763e0becde0228b30e31c63556ac11ded968aa67c9a079',
 'jittor/src/core/exec_runner.cc': 'a394d96534271c956c183d84106c55ef4d176c8b684fe0b93a692f249472343a',
 'jittor/src/runtime/launch_diagnostics.cc': '32850725e5d43c6c8cdcbb9c5c97029c17b890db9ca33c5651ccfe4e9d24e1fd',
 'jittor/src/runtime/launch_diagnostics.h': '0eb903711b5fc5f67405afb624abc90ff2badbb2be8e2f687cd52bc10d002d19'}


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
