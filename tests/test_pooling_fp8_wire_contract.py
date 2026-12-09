"""Actual NumPy wire quantization; no FP8 Tensor/provider is fabricated."""
import numpy as np
import pytest
from jittor_vllm import pooling_fp8_wire as wire


@pytest.mark.parametrize("name,values,expected", [
    ("fp8_e4m3", [0., -0., 1., -1., .5, 2., 448., 480., np.inf, -np.inf, np.nan],
     [0,128,56,184,48,64,126,126,126,254,127]),
    ("fp8_e5m2", [0., -0., 1., -1., .5, 2., 57344., 61440., np.inf, -np.inf, np.nan],
     [0,128,60,188,56,64,123,124,124,252,127]),
])
def test_known_native_bit_patterns(name, values, expected):
    assert wire.fp8_wire_bytes(np.array(values, dtype=np.float32), name) == bytes(expected)


@pytest.mark.parametrize("name,step", [("fp8_e4m3", 2.**-9), ("fp8_e5m2", 2.**-16)])
def test_subnormal_round_to_nearest_even_and_signed_zero(name, step):
    values=np.array([step/2,step,step*1.5,step*2.5,-step/2],dtype=np.float32)
    assert wire.fp8_wire_bytes(values,name)==bytes([0,1,2,2,128])


@pytest.mark.parametrize("name,midpoint,below,above", [
    ("fp8_e4m3", 1.0625, 0x38, 0x39), ("fp8_e5m2", 1.125, 0x3c, 0x3d)])
def test_normal_tie_and_next_float(name, midpoint, below, above):
    values=np.array([midpoint,np.nextafter(np.float32(midpoint),np.float32(np.inf))],dtype=np.float32)
    assert wire.fp8_wire_bytes(values,name)==bytes([below,above])


def test_noncontiguous_layout_is_logical_row_order_and_input_unchanged():
    array=np.arange(32,dtype=np.float32).reshape(4,8)[:,::2]
    before=array.copy()
    assert wire.fp8_wire_bytes(array,"fp8_e4m3")==wire.fp8_wire_bytes(array.copy(),"fp8_e4m3")
    np.testing.assert_array_equal(array,before)
    assert wire.fp8_wire_bytes(np.empty((0,4),dtype=np.float32),"fp8_e5m2")==b""


@pytest.mark.parametrize("array,name", [
    ([1.],"fp8_e4m3"),(np.array([1.],dtype=np.float64),"fp8_e4m3"),
    (np.array([1.],dtype=np.float32),"float32")])
def test_wrong_input_or_format_refused(array,name):
    with pytest.raises(TypeError):wire.fp8_wire_bytes(array,name)



from types import SimpleNamespace as N, ModuleType
from uuid import uuid4
import base64
import csv
import hashlib
import io
import sys
from jittor.compat.transaction import runtime_hook, TransactionConflict


@pytest.fixture
def physical_reference(monkeypatch, tmp_path):
    files = {name: (b'__version__ = "2.13.0+cu130"\n' if name == "torch/version.py"
                    else name.encode()) for name in wire.REFERENCE_FILES}
    record = []
    for relative, data in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).digest()
        record.append([relative, "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode(), str(len(data))])
    output = io.StringIO()
    csv.writer(output).writerows(record)
    distribution = N(version="2.13.0", locate_file=lambda relative: tmp_path / relative,
                     read_text=lambda name: output.getvalue())
    monkeypatch.setattr(wire, "_native_torch_distribution", lambda: distribution)
    monkeypatch.setattr(wire, "REFERENCE_FILES", {name: hashlib.sha256(data).hexdigest()
                                               for name, data in files.items()})
    return distribution, files


def test_reference_version_build_and_all_records_checked_without_torch_import(physical_reference):
    proof = wire.verify_reference()
    assert proof["native_distribution_version"] == "2.13.0"
    assert proof["native_build_version"] == "2.13.0+cu130"
    assert proof["reference_files_checked"] == 3


@pytest.mark.parametrize("case", ["distribution", "file", "record", "duplicate", "build"])
def test_unreviewed_reference_rejected(physical_reference, monkeypatch, case):
    distribution, files = physical_reference
    if case == "distribution":
        distribution.version = "2.14.0"
    elif case == "file":
        distribution.locate_file("torch/version.py").write_bytes(b"foreign")
    elif case == "record":
        distribution.read_text = lambda name: ""
    elif case == "duplicate":
        original = distribution.read_text("RECORD")
        distribution.read_text = lambda name: original + original
    else:
        monkeypatch.setattr(wire, "_NATIVE_BUILD_VERSION", "2.13.0+cpu")
    with pytest.raises(RuntimeError):
        wire.verify_reference()


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_multiple_physical_reference_rejected(monkeypatch, tmp_path, count):
    monkeypatch.setattr(wire, "_vllm_distribution", lambda: N(locate_file=lambda p: tmp_path / p))
    monkeypatch.setattr(wire.metadata, "distributions", lambda **kw: [N(metadata={"Name": "torch"})] * count)
    with pytest.raises(RuntimeError, match="one physical"):
        wire._native_torch_distribution()


def test_foreign_reference_root_rejected(monkeypatch, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(wire, "_vllm_distribution", lambda: N(locate_file=lambda p: tmp_path / p))
    monkeypatch.setattr(wire.metadata, "distributions", lambda **kw:
                        [N(metadata={"Name": "torch"}, locate_file=lambda p: other / p)])
    with pytest.raises(RuntimeError, match="owner changed"):
        wire._native_torch_distribution()


@pytest.mark.parametrize("enabled,backend", [(False, "cuda"), (True, "acl"), (False, "cpu")])
def test_cpu_acl_and_disabled_profiles_do_not_install(monkeypatch, enabled, backend):
    import jittor as jt
    monkeypatch.setattr(jt.capability, "accelerator", lambda name:
                        N(enabled=enabled, evidence={"build_backend": backend}))
    assert not wire.selected()
    assert wire.patch_fp8_wire(None) is False


@pytest.fixture
def original_module(monkeypatch, tmp_path):
    import torch
    import jittor as jt
    import jittor.compat.torch as domain
    source = 'def tensor2binary(tensor, embed_dtype, endianness):\n    return b"original"\n'
    path = tmp_path / "vllm/utils/serial_utils.py"
    path.parent.mkdir(parents=True)
    path.write_text(source)
    module = ModuleType(wire.TARGET_MODULE)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    monkeypatch.setitem(sys.modules, wire.TARGET_MODULE, module)
    monkeypatch.setattr(wire, "selected", lambda: True)
    monkeypatch.setattr(domain, "namespace_owner", lambda value: jt, raising=False)
    for dtype in ("float16", "float32", "bfloat16"):
        monkeypatch.setattr(torch, dtype, object(), raising=False)
    monkeypatch.setattr(wire, "_vllm_distribution", lambda:
                        N(locate_file=lambda p: tmp_path / p))
    monkeypatch.setattr(wire, "SOURCE_SHA256", hashlib.sha256(source.encode()).hexdigest())
    monkeypatch.setattr(wire, "_FUNCTION_SHA256", hashlib.sha256(source.encode()).hexdigest())
    token = torch.Tensor()
    token.dtype = torch.float32
    return module, module.tensor2binary, token, path


def test_owned_install_calls_only_fp8_helper_idempotent_and_rolls_back(original_module, monkeypatch):
    module, original, tensor, _ = original_module
    calls = []
    monkeypatch.setattr(wire, "_cpu_tensor_wire_bytes", lambda *args: calls.append(args) or b"fp8")
    with runtime_hook(("pooling-fp8", uuid4().hex)) as owner:
        assert wire.patch_fp8_wire(module)
        installed = module.tensor2binary
        assert not wire.patch_fp8_wire(module)
        assert module.tensor2binary is installed
        assert installed(tensor, "fp8_e4m3", "native") == b"fp8"
        assert calls == [(tensor, "fp8_e4m3", "native")]
        assert installed(tensor, "float16", "big") == b"original"
        assert installed(object(), "fp8_e4m3", "native") == b"original"
        assert calls == [(tensor, "fp8_e4m3", "native")]
        monkeypatch.setattr(wire, "selected", lambda: False)
        assert installed(tensor, "fp8_e4m3", "native") == b"original"
        owner.rollback()
    assert module.tensor2binary is original and not hasattr(module, wire._MARKER)


@pytest.mark.parametrize("case", ["source", "signature", "namespace", "module", "marker"])
def test_source_signature_namespace_module_and_foreign_marker_rejected(original_module, monkeypatch, case):
    module, original, _, path = original_module
    if case == "source":
        path.write_text(path.read_text() + "# changed\n")
    elif case == "signature":
        exec(compile('def tensor2binary(tensor, embed_dtype, endianness, extra): pass\n', str(path), "exec"), module.__dict__)
    elif case == "namespace":
        import jittor.compat.torch as domain
        monkeypatch.setattr(domain, "namespace_owner", lambda value: object())
    elif case == "module":
        monkeypatch.setitem(sys.modules, wire.TARGET_MODULE, ModuleType("foreign"))
    else:
        setattr(module, wire._MARKER, True)
    before = module.tensor2binary
    with pytest.raises(RuntimeError):
        wire.patch_fp8_wire(module)
    assert module.tensor2binary is before


def test_foreign_replacement_is_not_erased_by_rollback(original_module):
    module, original, _, _ = original_module
    foreign = lambda *args: b"foreign"
    with pytest.raises(TransactionConflict):
        with runtime_hook(("pooling-fp8-conflict", uuid4().hex)) as owner:
            assert wire.patch_fp8_wire(module)
            module.tensor2binary = foreign
            owner.rollback()
    assert module.tensor2binary is foreign
    assert not hasattr(module, wire._MARKER)


def test_second_install_write_failure_rolls_back_first_write(original_module, monkeypatch):
    module, original, _, _ = original_module
    import jittor.compat.transaction as transaction
    real_set_attr = transaction.set_attr
    def fail_marker(target, name, value, context=None):
        if name == wire._MARKER:
            raise RuntimeError("injected second write failure")
        return real_set_attr(target, name, value, context)
    monkeypatch.setattr(transaction, "set_attr", fail_marker)
    with pytest.raises(RuntimeError, match="injected second write failure"):
        with runtime_hook(("pooling-fp8-install-failure", uuid4().hex)):
            wire.patch_fp8_wire(module)
    assert module.tensor2binary is original
    assert not hasattr(module, wire._MARKER)
