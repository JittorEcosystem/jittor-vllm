"""Actual NumPy wire quantization; no FP8 Tensor/provider is fabricated."""
import numpy as np
import pytest
from jittor_vllm import acl_pooling_fp8_wire as wire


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


def test_actual_pinned_native_reference():
    wire.verify_reference()


def test_wrong_native_release_refused(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(wire,"_native_torch_distribution",lambda:SimpleNamespace(version="2.14.0+cpu"))
    with pytest.raises(RuntimeError,match="exact reviewed"):wire.verify_reference()


def test_wrong_reference_header_refused(monkeypatch,tmp_path):
    class Distribution:
        version = wire.TORCH_VERSION
        def read_text(self, name):return ""
        def locate_file(self,path):
            p=tmp_path/path
            p.parent.mkdir(parents=True,exist_ok=True);p.write_text("unreviewed")
            return p
    monkeypatch.setattr(wire,"_native_torch_distribution",lambda:Distribution())
    with pytest.raises(RuntimeError,match="reference header changed"):wire.verify_reference()


def test_non_target_does_not_create_any_fp8_provider(monkeypatch):
    monkeypatch.setenv("JT_BACKEND","cuda")
    monkeypatch.setenv("JITTOR_VLLM_PLATFORM","acl")
    monkeypatch.delenv("JITTOR_VLLM_ACL_POOLING_ENGINE",raising=False)
    assert not wire.selected()
    assert wire.patch_fp8_wire(None)is False


def test_physical_reference_is_distinct_from_compat_facade(monkeypatch):
    monkeypatch.setattr(wire.metadata,"version",lambda name:"2.0.2")
    proof=wire.verify_reference()
    assert proof["native_version"]=="2.13.0+cpu"
    assert proof["logical_frontend_version"]=="2.0.2"
    assert proof["reference_headers_checked"]==2


def test_missing_reference_record_refused(monkeypatch):
    original=wire._native_torch_distribution()
    class Distribution:
        version=wire.TORCH_VERSION
        locate_file=original.locate_file
        def read_text(self,name):return ""
    monkeypatch.setattr(wire,"_native_torch_distribution",lambda:Distribution())
    with pytest.raises(RuntimeError,match="RECORD mismatch"):wire.verify_reference()
