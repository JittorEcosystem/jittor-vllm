"""Opaque metadata guard tests; CUDA tests exercise copying and storage."""
from types import SimpleNamespace
import jittor as jt
import pytest
from jittor_vllm import mla_query as mla


class Tensor(jt.Var):
    def __init__(self, shape, dtype='bfloat16', device='cuda:0', strides=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.is_cuda = device.startswith('cuda')
        n = 1; result = []
        for size in self.shape[::-1]:
            result.insert(0, n); n *= size
        self.strides = tuple(strides if strides is not None else result)
    def stride(self):return self.strides


def inputs():return [Tensor((4,8,512)), Tensor((4,8,64)), Tensor((4,64,576))]


@pytest.mark.parametrize('layout',['contiguous','transposed','split','output_gap'])
def test_launch_receives_original_views(monkeypatch, layout):
    args=inputs();calls=[]
    if layout=='transposed':args[0].strides=(512,2048,1)
    if layout=='split':args[1].strides=(1536,192,1)
    if layout=='output_gap':args[2].strides=(64*592,592,1)
    monkeypatch.setattr(mla,'_native_cuda',lambda: True)
    monkeypatch.setattr(mla,'import_module',lambda name: SimpleNamespace(launch=lambda *xs:calls.append(xs)))
    assert mla.concat_mla_q(*args) is None
    assert calls==[tuple(args)]


@pytest.mark.parametrize('case,error',[
    ('backend',NotImplementedError),('cpu',NotImplementedError),('device',ValueError),
    ('dtype',NotImplementedError),('mixed_dtype',NotImplementedError),
    ('rank',ValueError),('dim',ValueError),('heads',ValueError),
    ('rope',ValueError),('out_tokens',ValueError),('out_dim',ValueError),
    ('inner_stride',NotImplementedError),('overlap',NotImplementedError)])
def test_invalid_call_rejects_before_kernel_import(monkeypatch,case,error):
    args=inputs();monkeypatch.setattr(mla,'_native_cuda',lambda: case!='backend')
    def refuse(name):raise AssertionError('invalid call reached kernel import')
    monkeypatch.setattr(mla,'import_module',refuse)
    if case=='cpu':args[0].is_cuda=False
    if case=='device':args[1].device='cuda:1'
    if case=='dtype':args=[Tensor(x.shape,dtype='float32') for x in args]
    if case=='mixed_dtype':args[1].dtype='float16'
    if case=='rank':args[0].shape=(32,512)
    if case=='dim':args[0].shape=(4,8,1024)
    if case=='heads':args[2].shape=(4,7,576)
    if case=='rope':args[1].shape=(4,7,64)
    if case=='out_tokens':args[2].shape=(3,64,576)
    if case=='out_dim':args[2].shape=(4,64,512)
    if case=='inner_stride':args[1].strides=(512,64,2)
    if case=='overlap':args[2].strides=(576,576,1)
    with pytest.raises(error):mla.concat_mla_q(*args)


def test_zero_tokens_does_not_import_or_launch(monkeypatch):
    args=[Tensor((0,8,512)),Tensor((0,8,64)),Tensor((0,64,576))]
    monkeypatch.setattr(mla,'_native_cuda',lambda: True)
    def refuse(name):raise AssertionError('zero-token call launched')
    monkeypatch.setattr(mla,'import_module',refuse)
    assert mla.concat_mla_q(*args) is None
