"""Host guards/registration; CUDA suite owns actual sorting and write semantics."""
from types import SimpleNamespace
import pytest
from jittor.compat.transaction import TransactionConflict
from jittor_vllm import moe_permute as op,moe_ops


@pytest.mark.parametrize('rows,experts',[(0,1),(66,64),(8192,256)])
def test_no_caller_workspace_does_not_claim_no_internal_allocation(rows,experts):
    assert op.workspace_size(rows,experts)==0


@pytest.mark.parametrize('rows,experts',[(-1,64),(8193,64),(33,0),(33,257),(True,64),(33,1.)])
def test_invalid_query_is_rejected(rows,experts):
    with pytest.raises(ValueError):op.workspace_size(rows,experts)


@pytest.mark.parametrize('enabled,backend,result',[(True,'cuda',True),(False,'cuda',False),(True,'rocm',False)])
def test_capability_is_public_native_cuda(monkeypatch,enabled,backend,result):
    monkeypatch.setattr(op.jt,'capability',SimpleNamespace(accelerator=lambda name:SimpleNamespace(enabled=enabled,evidence={'build_backend':backend})),raising=False)
    assert op.supported() is result


@pytest.mark.parametrize('name',[x[0] for x in op.OPERATORS])
def test_foreign_abi_cannot_be_replaced(name):
    foreign=object();target=SimpleNamespace(ops=SimpleNamespace(_namespaces={'_moe_C':SimpleNamespace(_ops={name:foreign})}))
    with pytest.raises(TransactionConflict):moe_ops.register(target)
    assert target.ops._namespaces['_moe_C']._ops[name] is foreign
