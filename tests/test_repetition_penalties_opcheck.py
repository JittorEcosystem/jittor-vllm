"""The registered mutation preserves metadata through all public opcheck stages."""
import pytest


@pytest.mark.runtime
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("dtype_name", ["float32", "float16"])
def test_repetition_penalties_full_opcheck(rows, dtype_name):
    import torch
    from jittor_vllm import custom_ops

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    custom_ops.register(torch)
    dtype = getattr(torch, dtype_name)
    logits = torch.arange(rows * 17, dtype=dtype, device="cuda").reshape(rows, 17) - 10
    prompt = torch.ones(rows, 17, dtype=torch.bool, device="cuda")
    output = torch.zeros(rows, 17, dtype=torch.bool, device="cuda")
    penalties = torch.full((rows,), 1.05, dtype=dtype, device="cuda")
    result = torch.library.opcheck(
        torch.ops._C.apply_repetition_penalties_, (logits, prompt, output, penalties))
    assert result == {name: "SUCCESS" for name in (
        "test_schema", "test_autograd_registration", "test_faketensor",
        "test_aot_dispatch_dynamic")}
