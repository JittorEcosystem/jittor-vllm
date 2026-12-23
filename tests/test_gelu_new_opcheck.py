"""NewGELU exposes its existing output mutation to all public opcheck stages."""
import pytest


@pytest.mark.runtime
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("operator", ["gelu_new", "gelu_fast", "gelu_quick", "relu_squared"])
def test_new_gelu_full_opcheck_preserves_output_metadata(rows, dtype_name, operator):
    import torch
    from jittor_vllm import custom_ops
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    custom_ops.register(torch)
    dtype = getattr(torch, dtype_name)
    value = torch.arange(rows * 17, device="cuda", dtype=dtype).reshape(rows, 17) - 4
    output = torch.empty_like(value)
    pointers = (output.data_ptr(), value.data_ptr())
    result = torch.library.opcheck(getattr(torch.ops._C, operator), (output, value))
    assert result == {name: "SUCCESS" for name in (
        "test_schema", "test_autograd_registration", "test_faketensor",
        "test_aot_dispatch_dynamic")}
    assert pointers == (output.data_ptr(), value.data_ptr())


@pytest.mark.runtime
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("operator", ["silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul"])
def test_gated_activation_full_opcheck_preserves_output_metadata(rows, dtype_name, operator):
    import torch
    from jittor_vllm import custom_ops
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    custom_ops.register(torch)
    dtype = getattr(torch, dtype_name)
    value = torch.arange(rows * 32, device="cuda", dtype=dtype).reshape(rows, 32) - 4
    output = torch.empty((rows, 16), device="cuda", dtype=dtype)
    pointers = (output.data_ptr(), value.data_ptr())
    result = torch.library.opcheck(getattr(torch.ops._C, operator),
                                  (), {"out": output, "input": value})
    assert result == {name: "SUCCESS" for name in (
        "test_schema", "test_autograd_registration", "test_faketensor",
        "test_aot_dispatch_dynamic")}
    assert pointers == (output.data_ptr(), value.data_ptr())


@pytest.mark.runtime
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("parameters", [{}, {"alpha": 1.25, "limit": 3.0}])
def test_swiglu_oai_full_opcheck_preserves_output_metadata(rows, dtype_name, parameters):
    import torch
    from jittor_vllm import custom_ops
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    custom_ops.register(torch)
    dtype = getattr(torch, dtype_name)
    value = torch.arange(rows * 34, device="cuda", dtype=dtype).reshape(rows, 34) - 4
    output = torch.empty((rows, 17), device="cuda", dtype=dtype)
    pointers = (output.data_ptr(), value.data_ptr())
    result = torch.library.opcheck(torch.ops._C.swigluoai_and_mul,
                                  (), {"out": output, "input": value, **parameters})
    assert result == {name: "SUCCESS" for name in (
        "test_schema", "test_autograd_registration", "test_faketensor",
        "test_aot_dispatch_dynamic")}
    assert pointers == (output.data_ptr(), value.data_ptr())
