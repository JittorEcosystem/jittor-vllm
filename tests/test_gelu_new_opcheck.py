"""Output activations expose mutation to every public opcheck stage."""
import pytest


@pytest.mark.runtime
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("operator", ["gelu_new", "gelu_fast", "gelu_quick", "relu_squared"])
def test_new_gelu_full_opcheck_preserves_output_metadata(rows, dtype_name, operator):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    # Arm the production owned hook before a lazy Triton import reaches vLLM.
    import vllm  # noqa: F401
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
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    # Arm the production owned hook before a lazy Triton import reaches vLLM.
    import vllm  # noqa: F401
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
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    # Arm the production owned hook before a lazy Triton import reaches vLLM.
    import vllm  # noqa: F401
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


@pytest.mark.runtime
@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("limit", [3.0, 7.0, 15.0])
@pytest.mark.parametrize("parameters", [{}, {"alpha": 1.25, "beta": 0.5}])
def test_packed_clamp_full_opcheck_preserves_output_metadata(rows, dtype_name, limit, parameters):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA accelerator")
    import vllm  # noqa: F401 -- exercise the production owned bootstrap
    dtype = getattr(torch, dtype_name)
    value = torch.arange(rows * 34, device="cuda", dtype=dtype).reshape(rows, 34) - 4
    output = torch.empty((rows, 17), device="cuda", dtype=dtype)
    pointers = (output.data_ptr(), value.data_ptr())
    result = torch.library.opcheck(torch.ops._C.silu_and_mul_with_clamp,
        (), {"result": output, "input": value, "limit": limit, **parameters})
    assert result == {name: "SUCCESS" for name in (
        "test_schema", "test_autograd_registration", "test_faketensor",
        "test_aot_dispatch_dynamic")}
    assert pointers == (output.data_ptr(), value.data_ptr())
