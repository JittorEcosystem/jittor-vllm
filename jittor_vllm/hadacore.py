"""Pinned vLLM Hadacore ABI using its original TensorCore CUDA kernel."""
import jittor as jt

from ._hadacore_kernel import CUDA_HEADER

SCHEMA = 'hadacore_transform(Tensor! x, bool inplace) -> Tensor'


def transform(x, inplace):
    capability = jt.capability.accelerator('cuda')
    if (not capability.enabled or capability.evidence.get('build_backend') != 'cuda'
            or not isinstance(x, jt.Var) or not x.is_cuda):
        raise NotImplementedError('Hadacore requires native CUDA tensors')
    # The pinned Native wrapper allocates an output for False but launches into
    # x twice. Do not substitute an invented out-of-place contract for that ABI.
    if inplace is not True:
        raise NotImplementedError('Hadacore currently requires inplace=True')
    dtype = str(x.dtype).removeprefix('torch.')
    if dtype not in ('float16', 'bfloat16'):
        raise NotImplementedError('Hadacore requires FP16 or BF16')
    shape = tuple(int(n) for n in x.shape)
    if not shape or any(n <= 0 for n in shape):
        raise ValueError('Hadacore requires a nonempty tensor with a last dimension')
    width = shape[-1]
    if width > 32768 or width & (width - 1):
        raise ValueError('Hadacore requires a power-of-two last dimension up to 32768')
    if not x.is_contiguous():
        raise NotImplementedError('Hadacore requires contiguous row-major input')
    numel = x.numel()
    if numel > 2147483392:
        raise NotImplementedError('Hadacore input exceeds the supported indexing range')
    if x.data_ptr() % 16:
        raise NotImplementedError('Hadacore requires 16-byte aligned input')
    import torch
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise NotImplementedError('Hadacore requires CUDA compute capability 8.0 or newer')
    # Native pads the flattened row count to 256 elements. This returns fresh
    # storage for padded inputs and leaves their original storage unchanged.
    padding = (-numel) % 256
    work = x
    if padding:
        work = torch.cat((x.reshape(-1), torch.zeros(
            (padding,), dtype=x.dtype, device=x.device))).reshape(-1, width)
    # Complete previous lazy readers before mutating shared input storage.
    jt.sync_all(True)
    if width != 1:
        scalar = 'Half' if dtype == 'float16' else 'BFloat16'
        source = ('jittor_vllm_hadacore::run_fht<'
                  'jittor_vllm_hadacore::ScalarType::' + scalar + '>'
                  '(in0_p, out0_p, in0->num, ' + str(width) + ', cudaStreamPerThread);')
        jt.code(inputs=[work], outputs=[work], cuda_header=CUDA_HEADER,
                cuda_src=source)
        # Publish the mutation before returning any previously created alias.
        work.sync()
    if padding:
        return work.reshape(-1)[:numel].reshape(shape)
    return x
