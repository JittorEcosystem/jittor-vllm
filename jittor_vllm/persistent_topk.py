"""vLLM persistent TopK ABI using bounded, exact CUDA prefix selection.

Native reference: csrc/libtorch_stable/topk.cu at
98dff2a81d747d1dba01a47f939f48c3526d4206, SHA256
2d0288facc79a50569cbd76e4445e8ebf800ed1a495296aa5ac6dba9ad7e8f60.
The ABI exposes scratch, not persistent state. Our selection needs no caller
scratch and does not reproduce Native cooperative scheduling/performance.
"""
import jittor as jt
from .dsa_decode_topk import decode, _native_cuda

# This ABI retains its own admission boundary even when Decode grows wider.
MAX_COLUMNS = 32768

SCHEMA = ('persistent_topk(Tensor logits, Tensor lengths, Tensor! output, '
          'Tensor workspace, int k, int max_seq_len) -> ()')


def persistent(logits, lengths, output, workspace, k, max_seq_len):
    tensors = (logits, lengths, output, workspace)
    if not _native_cuda() or any(not isinstance(t, jt.Var) or not t.is_cuda for t in tensors):
        raise NotImplementedError('persistent TopK requires native CUDA tensors')
    if any(t.device != logits.device for t in tensors):
        raise ValueError('persistent TopK tensors must share a CUDA device')
    if type(k) is not int or k not in (512, 1024, 2048):
        raise ValueError('persistent TopK requires k=512, 1024 or 2048')
    if type(max_seq_len) is not int or not 0 <= max_seq_len <= MAX_COLUMNS:
        raise NotImplementedError('persistent TopK max_seq_len must be within 0..32768')
    if len(logits.shape) != 2:
        raise ValueError('persistent TopK logits must be 2D')
    if int(logits.shape[1]) > MAX_COLUMNS:
        raise NotImplementedError('persistent TopK logits must have at most 32768 columns')
    if logits.stride(1) != 1:
        raise ValueError('persistent TopK requires unit inner logits stride, like Native')
    rows = int(logits.shape[0])
    if len(lengths.shape) not in (1, 2) or lengths.numel() != rows or not lengths.is_contiguous():
        raise ValueError('persistent TopK lengths must be contiguous 1D/2D with one value per row')
    if (str(workspace.dtype).removeprefix('torch.') != 'uint8'
            or len(workspace.shape) != 1 or not workspace.is_contiguous()):
        raise ValueError('persistent TopK workspace must be contiguous 1D uint8')
    # Scratch is not used by this algorithm, so its size is not device/grid
    # dependent. Reject aliasing nevertheless; no caller input is scratch.
    if workspace.numel():
        lo = workspace.data_ptr()
        hi = lo + workspace.numel()
        for t in (logits, lengths, output):
            if not t.numel():
                continue
            if any(int(s) < 0 for s in t.stride()):
                raise ValueError('persistent TopK requires nonnegative strides')
            start = t.data_ptr()
            end = start + (1 + sum((int(n)-1)*int(s) for n,s in zip(t.shape,t.stride()))) * t.element_size()
            if lo < end and start < hi:
                raise ValueError('persistent TopK workspace must not overlap inputs/output')
    # Every row has its own length. Unlike decode's 1D speculative ABI, there
    # is no next_n expansion or offset; reshape is a contiguous storage view.
    return decode(logits, 1, lengths.reshape(rows, 1), output, rows,
                  logits.stride(0), logits.stride(1), k)
