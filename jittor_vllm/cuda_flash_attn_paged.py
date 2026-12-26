"""Native FA2's zero result for causal rows with no visible key."""
import triton
import triton.language as tl


@triton.jit
def _clear_empty_rows(output, offsets, lengths, HEAD_DIM: tl.constexpr,
                      ROWS: tl.constexpr, WIDTH: tl.constexpr):
    seq = tl.program_id(0)
    start = tl.load(offsets + seq)
    end = tl.load(offsets + seq + 1)
    used = tl.load(lengths + seq)
    rows = start + tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(2) * WIDTH + tl.arange(0, WIDTH)
    # Native bottom-right causal alignment: query j sees keys <= j+K-Q.
    # Only the empty prefix is written. All nonempty rows are left intact.
    empty = rows < end - used
    tl.store(output + rows[:, None] * HEAD_DIM + columns[None, :], 0,
             mask=empty[:, None] & (rows[:, None] < end)
                  & (columns[None, :] < HEAD_DIM))


def clear_empty_rows(output, offsets, lengths, max_query_len):
    width = int(output.shape[1]) * int(output.shape[2])
    _clear_empty_rows[(int(lengths.shape[0]), triton.cdiv(max_query_len, 16),
                       triton.cdiv(width, 128))](
        output, offsets, lengths, width, 16, 128)
