"""CUDA submission for paired vLLM KV-cache metadata across groups."""
from functools import lru_cache

import jittor as jt
import torch

from ._guards import core_nn_op, dtype_name


_HEADER = r"""
#include "core/types.h"
struct BlockMetadataGroup {
    const jittor::int32* source;
    jittor::int32* target;
    int source_stride;
    int target_stride;
    int block_size;
    bool slot_enabled;
};

template<int N> struct BlockMetadataGroups {
    BlockMetadataGroup entries[N];
};

template<int N, typename Index>
__global__ static void prepare_block_metadata(
        BlockMetadataGroups<N> groups, const Index* indices,
        const jittor::int32* starts, const jittor::int64* positions,
        const jittor::int32* counts, int count_stride,
        jittor::int64* slots, int slot_stride, int live_reqs, bool reuse_rows,
        jittor::int64 pad_id) {
    const int batch = blockIdx.x;
    const int group = blockIdx.y;
    const int lane = threadIdx.x;
    const auto entry = groups.entries[group];
    jittor::int64* slots_row = slots + group * slot_stride;
    if (batch == live_reqs) {
        for (int token = starts[live_reqs] + lane; token < slot_stride; token += blockDim.x)
            slots_row[token] = pad_id;
        return;
    }

    const int request = indices[batch];
    const jittor::int32* source = entry.source + request * entry.source_stride;
    if (!reuse_rows) {
        const int columns = counts[group * count_stride + request];
        jittor::int32* target = entry.target + batch * entry.target_stride;
        for (int column = lane; column < columns; column += blockDim.x)
            target[column] = source[column];
    }

    for (int token = starts[batch] + lane; token < starts[batch + 1]; token += blockDim.x) {
        const jittor::int64 position = positions[token];
        slots_row[token] = entry.slot_enabled
            ? (jittor::int64)source[position / entry.block_size] * entry.block_size + position % entry.block_size
            : pad_id;
    }
}
"""


@lru_cache(maxsize=8)
def _source(groups):
    entries = ",\n".join(
        f'{{in{4+i}_p, out{i}_p, in{4+i}_shape1, out{i}_shape1,'
        f'int(data["block_size_{i}"]), bool(data["slot_enabled_{i}"])}}'
        for i in range(groups)
    )
    return f"""
BlockMetadataGroups<{groups}> layouts{{{{{entries}}}}};
prepare_block_metadata<<<dim3(in0_shape0 + 1, {groups}), 128>>>(
    layouts, in0_p, in1_p, in2_p, in3_p, in3_shape1,
    out{groups}_p, out{groups}_shape1, in0_shape0,
    bool(data["reuse_rows"]), jittor::int64(data["pad_id"]));
CHECK(cudaGetLastError() == cudaSuccess);
"""



def submit_grouped_metadata(table, indices, starts, positions, pad_id, reuse_rows):
    """Publish the paired gather and slot mapping on their CUDA compute stream."""
    if (not jt.flags.no_grad or jt.flags.auto_graph_replay
            or jt.core.graph_capture_active() or torch.compiler.is_compiling()):
        return False
    groups = table.num_kv_cache_groups
    mapping = getattr(table, "_slot_mapping_enabled", None)
    if mapping is None or len(mapping) != groups:
        return False

    inputs = [indices, starts, positions, table.num_blocks.gpu,
              *(entry.gpu for entry in table.block_tables)]
    outputs = [*table.input_block_tables, table.slot_mappings]
    device = indices.device
    values = inputs + outputs
    if not all(isinstance(value, jt.Var) and value.is_contiguous() and value.device == device
               for value in values):
        return False
    types = tuple(dtype_name(value) for value in values)
    expected = ("int32", "int64", "int32") + ("int32",) * (2 * groups) + ("int64",)
    if types[0] not in ("int32", "int64") or types[1:] != expected:
        return False

    core_fn = core_nn_op("paged_block_metadata", jt)
    if core_fn is not None:
        core_fn(
            indices,
            starts,
            positions,
            [entry.gpu for entry in table.block_tables],
            table.num_blocks.gpu,
            [int(size) for size in table.kernel_block_sizes],
            dst_block_tables=list(table.input_block_tables),
            out_slot_mappings=table.slot_mappings,
            slot_enabled=[bool(flag) for flag in mapping],
            reuse_rows=bool(reuse_rows),
            pad_value=int(pad_id),
        )
        jt.sync(outputs, False, False)
        return True

    data = {"reuse_rows": int(reuse_rows), "pad_id": int(pad_id),
            "_order_prepared_storage_writes": 1}
    for group, size in enumerate(table.kernel_block_sizes):
        data[f"block_size_{group}"] = size
        data[f"slot_enabled_{group}"] = int(mapping[group])
    jt.code(inputs=inputs, outputs=outputs, cuda_header=_HEADER, cuda_src=_source(groups),
            data=data, backend="cuda")
    # Replay consumes the persistent destinations by address. Submit the
    # writes before control returns to the runner, without waiting for CUDA.
    jt.sync(outputs, False, False)
    return True
