// SPDX-License-Identifier: Apache-2.0
// CUDA launch for the vLLM 0.29 FP16/U4B8 MoE Marlin specialization.
// Upstream csrc/libtorch_stable/moe/marlin_moe_wna16/{ops.cu,generate_kernels.py}
// at 98dff2a81d747d1dba01a47f939f48c3526d4206. Only the launch policy and
// allocation interface are local. The kernel consumes Marlin-packed words.
#pragma once
#include <algorithm>

#define MARLIN_NAMESPACE_NAME jittor_vllm_marlin
#include "marlin_template.h"
#undef MARLIN_NAMESPACE_NAME

namespace jittor_vllm_marlin {

// All supported projections share a 64x128 K/N tile and four pipeline stages.
// A single block per SM makes the split-K scratch/lock bound independent of
// occupancy heuristics. The kernel handles both single- and multi-stripe tiles.
template <int BlockM, int GroupBlocks>
inline cudaError_t launch(
    const void* a, const void* b, const void* scales,
    const int* sorted_ids, const int* experts, const int* padded_count,
    const float* weights, void* c, int* locks, void* scratch,
    int m, int n, int k, int top_k, bool multiply, int groups,
    int capacity, int workspace_size, int scratch_size, cudaStream_t stream) {
    static_assert(BlockM == 16 || BlockM == 32);
    static_assert(GroupBlocks == -1 || GroupBlocks == 2);
    constexpr int threads = 128;
    constexpr auto fp16 = vllm::kFloat16.id();
    auto kernel = Marlin<fp16, vllm::kU4B8.id(), fp16, fp16, threads,
                         BlockM / 16, 8, 4, false, 4, GroupBlocks, false>;

    int device, major, sms, shared;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) return err;
    if (major < 8) return cudaErrorNotSupported;
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return err;
    // Recheck both allocations against the actual device before touching C.
    if (workspace_size < std::min((n / min_thread_n) * (capacity / BlockM), sms * 4) ||
        scratch_size < std::min(n * capacity, sms * 4 * BlockM * max_thread_n))
        return cudaErrorInvalidValue;
    err = cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (err != cudaSuccess) return err;

    kernel<<<sms, threads, shared, stream>>>(
        static_cast<const int4*>(a), static_cast<const int4*>(b),
        static_cast<int4*>(c), static_cast<int4*>(scratch),
        nullptr, nullptr, static_cast<const int4*>(scales), nullptr, nullptr, nullptr,
        sorted_ids, experts, padded_count, weights, top_k, multiply, groups,
        m, n, k, locks, false, false, true);
    return cudaGetLastError();
}

}  // namespace jittor_vllm_marlin
