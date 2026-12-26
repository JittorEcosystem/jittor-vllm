"""CANN 8.5 MC2 fused W8A16_NZ Matmul + HCCL AllReduce for Ascend 910B3 TP>1."""
from __future__ import annotations

import os
import jittor as jt

_MC2_HDR = r'''
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <aclnnop/aclnn_weight_quant_matmul_all_reduce.h>
#include <aclnnop/aclnn_matmul_all_reduce.h>
#include <hccl/hccl.h>
#include "acl_jittor.h"
#include "acl_runtime.h"
#include "acl_workspace.h"

namespace jittor {
namespace {
static const char* jt_hccl_comm_name_for_group(int group_id) {
    static std::mutex mu;
    static std::unordered_map<int, std::string> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(group_id);
    if (it != cache.end()) return it->second.c_str();
    using GetCommFn = HcclComm (*)(int);
    auto fn = reinterpret_cast<GetCommFn>(
        dlsym(RTLD_DEFAULT, "_ZN6jittor23hccl_process_group_commEi"));
    CHECK(fn != nullptr) << "Failed to resolve hccl_process_group_comm for MC2";
    HcclComm comm = fn(group_id);
    CHECK(comm != nullptr) << "Null HcclComm for group_id=" << group_id;
    char name_buf[128] = {0};
    auto ret = HcclGetCommName(comm, name_buf);
    CHECK(ret == HCCL_SUCCESS) << "HcclGetCommName failed: " << ret;
    auto res = cache.emplace(group_id, std::string(name_buf));
    return res.first->second.c_str();
}
}}
'''

_MC2_W8_NZ_TMPL = r'''
// acl_mc2_w8a16_nz_g{gid}
const char* comm_name = jt_hccl_comm_name_for_group({gid});
int64_t M = in0->shape[0], K = in0->shape[1], N = out0->shape[1];
int64_t s1[2] = {{M, K}}, st1[2] = {{K, 1}};
int64_t s2[2] = {{K, N}}, st2[2] = {{1, K}};
int64_t s2_stor[4] = {{in1->shape[0], in1->shape[1], in1->shape[2], in1->shape[3]}};
int64_t sc_s[1] = {{N}}, sc_st[1] = {{1}};
int64_t so[2] = {{M, N}}, sto[2] = {{N, 1}};
aclTensor* t1 = aclCreateTensor(s1, 2, ACL_BF16, st1, 0, ACL_FORMAT_ND, s1, 2, in0_p);
aclTensor* t2 = aclCreateTensor(s2, 2, ACL_INT8, st2, 0, ACL_FORMAT_FRACTAL_NZ, s2_stor, 4, in1_p);
aclTensor* ts = aclCreateTensor(sc_s, 1, ACL_BF16, sc_st, 0, ACL_FORMAT_ND, sc_s, 1, in2_p);
aclTensor* tof = aclCreateTensor(sc_s, 1, ACL_BF16, sc_st, 0, ACL_FORMAT_ND, sc_s, 1, in3_p);
aclTensor* to = aclCreateTensor(so, 2, ACL_BF16, sto, 0, ACL_FORMAT_ND, so, 2, out0_p);
uint64_t ws_size = 0;
aclOpExecutor* exec = nullptr;
auto st = aclnnWeightQuantMatmulAllReduceGetWorkspaceSize(
    t1, t2, nullptr, ts, tof, nullptr,
    comm_name, "sum", 0, 1, 0, to, &ws_size, &exec);
CHECK(st == ACL_SUCCESS) << "aclnnWeightQuantMatmulAllReduceGetWorkspaceSize failed: " << st;
void* ws = ws_size ? mallocWorkSpace(ws_size) : nullptr;
st = aclnnWeightQuantMatmulAllReduce(ws, ws_size, exec, acl_current_stream());
CHECK(st == ACL_SUCCESS) << "aclnnWeightQuantMatmulAllReduce failed: " << st;
aclDestroyTensor(t1);
aclDestroyTensor(t2);
aclDestroyTensor(ts);
aclDestroyTensor(tof);
aclDestroyTensor(to);
'''

_SRC_CACHE: dict[int, str] = {}


def acl_w8a16_nz_matmul_all_reduce(
    x: jt.Var,
    w_i8_nz: jt.Var,
    scale: jt.Var,
    offset: jt.Var,
    out_features: int,
    group_id: int = 0,
) -> jt.Var:
    gid = int(group_id)
    if gid < 0:
        raise ValueError(f"acl_w8a16_nz_matmul_all_reduce requires non-negative group_id, got {gid}")
    out_n = int(out_features)
    if str(x.dtype).removeprefix("torch.") != "bfloat16":
        raise TypeError(f"MC2 x must be bfloat16, got {x.dtype}")
    if str(w_i8_nz.dtype).removeprefix("torch.") != "int8" or len(w_i8_nz.shape) != 4:
        raise TypeError(f"MC2 weight must be 4D int8 FRACTAL_NZ, got {w_i8_nz.dtype} {tuple(w_i8_nz.shape)}")
    if str(scale.dtype).removeprefix("torch.") != "bfloat16" or int(scale.numel()) != out_n:
        raise ValueError(f"MC2 scale must be bfloat16 of size {out_n}, got {scale.dtype} {tuple(scale.shape)}")
    if str(offset.dtype).removeprefix("torch.") != "bfloat16" or int(offset.numel()) != out_n:
        raise ValueError(f"MC2 offset must be bfloat16 of size {out_n}, got {offset.dtype} {tuple(offset.shape)}")
    src = _SRC_CACHE.get(gid)
    if src is None:
        src = _MC2_W8_NZ_TMPL.format(gid=gid)
        _SRC_CACHE[gid] = src
    orig_shape = tuple(int(d) for d in x.shape)
    K = orig_shape[-1]
    if K % 16 != 0 or out_n % 32 != 0:
        raise ValueError(f"MC2 requires K%16==0 and N%32==0, got K={K}, N={out_n}")
    M = 1
    for d in orig_shape[:-1]:
        M *= d
    x2d = x.reshape((M, K)).contiguous()
    out2d = jt.code(
        (M, int(out_features)),
        "bfloat16",
        [x2d, w_i8_nz, scale, offset],
        cuda_header=_MC2_HDR,
        cuda_src=src,
        backend="acl",
    )
    if len(orig_shape) != 2:
        return out2d.reshape(orig_shape[:-1] + (int(out_features),))
    return out2d


_MC2_BF16_ND_TMPL = r'''
// acl_mc2_bf16_nd_g{gid}
const char* comm_name = jt_hccl_comm_name_for_group({gid});
int64_t M = in0->shape[0], K = in0->shape[1], N = out0->shape[1];
int64_t s1[2] = {{M, K}}, st1[2] = {{K, 1}};
int64_t s2[2] = {{K, N}}, st2[2] = {{1, K}}, s2_nd[2] = {{N, K}};
int64_t so[2] = {{M, N}}, sto[2] = {{N, 1}};
aclTensor* t1 = aclCreateTensor(s1, 2, ACL_BF16, st1, 0, ACL_FORMAT_ND, s1, 2, in0_p);
aclTensor* t2 = aclCreateTensor(s2, 2, ACL_BF16, st2, 0, ACL_FORMAT_ND, s2_nd, 2, in1_p);
aclTensor* to = aclCreateTensor(so, 2, ACL_BF16, sto, 0, ACL_FORMAT_ND, so, 2, out0_p);
uint64_t ws_size = 0;
aclOpExecutor* exec = nullptr;
auto st = aclnnMatmulAllReduceGetWorkspaceSize(
    t1, t2, nullptr, comm_name, "sum", 0, 1, to, &ws_size, &exec);
CHECK(st == ACL_SUCCESS) << "aclnnMatmulAllReduceGetWorkspaceSize failed: " << st;
void* ws = ws_size ? mallocWorkSpace(ws_size) : nullptr;
st = aclnnMatmulAllReduce(ws, ws_size, exec, acl_current_stream());
CHECK(st == ACL_SUCCESS) << "aclnnMatmulAllReduce failed: " << st;
aclDestroyTensor(t1);
aclDestroyTensor(t2);
aclDestroyTensor(to);
'''

_BF16_SRC_CACHE: dict[int, str] = {}


def acl_bf16_matmul_all_reduce(
    x: jt.Var,
    w_nd: jt.Var,
    out_features: int,
    group_id: int = 0,
) -> jt.Var:
    """Lossless BF16 Matmul + HCCL AllReduce via CANN 8.5 aclnnMatmulAllReduce (ACLGraph-capturable)."""
    gid = int(group_id)
    if gid < 0:
        raise ValueError(f"acl_bf16_matmul_all_reduce requires non-negative group_id, got {gid}")
    out_n = int(out_features)
    if str(x.dtype).removeprefix("torch.") != "bfloat16":
        raise TypeError(f"BF16 MC2 x must be bfloat16, got {x.dtype}")
    if str(w_nd.dtype).removeprefix("torch.") != "bfloat16" or len(w_nd.shape) != 2:
        raise TypeError(f"BF16 MC2 weight must be 2D bfloat16 [N, K], got {w_nd.dtype} {tuple(w_nd.shape)}")
    orig_shape = tuple(int(d) for d in x.shape)
    K = orig_shape[-1]
    if int(w_nd.shape[0]) != out_n or int(w_nd.shape[1]) != K:
        raise ValueError(f"BF16 MC2 weight shape mismatch: expected ({out_n}, {K}), got {tuple(w_nd.shape)}")
    if K % 16 != 0 or out_n % 32 != 0:
        raise ValueError(f"BF16 MC2 requires K%16==0 and N%32==0, got K={K}, N={out_n}")
    M = 1
    for d in orig_shape[:-1]:
        M *= d
    if M == 0:
        return jt.empty(orig_shape[:-1] + (out_n,), dtype="bfloat16")
    src = _BF16_SRC_CACHE.get(gid)
    if src is None:
        src = _MC2_BF16_ND_TMPL.format(gid=gid)
        _BF16_SRC_CACHE[gid] = src
    x2d = x.reshape((M, K)).contiguous()
    w_nd = w_nd.contiguous()
    out2d = jt.code(
        (M, out_n),
        "bfloat16",
        [x2d, w_nd],
        cuda_header=_MC2_HDR,
        cuda_src=src,
        backend="acl",
    )
    if len(orig_shape) != 2:
        return out2d.reshape(orig_shape[:-1] + (out_n,))
    return out2d
