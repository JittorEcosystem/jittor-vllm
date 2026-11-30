# Ascend ACL 单仓库候选

[English](ascend.en.md) · [开发约定](development.md)

本候选仅修改 jittor-vllm。Jittor 与 compat 均正常安装自固定官方提交
`0a23c2410cf3571e15200466b4caf4019f90d8cf`（2.0.2），不应用框架补丁、来源覆盖或
未合并 companion。源码/CPU 合同通过不等于真机通过，Support 状态不变。

## 本轮可交独立验收的范围

- 官方 `tests/v1/sample/test_batched_count_greater_than.py::test_batched_count_greater_than_correctness`：
  保留原 conftest、四张量及 `[2,2]` 原断言。B 自己的 NPU 执行器必须核验 API `cuda` /
  physical backend `acl`、平台来源、namespace 所有权、SDK 映射、实际设备驻留、零回退和进程终态。
- 非随机 BF16 attention `(1,2,16,128)`：`python tools/benchmark_acl.py --case attention`
  仅准备；获设备准入后加 `--execute`。真实 NPU 计算，NumPy float64 仅作独立 oracle，
  使用实际量化后的输入，rtol/atol 均为 0.02；预热一次，正式样本三次。无已有数值/性能通过声明。

以上路径不需要私有设备 Generator、模型 CPU/NumPy 共享视图或 HCCL WORLD 初始化。
禁止在环境中预设 `JT_HCCL_WORLD_SIZE/RANK` 或 `JT_NCCL_WORLD_SIZE/RANK`。
本轮不包含模型初始化、Collective、HCCL 或 Worker 退出诊断。

## 安装与映射

官方算子测试的`default_vllm_config`创建`model_config=None`上下文；ACL平台允许这种无模型配置，不把它当作模型Benchmark。缺少该字段或字段非None时仍拒绝模型路径。此区分不证明算子通过，不改变正式模型初始化、warmup或Generator合同。

在新的私有环境正常解析安装本候选，并显式选择真实 CPU wheels：

```bash
uv pip install --python <new-venv>/bin/python . \
  'vllm==0.29.0+cpu' 'torch==2.13.0+cpu' 'numpy==2.3.5' 'transformers==5.22.1'
```

依赖的两个官方归档 URL 已固定在 pyproject/compatibility。可使用验过 SHA 的离线 wheelhouse；
不能使用 `--override`、`--no-deps`、伪造 metadata、Native vllm-ascend/torch-npu 混装。
B 需核对正常 resolver、pip check、direct_url/RECORD 及实际 Core 来源。版本号相同不能代替源码身份。
若没有来自上述官方提交的实际 ACL Core，B 必须先取得独立构建/设备准入；本轮 A 不构建 Core。
不得复用历史 a160 或 companion09c2 的旧 Core、cache 或 build stamp。

SDK 环境设置后、第一次框架导入前设置：

```bash
export JT_BACKEND=acl JITTOR_VLLM_PLATFORM=acl JITTOR_TORCH_SHIM=1
export JT_BUILD_USE_MPI=0 JT_AUTO_GRAPH_REPLAY=0
```

调用方显式提供 `JITTOR_VLLM_ACL_PHYSICAL_DEVICES` 和对应 `JT_HCCL_LOCAL_RANK`。
单卡 mask 必须与分配列表完全一致，mask 后 user ordinal 为0；不 mask 时使用实际分配物理索引。
`ASCEND_TOOLKIT_HOME` 指向已核验 CANN9.0.1；调用方持有分配和协作锁。不得干预其它用户。
`device_identity()` 核验 SDK user→logical→physical 及逆向关系；`tensor_identity()` 另检查
native Var、placement_backend2、location=device 和设备 ordinal。mask 路径仍需 B 真机实测。

CANN旧接口名有歧义：`aclrtGetPhyDevIdByLogicDevId` 实际以用户ID为输入，
`aclrtGetLogicDevIdByPhyDevId` 实际返回用户ID。因此用户↔逻辑和用户↔物理必须分别查询、
分别逆向校验；不能把第一组返回的逻辑ID再次传给第二组。SDK失败直接拒绝，不改用编号推测。
参见[Runtime接口语义勘误](https://github.com/hicann/runtime/blob/master/docs/zh/api_ref/04_device_management.md#aclrtgetphydevidbylogicdevid)。
本修复保留原物理分配和可见性准入合同，不扩大容器场景的支持声明。

vLLM 平台的内存查询直接使用已加载 CANN 的公开 `aclrtGetCurrentContext/GetDevice/GetMemInfo`。
它不初始化或切换 context，不改 `torch.cuda.mem_get_info`，不以 CUDA 或 allocator pool 估计替代失败。
这只支持平台查询；不等于原模型 MemorySnapshot 的全部调用已迁移。

vLLM distribution/module 版本必须精确为0.29.0/0.29.0；仅显式 ACL 选择接受
0.29.0+cpu/0.29.0。三段原始源码 SHA/AST 检查不放宽，CUDA 模型/attention 路径不改变。

## 平台初始化顺序

公开的 `jittor_vllm.acl_platform` 可以先于 `vllm` 导入。vLLM 0.29 的包初始化
会在 `PIN_MEMORY` 查询中选择并缓存平台，因此 ACL 身份检查函数必须先定义，
平台类由独立的 `jittor_vllm._acl_platform` 提供。公开的
`acl_platform.AclPlatform` 是该类的同一对象，逻辑 `cuda`、物理 `acl` 与
`hccl` 声明及所有 Core/设备归属守卫保持不变。

来源验收需同时绑定公开 helper 模块与实际类定义模块的完整 SHA，不能仅凭类名字符串。
不清除或替换 vLLM 已缓存的平台；导入顺序 CPU 回归不等于官方 Count 设备验收。

## 官方测试的可选分布式导入

显式 ACL 且 vLLM 适配器已激活时，适配器对 Transformers 5.22.1 的
`transformers.distributed.parallel_utils` 使用完整源码 SHA 与 AST 守卫，
仅把 `wait_tensor` 的导入移动到唯一消费点 `_WaitTensor.forward`。
这样非分布式测试可导入该文件；不会向 Torch 命名空间添加函数、关闭 distributed
可用性检查或实现异步通信。真正执行该消费点仍调用原 API，缺失时保留 ImportError。
这不是 functional collectives 支持，也不代表原 conftest 完整收集或官方 Count 已通过。
其它 Transformers 版本或源码在此 ACL 接入路径明确拒绝；普通 Transformers 导入与 CUDA
路径不改变。完整官方测试仍需独立安装、设备准入及原 setup/call/teardown 证据。

同一限定路径对 `tensor_parallel` 使用独立完整 SHA 与三个消费点的 AST 守卫，
把 `_StridedShard` 导入延后到真正使用它的分支。早退、普通 `Shard` 与 `Replicate`
分支保持原行为，不创建 `_StridedShard` 或替代类型；真实strided分支缺失API时仍报错。
这不提供DTensor分片、expert-parallel functional collective或DCP能力。后续完整conftest
仍可能被其它导入缺口阻断；不得把几个原文件的CPU导入通过当成完整收集或Count验收。

对固定 `expert_parallel` 和 `checkpoint` 原件也使用独立完整 SHA 及消费点 AST 守卫。
all-to-all仅在两个专家调度函数入口导入；HF DCP读写类在原可用性检查之后、真实功能入口
导入。checkpoint的 `Shard` / `_StridedShard` 仅在需要判断实际DTensor布局的分支导入，
普通值和reference分支保持原逻辑。真正缺少接口时仍明确报错，不提供通信、DCP或布局替身。
这些文件可导入不等于完整Jittor-owned conftest收集通过；Native Torch CPU收集对照也不能
替代真实兼容前端、ACL归属、零回退及原官方测试的独立验收。

## 连续批处理导入注解

固定 Transformers 5.22.1 的 continuous-batching `utils` 在定义函数时求值
`torch.cuda.StreamContext` 与 `torch.cuda.graph` 返回注解。相同的 owned ACL
加载器以独立完整 SHA 和签名/消费点 AST 守卫，仅将这两个返回注解改成字符串。
参数注解、默认值、函数体及设备接口调用保持原样，不发布任何 Torch 流或图 API。
非空 stream 仍调用 `torch.get_device_module().stream(stream)`；图捕获仍调用原设备
`graph` 接口。缺少实际接口时继续明确报错，类型提示解析也不会伪装存在缺失类型。
这只解决导入期注解求值，不代表连续批处理、异步流或图捕获已受支持。

## 模型仍然 BLOCKED

`--case qwen3` 返回 BLOCKED；即使加 `--execute` 也在导入框架前拒绝。
ACL 平台模型配置入口同样拒绝。原因：

1. 原 GPUModelRunner 的 sampler warmup 显式构造设备 `torch.Generator`，并非只有随机请求才需要。
   固定 Core/compat 不具备原生 ACL 私有 seed/offset stream。Python 分流或公开 kernel 注册
   不能单独补出这条既有 ABI；不能以 CPU RNG、全局重置 seed、关闭 warmup/检查来绕过。
2. Torch shim 下现有 Tensor 的公开 API 没有经验证的、持有 allocation 的可写 NumPy view。
   `numpy()` 是副本；保留 Tensor 再用裸指针不能保证 allocation 重绑定后的寿命。
   NumPy-owner→公开 `jt.from_dlpack` 可用于重新设计 adapter 自有缓冲，但不自动解决现有
   CpuGpuBuffer/InputBatch 的 Tensor→NumPy 别名合同，本轮未强行移植。
3. 原模型 MemorySnapshot 仍调用通用 accelerator memory API；将来可在 vLLM 私有入口迁移，
   不是必须修改 Core 的问题。本轮模型已被前两项阻断，不通过全局 monkey patch 处理。

公开 `jt.compile_custom_op(s)` 可支持另行设计的 vLLM 私有 RNG 扩展，但这不是已验证的
通用 Generator 等价实现，需要单独的源合同和目标设备验收。本轮未编译扩展。
框架候选中的文档与离线测试不构成底层运行能力。

历史 Worker 原5秒自然退出 FAIL/根因 UNKNOWN 保持独立，不续做专项。
训练、serve、随机采样、其它模型/拓扑与完整 Support 仍未验证。


固定源码的 Host 导入检查必须显式使用 `JT_BACKEND=cpu` 和 `JITTOR_VLLM_PLATFORM=cpu`，并加载与声明 native 基线匹配的 CPU Core。该入口不代表 NPU 执行验收。独立运行时可设置 `JITTOR_TORCH_DEPLOY_OPTIONAL_STUBS=0`，保留真实安装的可选依赖；原生 TorchVision 扩展不可加载时，只推迟其私有 autograd/meta 注册，显式使用原生算子仍由原始实现拒绝。此受限导入适配只接受固定 TorchVision 版本、源码 SHA 和 AST。
