# Ascend ACL 单仓库候选

[English](ascend.en.md) · [开发约定](development.md)

本候选仅修改 jittor-vllm。Jittor 与 compat 均正常安装自固定官方提交
`fb556055ecaf740752f9a3c841d438ac54ff73cc`（2.0.2），不应用框架补丁、来源覆盖或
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
2. 原生 `jt.Var.data` 是公开的 allocation-owning DataView；官方独立 Torch Tensor
   子类只覆盖自己的 `.data`，不修改原生基类。本候选通过公开基类 descriptor 为
   InputBatch、CpuGpuBuffer 及 prompt helper 取得可写共享 ndarray；不用保存的私有
   descriptor、裸指针或 NumPy 副本。检查固定原生租约源码/Core、namespace/类型、
   显式 CPU 驻留，以及同一指针、dtype/shape/stride 和可写非 owning view。
   此桥接有源码/Host 合同证据，真实原生 Tensor 的别名/寿命及 Engine 路径仍未验收。
3. `MemorySnapshot.measure` 已有固定源码/代码守卫的 ACL 接入及 CPU 接口证据，
   原生 SDK/pool 语义仍需真实设备验证。模型入口继续拒绝，不通过全局 monkey patch 放行。

公开 `jt.compile_custom_op(s)` 可支持另行设计的 vLLM 私有 RNG 扩展，但这不是已验证的
通用 Generator 等价实现，需要单独的源合同和目标设备验收。本轮未编译扩展。
框架候选中的文档与离线测试不构成底层运行能力。

历史 Worker 原5秒自然退出 FAIL/根因 UNKNOWN 保持独立，不续做专项。
训练、serve、随机采样、其它模型/拓扑与完整 Support 仍未验证。

## 单卡 Engine 的共同前置

独立模型准备分支恢复了 source/code 守卫下的 `MemorySnapshot.measure` ACL 接入：
真实 SDK free/total 与当前 user ordinal 的原生 pool used/reserved/peak 分别记录，
不使用 CPU、全局计数或零值估算。该接入仍仅有 CPU 接口证据，不解除模型入口拒绝。
单卡也需要 InputBatch 可写共享主存和 warmup 私有 Generator；greedy 请求不跳过这些前置。
Engine 初始化、首个 token、自然关闭及各下游工作流必须独立验收。

## 官方默认ACL随机流修复候选

本独立候选将Jittor和compat成对固定到已合入的
`fb556055ecaf740752f9a3c841d438ac54ff73cc`。直接使用官方实现：CUDA拼写的
seed、状态保存/恢复及`fork_rng`接到原生ACL默认设备随机流；不在Adapter重写
随机算法，不构造私有Generator或伪造offset。

保留受限V1 Engine的原始warmup、`processed_logits`、greedy、无请求seed配置，
以及两处V2依赖的受限延迟导入。CPU检查只验证源码/接口接入；模型加载、
无seed `exponential_()`、Token生成和自然退出仍需B统一真实设备验收。

本提交更改了框架源码版本。旧`0a23`的Core及DataView设备结果仍属于旧版本，
不得改stamp、复用为新来源或回写历史PASS。需在独立环境正常安装成对依赖并
使用与新源码一致的Core。DataView三个来源SHA已依据原生allocation lease源码
审查更新，原指针、可写共享视图、类型、驻留及Core-current拒绝条件全部保留；
新版本的原生存储验收尚未运行。CUDA共享main和原冻结候选保持不变。

## 受限单卡Engine的进程组注册

`4de219f`真机已进入Worker.init_device，首错是compat的HCCL/Gloo可用性查询均
返回false，尚未加载模型或执行随机warmup。原运行没有保存distributed函数的
来源，不能把静态源码当作该进程的来源回执；新路径会检查实际函数及完整源码。

仅在显式ACL greedy Engine、world=1/rank=0/local_rank=0、原FileStore路径下，
使用固定官方框架公开的`jittor.distributed.init_process_group`注册单成员组，
并完成compat的原`init_process_group`注册；随后继续原vLLM WORLD/模型并行
建组和完整warmup。对应销毁也通过原vLLM清理及两个公开API完成。
不修改`is_backend_available`、不声称Gloo或真实多卡HCCL可用，不用CPU代算。

多rank、elastic、split-group、外部已有组、不同源码或实际函数被替换均拒绝。
CUDA及未选择此受限路径时不注册该适配。需要与`fb556055`匹配的Core；本补丁
相对`66b3646a`没有新增Core修改。CPU的ProcessGroup/FileStore验收不等同于
真实设备通信、模型加载或Token生成通过。
# Engine 启动探针的设备标签

NPU运行时检查通过逻辑`cuda:<user ordinal>` API构造Tensor，官方compat对ACL backend 2报告`npu:<user ordinal>`。探针、cumsum和dtype view检查分别保留输入API及输出标签；输出仍须通过固定`fb55605`设备getter源码/对象身份、真实ACL驻留、backend 2、用户ordinal及SDK物理映射验证，不能只凭`npu`字符串通过。原数值、共享存储和零fallback检查不变。此修复不代表Engine或模型已完成设备验收。
# 原始 OPT basic 工作流候选

`JITTOR_VLLM_ACL_BASIC_ENGINE=1` 在既有 ACL/V1 单进程环境及
`JITTOR_VLLM_ACL_GREEDY_ENGINE=1` 的底层接入上，单独准入原始
`facebook/opt-125m`、BF16、`raw_logprobs`。前者是新的明确 opt-in；
后者只复用已有后端安装开关，不把请求改为 greedy。

使用 vLLM 的公开 `apply_config_platform_defaults` 选择 eager、FLASH_ATTN、
单卡 uni、同步单序列调度；每批 token 预算为完整模型上下文长度，不截断上下文。
四个原 prompt 通过原调度器逐个执行。模型 ID、Tokenizer、temperature/top_p、
请求 seed、max_tokens 和 logprobs 模式不改；不要修改官方 `basic.py`。

第一轮正式 sampler warmup 原样保留。第二轮仍执行原 native sampler，
但在单行、初始化主线程内用公开 `torch.random.fork_rng` 保存默认状态、
设置 seed 0、执行真实无显式 Generator 的指数采样并恢复状态。
保存前及恢复前均同步惰性操作，异常也恢复并继续抛出。
该作用域只等价于输出被丢弃、私有 owner 不再使用的单行 warmup；
多行、已有 seeded metadata、非初始化线程均拒绝。保留完整 Runner SHA、
实际加载代码及 AST 守卫；不注册 Torch 函数或虚构 Generator。

这不是完整私有 Generator 支持。真实 seeded 请求和 offset 回退仍不支持；
非 opt-in、CUDA 及既有 Qwen3 配置走原路径。CPU 控制验证不能代替
OPT 模型、正式 warmup、四 prompt 实际生成和自然退出的 NPU 验收。
离线资产应通过合法 Hub 缓存解析原 ID，不能以 Qwen3 或本地模型参数替换示例。

离线配置允许 vLLM 把原 OPT ID 解析为公开 HF 缓存路径；该路径必须与
`facebook/opt-125m` 的本地只读解析结果一致，且 revision 固定为
`27dcfa74d334bc871f3234de431e71c6eeba5dd6`。拒绝其他路径、revision、
独立权重/配置来源及 HF 配置覆盖，不修改已解析字段。此检查确认缓存身份，
不替代接收方既有的资产内容哈希验证，也不构成原生 Engine 配置或设备验收。

单 rank 初始化按显式 basic opt-in 选择严格 OPT 配置守卫，否则保持 Qwen3
守卫；共同的源身份、命名空间、设备、rank/backend 与事务保护不变。

ACL packed KV 读取在局部 `no_grad` 作用域内只基本切片本批使用的 block，
再用公开 `concat` 生成紧凑副本，避免 gather 对完整 strided cache 的连续化。
完整 cache 分配、写入、block 顺序及局部表映射保持原样；CPU 检查不代表设备验收。

# 受限 Qwen3 embedding 输出层退休

显式 ACL Engine 下，未量化、无 LoRA、单 rank 的 Qwen3 `pooling/embed` 转换
通过 vLLM 原 `no_init_weights` 的前置注册 hook 退休未使用的输出层。仅对已核验的
无子模块/缓冲区输出 head，使用公开 `register_parameter("weight", None)` 解除
其权重引用，再返回原 `StageMissingLayer`。绑权后再次赋值也只解除 head 引用，
不修改仍供 backbone 使用的共享 embedding Tensor 或存储。

原 placeholder 的属性转发、执行拒绝和权重加载器跳过规则保留。checkpoint 重新绑权、
量化、LoRA、多 rank 或未知参数布局均拒绝；非目标模型和 CUDA 保持原路径。
这是特定弃用输出 stage 的生命周期处理，不是通用 `Module.to("meta")` 支持，
不启用 stub、不伪造 meta Tensor。CPU 引用/生命周期对照不代表真实 embedding
输出、设备内存回收或完整工作流已通过；仍须独立 NPU 验收。

## 私有 Generator 丢弃采样候选

显式设置 `JITTOR_VLLM_ACL_PRIVATE_GENERATOR=1`，且 `JT_BACKEND=acl`、
`JITTOR_VLLM_PLATFORM=acl` 时，旧 Runner 在采样前保存按请求 ID 和 Generator
对象绑定的真实 `get_state()` 快照。原 bookkeeping 的 `offset - 4` 位置改为
对丢弃请求调用 `set_state()`；接受请求保持前进。此开关保留原始私有 Generator
warmup，并旁路 basic 候选的全局状态 warmup 替代。

该候选要求提供私有 ACL Generator 的独立精确源码 Framework/compat 安装；
仓库的默认依赖 pin 未因此更新。只允许同步、非 speculative、float32 噪声，
拒绝 async、FP64 Gumbel、共享或更换 Generator owner、遗留或并发事务。
源码文件、实际加载方法和唯一 AST 替换位置均受守卫约束。异常会清理事务引用；
异常后不承诺继续请求的随机流重放。完整快照 API 会同步 pending 工作，性能尚未验收。

该私有配置的设备 getter 合同固定为 Framework `f09fbd1cd76c714be8e3a6234ac3d05d6c95b6f3`。
Doctor 从当前解释器的标准安装目录读取唯一 compat wheel，以其 RECORD、文件大小和
固定整文件 SHA256 认证来源。允许正常 wheel 布局，或加载中 Jittor 包下的 canonical
compat 源码布局；后者还须匹配源码 distribution manifest，并通过同一 wheel 认证。
使用官方 Torch shim 时，即使全局 metadata 选择 installed wheel，Doctor 仍按加载中
Jittor 包定位唯一且版本匹配的源码 metadata；无需将 compat 内部目录加入 PYTHONPATH。
模块路径、函数源码路径、实际代码与精确 Tensor owner 守卫均保留，随后仍检查实际
ACL 驻留及 SDK 设备映射。这只是 Framework 配对和源码布局兼容，不改变随机算法，
不代表 Engine 已验收；默认 fb556 getter 合同不变。

私有配置的 singleton compat provider 和原生 DataView 源文件也固定为 f09。
canonical checkout 的 compat 链接及独立 src 目录必须同时匹配源码 manifest、
唯一 installed wheel 的 RECORD 和精确 SHA；公开函数代码、owner、默认参数、
当前 ACL Core 与原生 descriptor 检查保持不变。


默认、CUDA 和未启用开关的候选行为保持原样。仅在同时启用 basic profile 与
私有 Generator 开关时，允许调用者显式传入公共 `enable_chunked_prefill=True`、
`max_num_batched_tokens=16`，并要求 `max_model_len=128`、`max_num_seqs=1`、
同步调度。该组合保留调用者的开关和预算；所有数值必须是严格整数，布尔值不能
冒充整数。其他 chunked 配置拒绝。关闭 chunked 时沿用原 full-prefill 策略。

这是为长于 16 token 的合法 prompt 触发真实 discard 而开放的有界实验入口，
不代表 Engine 验收通过；不跳过原始私有 Generator warmup 或源码/设备守卫。
CPU 测试覆盖原 Runner 方法的状态控制、公共配置保留及负向守卫；ACL 数值、
原采样器及 Engine 验收仍需独立设备证据。

## 独立 Pooling HTTP 候选

`JITTOR_VLLM_ACL_POOLING_ENGINE=1` 将原始单卡 V1 AsyncMP 服务接入
BF16 Qwen3 的 `runner=pooling, convert=embed` 路径。它与 OPT basic、
Tensorizer 和私有 Generator 配置互斥。该候选继续固定 Framework/compat
`3b97c9c653a21d3382e9a88d6749883bd74cb792`，使用原始 Worker、模型加载、
pooler warmup、调度器和服务端响应；不替换为生成模型或伪造向量。

在同一源码匹配的 ACL Core 可用后，B 可在独立接收环境使用：

```bash
env JT_BACKEND=acl JITTOR_VLLM_PLATFORM=acl \
  JITTOR_VLLM_ACL_HTTP=1 JITTOR_VLLM_ACL_POOLING_ENGINE=1 \
  JITTOR_VLLM_ACL_BASIC_ENGINE=0 JITTOR_VLLM_ACL_GREEDY_ENGINE=1 \
  JITTOR_VLLM_EXPERIMENTAL_ENGINE=1 VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_ENABLE_V1_MULTIPROCESSING=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  jittor-vllm-acl --host-check-only serve /path/to/Qwen3-0.6B \
  --runner pooling --convert embed --dtype bfloat16 --enforce-eager \
  --max-model-len 128 --gpu-memory-utilization 0.25
```

实际服务沿用相同参数，移除 `--host-check-only`。运行前仍须实时设备准入、
明确的物理设备分配、匹配 Core、零 fallback 和原始 worker 身份握手。
不得复用不匹配的 fb556 Core。新的 Adapter Python 修改不另需重建 3b97 Core。
保留当前第68组已接收候选；本候选不要求中断或替换其待执行任务。

新接入通过真正的 meta 存储运行原始 `no_init_weights`，不会安装旧的
输出头退休 hook。Matryoshka、dimensions、模型及 tokenizer 能力检查保持
原始语义；普通 Qwen3 不因此支持 `dimensions=32`。

Pooling bytes 响应在已激活的 CPU 或显式 ACL Pooling 配置下，将真实 Tensor
形状容器转换为可 JSON 序列化的整数元组。原始编码器生成的全部字节保持不变，
同时检查 shape、字节数、index、dtype、endianness 及偏移。模块、源码 SHA、
已加载函数代码与 Jittor Tensor 所有者均受检查；CUDA 与外来 Torch 不处理。

真实 CPU 组件回归覆盖已知小型 Embedding、原始 LastPool/EmbeddingPoolerHead、
独立 spawn worker、OpenAI SDK、base64/bytes/bytes_only 的 FP32/FP16/BF16
及三种字节序、错误传播、后续请求恢复与自然退出。它不是完整 vLLM AsyncMP
Engine 或 NPU 验收。

原始 Pooling HTTP 客户端要求 FP8 线格式，并不要求服务器创建 FP8 Tensor。
在相同的已激活 CPU 或显式 ACL Pooling 配置下，专用编码器将原始服务路径
已暂存到 CPU 的真实推理输出编码成 E4M3fn/E5M2 字节；不执行模型计算、不隐式
迁移设备、不创建 FP8 Tensor，也不改变其他编码格式。输入仅接受无梯度的真实
CPU FP16/BF16/FP32 Tensor。算法与固定 Native Torch 2.13.0+cpu 的舍入、
饱和、NaN 和符号语义一致，参考头文件 SHA 及其 wheel RECORD 均受检查。
实际 Native Torch 客户端使用原始解码器读取 FP8 字节。框架通用
Tensor.to(FP8) 仍明确不支持；服务端线格式编码不代表 FP8 计算能力。
真实模型服务、Matryoshka 和相应完整 Support 合同仍须分别取得证据。


### 实验性 V2 trace 组件

显式设置 `JITTOR_VLLM_TRACE_REPLAY_COMPONENT=1` 后，在已激活的 CPU 或明确
选择 ACL 的前端接入固定 vLLM 0.29 的请求状态、采样元数据、greedy 采样、
trace token 覆盖、选中 token 的 logprob/rank 及采样/拒绝计数。检查发行与
模块版本、原件 SHA、已加载调用对象、前端所有权及当前 Core。ACL 操作数还
必须通过已有 SDK 认证的 Tensor 驻留检查。默认及 CUDA 路径不变。

Host 元数据持有真实可写 DataView allocation；发布后是明确同步的独立后端
快照，不宣称 UVA 或 CPU/设备零拷贝别名。分行暂存写入保留其他设备已更新的行。
原始 RequestState 与 Sampler 方法保留请求映射、分块 prefill 计数及先覆盖
trace token、再计算其真实 logprob 的顺序。

真实 CPU 回归将小模型实际生成的 token 经原始 Msgpack 编码器保存并读回，
在原 V2 Sampler 中强制重放；另一条指定 trace 会改变后续真实模型输入。
logits、logprob 和 rank 对照 Native Torch。这是组件回归，不能代替原 OPT
模型、完整 V2 Engine 或第58组官方验收。

组件新增非零 temperature 的 FP32 Gumbel，使用真实后端 Tensor 运算实现
Philox-4x32-10。请求seed/position确定无状态随机流，词表ID确定draw；十轮
计数、unsigned word乘法、signed-fold uniform映射及draft位置盐遵循
[Triton3.5.0原始算法](https://github.com/triton-lang/triton/blob/v3.5.0/python/triton/language/random.py)
和固定vLLM Gumbel源码。没有实现私有Generator、全局RNG reservation或猜测offset/discard。

unsigned乘法使用实际int64 Tensor的有界16位部分积，避免signed溢出。已知
Random123向量与独立Native Torch FP32对照覆盖计数、转换、温度、请求映射与
draft盐。非零温度FP64及draft/logits-cache协议仍明确拒绝。正式warmup不跳过，
单独启用采样组件不开放V2 Engine；完整model-runner与正式warmup接入
不能由本采样组件代替。原第58组示例仍待完整NPU验收，不宣称异步UVA、图或设备能力。

### V2 BlockTable显式发布组件

显式trace组件增加单KV组、无context parallel的原BlockTables构造及发布。保留原append、kernel block拆分、dummy/warmup辅助方法；用真实后端Tensor执行gather/slot映射，保留真实行尾、padding、显式输出及错误身份拒绝。Host存储是原生DataView，设备快照在发布后独立，不声称UVA或异步/图捕获。多KV组和CP仍明确不支持；单独组件不开放V2 Engine，真实ACL/完整第58组待独立验收。

### V2输入与请求更新组件

同一显式trace profile保留原InputBatch/RequestState及调用顺序，适配原prefill/lookahead、position/seq_len padding、采样与draft输入拼接、logits行映射和post-update提交。真实后端Tensor承载token、计数及重复token频次；在写入前检查请求、容量、边界及来源，负请求行按原post-update语义跳过。CPU定向回归包括分块prefill到decode、请求slot复用和原dummy context辅助流程。同步标量路由与显式发布不提供UVA、异步或图能力；这些组件通过不等于原OPT正式warmup或完整V2 Engine通过，现有准入门禁保留。


该profile还提供原正式warmup实际使用的prompt/output直方图、repetition/frequency/presence penalty、grammar bitmask、allowed-token/logit-bias/min-token恢复、bad-word后缀及draft匹配、temperature/min-p与shifted prompt-logprob目标。保留原Sampler、top-k/top-p、logprob、请求更新和warmup配置；不替换随机结果。原类的独立globals快照在绑定真实运算provider后创建。

CPU Host集成通过公开vLLM attention registry选择真实张量causal attention，KV采用该provider一致读写的`[blocks, heads, tokens, K||V]`布局，保留strided allocation；同步输出持有独立真实Tensor快照并使用原get_output转换。CPU不伪装ATen AMX/oneDNN或CUDA流，ACL/CUDA流代码不改。只支持未量化decoder、无CP/spec/EP；不提供异步或图捕获保证。

原OPT的V2 Runner类构造、权重加载、KV初始化及未经删减的原warmup函数可以在匹配CPU Core上单独验证。这种组件入口使用基础VllmConfig，不能冒充公开LLM/V2 Engine或原第58组工作流；单独组件不更改原Triton准入，真实ACL完整执行仍待独立完成；下述CPU profile另行接入真实Worker/provider。

### 显式 CPU V2 Engine Host 验证

`JITTOR_VLLM_TRACE_CPU_ENGINE=1` 在同一 trace profile 下提供真实 `WorkerBase` 实现。必须显式选择 `worker_cls="jittor_vllm.trace_cpu_worker.TraceCPUWorker"`、CPU、FP32 OPT、单 rank uni、同步 eager、关闭 prefix caching，并设置 `JT_AUTO_GRAPH_REPLAY=0`。不导入原 CPU Worker 的 placeholder shim，不修改 Torch 命名空间或 `HAS_TRITON`；只在精确 vLLM 源码与真实 CPU provider 合同成立时提供独立的准入条件，原不支持特性校验保留。模型执行始终使用原 V2 Runner，保留原 profile、完整 warmup、调度器、请求状态更新与 shutdown。

forward context 中的动态 KV 元数据不能进入 Jittor 自动图重放；未显式禁用时在缓存写入前拒绝。读取引用的 KV block 时建立独立快照，固定 compat 的单输入 cat 返回原对象，因此该分支显式 clone，避免把快照保留成可写缓存的别名。不复制整份多层 cache。

实际公开 `LLM` Host 检查使用本地原 OPT-125m 权重、FP32、context 32、并发上限 2、64 MiB KV 预算，完成原完整 warmup、8 Token 正常生成、真实 Msgpack trace 写入/读取及原示例函数的 8 Token replay。两次输出 Token、logprob、rank 一致，原 EngineCore shutdown 返回，进程自然退出 0、fallback 0，复用匹配 CPU Core。该有界 CPU 配置与原始完整 NPU Support58 验收分开记录。

原先严格对照 Native FP32 log_softmax 的两个失败保留。对同一真实 logits，Native FP32 归约与其 FP64 结果存在约 6.7e-5 差异；Adapter 输出匹配稳定 FP64 对照，16 项逐 Token 检查通过。没有为匹配该舍入差异修改算法或放宽原断言。ACL V2 Worker/完整模型路径的新增候选见下节，真机尚未验收，不能据此宣布 NPU trace replay 或完整 Support58 PASS。


### ACL V2 Engine 候选

在 trace 组件之外显式选择 `JITTOR_VLLM_TRACE_ACL_ENGINE=1`，由
`jittor_vllm.trace_acl_worker.TraceACLWorker` 接入原始 V2 Runner、Scheduler、
RequestState、Sampler 和完整原 warmup。初始范围为单卡、单 rank、uni、Eager、
FP32 原始 OPT-125m；拒绝 CP、speculation、LoRA、量化、异步调度、图及 prefix caching。
固定 Framework `3b97c9c6` 尚不含独立的 BF16 标量升型修复，本配置的自动 dtype
明确选择 FP32，不隐式转换模型中间结果。CUDA 与 ACL V1 默认路径不变。

设备初始化验证真实 SDK user/logical/physical 双向映射和显式分配；内存预算由
实际 ACL driver free/total、SFRL 及原始 profiling 结果计算。CUSTOM attention
直接调用公开 Jittor paged attention，并复用原始 head-major KV 分配及现有 ACL
逐槽写入、引用块紧凑读取；不执行 Host attention。自动图重放必须关闭。
输出在真实同步后显式复制到 CPU，保留原始 V2 get_output 的计数、logprob/rank
和错误处理；不宣称独立物理流或异步 Event 能力。

`python -m jittor_vllm.trace_acl_entry` 接收原始 `trace_replay_offline.py` 及其
CLI 参数，调用未修改的 build_llm、正常八 Token 生成和 replay 函数；将真实
生成序列用原始 Msgpack 编码器写文件、读回后重放，最后显式调用原始 shutdown。
`--host-check-only` 检查正式依赖来源、原文件 SHA、原参数及已有固定模型资产，
不加载 Core、不查询设备。完整命令及必要环境由交接文件提供。

本轮仅完成 Host 接入与拒绝合同，ACL profiling/warmup、Tensor/KV 真实计算、
Token/logprob、trace 往返及自然退出仍须 B2 真机验收。Python-only 修改不要求
重建相同 Framework 的 ACL Core；B 必须独立核验现有 Core source-current。
历史两项 Native FP32 严格对照 FAIL 保留；相同 logits 的 FP32/FP64 参考及误差
须分别记录，不能为了参考舍入修改算法或放宽原始阈值。Support58 尚未 PASS。
