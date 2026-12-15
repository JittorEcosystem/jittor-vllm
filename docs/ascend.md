# Ascend ACL 与受限 RMSNorm 候选

[English](ascend.en.md) · [开发约定](development.md)

本独立开发组合将 Jittor 与 compat 固定至
`f2b5739f149f80c13d696f45f6c282bcee115296`（2.0.2），依赖尚未合入的原生
Meta/dispatch 及 Python FakeTensor、functionalization、推理 AOT 修改。
受限 RMSNorm 的 CPU 验证不等于 ACL 执行通过；仍须匹配的 ACL Core 及独立真机验收。
现有生产候选及 Support 记录不变。下文保留历史候选及其原始限制，旧 pin 和旧设备结果
不能用来认证本组合。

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

## 无模型算子配置

原始 vLLM `default_vllm_config` fixture 使用 `VllmConfig()` 建立算子上下文。
平台仅在 `model_config` 字段明确存在且为 `None` 时直接返回，不修改配置，
也不进入任何模型 profile。缺少该字段或任何非 `None` 值仍走原有模型门禁；
设备、Core、SDK 映射、Tensor 归属及零回退检查保持原样。此 Python 准入修复
不改变 Framework 依赖或 Core 源码，不代表原始算子或设备验收通过。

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
`242b11e8b4f5e4ad56ccf9387ca50534044b72d4`，使用原始 Worker、模型加载、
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


## 原始 Tensorizer serialize 的只读元数据联网策略

原始导出器使用 HfApi.snapshot_download 填充新的 local_dir。固定 SDK 在全局
离线模式下无法完成该操作，即使全部文件已在真实缓存中。仅对此固定源码的
serialize 入口，显式设置 JITTOR_VLLM_ACL_TENSORIZER_METADATA_ONLY=1，
并在导入 Hugging Face 前设置 HF_HUB_OFFLINE=0。TRANSFORMERS_OFFLINE
保持1；模型及来源查询仍使用固定 revision 和 local_files_only=True。

使用 SDK 公共客户端的 request/response hooks，仅允许固定 OPT 模型的元数据
GET、HEAD及其认证重定向，检查解析出的提交身份，并拒绝全部文件 body GET。
保留调用者原有 factory、代理、认证、transport 和 hooks；不修改 SDK 函数、
缓存常量或原始导出参数。缺少真实缓存文件时明确失败，不是开放下载模式。

继续通过 jittor-vllm-acl example 执行未修改的原始示例。进入 deserialize 或
HTTP serve 前清除元数据策略标志，原有离线合同保持。修复仅涉及 Adapter Python，
不改变 Framework/C++ 或增加 Core 要求；仅复用 B 独立认证为 source-current 的
3b97 Core。Host公共入口及真实 SDK 缓存复制通过，不等于第68组或NPU完整通过。


### 固定来源的 Jina V3 Matryoshka 候选

新增显式 `JITTOR_VLLM_ACL_JINA_V3=1` 配置，保留原始
`jinaai/jina-embeddings-v3` 架构、上游 RobertaEmbeddingModel/JinaRobertaModel、
checkpoint 内私有 LoRA 合并、MEAN Pooling、合法 Matryoshka 维度及归一化。
固定模型 revision `ab036b023d30b4d1138c4c3bfa9f0c445ab455d6` 和配置代码
revision `bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3`，检查真实原始 config、
Pooling 文件、配置类源码及 safetensors 内容身份。仅有 XLM-R 标签或维度列表
不能通过准入。

该 encoder 使用分段双向注意力，不需要 KV Cache；不能套用 Qwen 的 paged-KV
解码路径。新的固定源码 EncoderOnlyAttention forward 使用真实前端后端计算
和原 forward context 的序列边界，拒绝量化、因果、GQA 及 speculative 变体。
不伪造通用能力、模型注册、Torch 命名空间或官方示例。原无 metadata 的 profiling
行为保留，未移除正式 Engine/pooler warmup。默认、CUDA 及既有 Qwen 路径不变。

真实 Host 验证使用两层、hidden128 的小结构和已知小权重，执行原始 LoRA 合并、
Pooler、32维输出及响应编码；不能代替预训练 Jina 质量或 NPU 验收。仅 CPU
开发配置选择真实的未打包前端 GEMM，避免探测未提供的 AMX/oneDNN，不宣称
这些 kernel 可用。

B 独立取得并核验原模型/Tokenizer 资产后，可接收本 Adapter 并复用来源匹配的
3b97 ACL Core。Python Adapter 更新不要求新 Core；保留实际 Framework 安装
路径、Core/stamp 及资源、SDK、fallback、Worker 全部门禁。本候选不包含完整权重。

原服务入口除既有显式 V1/spawn/uni 策略外，选择 ACL_HTTP=1、
ACL_POOLING_ENGINE=1，使用原公开 `serve <snapshot> --trust-remote-code
--revision <模型revision> --code-revision <代码revision> --runner pooling`。
保留自动转换，不对原生 embedding 架构强制 convert=embed。

公开 `example <原始 embed_matryoshka_fy_offline.py> -- <原始参数>` 入口也接入
该精确原件；离线执行使用 HTTP=0、V1 multiprocessing=0。model/revision/
code-revision 均为原公开参数，六个 prompt 和 dimensions32 不改。正式预检必须
具有原权重，因此配置级 Host fixture 不能制造准入成功。完整第11组仍待 B 的
真实预训练离线和 HTTP 验收；不据此推断第55/69组不同任务及插件支持。

该公开离线入口分别核验 `embed_jina_embeddings_v3_offline.py` 与
`embed_matryoshka_fy_offline.py` 的精确文件名及完整源码 SHA。前者保留原
`llm.embed(prompts)` 默认 1024 维输出，后者保留原
`PoolingParams(dimensions=32)`；不会重写参数或替换示例。两者均须通过相同的
完整权重、Tokenizer 及模型/代码 revision 门禁。legacy pooling 退役路径的两处
公开注册 API 源码绑定与正式 bcaf Framework 对齐，原所有权与源码拒错检查保留。
Host 来源准入不代表这两个完整设备工作流或数值验收通过。

### 原始EngineCore Tensor传输兼容

在实际owned CPU/ACL配置中，仅将Msgpack Tensor的shape元数据转换为标准tuple，
并与原生Var shape descriptor对照。原始固定源码编码器继续产生inline Ext、
外部缓冲或OOB consumer元数据，dtype和数据字节不变，不启用不安全pickle。
OOB consumer仍收到原始Tensor对象。标量仅在vLLM raw-data helper内部使用真实
单元素view表达原生flatten语义，不修改Framework全局API。编码/解码及源码漂移、
伪造shape拒绝均以实际Native Torch/vLLM原始协议对照。

该修复用于真实EngineCore Pooling输出及其他Tensor消息，不独立等于完整HTTP/
AsyncMP、模型或NPU验收通过。

Jina公开serve入口同时接纳原始repo ID与本地snapshot。repo解析固定revision并使用真正snapshot_download(local_files_only=True)，不会下载缺失权重。两个公开入口保留原始参数，并在runtime加载前要求模型及代码revision准确配对。仅配置缓存仍必须被真实safetensors/Tokenizer资产门禁拒绝，不视为完整生产Host准入。

Tensorizer元数据策略将原SDK针对固定OPT模型的`tree/main`目录GET显式绑定至冻结revision，保留query、认证和原transport；不开放main浮动目录或文件body GET。拒绝消息记录脱敏method/host/path，避免首错丢失实际拒绝位置。

HTTP general plugin区分两种原生进程角色：源码、实际命令、原`_run`调用栈和内核父身份均经过验证的registry检查进程可以执行元数据检查，但不会获取模型scope或EngineCore回执。真正EngineCore仍要求原spawn、前端所有权、SDK及Tensor/Core合同；普通exec子进程不能借用registry例外。

### 匹配 Meta 退役及 Tokenizer 元数据目录

显式 ACL Pooling 服务固定原始 no_init_weights 源码及两处明确丢弃权重数据的调用。Framework 3b97 尚不支持通用 Module.to("meta")；这两处改用真实公开 Module.to_empty(device="meta")。原注册 hook、占位转发、异常和递归保留；真实参数、buffer、梯度成为无存储的 Meta Tensor，共享输入 embedding 保持原存储。这不宣称通用 Module.to 支持，也不使用仅释放引用的旧退役实现；公开 provider 的源码及归属受检查。

原 Tensorizer 序列化还查询可选 additional_chat_templates 目录。仅允许该精确元数据目录和仓库根目录；main 请求绑定冻结模型 revision。真实目录 404 交原 SDK 正常转换错误，不伪造空目录或 chat template。模型正文 GET、其他目录、外部 revision/host 和不安全协议仍拒绝。


### 已注册子模块与隐藏引用

当前候选在原 Meta/dispatch 框架上增加真实的子模块注册表语义：正常属性赋值及
`_modules` 写入注册子模块，直接存入 `__dict__` 的隐藏引用不参与子模块遍历。
这保留 vLLM `StageMissingLayer` 隐藏的已退休 meta 层，避免原权重后处理读取
不存在的数据；真实注册参数仍正常遍历和加载，meta 到 CPU 的数据读取仍拒绝。
历史生产组合固定到 `242b11e8b4f5e4ad56ccf9387ca50534044b72d4`，其安装检查同时核验
原 Meta 源码及 `_core/module.py`。该增量仅涉及 Python；相对父提交 3b97c9c6
没有 C++/生成器输入变更。是否可复用现有 Core 仍以实际安装路径、ABI 及
source-current 检查为准，不修改 stamp。Host 验证不代表真实 NPU 服务通过。

真实 meta Tensor 的复制及pickle仅重建无存储元数据；保留dtype、形状、稠密步幅、leaf及Python状态。尚不能保持的非稠密布局明确拒绝，meta数据仍不可读。

新的 Framework 依赖补齐真实 `Module.to("meta")`：通过 `_apply` 转换注册参数、梯度及 buffer，释放目标存储并保留元数据；从 meta 复制数值仍拒绝，需使用 `to_empty` 后加载真实权重。该修复用于原始模型构造/加载，不在前向中伪造已加载权重。冻结的 `642a230a`/`316e322c` 历史证据保留；新候选的 Host 验证和真实 NPU 验收分别记录。

### Tensorizer 请求的 Eager 维度标记

历史生产依赖包含官方 `9d17df5a` 的不改写回迁 `242b11e8`。原始 Sampler.gather_logprobs 的 `mark_unbacked` 调用保留，由 Framework 自有的 `torch._dynamo.decorators` 记录 Tensor 维度元数据。安装门禁核验该实现的完整源码 SHA；不会在 Adapter 注入 Dynamo 模块。高级约束显式报错，不宣称支持 Dynamo 编译、重编译计数或动态 AOT。该增量仅修改 Python，不改变 Core 源码；既有 Core 仍须独立通过实际 source-current、ABI 及 stamp 核验。Host Sampler 验证不等于 NPU 完整工作流通过。

### 独立有界 RMS inference 组合

此独立开发组合固定到 `chk0410/jittor` fork Framework `af2f8d1643ae94184d3a16dd69eec885d41cf5bd`，在冻结 Adapter `37b3a93` 上继续整合官方 `32c79bbf`。冻结 `bc6d/37` 的23个CPU节点、92项opcheck与24项收集证据保留，不能直接视为新组合的已安装验收。新组合的真实CPU四项整合回归已通过；完整受影响检查及统一安装验证另行记录。原生C++/后端输入相对 `bc6d` 逐字节相同；仅在实际来源、ABI、配置及原stamp证明精确匹配时才能复用合法Core，否则由B独立构建，不复制或编辑stamp。完整发行来源、wheel/source payload及48个native/Meta/Fake/HOP/AOT/FX文件继续绑定，不使用依赖override、runtime别名或版本替换。

范围仅为原 RMSNorm standalone 消费者与有界无梯度 inference 检查。真实 Meta 逻辑 `npu:N` 元数据与 CPU 执行不证明实际 ACL；B 仍须独立匹配 source-current ACL Core 并取得真实设备证据。此候选不包含或声明 AA9D 特殊自有 SDK 返回捕获保证。原 Engine/provider 来源拒绝门及模型失败保留，不能继承其他 Framework pin 的模型或服务验收。


当前后续候选固定到 Framework f2b5739f149f80c13d696f45f6c282bcee115296（仍为 Draft PR #18483），恢复 Linear 参数分配及 reset hook 前的真实 Module 初始化。沿用现有可写参数、buffer及子模块视图，不伪造字典，不改变 Meta/dtype 分配。先前 AF/d708 的23项CPU、92项opcheck及24项收集记录仍归属旧组合；新组合必须独立复验，不能继承为NPU通过。匹配Core要求不变：核验实际来源、ABI、配置与原stamp，不复制或编辑stamp。

## ACL来源检查的Host开销

当前候选固定到含并发fresh扫描的Framework提交`955e57ffac13514a4523bb3ee8df35029fc0f1ac`。
逐次来源检查保留，ACL源码根使用最多四个Host线程并发遍历，不缓存成功身份或文件列表。
Host计时不能替代原始HTTP超时及真实推理验收。安装包核验包含编译器源码SHA；
编译器属于Core生成器身份，须使用正常bootstrap完成匹配核验，不手改旧stamp。

## ACL Fused Add RMSNorm原地写回

显式ACL路径的私有vLLM算子使用公开`copy_`写回归一化结果与residual，保留两个目标
Tensor的既有存储。原生`assign`会重绑Var，不能满足`maybe_inplace`的指针合同。
算术仍使用同一公开`jt.nn.fused_add_rms_norm`，不修改精度、权重或容差；非目标
路径保持原逻辑。CPU别名对照不能代替官方ACL数值、mutation及原始指针断言验收。

## ACL Attention状态合并

显式ACL接入为固定vLLM的`_C.merge_attn_states`注册真实公开Jittor运算。输入与输出保持`[tokens,heads,head_size]`，LSE保持FP32的`[heads,tokens]`及自然对数单位；权重与合并在FP32计算后转换到原输出精度。保留输出存储及别名，不修改输入。前缀边界以外直接复制suffix及其原始LSE；两侧空状态沿用原C++接口的prefix值和负无穷LSE。支持FP32、FP16、BF16及逻辑strided视图，保持原head打包对齐约束。

该接入复用严格ACL来源及当前用户设备合同；CPU/default不注册此新增算子。带`output_scale`的FP8输出在写入前明确拒绝；这不构成Triton provider、分块Attention或完整工作流支持声明。Host算术及注册回归不能代替原始官方ACL节点复验。
