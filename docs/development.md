# 开发与维护

[English](development.en.md) · [文档首页](index.md)

## 代码边界

每个下游库独立发行 adapter。通用算子、存储和设备能力归 Jittor；Torch 公共接口与语义归 compat；本仓只维护 vLLM 特有的接入。

`jittor.module_patches` 提供 before-import / after-import 注册，使用公开事务处理所有权与回滚。`vllm.general_plugins` 提供 worker 运行检查。不得修改框架命名空间来伪装支持。

## 注意力后端与图重放限制

vLLM 0.29 的 FlashAttention 后端按 `[blocks, kv_heads, block_size, 2*head_dim]` 组织 KV 缓存，而本仓的 paged attention 读取 `[blocks, 2, block_size, kv_heads, head_dim]`；两者不是同一个内存排列，因此默认后端为 `TRITON_ATTN`。Triton 内核对 Jittor 自动图重放是 opaque 操作（trace 中出现 Triton launch 时重放拒绝捕获），解码步的模型图因此每步重建，这是当前离线生成的性能上限。

不要为 vLLM 服务开启自动图重放。注意力元数据（block table、slot mapping、序列长度）保存在 forward context 中，不在模型调用的参数里；重放会冻结首次捕获的元数据，随后从过期的缓存位置解码（实测输出会退化为重复短语）。实验性 Jittor 解码路径（`JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1`）要求启动时 `JT_AUTO_GRAPH_REPLAY=0`；重放开启时该路径拒绝安装。该解码路径在 prompt 处理结束后为每层维护一份连续镜像缓存：vLLM 传入的分层缓存是跨步视图，Jittor 对它的高级索引写入和 gather 会转置整张页表，镜像让两者退化为普通拷贝（离线生成 batch1 19.3→26.1 tok/s，batch8 136.1→175.3 tok/s，token ids 与不启用时一致）。`JITTOR_VLLM_DECODE_MIRROR=0` 可关闭镜像。解码注意力本身也已融合为每层一个 CUDA kernel（页表 gather、布局变换、带掩码 softmax 与两次 matmul 合为一次发射），`JITTOR_VLLM_FUSED_ATTN=0` 可关闭；离线生成 batch1 30.0→33.5、batch8 195.9→220.6 tok/s，token ids 与未融合时一致。Qwen3 的 q/k RMSNorm 与 RoPE 也各融合成一个 CUDA kernel（`JITTOR_VLLM_QK_FUSED=0` 可关闭；KV 写入按 step 复用同一 slot mapping 的块/偏移拆分（`JITTOR_VLLM_SPLIT_CACHE=0` 可关闭），同作业 A/B 约 +3%。），batch1 33.5→42.9、batch8 220.6→275.6 tok/s，token ids 同样一致。qkv 投影后的 split 与 q/k Norm+RoPE 也已合并为一个三输出 kernel（`JITTOR_VLLM_QKV_FUSED=0` 可关闭），batch1 46.7→49.0、batch8 301.5→323.8 tok/s，ids 一致。注意力结果的形状已与输出缓冲一致时直接赋值、跳过恒等 reshape（交替 A/B 下 batch1 序列时间 -7%、batch8 -2.5%）。形状一致时改为直接交换缓冲区（`output.swap`，`JITTOR_VLLM_OUT_SWAP=0` 可关闭）：交替 A/B 下 batch1 序列时间再 -3.4%、batch8 -3%。由于该方式每步复制整层镜像，仅在单层缓存 ≤16 MiB 且 float32 时启用（`JITTOR_VLLM_COPY_SCATTER_MAX_BYTES` 可调），大缓存自动回退到就地写 + sync。注意力的结果写回改用缓冲区重绑定（`JITTOR_VLLM_OUT_ASSIGN=0` 可关闭），同一进程交替 A/B 下 batch1 时间 -3.3%、batch8 时间 -2.7%。decode 的 KV 写入改为函数式 copy-scatter（返回更新后的镜像，依赖由图跟踪，去掉逐层 setitem+assign+sync；`JITTOR_VLLM_COPY_SCATTER=0` 可关闭）：同进程交替 A/B 下 batch1 1.288→1.064 s（+17%）、batch8 1.562→1.280 s（+18%），ids 一致。该 copy-scatter 与解码注意力现已合并为一个双输出 kernel：同一发射既返回更新后的镜像，也返回本步注意力结果（当前位置的 K/V 直接取 kernel 入参）；每层少一次 kernel 发射，交替 A/B 下 batch1 1.096→1.059 s、batch8 1.295→1.270 s（+2.0%），ids 一致。`JITTOR_VLLM_FUSED_ATTN_COPY=0` 可关闭，关闭后回到先 copy-scatter 再注意力的两次发射。其后的解码步骤把这层缓存作为 `jt.code` 的显式输出原地写入（首步仍用拷贝路径生成一个原生镜像，之后只写 R 行；`JITTOR_VLLM_INPLACE_UPDATE=0` 可关闭）：交替 A/B 下 batch8 1.2895→1.2726 s（+1.3%），ids 一致。解码 kernel 的并发数与令牌数不再写进源码，而由输入 shape 在运行时提供：JIT 缓存以源码+形状为键，内联这些值会让每个新并发数各触发一次编译（实测单次约 3.3 s），改用 `in0_shape0` 后同一 kernel 跨并发数复用（首次 3.3 s，之后 <1 ms），生成 ids 不变。

## 仓库作为模板

复用目录职责、测试分层、记录格式和校验流程。新仓库替换包名、入口、上游版本与固定提交，并使用自己的测试结果生成支持表。

| 内容 | 唯一维护位置 |
|---|---|
| 安装版本与源码约束 | `pyproject.toml`、`compatibility.json`（CI 核对一致） |
| 上游原件与来源 | `upstream/vllm/`、`upstream/lock.json` |
| 上游来源目录 | `upstream/catalog.json` |
| 功能 × 芯片声明 | `support/scope.json` |
| 当前验收节点与版本 | `support/results.json` |
| 人可读支持表 | 自动生成的 `docs/support.md` / `support.en.md` |
| 原始日志、缓存、模型、测速结果 | 仓外运行目录 |

记录字段见 [support 说明](../support/README.md)。

## 更新流程

1. 同步远端并保留本地修改，记录源码基线。
2. 固定上游版本及提交；更新官方快照时保留原断言、fixtures 和许可证，以逐文件哈希校验。
3. 运行最小复现，把缺口修到正确仓库。不同后端使用独立缓存，首次 JIT 串行执行。
4. 在目标芯片上执行真实测试，参考使用独立原生框架。记录硬件与实际设备放置。
5. 更新当前 `results.json` 与对应场景的 backend 记录，注明硬件、版本和测试节点。
6. 运行下面的检查，提交变更；历史结果通过 Git 追溯。

```bash
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/check_compatibility.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

wheel 仅携带运行实现；sdist 携带测试、文档和支持配置。新增 backend 时同时更新证据格式、表格、设备执行器和负向测试。

支持表按单测与示例任务分组，配置明细和设备证据见验证记录。

[Ascend ACL 单仓库候选](ascend.md) 给出官方框架 pin 下的算子范围与模型阻塞边界。

## 显式 CPU 稠密矩阵乘法

在真实 CPU profile（`JT_BACKEND=cpu`、`JITTOR_VLLM_PLATFORM=cpu`）下，`JITTOR_VLLM_CPU_UNQUANTIZED_GEMM=1` 让固定版本 vLLM 的非量化权重后处理选择公共 `torch.nn.functional.linear`。原 Jina CPU profile 复用同一实现。该路径保留真实 Parameter，不宣称 AMX、oneDNN 或打包权重能力；后续替换 Parameter 时使用新权重。退休层的 meta 参数沿用上游仅登记算子的分支，不读取或物化无存储权重。实际稠密参数只接受 CPU FP32/FP16/BF16 矩阵。

这是权重后处理与 CPU GEMM 接入，不代表原 CPUWorker、AsyncMP 服务或任何加速器完整验收。原 CPUWorker 的占位流/事件 shim 不属于此接入。

## 显式 CPU Pooling Worker

`JITTOR_VLLM_CPU_POOLING_ENGINE=1` 配合 Jina profile 和公开 `worker_cls=jittor_vllm.cpu_pooling_worker.CPUPoolingWorker`，接入原始 V1 GPUModelRunner 的模型加载、完整 profile/warmup、请求调度及 pooling；Worker 使用真实 CPU 同步与单 rank MPI 生命周期。只接受固定正式 Jina 权重、同步 eager、uni executor、完整非因果请求，拒绝缓存前缀、分块、量化、分布式和 speculative 配置。CPU FP32、FP16、BF16 的准入与相应精度的实际模型验收分开。

CPU metadata provider 保留真实序列边界，并将 ndarray 缓冲区绑定到公开 native DataView 的真实可写存储租约。没有导入原 CPUWorker 的占位流/事件 shim，也不改动 ACL/CUDA 分支。必须保留原模型 revision、dtype、维度和 normalize 合同；开发 FP32 运行不能替代原默认 auto 入口验收。原 HTTP/AsyncMP 与设备验收需各自实际证据。

## 显式 CPU 因果模型 Worker

`JITTOR_VLLM_CPU_CAUSAL_ENGINE=1`、`JITTOR_VLLM_CPU_UNQUANTIZED_GEMM=1` 与两个 CPU 后端标志选择公开 `CPUCausalPlatform` / `CPUCausalWorker`，仅接入未量化 OPT-125m 的真实 V1 Runner。平台插件需包含在 `VLLM_PLUGINS=jittor_vllm_runtime_guard,jittor_vllm_acl` 中；不要同时使用绕过插件选择的 `VLLM_TARGET_DEVICE=cpu`。实际 CPU Core 必须来源匹配，`JT_AUTO_GRAPH_REPLAY=0`。这不是 ACL 或 V2 支持声明。

原始模型加载、profiling、完整 warmup、调度和 sampler 保留；Worker 提供真实 CPU 同步、单 rank MPI 生命周期及独立可写 KV 缓存。CPU 注意力使用 `[blocks, heads, tokens, K||V]`，读取当前元数据和独立块快照。只接受真实 `auto` / `tensorizer` 权重加载，拒绝 dummy、量化、多 rank、异步调度、分块、前缀缓存及 graph capture。Tensorizer 原加载器不恢复 CPU callable，Worker 对原始非量化 Linear/Embedding 方法执行正式后处理，仅登记已验证的 `F.linear`，保留已加载 Parameter。

默认值在原 EngineArgs 解析可选值之前设置：仅未指定的请求数/批量预算使用 CPU 默认；显式不支持功能被拒绝，显式模型长度、dtype、采样参数和 KV 预算不被改写。CPU 默认 eager、两条并行序列及 256 MiB KV 预算，分配前执行原 profile 并检查实际 Host 可用内存。原公开示例、真实 HTTP/AsyncMP 与数值验收仍须分别记录完整运行证据，不能以组件测试替代。

原 V1 slot-mapping registry 保留登记和键展开；CPU warmup 实际执行请求使用的同一精确 Host 元数据 provider，包含拆分 KV block。启动失败仅清理 Worker 自有通信组，并保留原始异常。
## ACL 完整词表权重加载

ACL 单卡未量化词表加载会先按原始 loader 的分片范围组合有效行与零补齐，再通过公开 `Parameter.copy_` 一次写入完整父权重。它保留 tied embedding/LM head 的同一 Parameter 身份，避免向 ACL 物化切片的 `.data` 副本写入。量化、packed、多卡和非匹配类型仍走原始 loader；通用 Framework 视图语义未修改。Host 数值回归不代表 ACL 或完整工作流验收。

此修复用于从原始 checkpoint 加载权重，不能恢复已经序列化为全零的旧词表。旧 Tensorizer 归档必须保留其原始结果，并通过原公开序列化入口重新生成、核对有效行及零补齐后，才能用于完整模型验收。

原公开 Tensorizer 序列化的附属文件阶段可显式选择 `JITTOR_VLLM_CPU_TENSORIZER_METADATA_ONLY=1`。它仅在上述 CPU 因果 profile 下复用固定模型 revision 的现有 metadata-only HTTP 策略；须在导入 HF SDK 前调用 `acl_tensorizer_metadata.launch_environment(original_serialize=True)`，并用 `metadata_requests(original_serialize=True)` 包围原始序列化入口。只允许已审查元数据 GET/HEAD，模型和附属文件正文仍须来自真实本地缓存，外部正文下载被拒绝。

## 原始演示 API Server

`jittor-vllm-acl example <原examples/applications/api_server/server.py> -- --model <已验证OPT归档> --load-format tensorizer --dtype bfloat16` 选择独立、精确源码限定的 AsyncMP 服务路径。它保留官方 server/client、`AsyncLLMEngine.from_engine_args`、原始 `/generate` 及逐行 JSON 流协议，不替换为 OpenAI API。HTTP 绑定前通过原客户端核验真实 Worker；保留原 launcher 的配置 timeout/drain，并在握手或 HTTP 异常及正常返回后清理原客户端。构造期失败保留原上游清理。Host 准入不能代替真实设备、原客户端两种模式和完整收尾验收。

## 显式 HTTP 输出任务收尾

显式 ACL HTTP 或上述 CPU Jina/因果开发 profile（`spawn`）在公开 after-import 事务中安装固定版本 `AsyncLLM.shutdown` 的受限包装。它保留完整原始 shutdown：manager 完成原 timeout/drain 后，在 BackgroundResources 关闭 transport 前，通过原 loop 调度函数检查真实 OutputProcessor 的未完成请求数。仅在消费 loop 上确认零 pending 时才调用原线程安全取消函数；若最后响应仍排队，则保留原处理和原错误。跨线程仅提交回调，不同步等待事件循环；同 loop 直接执行。普通 CUDA/default 不安装。

安装和调用均校验原发行版本、五个源文件及 wheel RECORD、加载函数和原 cleanup AST；公开事务回滚恢复两个原方法并移除所有权记录；尚未执行的回调在所有权退出后不再取消任务。取消错误在原清理成功时传播，原清理错误优先并保留异常 context；非 shutdown 的 EngineDeadError 不被过滤。原始上游 asyncio/真实 ZMQ 生命周期回归与实际模型/HTTP、设备验收分开，不能将历史服务错误日志改写为无异常 PASS。

原方法回放需要独立的 PyZMQ Host 环境及已存在的发行文件。它从完整原文件的编译结果读取 CodeType，不执行 vLLM 包初始化、构造模型或加载 Core：

```bash
python -I tools/check_async_shutdown_lifecycle.py \
  --vllm-site /path/to/existing/site-packages \
  --compat-source /path/to/installed/jittor/compat \
  --output /path/to/private/evidence
```

## ACL 来源元数据解析

私有来源检查仍在每次调用完整发现发行包、读取 METADATA/RECORD 并核对版本、WHEEL、目标 RECORD 条目、源码 SHA/size、路径所有权及实时对象。仅复用完整新读文本相同的 Name/RECORD 解析结果；未知发行类型回原公开解析器，RECORD 解析器或 CSV 配置变化使解析缓存失效。Name 缓存只保留当前成功枚举的输入，RECORD 只保留最近一个输入；不缓存来源验收结果，也不省略 Core 当前性检查。

每次扫描通过标准库 finder 的失效接口刷新发行目录清单，防止同时间戳新增或移除的冲突发行包被遗漏；内容解析缓存继续保留。

## 原始run-batch入口

公开ACL入口接受原始`run-batch -i INPUT -o OUTPUT --model <qualified OPT checkpoint> --load-format tensorizer`命令，并将完整参数交给未修改的vLLM CLI及batch runner。该接入复用现有受保护AsyncMP Worker握手、正式模型加载/warmup及原始context清理；不替换JSONL处理、请求参数、custom_id、输出或错误语义。模型准入仍限定已认证的OPT Tensorizer profile；原Llama示例、其他架构及远程/S3变体需要独立资产和完整验收，命令准入不表示这些功能通过。Host检查不加载Core、不执行推理。

## 原始单rank暂停与恢复入口

显式ACL basic AsyncMP profile可运行`jittor-vllm-acl example <原examples/features/pause_resume/pause_resume_offline.py> --`。入口核对原示例、AsyncLLM、EngineCore及Scheduler源码，复用真实spawn生命周期；保留原OPT模型ID、`dtype=auto`、30 Token随机采样、3秒暂停、原始断言和shutdown。模型资产仅从固定revision的已有本地HF缓存检查，不改写原示例参数。

该入口不要求Tensorizer归档或其加密依赖，也不将原异步示例按同步单进程脚本执行。仍保留basic模型、真实设备和来源门禁；DP4、V2及其它模型不在此入口范围。Host参数和来源回归不能证明真实暂停、Token或设备验收通过。

## 显式 ACL V1 grammar 掩码

现有 ACL basic、V1 且非 private Generator profile 对固定 vLLM 及 xgrammar 源码安装事务所有的 grammar provider。保留原始请求排序、speculative 行偏移、CPU 元数据暂存及异步设备拷贝；实际 logits 和掩码必须通过真实 ACL 驻留与前端所有权检查。仅将 signed int32 低 32 位解码实现为 int64 正整数位权与 BitwiseAnd，不修改设备名称或全局 xgrammar backend。

Native CPU 原 kernel 对照是数学及 Host 来源验证，不能代替 ACL 或 Support 整组验收。当前候选未取得 NPU 证据，不更改历史 PASS、FAIL 或 Support 计数。

V1 compact mask构造保留原Host暂存Tensor和pin_memory参数。Jittor的`.numpy()`是快照，因此组装后通过公开`copy_(torch.from_numpy(array))`写回，再进行原H2D拷贝；这里不依赖NumPy与Tensor共享内存。正式logits掩码运算仍在其原设备执行。
