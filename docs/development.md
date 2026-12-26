# 开发与维护

[English](development.en.md) · [文档首页](index.md)

### 固定Qwen3序列Reward的丢弃输出头

非量化Qwen3序列Reward在CUDA、FP32、pooling与`convert=classify`下复用丢弃输出头的CPU元数据边界，限定单标签、1024隐藏维、28层和151936词表的配置。仅替换被`StageMissingLayer`丢弃的LM输出头引用；真实Embedding、Transformer与训练好的score头保持原权重和加载路径。其他模型、dtype、量化和从LM token在线构造分类头均沿原实现。该适配不实现全局meta Tensor。完整官方离线与在线验收另行记录，不能由构造成功推定。

固定Qwen3-Reranker-0.6B另在CUDA、FP32、TP1/PP1、未量化与原始`no/yes`两Token分类转换配置下复用同一初始输出头元数据边界。模型维度、词表、tied配置及原始构造/加载helper源码和签名严格核验。上下文结束后的真实LM Head重建、Embedding共享、检查点加载、`yes-no`权重差及删除临时Head均保留上游路径；不将CPU元数据用于评分计算。此局部构造适配不等于完整Score功能通过。

## 代码边界

### Whisper Encoder的单音频批次维

固定vLLM 0.29的`WhisperEncoder.forward`本身支持二维单音频特征和三维批次特征。CUDA前端仅对全部为二维Jittor特征的输入增加只读单例批次维，沿原函数已有的三维Conv1d与`cat`路径输出相同的`(B,T,D)`结构；已有三维输入及其他后端保留原路径。不修改全局Conv1d、Tensor、模型权重或模块注册。原方法源码与签名受保护，安装可通过公开事务回滚。该形状兼容不代表完整语音模型的数值或转录正确性已验收，性能也未声明等价。

固定vLLM的`WhisperCausalConv1d.forward`另对非空二维CUDA FP32/FP16/BF16输入增加单例批次维，调用原方法后移除该维；原因果padding、两层卷积、编码器逐音频循环和变长时间轴拼接保持原实现，不转换计算dtype。CPU、其他dtype、三维及空输入沿原路径。模块、原卷积、padding和编码器源码及签名受保护，安装通过公开事务支持回滚；不修改Framework或全局Conv1d。验证范围仅为局部小张量的形状与数值对照，不代表完整Voxtral默认BF16模型、实时WebSocket或麦克风工作流恢复，也不声明性能等价。

### 固定Perses Dashboard的部署信封

`python -m jittor_vllm.perses_dashboard --official-yaml <原件路径>`默认输出原始资源的JSON表示。显式添加`--deployment-envelope native --project <项目>`时，仅将两个固定vLLM 0.29 YAML资源的`kind: PersesDashboard`转换为Perses 0.55原生API所需的`Dashboard`并设置项目；所有`spec`字段、顺序、变量、数据源和查询保持不变。命令要求环境已有PyYAML（vLLM依赖），不修改原件、不连接服务、不安装运行时补丁。源文件名与完整SHA均受保护；此兼容入口不代表原始`percli apply`已能直接接受该资源。导入和全部真实查询仍须单独验收，不据转换成功声明Support PASS。

每个下游库独立发行 adapter。通用算子、存储和设备能力归 Jittor；Torch 公共接口与语义归 compat；本仓只维护 vLLM 特有的接入。

`jittor.module_patches` 提供 before-import / after-import 注册，使用公开事务处理所有权与回滚。`vllm.general_plugins` 提供 worker 运行检查。不得修改框架命名空间来伪装支持。

## Qwen3.5-4B 显式推理路径

默认使用 `JITTOR_VLLM_QWEN35_MODE=off`。在导入 vLLM 前选择 `eager` 或 `graph`，配合 `JT_AUTO_GRAPH_REPLAY=0`，避免重复捕获。参见[单卡复现](benchmarks.md)。配套 Jittor 提交 `ef3f6e59ce561c605345289d2e4e298b7c3baa6a` 提供 `prepare_triton_call`、`InitializedOutput`、`storage_window`、`cublas_linear`、`prepare_bf16_linear` 和 `prepared_bf16_linear_bytes`。正式依赖仍固定在 `855ffe5c36df7d6063613deb0787871221728b45`，缺少所需接口。该实验需要另外构建核心与兼容层，不属于默认依赖的验收范围。

实验引擎导入固定版本的 Qwen GDN 模块时，先核对分发版本、整文件摘要、类名、方法名和装饰器语法。仅对 `prepare_gdn_attention_core_inputs` 移除要求 PyTorch 完整图编译的装饰器。布局变换保留原函数体。

`JITTOR_VLLM_QWEN35_PACKED=auto` 在建立解码器时检查公开内核接口、SM 8.9 和可用显存。先为预填充和工作区预留 2 GiB 加每个批内 token 上限 1 MiB，再按核心层的 `prepared_bf16_linear_bytes` 估算额外开销。设备上后续的其他分配可能改变可用容量。设为 `0` 可以关闭额外布局。

| `projection_layout` | 配套版本的额外显存 | 选择条件 |
|---|---:|---|
| `packed` | 6,323,609,600 字节 | 允许多个并发请求，全部布局可放入显存 |
| `partial` | 4,683,571,200 字节 | 只缓存内维为 2,560 的输入投影与词表权重。单请求引擎优先选择，显存不足以缓存全部投影时也可选择 |
| `dense` | 0 | 关闭布局、平台或接口不适用、容量不足，或单请求引擎缺少适用的向量内核 |

每个 8 × 128 分块为 1,024 个 BF16 权重各存 12 位信息。另用一个 32 位字记录最多三个需要修正指数位的位置。超出容量或数值范围时，直接读原矩阵对应块。乘法前恢复原始 BF16 位，保留大批量预填充需要的完整矩阵。重新加载权重时销毁旧的图和投影缓存。

权重存储无损，浮点归约顺序依然影响输出。2 至 8 行的目标投影在 Tensor Core 上按 K 维顺序使用 FP32 累加。单行加速只在实测的 128 个 SM 的 SM 8.9 配置下启用。输入投影使用 32 路交错累加，词表投影使用 16 路，均按步长减半合并。保留 cuBLAS 处理其他单行矩阵、未命中的形状和较大批次。改变 GPU、数学库或矩阵形状后需重新对照独立的原生 PyTorch。

仅对匹配固定版本源码摘要和网络布局的纯文本 BF16 模型启用，要求 V2、TP/PP/DP 均为 1、Triton 注意力、关闭前缀缓存和 vLLM 自身的图捕获。量化、LoRA、推测解码和多模态不进入这条路径。普通自回归吞吐与推测解码的支持状态相互独立。

32 层中有 24 层 Gated DeltaNet 和 8 层全注意力。解码时把 GDN 的 QKVZ 和 BA 投影合并为一次 BF16 矩阵乘，原参数仍指向各自的权重区间。预填充保留独立投影。图重放每步重新绑定 token、三轴位置、序列长度、块表、槽位和循环状态索引。卷积及循环状态读写调度器分配的实际页。首段预填充总计最多 4096 个 token，批量不超过 8。单步解码每条一个 token。其他调度形状委托上游模型，设备错误仍由运行时拒绝。

等长且对齐到 8 个 token 的首段预填充只依赖形状确定卷积分块。长度不同时，直接使用 vLLM 生成的各请求分块。最长请求没有历史时，较短请求仍可能已有上下文，因此分派前还要核对初始状态。重放每次接收实际分块、偏移和序列长度，最后一块可以不满。调度器的槽位表容量为奇数时，行首可能偏移 8 字节，因此单个索引的读取不假定 16 字节对齐。张量和 KV 数据的对齐检查保留。预填充和解码都直接从投影结果读取 GDN 输出门。以上是代码分派条件，具体测试范围以实测证据为准。

## 注意力后端与图重放限制

vLLM 0.29 的 FlashAttention 后端按 `[blocks, kv_heads, block_size, 2*head_dim]` 组织 KV 缓存，而本仓的 paged attention 读取 `[blocks, 2, block_size, kv_heads, head_dim]`；两者不是同一个内存排列，因此默认后端为 `TRITON_ATTN`。Triton 内核对 Jittor 自动图重放是 opaque 操作（trace 中出现 Triton launch 时重放拒绝捕获），解码步的默认路径因此每步重建模型图。上面的显式捕获由单独的模型实现管理。

不要为 vLLM 服务依赖隐式自动图重放。注意力元数据（block table、slot mapping、序列长度）保存在 forward context 中，不在模型调用的参数里；隐式重放会冻结首次捕获的元数据，随后从过期的缓存位置解码（实测输出会退化为重复短语）。（历史记录：早期实验阶段 `JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1` 曾在导入时要求手动设 `JT_AUTO_GRAPH_REPLAY=0`；现已在 `GPUModelRunner.execute_model` 中自动以 `jt.flag_scope(auto_graph_replay=0)` 隔离，见下文默认策略；但 Qwen3.5 专用路径 `jittor_vllm/qwen35.py` 初始化时仍保留自动图重放检查。）该解码路径在 prompt 处理结束后为每层维护一份连续镜像缓存：vLLM 传入的分层缓存是跨步视图，Jittor 对它的高级索引写入和 gather 会转置整张页表，镜像让两者退化为普通拷贝（离线生成 batch1 19.3→26.1 tok/s，batch8 136.1→175.3 tok/s，token ids 与不启用时一致）。`JITTOR_VLLM_DECODE_MIRROR=0` 可关闭镜像。解码注意力本身也已融合为每层一个 CUDA kernel（页表 gather、布局变换、带掩码 softmax 与两次 matmul 合为一次发射），`JITTOR_VLLM_FUSED_ATTN=0` 可关闭；离线生成 batch1 30.0→33.5、batch8 195.9→220.6 tok/s，token ids 与未融合时一致。Qwen3 的 q/k RMSNorm 与 RoPE 也各融合成一个 CUDA kernel（`JITTOR_VLLM_QK_FUSED=0` 可关闭；KV 写入按 step 复用同一 slot mapping 的块/偏移拆分（`JITTOR_VLLM_SPLIT_CACHE=0` 可关闭），同作业 A/B 约 +3%。），batch1 33.5→42.9、batch8 220.6→275.6 tok/s，token ids 同样一致。qkv 投影后的 split 与 q/k Norm+RoPE 也已合并为一个三输出 kernel（`JITTOR_VLLM_QKV_FUSED=0` 可关闭），batch1 46.7→49.0、batch8 301.5→323.8 tok/s，ids 一致。注意力结果的形状已与输出缓冲一致时直接赋值、跳过恒等 reshape（交替 A/B 下 batch1 序列时间 -7%、batch8 -2.5%）。形状一致时改为直接交换缓冲区（`output.swap`，`JITTOR_VLLM_OUT_SWAP=0` 可关闭）：交替 A/B 下 batch1 序列时间再 -3.4%、batch8 -3%。由于该方式每步复制整层镜像，仅在单层缓存 ≤16 MiB 且 float32 时启用（`JITTOR_VLLM_COPY_SCATTER_MAX_BYTES` 可调），大缓存自动回退到就地写 + sync。注意力的结果写回改用缓冲区重绑定（`JITTOR_VLLM_OUT_ASSIGN=0` 可关闭），同一进程交替 A/B 下 batch1 时间 -3.3%、batch8 时间 -2.7%。decode 的 KV 写入改为函数式 copy-scatter（返回更新后的镜像，依赖由图跟踪，去掉逐层 setitem+assign+sync；`JITTOR_VLLM_COPY_SCATTER=0` 可关闭）：同进程交替 A/B 下 batch1 1.288→1.064 s（+17%）、batch8 1.562→1.280 s（+18%），ids 一致。该 copy-scatter 与解码注意力现已合并为一个双输出 kernel：同一发射既返回更新后的镜像，也返回本步注意力结果（当前位置的 K/V 直接取 kernel 入参）；每层少一次 kernel 发射，交替 A/B 下 batch1 1.096→1.059 s、batch8 1.295→1.270 s（+2.0%），ids 一致。`JITTOR_VLLM_FUSED_ATTN_COPY=0` 可关闭，关闭后回到先 copy-scatter 再注意力的两次发射。其后的解码步骤把这层缓存作为 `jt.code` 的显式输出原地写入（首步仍用拷贝路径生成一个原生镜像，之后只写 R 行；`JITTOR_VLLM_INPLACE_UPDATE=0` 可关闭）：交替 A/B 下 batch8 1.2895→1.2726 s（+1.3%），ids 一致。解码 kernel 的并发数与令牌数不再写进源码，而由输入 shape 在运行时提供：JIT 缓存以源码+形状为键，内联这些值会让每个新并发数各触发一次编译（实测单次约 3.3 s），改用 `in0_shape0` 后同一 kernel 跨并发数复用（首次 3.3 s，之后 <1 ms），生成 ids 不变。解码 kernel 现在也接受 float16/bfloat16：读写按模型 dtype 转换、内部按 float32 累加。Qwen3-0.6B bf16 下 batch1 61.7 / batch8 444.2 tok/s，对 torch bf16 为 +8.9%/+1.8%，相对自身 fp32 的 batch8 提升 +10.7%；batch-8 首个请求的 16 个 token 与 torch 逐位一致，batch1 仅在一个 0.125 nats 的近平局处不同（不改融合 kernel 也会发生，属 bf16 不同 batch 形状的舍入差）。贪心 decode 在没有任何 penalty/top-k/top-p/min-p/logprobs 处理时直接取 argmax（`JITTOR_VLLM_GREEDY_SAMPLER=0` 可关闭），跳过每步的 gumbel 采样 kernel；交替 A/B 下 batch1 0.500→0.492 s，batch8 持平，ids 与原来一致。服务时默认关闭 Jittor Triton 兼容层的弹跳守卫（vLLM 的 Triton 内核按构造保证边界；`JITTOR_VLLM_TRITON_GUARD=1` 可恢复），Qwen3-0.6B fp32 解码从 6.25/15.07 ms 降到 **5.86/12.89 ms/步**，ids 不变。（历史调优记录，已由下文默认开启的 `jt.capture_step` 策略取代：早期实验性设备图回放 `JITTOR_VLLM_DECODE_REPLAY=1` 最初默认关闭，在第 `JITTOR_VLLM_REPLAY_SKIP`（默认 6）个解码步捕获 `jt.graph_replay(..., allow_state=True)`；Qwen3-0.6B fp32 下 48-token greedy ids 与 eager 一致，单请求 64 token 1.075→0.499 s（2.15×）、batch8 约 1.29→1.02 s（1.25×）。）开启回放后，`JITTOR_VLLM_REPLAY_MULTI=1` 按解码 batch 尺寸各保留一张捕获图，请求陆续结束（batch 8→7→…）时不再丢弃整图：Qwen3-0.6B fp32、batch8、64 token 生成在同一作业 A/B 下从 0.93–0.95 s 降到 0.83–0.86 s，ids 不变。没有新请求调度的解码步会跳过 sampler 的 staged-write 拷贝（`JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES=0` 恢复每步拷贝）：同作业 A/B 下 batch8 吞吐 610→632 tok/s，生成文本逐字一致。跨 prompt 保留捕获改为 opt-in（`JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1` 且 `JITTOR_VLLM_MIRROR_INPLACE=1`）：它只在服务 prompt 不变时成立，因为捕获读取的是录制时的镜像缓冲，后续 prompt 的 KV 行到不了那里（issue #59）。默认改为丢弃并重捕获。Qwen3-0.6B fp32、batch8、64 token 生成：0.795→0.658 s（+20%），文本一致。单引擎时，空闲转换不再执行只为 DP 集合通信服务的 dummy 前向（`JITTOR_VLLM_SKIP_IDLE_DUMMY=0` 恢复）：batch8 762→776 tok/s，文本一致。块表在没有任何块 id 变化时跳过重收集（`JITTOR_VLLM_SKIP_IDLE_GATHER=0` 恢复）：775→787 tok/s，文本一致。块表的暂存写入只在确有 append 时才应用（`JITTOR_VLLM_SKIP_IDLE_APPLY=0` 恢复）：783→795 tok/s，文本一致。采样 id 的回读从构造挪到 `get_output`（`JITTOR_VLLM_DEFER_OUTPUT=0` 恢复为构造时回读），让引擎先把下一步交给 GPU；配合 `async_scheduling=True`：795→819 tok/s，文本一致。内容未变的 host 数组不再重复上传（`JITTOR_VLLM_SKIP_IDLE_UPLOAD=0` 恢复）：805→814 tok/s，文本一致。

## FP32 LM Head兼容路径

在当前公开Framework不支持`torch.mm(out_dtype=...)`时，Adapter仅为CUDA上的未量化FP16/BF16 LM Head、且明确指定`head_dtype=float32`的配置，先将输入和权重转换为FP32再投影。偏置也以FP32相加，参数本身不被修改，转换结果不跨请求缓存。此路径每次投影会产生FP32操作数临时副本，需为权重转换预留显存；其他dtype、后端及量化路径保留上游行为。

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


## 与 torch cudagraph 的服务级对比及其边界

已核验对比（2026-11）：Qwen3-0.6B fp32、batch 8、64 token、greedy、同作业，torch 使用 `FULL_DECODE_ONLY` cudagraph。只有标注“文本一致”的行可直接比较：加入按尺寸门控（#64）后，fp32 重放文本 md5 与 torch/eager 相同（`ff26cbb431`）。`ignore_eos`（无缩小 batch 尾部）下吞吐：torch 1478.2 tok/s、Jittor eager 437.9、Jittor replay 768.9 —— 落后 torch 1.92×、领先 eager 1.76×；不开启时（提前 EOS）：torch 1464.5、eager 460.3、replay 732.4。重放的固定/稳态拆分为每次 generate 103.9 ms、每解码步 8.81 ms（其中设备侧约 4.4 ms：2.4 GB 权重按 ~1 TB/s 读取加 lm_head）。bf16 下 eager 仍与 torch 一致（`ff26cbb431`，483.9 tok/s 对 torch 2315.1），但重放不一致（`2c821d8a2f`，1144.0 tok/s），故 bf16 重放未验证。此前 809/1253 tok/s 的表格来自与 torch 文本不同的重放配置，已作废。

已实测但无收益的方向：六个 prep kernel 的 jt.code 原生版（每次发射 0.266 vs 0.142 ms）、单独开启 async scheduling（+2–3%；8 请求占满 `max_num_seqs`，引擎没有第二批次可重叠）、prefill 捕获（保留约 22 GiB，24 GiB 卡上 OOM）、以及用逐行内核替换 prompt 的高级索引写入（隔离测试逐位一致，但它省掉的转置与其它设备工作重叠、墙钟不变；batch8 A/B 为 806.8→731.6 tok/s，因此保持可选项且默认关闭）。C 的 `cuLaunchKernel` 路径值 +1.3%（Jittor PR #18154）；其余差距需要引擎级流水或 C++ API binder。

**历史说明（早期 `jt.graph_replay` 阶段解码重放记录，已被下方默认 `jt.capture_step` 策略取代）：** 使用按尺寸缓存的重放后，重放只用于引擎启动时的 batch 尺寸；更小的 batch（有请求结束）保持 eager 路径。该配置下与 torch cudagraph 的同作业对照文本一致：torch 1464.5 tok/s md5 `ff26cbb431`，eager 460.3 md5 `ff26cbb431`，重放 732.4 md5 `ff26cbb431`（比 eager 快 59%，fp32）。bf16 下 eager 仍与 torch 一致而重放不一致（torch 2315.1 md5 `ff26cbb431`、eager 483.9 md5 `ff26cbb431`、replay 1144.0 md5 `2c821d8a2f`），因此 bf16 重放尚未验证（issue #59）。在 batch 缩小后再重放会从该步起偏离 eager（`JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1` 恢复旧行为），因此默认使用该门控。仍未解决：同一引擎换成另一组 prompt 时会用捕获时的上下文解码（issue #59）。

**默认开启的 CUDA 加速与显式图重放策略：** 在完成 `jt.capture_step` 显式捕获、5D KV 池视图直写（带 DAG 依赖令牌与 BSHD 直读）以及多 prompt/缩 batch 全词表校验后，以下已验证路径在原生 CUDA 上改为默认开启，并保留显式 `=0` 回退：`JITTOR_VLLM_JITTOR_DECODE_ATTENTION`、`JITTOR_VLLM_JITTOR_PREFILL_ATTENTION`、`JITTOR_VLLM_DECODE_REPLAY`、`JITTOR_VLLM_PREFILL_REPLAY`、`JITTOR_VLLM_REPLAY_MULTI`、`JITTOR_VLLM_REPLAY_SMALLER_SHAPES`、`JITTOR_VLLM_NATIVE_METADATA_ANY` 与 `JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH`（非 CUDA/Ascend 设备及未验证的并行/LoRA/投机/编码器-解码器配置自动回退，显式 `=0` 全局生效包括 Qwen3.5）。`GPUModelRunner.execute_model` 在每次执行期间通过公开的 `jt.flag_scope(auto_graph_replay=0)` 临时关闭隐式自动图重放并在退出时恢复原值，普通模型启动无需手动导出 `JT_AUTO_GRAPH_REPLAY=0`（Qwen3.5 初始化检查仍要求关闭 `auto_graph_replay`）；`JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH` 仍默认 `0` 以确保镜像模式在切换 prompt 时安全重建（BF16 直写 BSHD 路径不建镜像，不受其影响）。

## Attention状态合并接口

CUDA未量化`_C.merge_attn_states`通过公开算子注册接入固定vLLM版本已有的Triton实现，保留输出与可选LSE的原始存储，并转发前缀截止位置。支持匹配的FP32/FP16/BF16输出、打包的Token/Head行及FP32 LSE；FP8缩放、其他设备和不支持的布局明确拒绝。本接口不新增Attention数学实现，也不修改Framework通用算子。
两侧LSE皆为空时，派生的固定上游Triton Kernel按Native CUDA语义直接写入prefix输出；其余合并数学保持原样。原始许可证、来源及文件哈希保留在Kernel模块中，不增加整输出或KV临时拷贝。


该编译算子入口在外部Triton写入前使用公开同步接口完成待执行的读取者，保护调用方旧输出与可选LSE的clone/表达式；现有输出别名仍读取新值。同步仅在参数和源码签名检查通过后执行，不修改Kernel数学、Framework的clone或通用Tensor语义；此保守屏障的模型级性能开销未测。

## Packed SwiGLU clamp

CUDA私有`_C.silu_and_mul_with_clamp`读取连续的两半gate/up输入，支持FP32/FP16/BF16并写入调用方原输出存储。按Native顺序，gate截断后舍入至输入dtype，SiLU计算后再次舍入至输入dtype，最后与FP32的`up+beta`相乘；不产生整激活临时副本。参数先窄化到FP32；当前接受有限正`limit`/`alpha`和有限`beta`，低精度输入的`limit`必须可由输入dtype精确表示，否则明确拒绝。这使Native标量与向量分支在接受范围内一致，无须猜测编译CUDA版本。输入输出不得重叠。共享MoE与`SiluAndMulWithClamp.forward_cuda`使用同一binding。

## Interleaved SwiGLU-OAI

CUDA私有`_C.swigluoai_and_mul`按交错的gate/up读取连续FP32/FP16/BF16输入，按Native顺序在FP32中截断并计算，再写入调用方原输出存储；`alpha`和`limit`保留上游默认值1.702和7，当前接受有限正FP32参数。gate仅有上限，up双向截断，线性偏移固定为1。输入与输出不得重叠，不产生整激活临时副本；共享MoE与`SwigluOAIAndMul.forward_cuda`使用同一binding。

## 无权重RMSNorm

私有`_C.rms_norm`收到`weight=None`时，Adapter每次按输入dtype、显式在输入设备上创建hidden长度的一维全1权重，复用已有归约与输出写回。FP16/BF16仍在FP32中归约并转换回输入dtype，`out.copy_`保留调用方存储与别名；已有权重、二维权重和残差融合路径未改。此补偿不缓存权重、不分配激活大小的全1张量，也不新增通用RMSNorm数学实现。

## Fused RMSNorm输出存储

私有`_C.fused_add_rms_norm`通过公开`copy_`将既有primitive的双输出写回input与residual原存储，保留已物化的parent/sibling别名与旧读取者。Adapter不额外同步、克隆或修改Framework状态；公开写入接口负责等待已有读取。当前开发侧验证针对有权重、eager、无梯度的CUDA FP32/FP16/BF16路径及IR默认/可原位调用关系。两份输出写回复制及读取同步可能增加开销，尚未作模型性能评测。

## 批量权重RMSNorm

vLLM私有`_C.rms_norm`的二维权重按输入最外层索引选择对应行，不能按普通广播解释。Adapter对该配置逐行调用已有一维权重实现，再写回原输出存储；保持FP32累加及仿射计算、原dtype输出和已有别名。一维权重路径不变。保守实现每个权重行增加一次算子调用，并产生与输出同规模的临时结果及合并结果；尚未进行模型级性能评测。此修复不改变Framework的通用RMSNorm或正式数值容差。

## 独立K/V缓存写入binding

CUDA私有`_C_cache_ops.reshape_and_cache_flash`经公开事务算子注册，调用固定vLLM版本已有的Triton缓存写入实现。当前仅支持`kv_cache_dtype="auto"`、匹配FP32/FP16/BF16、四维NHD/HND或独立K/V缓存，以及连续int64槽位。按实际stride和偏移原位写入，保留调用方存储与未写槽位；负槽位跳过。非负槽位必须在容量内且并发写入目标不能冲突，与Native调用约定相同。量化、不匹配stride及其他设备明确拒绝。该路径不复制整份缓存、不更换缓存布局，不修改旧索引别名阻塞；模型级性能及完整MiniMax推理尚未验收。

## MLA Query拼接binding

CUDA私有`_C_cache_ops.concat_mla_q`将FP16/BF16的512维NoPE和64维RoPE直接拷贝到调用方输出。按实际stride读取转置或split输入，允许输出Head填充和行间空隙；仅写入活跃Head，保留输出存储、偏移及其余字节。使用16位整数载入/存储保留NaN载荷等原始位模式，不引入浮点计算或完整拼接临时副本。输入与输出必须不重叠，与Native restrict Kernel约定相同。其他维度、dtype、设备及重叠行布局明确拒绝。此实现每次调用发射一个Triton Kernel；未作模型级性能或完整MLA模型验收，不改变Framework通用Tensor语义。

## Bert持久输入的Token Type解码

当Framework缺少`Tensor.bitwise_and_`时，Adapter仅替换固定vLLM Bert模型的`_decode_token_type_ids`。CUDA一维int32/int64输入先提取第30位，再通过公开`copy_`将掩码结果写回原Runner缓冲区，保留存储、别名及旧输入读者。补丁核验原helper源码哈希、签名与位移常量，并使用公开事务支持回滚；不新增全局Tensor方法。已有原位API时不安装，其他设备、dtype和维数保留原路径。相邻的Token Type编码及其他模型路径未修改；本次只声明E5 FP32、TP1、eager、V1代表配置的开发侧验证，不覆盖默认V2或整组Embedding验收。

## Pooling bytes元数据

固定vLLM的`encode_pooling_bytes`将Tensor shape放入HTTP元数据；Jittor的NanoVector不能直接被JSON编码。Adapter仅将该helper新建字典中的shape转换为整数tuple，保留原编码器生成的二进制payload、dtype、字节序及偏移。安装核验源码哈希和签名，通过公开事务支持回滚；不修改全局Tensor或JSON语义。此修改不增加FP8 wire dtype支持，不改变Embedding计算。

## MoE行重排binding

CUDA私有`_moe_C.shuffle_rows`按int32目标到源行映射重排或复制连续FP16/BF16/FP32矩阵，负数及超出源行数的索引写零。独立Triton Kernel直接写调用方输出，使用整数载入/存储保留NaN载荷和有符号零；不复制整输入、不重绑输出、不使用CPU计算。仅支持同设备、连续且输出不与输入/映射重叠的布局，经公开事务注册与回滚。此为私有binding兼容，不声明完整MoE模型或量化路径验收，也未作模型级性能评测。

行宽保留Native的128位拷贝约束：FP16/BF16须为8的倍数，FP32须为4的倍数。固定上游`test_shuffle_rows_edge_cases`的宽度1配置在Native也失败，此共同失败独立保留，未修改官方原件。

## GPT-2 NewGELU binding

CUDA私有`_C.gelu_new`映射到公开`jt.nn.gelu(..., approximate="tanh")`，保留旧版Native `gelu_new`的原dtype中间舍入，再通过`copy_`写入原输出，不将整个公式提升至FP32。支持同设备、相同shape/dtype的连续FP32/FP16/BF16 Tensor，保留既有别名；不修改全局Tensor或Framework激活数学。此保守路径会产生与激活同规模的计算临时量，未作模型性能评测；注册、冲突拒绝及回滚沿用已有私有算子事务。

NewGELU保留其原有CUDA入口，调用已补齐的私有binding；不再将该类重定向到低精度plain-Torch兼容表达式，其他激活类的既有路由不变。

## Kimi Decode无RoPE拼接与缓存写入

CUDA私有`_C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert`仅支持未量化、无RoPE的FP16/BF16分支：单Triton Kernel按实际stride拼接512+64 Query，并向指定分页缓存行写入512+64潜变量。负slot跳过缓存写入但保留Query输出；非负slot须合法且不重复，与Native调用前提相同。直接16位拷贝保留NaN载荷和符号零，不分配缓存副本，不替换Tensor指针；允许Native对齐的转置Query、padding key和cache行，拒绝重叠输入输出。提供position或cos/sin时明确拒绝未验收的RoPE分支，不声称FP8、prefill、K-concat、完整Kimi模型或性能通过。

## Batched MoE块对齐binding

CUDA私有`_moe_C.batched_moe_align_block_size`按每个Expert的有效前缀Token数生成GEMM布局。两个整数Triton Kernel初始化完整输出与前缀和，再写入有效Token及块Expert ID；保留Native的padding sentinel、空Expert和调用方存储，最多使用4 KiB前缀临时量，不复制整输出。仅支持同设备、连续int32向量、1–1024个Expert及int32容量；输入计数须在`[0,max_tokens_per_batch]`内，与Native调用前提相同。输入输出不得重叠。此为独立batched入口，不增加普通`moe_align_block_size`、Router、GEMM或完整MoE模型支持；尚无性能结论。

## 普通MoE路由块对齐

私有`_moe_C.moe_align_block_size`使用三个CUDA Triton阶段完成路由计数、前缀/输出初始化和稳定Expert分组；原位写入输出，保留padding、无效路由过滤、可选本地Expert映射和原Token索引。只支持连续CUDA int32/int64路由、int32输出/映射及Native的1–992 Expert上限；map项须为-1或合法本地Expert。临时量仅每Expert一个int32，但保守实现扫描路由两次/Expert，工作量为O(路由数×Expert数)，未做模型吞吐验收。普通入口不改变已合并的batched/shuffle计算，也不处理权重布局、Router打分、GEMM或输出数值计算；原索引仅保证后续结果恢复所需的元数据。

## 跳过阶段的元数据委托

固定vLLM的`StageMissingLayer`把跳过的模型作为元数据保留，但其直接`__dict__`写入仍会被Jittor识别为子模块。Adapter仅替换该vLLM类绑定，通过非Module的强引用持有委托对象，保留`.module`身份、属性转发和禁止执行语义。正常模块的参数、Buffer及Framework遍历不变。安装核验原方法哈希和签名；事务回滚恢复原类绑定，已创建的占位实例仍可用。此修复不补齐媒体加载所需的稀疏合法性检查，不声明完整Encoder工作流通过。

## FlashAttention公共分页入口

固定vLLM的`flash_attn_varlen_func`接受`q/k/v`关键字和`seqused_k`有效长度。Adapter对连续CUDA FP16/BF16、int32分页元数据、全局FA2入口复用固定上游`unified_attention` Triton实现，按原页表读取独立四维K/V，保留底部右对齐因果掩码、GQA及调用方输出存储；不复制整缓存或修改Framework。原三维打包位置参数路径保留。下文另述因果窗口、分页 LSE 和全局掩码 softcap 50 的支持范围。量化、ALiBi 和 FA3/4 仍明确拒绝。此项为局部接口验证，不等于完整FlashAttention后端、模型性能或Support整组验收。

因果调用另发射一个小型Triton Kernel，仅将无可见Key的前缀行写零，以补齐Native FA2在Q长于KV时的语义；正常非空行不重算，不分配整输出副本。该额外发射尚未进行模型性能评估。

## Pooling标量输出的Msgpack字节导出

公开Framework对零维Tensor的默认`flatten()`仍有语义缺口。Adapter仅在固定vLLM的`serial_utils.tensor_data`局部绑定中，对原生CUDA后端的CPU FP32结果标量及INT64音频长度元数据标量先构造共享存储的一元素视图，再调用原字节导出函数。编码器仍接收原零维对象，shape、dtype、阈值、OOB consumer及wire格式不变；其他shape、dtype、输出设备和后端保留原路径。安装核验固定helper源码与签名，支持事务回滚；不修改Framework或全局Tensor方法，不声明一般flatten问题已修复。

## MoE专家输出归约binding

CUDA私有`_moe_C.moe_sum`按Token和Hidden读取实际输入stride，沿TopK顺序以FP32累加后一次转换回匹配的FP32/FP16/BF16输出。可选int32/int64路由跳过负ID，int32 Expert映射跳过非本地Expert；没有路由时忽略映射，与固定Native入口一致。原位写入调用方连续输出，保留存储、偏移及既有别名，不分配整输入/输出临时副本。输入输出不可重叠；非负路由须能合法索引提供的映射，与Native调用前提相同。一个Triton Kernel提供保守的逐元素归约，不修改通用Tensor或Framework；尚无模型吞吐、分布式EP或完整量化MoE模型验收结论。

## MoE Sigmoid路由binding

CUDA私有`_moe_C.topk_sigmoid`对连续FP32/FP16/BF16 logits以FP32计算Sigmoid和TopK，保留NaN钳零、无偏权重、低Expert ID并列优先、source-row映射及padding。重归一化之后应用有限FP32 routed scaling；专用和工作区选择分支分别保留固定Native的哨兵行为。仅支持1–1024 Expert、最多32个TopK、int32/int64 ID及有限FP32 bias；直接写入原输出且拒绝重叠存储，不复制整输入或输出。独立Triton Kernel与事务binding不改变已验收的Softmax实现、Framework或通用Tensor语义。bias合法性检查增加一次设备归约及Host同步；未声明完整MoE模型、分布式EP或性能验收。

## 默认MoE Softmax路由binding

CUDA私有`_moe_C.topk_softmax`对FP32/FP16/BF16 logits以FP32计算Softmax、选择TopK并按需重归一化。保留低Expert ID优先的并列规则、Softmax之后的NaN/Inf钳零、未加bias的输出权重、source-row映射和原输出存储；padding及选择哨兵分别遵循固定Native的专用/工作区分支，不将两者擅自统一。支持连续同设备矩阵、int32/int64 Expert ID、1–1024 Expert和最多32个TopK；可选bias须为有限FP32向量，其检查增加一次设备归约和Host同步。一个Triton Kernel直接写入调用方三个互不重叠的输出，无整份logits或输出临时副本。其他打分函数、uint32输出、分布式EP、模型吞吐和完整MoE模型未在本项验收。

外部Kernel写入前，Adapter以公开`jt.sync_all(True)`完成已有输出的延迟clone和读取表达式；仅写后同步不能恢复已被覆盖的旧值。该顺序保证保留原位存储与数值，但增加一次执行器/设备同步；空行及非法元数据不进入此同步，性能和Graph尚未验收。

## 分组INT8量化binding

私有`_C.per_token_group_quant_int8`直接调用固定vLLM的Triton分组量化Kernel，并核验其源码哈希。当前支持同设备、连续非空二维FP32/FP16/BF16输入、64/128分组、INT8输出及行优先FP32尺度；按组最大绝对值缩放并向零截断，直接写入调用方原存储。不分配整激活副本、不启用CPU fallback，也不修改Framework。输入须为有限值且输入输出不重叠；其他布局、量化边界或不产生正常FP32尺度的epsilon明确拒绝。此为量化入口兼容，不声明完整W8A8模型、FP8或模型性能验收。

## 未量化MLA缓存收集

私有`_C_cache_ops.gather_and_maybe_dequant_cache`在`auto`模式下按累计请求长度、可选源起点及块表读取320/576维CUDA FP32/FP16/BF16缓存，直接写入调用方原目标行；支持带行间隙的存储视图，不复制整缓存。独立Triton Kernel使用整数载入/存储保留位模式，逻辑块列越界不写入目标，零Token不发射。按固定Native版本，`token_to_seq`与`scale`在此模式下不读取；不增加FP8解量化。累计长度须有序非负，源起点及实际引用的物理块须合法，目标不得与读取区域重叠。外部写入前使用公开`jt.sync_all(True)`先完成旧读取者，避免延迟clone读到新值；此保守同步可能增加开销。当前实现每Token一个程序并二分查询请求边界；模型吞吐、完整MLA模型与图捕获未验收，不改变Framework存储语义。

### Kimi Context Key 拼接

CUDA 私有 `_C.fused_kimi_k3_mla_kv_concat` 支持未量化 FP16/BF16 的 chunked-context Key：按实际 stride 读取 `[T,H,128]` NoPE 及 `[T,64]` PE，每个 Head 共享同一 PE，直接写入调用方连续 `[T,H,192]` 输出。注册沿用 Adapter 的受控事务，不修改 Framework Tensor。输入保持 Native 的 16 字节行对齐，输出不得与输入重叠；其他 dtype、设备和非连续输出明确拒绝。16 位整数拷贝保留 NaN 载荷和符号零，不分配完整拼接副本，不替换输出存储。写入前通过公开 `jt.sync_all(True)` 完成已有延迟读操作，保证旧 clone 与新消费者的可见性；该同步可能增加延迟，未作性能承诺。本入口不覆盖 FP8 量化、RoPE、KV 插入或完整 Kimi 模型验收，与 Query 拼接和 Decode KV 插入入口分开。

## Kimi Prefill无RoPE Key与分页缓存写入

CUDA私有`_C.fused_kimi_k3_mla_key_concat_kv_cache_insert`支持未量化FP16/BF16无RoPE分支：按实际stride读取128维NoPE与64维PE，写入调用方连续192维Key输出，并把512维潜变量与64维PE写入指定分页缓存。每个Token均生成Key，包括负slot；负slot仅跳过缓存写入，非负slot须合法且互不重复，与Native调用前提一致。Query在此分支保持原样。单Triton Kernel采用16位整数拷贝，保留NaN载荷、符号零、缓存padding、输出偏移与存储别名，不分配完整缓存或Key拼接临时副本。输入维持Native的16字节行对齐；输出不得与输入或彼此重叠。写入前使用公开`jt.sync_all(True)`完成先前延迟读取，保证旧clone与后续消费者的可见性；额外同步延迟尚未评测。带positions/cos-sin的RoPE、FP8与DS-MLA量化入口明确不在本次支持范围；未作完整Kimi模型或性能验收，不改变Framework通用Tensor语义。

## DSA Decode TopK私有入口

CUDA私有`_C.top_k_per_row_decode`为FP32 logits和int32长度/输出提供独立Triton实现，支持最多300000列、TopK最多4096。同Native，一维`seq_lens[B]`按`next_n`展开并把有效长度截断至非负；二维`[B,next_n]`直接使用每行长度。短行按原索引顺序输出完整有效范围，余位写`-1`；长行按分数选择真实TopK，按分数降序、同分较小索引优先发布。Native未保证所选索引的整体顺序或并列分数的成员身份，数值对照按集合/分数校验，不宣称长行顺序逐位一致。

读取实际非负stride，直接写入调用方连续int32输出，保留原存储、偏移、别名及边界字节；输入输出不得重叠，不复制整个logits或输出。选择分支要求有效前缀为有限数；短行不读取分数，未使用尾部可含NaN/Inf。独立设备验证Kernel在写输出前检查长度上界与选择分支的有限性，发现不支持的数据明确报错，不静默截断或回退。选择以精确分块TopK归并执行，每次最多排序8192个uint64键，不随整行宽度申请排序共享内存。暂存状态每行4字节；状态回读与公开`jt.sync_all(True)`保证已有延迟读取完成，但增加同步及排序成本，尚无性能验收。此入口不新增persistent/cooperative TopK、FP8索引器、超出上述范围的长上下文或完整DSA模型支持，不改变Framework Tensor/采样语义。

Decode TopK在任何输出写入前，以固定1024 lane分段检查长行有效分数的有限性；非法长度不会读取列边界以外的数据。正负零按相同数值并列规则优先较小索引，K=1保留两条选择lane以避开上游标量TopK编译缺陷。300000列为明确上限，更大列宽拒绝执行。

## 显式Head轴的RoPE适配

vLLM的基础`RotaryEmbedding`接受`[B,S,H,D]`、`[T,H,D]`及末维打包输入。Adapter保留原position网格，仅将额外Head轴合入末维，再调用公开`jt.nn.rotary_embedding`并恢复原输出形状；Q/K分别处理，支持不同Head数。已打包输入保留原调用布局，`key=None`保留上游路径。仅修复vLLM调用布局，不修改Framework、旋转公式或缓存生成。含padding的输入reshape可能产生紧凑临时副本；输出为新结果，不写入原Q/K或padding，不新增CUDA原位别名承诺。验证限于基础RoPE、FP32/BF16及声明的完整/部分旋转配置，不扩大为所有RoPE变体、完整模型或性能验收。

## DSA persistent TopK入口

私有`_C.persistent_topk`为原生CUDA FP32 logits、int32逐行长度与输出补齐独立ABI，K限定512/1024/2048，最多32768列与同范围`max_seq_len`提示。连续一维或二维长度按行展开，不使用Decode入口的一维推测长度偏移。复用精确CUDA分块选择实现；短行顺序输出有效范围并补`-1`，长行按分数选择，Native不保证长行索引整体顺序或并列成员身份。有效长度须非负且不超过行宽；选择分支有效前缀须有限。logits末维stride须为1，可有行间隙，连续输出原位写入；输入输出及工作区不得重叠。

工作区是Native算法的临时scratch而非跨调用状态；此实现不使用或修改调用方uint8工作区，重复调用直接读取新长度和分数。选择前复用公开同步与设备验证，保留旧读取者、输出偏移及别名，不复制整份logits或输出。该实现采用普通Triton精确选择，不复现Native持久/协作Kernel调度；存在同步和排序开销，未承诺性能、图捕获或完整DSA模型支持。未新增通用TopK或Framework接口，不改变既有Decode TopK实现。

## DSpark FP32候选Markov bias

在公开Frontend缺少`Tensor.baddbmm_`时，Adapter仅对固定vLLM的`DSparkMarkovHead.apply_bias_gathered`安装有源码保护的CUDA FP32局部适配：复用非原位`baddbmm`，用公开`copy_`写回原候选值，再将scatter结果写回原logits，保留两者的存储与别名。支持同设备二维FP32参数/Embedding/logits/values、int64候选索引及有限实数scale；零scale的推理分支不计算可能含NaN/Inf的无效乘积。零scale启用梯度、CPU、低精度及其他未覆盖配置保留上游路径，不声称补齐通用Tensor接口或训练支持。非原位候选计算和稠密scatter会产生临时结果，显式写回增加内存流量，未作吞吐承诺。本项仅验证Markov更新边界，不证明完整DSpark草稿模型、编译或端到端推测解码支持。

候选索引在任何values/logits写入前按当前int64值验证`0 <= index < vocab_size`，零scale与非零scale共用此检查。非法索引抛出RuntimeError，不执行gather、baddbmm或scatter；拒绝后原内容、指针和别名不变。空索引不作空归约。该局部校验增加一次设备布尔归约及Host同步，不缓存范围结果、不窄化索引，也不改变Framework对负索引的通用语义。

### 分页FA2因果滑窗

分页入口除全局窗口外，支持`causal=True`及`window_size=(left,0)`，其中`-1 <= left <= 2**31-2`；`left=-1`表示无左界，其他值表示当前Key位置左侧可见的Token数。直接将原二元组转发给固定上游`unified_attention`，其窗口宽度为`left+1`，保留底部右对齐、GQA、原页表与输出存储。没有新增Attention公式或KV副本；Q长于KV的空前缀仍由原有零行补齐处理。非因果局部窗口、任意非零/无限右窗口、非整数或越界窗口明确拒绝，不声明一般非对称窗口支持。局部CUDA配对限FP16/BF16及声明布局，不等于完整FlashAttention后端、训练、编译或性能验收。

对调用方提供的输出，外部Triton写入前使用公开`jt.sync_all(True)`完成旧读取者，避免延迟clone读到新值；输出存储不重绑定，不复制整个KV或输出。新分配输出不需要此旧读取屏障。此同步也适用于原全局窗口调用，增加的延迟未做性能评估；不宣称CUDA Graph捕获支持。


## TensorCore Hadacore binding

CUDA私有`_C.hadacore_transform`通过公开`jt.code`编译固定vLLM的原始TensorCore Kernel，保留FP16/BF16分阶段舍入、发射配置及Meta BSD许可。当前接受SM80及更新设备、16字节对齐的连续FP16/BF16输入、末维为1至32768的2次幂，以及`inplace=True`。元素数为256倍数时写入原存储；否则按Native补零至256倍数并返回新存储，原输入保持不变。末维1不发射变换Kernel。

调用前完成旧延迟读取，发射使用公开Framework的`cudaStreamPerThread`，返回前完成输出计算，保留既有别名与重复调用可见性；同步及padding临时分配可能增加延迟。非连续、未对齐、空输入和`inplace=False`在写入前明确拒绝；固定Native的False分支分配输出却仍向输入发射，未把未初始化输出当作有效参考。不修改Framework或官方测试/容差，不声明训练、图捕获、完整量化模型或性能验收。
### MoE ReLU2 输出兼容

仅在固定 `fused_moe.activation.apply_moe_activation` 的 `RELU2_NO_MUL` CUDA 分支补齐 `square(out=...)` 所需计算：一个 Triton Kernel 将输入原位更新为 ReLU，再将平方写入原输出。支持同设备、同 shape/dtype 的连续二维 FP32/FP16/BF16 Tensor，保留输入/输出的完整别名和偏移，拒绝部分重叠；输入与输出完全重合时最终输入为平方，与 Native 一致。负零变正零、NaN/Inf 传播及低精度最终舍入均有配对检查。外部写入前完成惰性读取，不分配激活规模临时量。其他激活分支和全局 `torch.square` 不变；此为推理路径，未声明训练、编译或完整 MoE 模型/吞吐验收。
### LoRA 具名子模块替换

固定 vLLM 的 `lora.utils.replace_submodule` 在原生 CUDA Jittor 前端中，对 `Sequential` 已存在的子模块通过公开 `add_module` API 替换，保持执行顺序、具名参数与状态遍历一致。仅修改此 LoRA helper，安装核验固定源码/签名并支持事务回滚；不修改 Framework 的 `Module.__setattr__`。普通 Module、非 Module 替换对象以及新增子项等其他调用保留原实现，不声明这些已知通用容器语义已修复。此项是模块替换和小型 CUDA 前向验证，不等于完整 LoRA 模型或训练验收。
## Qwen3-VL Pooling中弃用的输出Head

仅对固定未量化Qwen3-VL的`convert=embed` Pooling构造，Adapter以同shape/dtype的独立CPU参数保留弃用输出Head的元数据，不实现meta Tensor。被跳过Head仍禁止执行，排除在实际模型参数遍历及权重加载之外；CPU值未定义，不是模型权重。参数引用独立，避免迁移或修改共享的输入Embedding；原Head、quant_method对象及已知参数元数据保留。未知元数据、子模块/Buffer状态和量化路径明确拒绝或保留上游路径，正常模型及其他`no_init_weights`上下文不变。此路径可能在Host保留约一个词表Head规模的空间，GPU驻留及输出仍须真实CUDA独立验收；不声明训练、量化或通用meta设备支持。

## DSA Prefill TopK私有入口

CUDA私有`_C.top_k_per_row_prefill`按每行显式`[rowStart,rowEnd)`区间选择FP32分数，返回相对`rowStart`的int32索引。短行及空行保留Native的顺序索引与`-1`填充；长行选择真实TopK分数。Native未规定长行顺序及并列成员身份，对照按集合和分数校验。正负零视为相同分数，本实现以较小相对索引打破并列。

有界实现支持最多32768列、TopK最多4096、连续int32区间/输出及输入实际非负stride。保留输出存储、偏移、别名与边界字节，输出不得与任何输入重叠。设备验证阶段在任何输出写入前拒绝非法区间和长行中的非有限分数；短行不读取分数，未使用列可含NaN/Inf。精确分块TopK归并每次最多排序8192个uint64键，全局暂存仅每行4字节状态。状态回读与公开`jt.sync_all(True)`在外部写入前完成旧读取者；同步与排序开销尚无性能验收。此私有binding不修改Framework、Decode/persistent/cooperative TopK，也不证明完整DSA模型支持。
V2 EncoderDecoder 长度元数据在 CUDA 适配器中使用显式 NumPy 数组计算，再通过公开 `copy_` 写入原 GPU int32 向量（包括清零尾部），避免将 `Tensor.numpy()` 快照误当可写视图。适配仅作用于固定源码/签名的模型状态方法；返回的 GPU 切片、跨注意力分组及原分配保持不变。此修复不改变 Framework、全局 Tensor/NumPy 或旧 V1 规则，也不单独代表 Speech 正式验收通过。

Persistent TopK独立限制`max_seq_len`与实际logits列宽均不超过32768；二者不要求相等，不随Decode的300000列上限扩张。
### CUDA LoRA MoE 路由对齐

固定 vLLM 的私有 `_moe_C.moe_lora_align_block_size` 由三个整数 Triton 阶段实现 LoRA 槽位内的 Expert 分组、块对齐和 padding。读取前 `max_loras+1` 个活动 ID；跳过基座 `-1`、越界 ID、未活动和禁用槽位，保留这些槽位的全部输出。支持同设备连续 CUDA int32/int64 路由、int32 元数据、1–992 Expert 和 1–64 LoRA 槽位；可选 Expert 映射项须为 `-1` 或合法本地 Expert，与 Native 的调用前提一致。int64 路由先窄化为 int32 再检查 Expert 范围，与固定 Native 的 C++ `int` 转换一致。原路由位置用于后续恢复，组内顺序不作为 Native 合同。

Kernel 直接写入调用方三个互不重叠的输出，保留偏移和别名；临时量只有每槽位每 Expert 一个 int32，不复制完整缓存或输出。写入前通过公开同步接口完成先前的惰性读取，以保证旧视图/克隆和重复调用的可见性。这是保守的 O(槽位数×Expert数×路由数) 元数据实现，新增同步的性能影响未测；不声明完整 MoE LoRA 模型、编译、训练或分布式吞吐支持。注册和回滚沿用既有算子所有权事务，不改变通用 Tensor、Framework 或 PR #102。
## 词表分片Embedding binding

CUDA私有`_C.vocab_parallel_embedding`将原始与新增LoRA分片行拷贝到调用方连续`[T,H]`输出，原始范围优先，其他ID贡献零。单个独立Triton Kernel使用整数载入/存储，精确保留NaN载荷与符号零，包括奇数行宽与存储偏移。仅支持同原生CUDA设备、连续FP32/FP16/BF16矩阵及一维int32/int64 ID；保留输出存储与输入字节，不复制整份权重。外部写入前通过公开同步完成旧读取者，可能增加延迟。注册与回滚沿用已有算子所有权事务。

Adapter在写入前拒绝输出与输入重叠、负数或溢出的metadata、反向范围、不足的权重容量及超出CUDA grid容量的发射；Native不验证全部这些非法调用。非空ID要求正的Hidden维度，空ID保留no-op。负数和极大非本分片ID仍是合法的零贡献。本项仅实现局部私有ABI，不声明分布式通信、模型、训练、图捕获或性能验收。

## Chunked Prefix CUDA平台分派

固定 vLLM 0.29 的 `chunked_prefill_paged_decode` 在 CUDA 上跳过仅适用于 ROCm 的能力导入，继续执行原 Prefill 和 Paged Decode Triton Kernel。适配核验完整模块、函数源码和签名，仅将 ROCm import/probe 两个 AST 语句改为 `use_custom=False`；生成函数保留原模块 globals、默认值和注解，非 CUDA 调用保留原函数，安装使用公开事务。既有 Kernel 对象、调用参数、输出存储和 KV Cache 不替换或复制。

CUDA 调用在参数绑定验证后、原 Kernel 写入前，通过公开 `jt.sync_all(True)` 完成已有延迟读操作，保留旧 clone 与输出别名的语义。该全局同步增加开销，性能未测；没有 Graph 捕获、训练、完整 Prefix/ROCm 或其他窗口/量化配置的验收声明。本项 CUDA 对照限记录的三个原始 SW0/auto/FP16 节点和小型 FP16/BF16 混合 Prefill/Decode 存储用例。

## INT8 KV缓存写入前的旧读取者

固定 vLLM 的 `triton_reshape_and_cache_flash_per_token_head_quant` 在原生 CUDA、七个 Tensor 均位于 CUDA、双缓存为 INT8 且模式为 `INT8_PER_TOKEN_HEAD` 时，先验证完整调用参数，再通过公开 `jt.sync_all(True)` 完成已有延迟读取，随后以原参数调用原函数。这样旧 clone 保留写入前的缓存值；原 Triton 量化、负 slot 跳过、KV/尺度缓存存储及别名均不替换，不复制整个缓存。其他模式和后端保留原调用路径。

包装安装核验完整模块/函数源码与签名，通过公开事务回滚；幂等标记仅属于包装函数。新增全局同步的性能影响未测，不声明训练、Graph 捕获、FP8/INT4 或完整模型验收，不改变 Framework Tensor/clone 的通用语义。

对1–8个Head、Key/Value Head维度1–64且形状/dtype/设备均合法的零 Token INT8调用，保留 Native Triton 零网格不发射的 no-op；错误形状、dtype及设备组合仍交原函数处理，不忽略异常。
超出该空批次范围仍调用原函数，以保留原有编译检查；非空调用不受该维度上限限制。
## CUDA FA2 分页 LSE

`return_softmax_lse=True` 的分页调用使用固定 vLLM 0.29 Triton 2D kernel 的派生版本，从同一次在线 softmax 的 FP32 累积量输出自然对数 LSE，布局为 `[heads, tokens]`；非空 KV 序列中无可见 key 的行输出零和正无穷 LSE。它保留 Cascade 的前缀、后缀和合并流程，不复制 KV。源码保留 Apache-2.0 标识、作者及原文件 SHA256，并保护完整上游 kernel/helper 文件哈希。

Native 对整条 KV 长度为零的序列未初始化 LSE；该形式在写入前明确拒绝。

该入口仅接受 CUDA FP16/BF16、无量化 FA2 推理，以及 2 的幂 GQA 比率；支持全局掩码和已有的因果左窗口。后缀页表可以是列连续、行间有间隙的切片；其他输入仍须连续。紧凑索引元数据在写入前回读校验，调用方输出的旧读依赖在外部 kernel 写入前完成。全局掩码下的 softcap 50 复用此内核，在掩码前以 FP32 计算 `50 * tanh(score / 50)`，避免大分数的指数溢出。不请求 LSE 时省略其写入，无需额外工作区。未启用软上限且不请求 LSE 时仍使用原固定上游入口。其他非零软上限、FA3、训练、dropout、ALiBi 和 sink 仍明确拒绝。此实现与局部验证不构成完整服务或 Support 验收。


## EP1 MoE置换与逆置换

私有MoE置换的五个ABI在原生CUDA上提供受限、非量化BF16 EP1实现：canonical展开索引、无expert_map、1..5000 Token、topk2/4/6/8、专家数<=256及8对齐hidden<=8192。公开稳定排序、lower_bound及已有shuffle_rows构成置换；scratch的sorted expert/row、offset和逆映射真实写入并保留原Backing及容量后缀，EP1未使用的topk_ids_for_sort保持不变。公共排序自有临时分配；workspace查询限定0..40000展开行，返回caller字节数0，不声称无内部显存分配。5000行准入复用原排序、shuffle及FMA路径，不改变计算或同步；更大Token数、容量超界及其他未声明域仍在写入前拒绝。逆置换按k顺序在FP32中FMA，末尾一次转BF16；固定Native构建的FMA行为通过对消反例核验。写前验证范围、形状、设备及重叠，并同步旧读取者；查询True表示受限路径可调用，不扩大为EP/量化/Graph/性能或完整模型支持。
## Indexer KV字节写入

私有`_C_cache_ops.indexer_k_quant_and_cache`仅在SM89及以上原生CUDA、有限BF16连续`[tokens,128]`、量化块128、`ue8m0`下接入局部Kernel。缓存保持真实uint8容器，页大小仅1/4/64；每块先存E4M3值字节、再存每slot的4字节FP32 scale，不能按每Token交错解释。支持非零offset及加大的块stride，写回同一Backing，不分配Framework FP8 Tensor或整缓存副本。负slot跳过；正slot越界、重复、输入重叠及未验证dtype/layout在写前拒绝。紧凑slot回读、有限值检查和旧读取者同步有开销，未作性能/Graph/完整模型支持声明。
## 私有 RMSNorm 大维度重复性

在原生 CUDA 上，私有 `_C.rms_norm` 对连续、非空、rank 2–4、4096 < H <= 8192 且 H 为8倍数的 FP16/BF16/FP32 输入，可复用已有的 Adapter CUDA 归约 Kernel。输入/输出及一维权重须同 dtype/device，输出同形状，epsilon 有限且为正；仅接收现有 Kernel 实际采用256或1024线程的配置，权重也可为 None。该局部路径避免大维度通用归约在重复调用时漂移，继续 `out.copy_` 写回，不改变输出存储或 Framework 通用 RMSNorm。二维权重、fused residual、非连续输入、Batch Invariance及其他未验证域保留原路径。此范围需独立数值与生命周期审核，不声明训练、Graph或性能提升。

## Indexer量化缓存的原始字节收集

私有`_C_cache_ops.cp_gather_indexer_k_quant_cache`按固定vLLM的块布局，将每块前部K字节和尾部FP32 scale字节直接写入原输出，支持128维K及每Token四个scale字节。只接受同设备CUDA uint8缓存/输出、连续int32元数据、Native向量对齐及连续输出；块间允许间隙。只读取有效请求和物理块，保留上界容量中的尾部padding、输入、原指针、偏移和别名，不分配整缓存或输出副本。写前检查累计长度、容量、所引用块及重叠，并以公开同步完成旧读取者；元数据Host传输及同步可能增加开销，尚无模型级性能结论。

本接口只搬运真实原始字节，不创建或解码FP8 Tensor，不改变Framework dtype或view语义。局部Native/Jittor逐字节CUDA对照不代表完整官方FP8 roundtrip节点PASS；该节点后续的真实FP8视图/转换仍需Framework支持。其他Head维数、scale格式和非连续输出未验收。

请求边界与块表地址使用int64算术，二分中点为`lo+(hi-lo)//2`；避免合法int32请求数接近上限时`lo+hi`溢出。小型CUDA回归直接调用生产中点helper，并保留原溢出反例；没有分配巨型块表或声称全尺寸执行。
### RMSNorm的5120/7168维小批次

私有`_C.rms_norm`额外接收5120/7168维、少于256行的连续FP16/BF16输入，继续复用现有CUDA归约及原输出`copy_`路径。这些输入只有640/896个有效向量线程，局部启动补足CUB模板的1024线程；额外线程贡献零，不读取越界元素。已有256/1024线程、残差融合、Batch Invariance及其他未验证维度保留原路径。此为vLLM私有算子局部实现，不修改Framework通用归约、官方容差或Tensor语义；性能未评估。

## CUDA 分组 MoE 路由

私有算子 `_moe_C.grouped_topk` 仅用于推理。分数矩阵 `[tokens, E]` 和偏置向量 `[E]` 必须连续，位于同一 CUDA 设备上，且所有元素均为有限值。E 表示专家总数，K 表示每个 token 选取的专家数。

- **单组**要求 `n_group = topk_group = 1`、`1 <= E <= 1024`、`1 <= K <= min(16, E)`。分数和偏置可分别使用 FP16、BF16 或 FP32。内核将两者分别转换为 FP32，按加偏置后的分数降序选择专家，同分时优先选择索引较小的专家。
- **多组**仍要求分数和偏置均为 FP32，且 `(n_group, E)` 仅限 `(8, 16)`、`(4, 32)`、`(8, 64)`。每组最高的两个加偏置分数之和决定组间排序。可选 1 至 4 组，K 至少为 1，最多为 8，且不能超过所选组的专家总数。

`scoring_func=0` 接收调用方按输入精度计算的概率，取值范围为 [0, 1]。`scoring_func=1` 接收原始分数，由内核计算 sigmoid。算子按加偏置后的分数选择专家。单组中，E 小于 256，或 E 在 256 至 768 之间且 token 数超过 1024 时，按固定 Native 的 warp 路径从 FP32 选择分数中减去偏置来计算权重。大偏置可能使原分数在加法时被舍入，减回后得到零。其他单组配置沿 block 路径保留原分数。算子返回新分配的 FP32 权重和 int32 索引，保留输入存储、偏移和别名。输入检查会引入主机同步，尚未评估吞吐量。

历史 BF16 多组参考路径的两项失败（编译模式和即时执行模式）仍保留为 FAIL。单组验证不涵盖这些路径或完整 MoE 模型。


SwiGLU-OAI 的外部 CUDA 写入在所有参数校验通过后，使用公开 `jt.sync_all(True)` 完成调用方输出的旧读取者；合法空输出仍不发射 Kernel。原 Kernel、舍入、输出指针及别名不变。该进程范围同步可能增加延迟，未声明模型性能、Graph 或训练等效。

## DS-MLA原始字节缓存写入

CUDA私有`_C_cache_ops.concat_and_cache_mla`的`fp8_ds_mla`分支，以及`_C.fused_kimi_k3_mla_key_concat_ds_mla_insert`的无RoPE分支，支持BF16潜变量和uint8分页缓存。每个656字节行包含四组128元素的E4M3字节、四个FP32动态尺度和64个BF16位置分量的原始位；不创建Framework FP8 Tensor或视图。两个入口分别与固定Native入口逐字节比较，随后执行官方两入口相等测试，不能只以两个Adapter实现互相一致作为证明。

一个Triton Kernel按实际对齐行stride写入调用方原存储，融合入口同时拼接完整Key并保持Query不变；负slot仅跳过缓存写入。参考入口按slot数读取有效输入前缀，DS模式忽略传入的全局scale，与Native一致。仅接受SM89及更新CUDA、有限BF16潜变量、连续潜变量/slot与16字节对齐且互不重叠的行；活跃slot须合法且唯一。元数据复制到Host验证，Kernel写前使用公开同步完成旧读取者；不复制整缓存，不启用CPU计算fallback。空批次在Adapter中不写入；Native参考入口的零网格失败单独保留，不能宣称该项Native配对通过。非有限潜变量、旋转RoPE、FP16、其他KV格式、完整Kimi模型及性能未在此适配中验收。新增同步及Host校验的性能开销未测。


## Q/KV融合RMSNorm的非PDL启动参数

固定vLLM 0.29的`fused_q_kv_rmsnorm`在CUDA上使用与启动选项同名的`launch_pdl` Kernel constexpr。Adapter只在原值为`False`、平台不支持PDL且六个Tensor参数均为原生CUDA Tensor时，将完整绑定的Kernel参数按原签名位置传递；原Kernel源码、grid、数值计算、False取值、输出分配及启动选项保持一致。安装核验固定模块/Kernel哈希与签名，并通过公开事务维护所有权及回滚。未改变Framework的通用Triton启动器，也不增加同步、缓存或CPU计算回退。

FP16/BF16的原官方文件包含13个节点，覆盖打包输出及131072 Token启动边界；独立冻结输入另查零批次、带间隙输入行、非2次幂宽度、重复调用、旧输出、只读别名和非法形状。Native/Jittor输出存在少量低精度舍入差异，按原官方`rtol=atol=1e-2`检验并保留完整数组，不声明逐bit一致。PDL开启、支持PDL的设备、其他后端及完整模型/性能未由本项验收。

## 固定KDA元数据的非PDL启动绑定

仅在原生CUDA后端、不支持PDL的平台且调用方实际传入`launch_pdl=False`时，Adapter将固定vLLM的两个KDA元数据Kernel参数按原签名绑定后以位置参数转发，避免该constexpr被公开桥误当成启动选项移除。原Kernel、网格、stride、输出存储与`do_not_specialize`保持不变；两个入口在完整源码及签名核验后一起注册，支持所有权回滚。暂存入口在原位写入前通过公开`sync_all()`完成旧读取者，避免惰性计算延后读取被覆盖的缓冲；这是每次暂存新增的Host同步，尚无性能结论。新分配输出的对齐索引入口不增加该同步。其他后端、CPU或PDL路径不改写。本项只覆盖元数据暂存与对齐状态索引，不代表完整KDA模型、PDL、图捕获或性能验收。

## Fused Add RMSNorm的可选权重

固定vLLM私有`_C.fused_add_rms_norm`允许`weight=None`。Adapter仅对原生CUDA、同设备同dtype的连续非空二维FP32/FP16/BF16输入与残差，以及有限正epsilon，构造同dtype/device的单位权重向量并复用公开融合原语，最后通过`copy_`保留调用方存储、别名和旧读取者；空batch未纳入兼容范围，保留原路径。向量长度为Hidden维，不复制模型权重或整缓存。其他配置及已有加权路径保持原实现；该局部修复不表示Framework通用可选权重、训练、图捕获或完整模型已验收。单位向量分配和输出拷贝的性能未测。

## 无KV Cache的Pooling预热

V2块元数据适配器仅在配对Gather已实际进入单组融合路径时读取融合操作数。没有待执行Gather的普通调用直接保留上游Slot Mapping路径，因此零KV组返回原来的空slot张量，不虚构块表或缓存。已有单组融合Kernel、Runner作用域及其他设备路径不变；本修复不增加计算或同步，也不宣称模型性能提升。

## KDA初始状态Gather的非PDL启动

固定vLLM 0.29的`gather_initial_states`在原始`launch_pdl=False`、设备不支持PDL且四个参数均为原生CUDA Tensor时，复用既有启动适配，按原签名位置传递真实constexpr。模块与Kernel源码、签名和constexpr注解均受保护；公开事务负责所有权与回滚。原Kernel、page padding、mask、stride、新输出分配及启动选项保持不变，不添加同步或计算替代。CPU、其他后端及PDL路径沿原实现。局部验证不代表完整KDA模型、PDL、图捕获或性能验收；有效行索引仍须满足上游调用方前置条件。

## KDA recurrent启动参数的双重语义

固定vLLM 0.29 NVIDIA dense recurrent入口在原heuristics推导完成后，仅对显式`launch_pdl=False`、实际以关键字传入`num_stages`的非PDL原生CUDA调用，将Kernel参数按原签名位置传入，同时将同一个`num_stages`值保留为编译选项。不硬编码stage值，也不重新执行heuristics；仅位置传参、warmup、其他设备和PDL路径沿原实现。同模块packed入口复用既有false constexpr启动适配，保留其独立的stage编译选项。两处源码、签名、constexpr和heuristics均受保护，并使用公开事务回滚。Kernel、grid、布局和数学未改；原位state/out写入前通过公开同步完成旧读取者，每次调用增加同步开销，性能未测。该局部验证不声明完整KDA模型、PDL、训练或图捕获支持；有效状态索引仍须满足上游调用方前置条件。

## Kimi Prefill的GPT-J RoPE

私有`_C.fused_kimi_k3_mla_key_concat_kv_cache_insert`的非量化CUDA FP16/BF16入口可在同一Kernel中旋转Query末64维、拼接Key，并将512维潜变量原始位及旋转后的64维位置分量写入调用方分页缓存。Query前128维和只读输入不变；负slot仅跳过缓存写入，仍旋转Query并输出完整Key。原无RoPE实现和分派保持不变，不涉及Decode或DS-MLA量化入口。

位置须为连续CUDA int64 `[tokens]`；cos/sin须为连续CUDA FP32 `[positions,64]`，与Native实际按`position*64`寻址一致。Query允许对齐且不重叠的打包、带间隙或head-major行；输出与其他操作数不得重叠。写前回读紧凑位置/slot元数据，拒绝位置越界、非负slot越界或重复，再以公开同步完成旧读取者。原始NoPE/潜变量按16位搬运；旋转以FP32计算后一次转回目标dtype，按原官方容差验证，不声明旋转值逐bit一致。新增元数据Host传输和同步的性能未测；本项不表示完整Kimi模型、PDL、训练、图捕获或量化支持。

## Kimi Decode的GPT-J RoPE

私有`_C.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert`的非量化CUDA FP16/BF16入口可读取只读`ql_nope/q_pe/kv_c_normed/k_pe`，旋转64维位置分量后直接写入原576维Query输出及分页缓存。512维NoPE/潜变量按16位原始位搬运；负slot仅跳过缓存写入，不跳过Query输出。既有无RoPE Kernel和分派不变，不涉及Prefill、FP8或DS-MLA入口。

位置须为连续CUDA int64 `[tokens]`，cos/sin为连续CUDA FP32 `[positions,64]`；保留Native实际`position*64`寻址与FP32旋转后一次目标dtype转换。原对齐行stride准入继续适用，输出不能与任何输入或其他输出重叠。写前校验紧凑位置/slot范围及活跃slot唯一性，并以公开同步完成旧输出读取者。元数据Host复制与进程同步的性能开销未测；局部数值与存储验证不构成完整Kimi模型、PDL、训练或图捕获支持。

RoPE启动将每个Token的Head及一个Cache任务线性化，一维Grid最多65535个program，由int64轮次恢复Token/Head。Python整数计算任务数，写前拒绝超过int64寻址域的不可表示元数据；轮次计数避免末次task递增溢出。空Token不启动Kernel，零Head仍保留Cache任务。此几何修复不改变旋转公式、存储布局或原无RoPE路径；高任务数下的性能未测。

## Voxtral实时模型的时间频率初始化

固定vLLM的`TimeEmbedding`仅在原生CUDA、dim3072、theta10000及原FP32一维1536元素buffer下，将其初始化中的标量除法按独立Native CUDA的FP32倒数乘法舍入顺序计算。原构造器先执行，随后仅重新注册该构造器拥有的非持久化buffer；不读取参考数组、不复制Native值，也不改变Framework通用除法或原forward的dtype/device转换。完整模块、构造及forward源码和签名受保护，安装通过公开事务支持所有权回滚。其他配置保留原路径。此局部对齐不代表完整实时语音、关闭生命周期或Support整项已通过。


## Pooling的FP8响应表示

CUDA服务的固定`vllm.utils.serial_utils.tensor2binary`仅为已经由原vLLM放到CPU的FP32/FP16/BF16推理结果编码E4M3FN/E5M2响应字节。复用PR #230的CPU表示数学，不分配Framework FP8 Tensor、不替换模型计算、不调用Native Torch计算。每个元素一字节，三种endianness的FP8载荷相同；其他dtype仍调用原编码器，既有shape与scalar补丁保持各自所有权。

安装核验固定vLLM模块/函数源码、签名与活动Jittor namespace，使用公开事务注册并支持回滚。FP8编码前从该vLLM分发根只读定位唯一真实Native Torch参考分发，分别核验METADATA版本`2.13.0`、实际`version.py`的`2.13.0+cu130`及RECORD和两份原始FP8头文件哈希；不导入Native Torch。缺失、重复、foreign或变化的参考明确拒绝，不修改sysconfig或共享包。该CUDA选择不启用PR #230的CPU/ACL服务profile；后者仍独立交付。

Host同输入字节对照只证明CPU响应表示；完整原始客户端、模型向量、生命周期及真实CUDA服务验收单独记录，不据此声明Support11或Framework FP8计算支持。

## 通用MoE sqrt-softplus路由binding

私有CUDA `_moe_C.topk_softplus_sqrt`的非hash分支以局部Triton评分Kernel调用CUDA libdevice的`fast_expf/fast_logf/sqrt_rn`，匹配Native显式`__expf/__logf/sqrtf`的FP32分数和并列层级；后续仍复用公开CUDA Tensor选择与写入算子。保留Native的FP32 `sqrt(log(1+exp(x)))`、20阈值、NaN logits置零、bias参与选择后减回、并列小Expert ID优先、逐项归一化及路由缩放。原位写入FP32权重、int32/int64 Expert ID和int32源行索引；显式Padding输出零权重/-1 ID。只支持同设备连续Tensor、Native支持的Expert数和非空行；非Hash的uint32 ID及非有限bias明确拒绝，Hash候选范围见下节。实现先在GPU检查bias有限性，再同步读取一个布尔结果；重复argmax、分数临时量及该同步构成保守兼容开销，尚无模型性能结论。不修改全局Tensor/Framework或dsv4快路径，也不声明完整MoE模型、hash或其他路由入口支持。

评分Kernel只写新分配的FP32分数缓冲，不改变选择规则或加入tie epsilon。固定2×128相邻FP32输入同时验证k8专家成员与k12未归一化分数位；原成员FAIL和旧候选身份保留。新增局部评分启动的性能尚未评测，不改变Framework通用数学。


### Hash sqrt-softplus 局部候选

同一私有ABI在同时提供连续同设备`input_ids[rows]`和`tid2eid[vocab,k]`时提供Hash路径，两者须为相同int32/int64，输出ID可独立选择int32/int64。按表顺序保留重复Expert，忽略bias数值，完全保留source行缓冲。通用路径复用原20阈值评分，按Native lane归属依次累加，再执行XOR树；FP32、k6、重归一化且256/384 Expert时单独采用稳定softplus公式及先乘scale后除sum。只写原权重/ID存储，显式padding输出零/-1；原非Hash计算不变。

写入前在设备上校验所有Token及整个表的非负范围，Host仅读取归约布尔结果；Native没有完整校验这些域，因此这是Adapter准入限制。输入独有而无表、非连续布局、重叠输出、空行、uint32输出和非有限scale仍拒绝。Hash允许非有限FP32 bias，因为不读取其数值。Kernel只写新建权重/ID中间量，再通过公开`copy_`更新调用方存储，由其管理旧读取者和别名，不添加强制全局同步；评分和输出临时量及范围归约有开销，未作性能/Graph/训练声明。该路径已有固定配置的同设备Native/Jittor局部数值与存储对照；完整模型、图捕获和性能仍未验收。

## DS-MLA Decode字节缓存ABI

无RoPE的私有`_C.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert`接受BF16的512维潜在Query与64维位置分量，按原始16位拼接到调用方576维输出，并复用既有DS-MLA编码器写入uint8的656字节Cache行。负slot仍输出Query，仅跳过Cache；不创建Framework FP8 Tensor。输入布局、Native对齐、独立输出、有限潜变量、slot容量及唯一性在任何写入前验证，随后公开同步完成旧读取者。Query拼接与原字节编码为两次CUDA启动，不分配整份Query/Cache临时副本；不声明Native单次启动或性能等价。RoPE、其他精度、训练、Graph及完整模型不在本项范围。

## LoRA PDL拒绝边界

固定vLLM LoRA expand/shrink私有Kernel的`launch_pdl=True`在Jittor原生CUDA后端明确拒绝。补丁核验原模块/Kernel源码与签名，通过公开事务安装并支持回滚。`False`、省略参数与其他后端原样交给当前Core，不改参数绑定、不将元数据搬到CPU、不加入同步；它不声明PDL加速或完整LoRA模型验收。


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
