# 开发与维护

[English](development.en.md) · [文档首页](index.md)

## 代码边界

每个下游库独立发行 adapter。通用算子、存储和设备能力归 Jittor；Torch 公共接口与语义归 compat；本仓只维护 vLLM 特有的接入。

`jittor.module_patches` 提供 before-import / after-import 注册，使用公开事务处理所有权与回滚。`vllm.general_plugins` 提供 worker 运行检查。不得修改框架命名空间来伪装支持。

## 注意力后端与图重放限制

vLLM 0.29 的 FlashAttention 后端按 `[blocks, kv_heads, block_size, 2*head_dim]` 组织 KV 缓存，而本仓的 paged attention 读取 `[blocks, 2, block_size, kv_heads, head_dim]`；两者不是同一个内存排列，因此默认后端为 `TRITON_ATTN`。Triton 内核对 Jittor 自动图重放是 opaque 操作（trace 中出现 Triton launch 时重放拒绝捕获），解码步的模型图因此每步重建，这是当前离线生成的性能上限。

不要为 vLLM 服务开启自动图重放。注意力元数据（block table、slot mapping、序列长度）保存在 forward context 中，不在模型调用的参数里；重放会冻结首次捕获的元数据，随后从过期的缓存位置解码（实测输出会退化为重复短语）。实验性 Jittor 解码路径（`JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1`）要求启动时 `JT_AUTO_GRAPH_REPLAY=0`；重放开启时该路径拒绝安装。该解码路径在 prompt 处理结束后为每层维护一份连续镜像缓存：vLLM 传入的分层缓存是跨步视图，Jittor 对它的高级索引写入和 gather 会转置整张页表，镜像让两者退化为普通拷贝（离线生成 batch1 19.3→26.1 tok/s，batch8 136.1→175.3 tok/s，token ids 与不启用时一致）。`JITTOR_VLLM_DECODE_MIRROR=0` 可关闭镜像。解码注意力本身也已融合为每层一个 CUDA kernel（页表 gather、布局变换、带掩码 softmax 与两次 matmul 合为一次发射），`JITTOR_VLLM_FUSED_ATTN=0` 可关闭；离线生成 batch1 30.0→33.5、batch8 195.9→220.6 tok/s，token ids 与未融合时一致。Qwen3 的 q/k RMSNorm 与 RoPE 也各融合成一个 CUDA kernel（`JITTOR_VLLM_QK_FUSED=0` 可关闭；KV 写入按 step 复用同一 slot mapping 的块/偏移拆分（`JITTOR_VLLM_SPLIT_CACHE=0` 可关闭），同作业 A/B 约 +3%。），batch1 33.5→42.9、batch8 220.6→275.6 tok/s，token ids 同样一致。qkv 投影后的 split 与 q/k Norm+RoPE 也已合并为一个三输出 kernel（`JITTOR_VLLM_QKV_FUSED=0` 可关闭），batch1 46.7→49.0、batch8 301.5→323.8 tok/s，ids 一致。注意力结果的形状已与输出缓冲一致时直接赋值、跳过恒等 reshape（交替 A/B 下 batch1 序列时间 -7%、batch8 -2.5%）。形状一致时改为直接交换缓冲区（`output.swap`，`JITTOR_VLLM_OUT_SWAP=0` 可关闭）：交替 A/B 下 batch1 序列时间再 -3.4%、batch8 -3%。由于该方式每步复制整层镜像，仅在单层缓存 ≤16 MiB 且 float32 时启用（`JITTOR_VLLM_COPY_SCATTER_MAX_BYTES` 可调），大缓存自动回退到就地写 + sync。注意力的结果写回改用缓冲区重绑定（`JITTOR_VLLM_OUT_ASSIGN=0` 可关闭），同一进程交替 A/B 下 batch1 时间 -3.3%、batch8 时间 -2.7%。decode 的 KV 写入改为函数式 copy-scatter（返回更新后的镜像，依赖由图跟踪，去掉逐层 setitem+assign+sync；`JITTOR_VLLM_COPY_SCATTER=0` 可关闭）：同进程交替 A/B 下 batch1 1.288→1.064 s（+17%）、batch8 1.562→1.280 s（+18%），ids 一致。该 copy-scatter 与解码注意力现已合并为一个双输出 kernel：同一发射既返回更新后的镜像，也返回本步注意力结果（当前位置的 K/V 直接取 kernel 入参）；每层少一次 kernel 发射，交替 A/B 下 batch1 1.096→1.059 s、batch8 1.295→1.270 s（+2.0%），ids 一致。`JITTOR_VLLM_FUSED_ATTN_COPY=0` 可关闭，关闭后回到先 copy-scatter 再注意力的两次发射。其后的解码步骤把这层缓存作为 `jt.code` 的显式输出原地写入（首步仍用拷贝路径生成一个原生镜像，之后只写 R 行；`JITTOR_VLLM_INPLACE_UPDATE=0` 可关闭）：交替 A/B 下 batch8 1.2895→1.2726 s（+1.3%），ids 一致。解码 kernel 的并发数与令牌数不再写进源码，而由输入 shape 在运行时提供：JIT 缓存以源码+形状为键，内联这些值会让每个新并发数各触发一次编译（实测单次约 3.3 s），改用 `in0_shape0` 后同一 kernel 跨并发数复用（首次 3.3 s，之后 <1 ms），生成 ids 不变。prefill 注意力同样提供单个 `jt.code` kernel（`JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=1`）：对同一块表做因果 paged 注意力。Qwen3-0.6B fp32、32 token 生成、交替 A/B 下 batch8 850.9→860.2 tok/s（+1.1%）、batch16 1033.7→1052.9 tok/s（+1.9%），文本一致；默认关闭，因为在 64 token 的生成里它只值 1-2%，省下的主要是 Triton 桥每次约 1 ms 的发射开销。解码 kernel 现在也接受 float16/bfloat16：读写按模型 dtype 转换、内部按 float32 累加。Qwen3-0.6B bf16 下 batch1 61.7 / batch8 444.2 tok/s，对 torch bf16 为 +8.9%/+1.8%，相对自身 fp32 的 batch8 提升 +10.7%；batch-8 首个请求的 16 个 token 与 torch 逐位一致，batch1 仅在一个 0.125 nats 的近平局处不同（不改融合 kernel 也会发生，属 bf16 不同 batch 形状的舍入差）。贪心 decode 在没有任何 penalty/top-k/top-p/min-p/logprobs 处理时直接取 argmax（`JITTOR_VLLM_GREEDY_SAMPLER=0` 可关闭），跳过每步的 gumbel 采样 kernel；交替 A/B 下 batch1 0.500→0.492 s，batch8 持平，ids 与原来一致。服务时默认关闭 Jittor Triton 兼容层的弹跳守卫（vLLM 的 Triton 内核按构造保证边界；`JITTOR_VLLM_TRITON_GUARD=1` 可恢复），Qwen3-0.6B fp32 解码从 6.25/15.07 ms 降到 **5.86/12.89 ms/步**，ids 不变。解码步还提供一个可选的设备图回放（`JITTOR_VLLM_DECODE_REPLAY=1`）：在引擎预热之后、第 `JITTOR_VLLM_REPLAY_SKIP`（默认 6）个真实解码步处捕获一次 `jt.capture_step(...)`，之后每步重放整张图；prompt 刷新镜像时丢弃重捕。Qwen3-0.6B fp32 下 48-token 的 greedy ids 与 eager 完全一致，单请求 64 token 生成 1.075→0.499 s（2.15×）、batch8 约 1.29→1.02 s（1.25×）。默认关闭：捕获点、镜像刷新和形状变化都由适配器判断，属于实验性路径。开启回放后，`JITTOR_VLLM_REPLAY_MULTI=1` 按解码 batch 尺寸各保留一张捕获图，请求陆续结束（batch 8→7→…）时不再丢弃整图：Qwen3-0.6B fp32、batch8、64 token 生成在同一作业 A/B 下从 0.93–0.95 s 降到 0.83–0.86 s，ids 不变。没有新请求调度的解码步会跳过 sampler 的 staged-write 拷贝（`JITTOR_VLLM_SKIP_IDLE_STAGED_WRITES=0` 恢复每步拷贝）：同作业 A/B 下 batch8 吞吐 610→632 tok/s，生成文本逐字一致。跨 prompt 保留捕获改为 opt-in（`JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1` 且 `JITTOR_VLLM_MIRROR_INPLACE=1`）：它只在服务 prompt 不变时成立，因为捕获读取的是录制时的镜像缓冲，后续 prompt 的 KV 行到不了那里（issue #59）。默认改为丢弃并重捕获。Qwen3-0.6B fp32、batch8、64 token 生成：0.795→0.658 s（+20%），文本一致。单引擎时，空闲转换不再执行只为 DP 集合通信服务的 dummy 前向（`JITTOR_VLLM_SKIP_IDLE_DUMMY=0` 恢复）：batch8 762→776 tok/s，文本一致。块表在没有任何块 id 变化时跳过重收集（`JITTOR_VLLM_SKIP_IDLE_GATHER=0` 恢复）：775→787 tok/s，文本一致。块表的暂存写入只在确有 append 时才应用（`JITTOR_VLLM_SKIP_IDLE_APPLY=0` 恢复）：783→795 tok/s，文本一致。采样 id 的回读从构造挪到 `get_output`（`JITTOR_VLLM_DEFER_OUTPUT=0` 恢复为构造时回读），让引擎先把下一步交给 GPU；配合 `async_scheduling=True`：795→819 tok/s，文本一致。内容未变的 host 数组不再重复上传（`JITTOR_VLLM_SKIP_IDLE_UPLOAD=0` 恢复）：805→814 tok/s，文本一致。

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

**解码重放的正确性：** 使用按尺寸缓存的重放后，重放只用于引擎启动时的 batch 尺寸；更小的 batch（有请求结束）保持 eager 路径。该配置下与 torch cudagraph 的同作业对照文本一致：torch 1464.5 tok/s md5 `ff26cbb431`，eager 460.3 md5 `ff26cbb431`，重放 732.4 md5 `ff26cbb431`（比 eager 快 59%，fp32）。bf16 下 eager 仍与 torch 一致而重放不一致（torch 2315.1 md5 `ff26cbb431`、eager 483.9 md5 `ff26cbb431`、replay 1144.0 md5 `2c821d8a2f`），因此 bf16 重放尚未验证（issue #59）。在 batch 缩小后再重放会从该步起偏离 eager（`JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1` 恢复旧行为），因此默认使用该门控。仍未解决：同一引擎换成另一组 prompt 时会用捕获时的上下文解码（issue #59）。

显式解码使用公共 `jt.capture_step` 接口记录 KV 镜像的可变状态，捕获错误直接抛出。默认在 prompt 刷新时丢弃捕获。`JITTOR_VLLM_ATTN_KEY_WARPS=8` 可为 FP32、head_dim=128 的原地解码注意力启用按 key 分片的多 warp 归约；可选 4、8、16，默认 0 保留原路径。其他 dtype 和维度继续使用既有实现。参数控制执行布局，不改变注意力定义；支持验收仍以实际版本、形状和设备记录为准。

`JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=1` 为 vLLM 0.29 的现代 `AsyncOutput` 提供 CUDA 异步输出：在构造时将 token ID 和实际采样数量一起提交给 `jt.fetch`，回调复制为自有 NumPy 数组，`get_output` 等待对应副本。配合 `VLLM_ASYNC_SCHED=1` 时可与下一步模型执行重叠。默认关闭；需要核心支持通过非阻塞 `jt.sync_all(False)` 派发已完成回调，见 [Jittor #18172](https://github.com/Jittor/jittor/issues/18172)。保留临时 H2D 源的同步保护；额外的 logprobs、NaN 诊断、采样 mask、路由专家和 EP 故障检查继续走既有路径。未知构造签名不安装该补丁，运行或回调错误直接传播。此开关不扩大功能或芯片支持声明。


## Prefill 显式捕获

`JITTOR_VLLM_PREFILL_REPLAY=1` 为适用的 prompt 前向保留公共 `jt.capture_step` 捕获。配合 `JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=1`、`JITTOR_VLLM_DECODE_REPLAY=1`，并保持 `JT_AUTO_GRAPH_REPLAY=0`。索引存储写入能力随安装约束所指定的 Jittor 核心构建；集成层只负责 vLLM 的元数据和调度接入。

当前捕获范围为未量化 FP32、CUDA、TP1/PP1/DP1，关闭 prefix caching、chunked prefill、LoRA、speculative decoding 和 DBO。只有当本次调度的所有请求都是新请求时才捕获；混合新旧请求及带额外模型输入的调用使用既有执行路径。输入 token、position 和四份注意力元数据均为每次更新的显式输入。

缓存键包括输入规模、注意力边界及 KV 对象身份。最多保留八份捕获，同时保留它们的 KV 对象，避免存储替换后对象身份复用造成误命中。每次 prefill 回放结束后，标记这些层所拥有的 KV 镜像需要刷新。解码随后通过已刷新的镜像继续执行。

正确性验证须实际进入 CUDA 图回放，并覆盖相同形状的不同 prompt、混合长度、返回旧形状和缓存替换。对比参考、误差标准和当前设备范围以[测试说明](testing.md)及[验证记录](validation.md)为准；执行结果在 [Jittor #18167](https://github.com/Jittor/jittor/issues/18167) 记录。
