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

### ACL文本路径的可选音频扩展

显式ACL、已激活的vLLM和Jittor-owned Torch下，仅对固定Transformers 5.22.1的完整audio_utils源码延迟torchaudio导入，移动到load_audio的torchaudio分支、原requires_backends检查之后。版本、模块所有权、源码SHA和消费者AST均受保护。真实音频解码仍导入原包，缺少libtorch扩展ABI时保留原错误；不提供音频能力、替代模块或可用性标志。不改写安装文件，不改变CUDA路径。此导入兼容不代表官方节点数值或音频功能已验收。

### 固定ACL基线的可选ONNX注册

仅在显式ACL、已激活owned vLLM、TorchVision 0.28.0+cpu及精确0a23+ed77 compat exporter来源下，延迟TorchVision ops的ONNX符号注册。原exporter明确抛NotImplementedError且没有register_custom_op_symbolic；本适配不添加该接口、opset模块或可用性标志。普通算子导入保持，显式调用_register_custom_op仍导入真实注册模块并保留原始错误。有真实注册接口的源码分支仍在初始化时注册。包、ops、注册源码SHA与AST受保护，不改安装原件、官方测试或CUDA路径。此导入边界不代表ONNX或NPU算术已验收。

### 独立CPU导入验证组合

显式 `JT_BACKEND=cpu`、`JITTOR_VLLM_PLATFORM=cpu` 可接收精确vLLM 0.29.0+cpu/0.29.0配对。运行时必须为真实Jittor-owned CPU前端；不改CUDA选择，不代表NPU或模型验收。已审查的可选依赖延迟导入仍保留全部版本、源SHA、AST和实际消费者错误。Native固定0a23，Python compat使用独立声明的不可变回迁提交；正常依赖解析不应把回迁覆盖为原0a23前端。
