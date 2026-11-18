# 开发与维护

[English](development.en.md) · [文档首页](index.md)

## 代码与版本边界

本仓只维护 vLLM 特有接入。通用计算、存储、设备和捕获能力归 Jittor；公共 Torch 语义归 compat。集成通过公开接口调用它们，不修改框架命名空间，也不要求用户手动打补丁。

`jittor.module_patches` 注册 before-import / after-import 适配，事务负责所有权与回滚；`vllm.general_plugins` 注册 worker 检查。未知私有签名不得套用旧补丁，运行和编译错误不能被当成成功。

安装版本和固定源码在 `pyproject.toml`、`compatibility.json` 维护，CI 核对两者一致。本开发版需要尚待合入的核心修复，包括异步 fetch 进度、存储读者排序、数组放置、捕获状态和 BF16 数值：[核心工作记录](https://github.com/Jittor/jittor/issues/18167)、[状态别名](https://github.com/Jittor/jittor/pull/18177)、[捕获中的索引写入](https://github.com/Jittor/jittor/pull/18178)、[BF16 捕获写入](https://github.com/Jittor/jittor/pull/18183)及 [RMSNorm 权重精度](https://github.com/Jittor/jittor/pull/18182)。安装约束直接取得配套源码；版本准入不代表整库或所有芯片验收。

## 显式图重放

自动图重放无法从普通模型调用参数中看到全部 vLLM 注意力状态。因此这条路径必须设置 `JT_AUTO_GRAPH_REPLAY=0`，由集成层使用公共 `jt.capture_step`，把 token、position、序列长度、block table、slot mapping 和 query start location 作为更新输入。

| 开关 | 行为 |
|---|---|
| `JITTOR_VLLM_JITTOR_DECODE_ATTENTION=1` | 使用 Jittor CUDA 解码注意力与 KV 镜像 |
| `JITTOR_VLLM_DECODE_REPLAY=1` | 显式捕获解码步骤 |
| `JITTOR_VLLM_REPLAY_MULTI=1` | 按解码 batch 尺寸保留独立捕获 |
| `JITTOR_VLLM_REPLAY_SMALLER_SHAPES=1` | 请求陆续完成时允许捕获较小的解码 batch |
| `JITTOR_VLLM_MIRROR_INPLACE=1` | 在模型所拥有的镜像存储上更新 KV |
| `JITTOR_VLLM_KEEP_REPLAY_ON_REFRESH=1` | 刷新镜像后保留适用的显式解码捕获 |
| `JITTOR_VLLM_JITTOR_PREFILL_ATTENTION=1` | 使用 Jittor CUDA prefill 注意力 |
| `JITTOR_VLLM_PREFILL_REPLAY=1` | 为适用的新请求捕获 prefill |
| `JITTOR_VLLM_NATIVE_METADATA_ANY=1` | 为适用 batch 使用原生元数据路径 |
| `JITTOR_VLLM_ATTN_KEY_WARPS=4/8/16` | 头宽 128 的 FP32 key warp 归约和 BF16 分块解码。默认 0 使用既有布局 |
| `JITTOR_VLLM_EXPERIMENTAL_ASYNC_FETCH=1` | 为适用的现代 `AsyncOutput` 提交异步输出副本 |

这些实验性开关不扩大支持声明。当前实测配置与限制以[功能与芯片支持](support.md)及[验证记录](validation.md)为准，复现见[测试说明](testing.md)。

### Prefill 的适用范围与状态所有权

捕获范围为 CUDA 上未量化的 FP32 或 BF16，TP1/PP1/DP1，关闭 prefix caching、chunked prefill、LoRA、speculative decoding 和 DBO。本次调度的所有请求须为新请求，最长 query 须为 2 至 128 token。更长的 query 由固定版本的 vLLM Triton 注意力处理。混合新旧请求、encoder-decoder 及额外模型输入使用既有执行路径。

CUDA 上，符合条件且注意力头宽为 128 的 BF16 prefill 每次处理 32 个 key。分母和运行中的最大值保留 FP32，乘 V 前把概率转换为 BF16，匹配固定版本的 vLLM Triton 内核。已有长缓存的请求也走 vLLM 注意力路径。

启用 key 分片后，紧凑布局的 BF16 解码按 16 个 key 分块，最多分 16 个 CUDA 线程块处理。各块的边界随实际序列长度变化，图重放时可使用新的长度。各分片以 FP32 累积分子、最大值和分母，乘 V 前将概率转成 BF16，最后合并分片。CUDA BF16 RMSNorm 按 vLLM CUDA 内核的顺序在 FP32 下乘权重，再统一转换精度。

缓存键包括输入规模、注意力边界与实际 KV 对象身份，最多保留八份捕获。捕获同时持有对应 KV 对象，防止对象身份复用造成误命中；淘汰时使捕获失效。元数据作为每次调用的显式输入，结束后恢复解码模板，并标记本模型所拥有的 KV 镜像需要刷新。其他模型的镜像不参与更新。

核心负责共享分配上的物理视图只记录一个可恢复的状态根，以及符合条件的捕获内索引写入。集成层不复制这套通用逻辑。主机测试检查路由、所有权、淘汰与模板恢复；真实 CUDA 测试检查写入和数值，并断言确实发生了图重放。

### 异步输出和数组分配

现代 `AsyncOutput` 在构造时把 token ID 和实际采样数量提交给 `jt.fetch`。回调复制为独立 NumPy 数组，`get_output` 等待对应副本；配合 `VLLM_ASYNC_SCHED=1` 可与后续模型工作重叠。保留临时 H2D 源的同步保护。额外的 logprobs、诊断信息、采样 mask、路由专家和 EP 检查继续使用既有路径。

原生数组构造与 CPU 暂存的内存策略会影响该工作负载。验证工具在创建引擎前设置公共 `jt.flags.use_cuda_host_allocator=0`；它是明确的运行配置，不是替换算子。复现相同配置时在创建引擎前设置：

```python
import jittor as jt
jt.flags.use_cuda_host_allocator = 0
```

不因一个工作负载的结果修改其他应用的分配器默认值。

## 模板与维护流程

复用目录职责、测试分层和证据格式；新仓库替换包名、入口、上游版本与提交，并运行自己的测试。

| 内容 | 维护位置 |
|---|---|
| 安装版本与源码约束 | `pyproject.toml`、`compatibility.json` |
| 上游原件及来源 | `upstream/vllm/`、`upstream/lock.json`、`upstream/catalog.json` |
| 功能与设备声明、原始执行身份 | `support/scope.json`、`support/results.json` |
| 自动生成的人可读页面 | `docs/support*.md`、`docs/validation*.md` |
| 原始日志、模型、缓存和测速数据 | 仓外运行目录；执行结论写入 issue/PR |

1. 同步远端，保留本地工作并记录完整源码 SHA。
2. 固定上游原件；保留断言、fixtures 和许可证，以哈希核验字节。
3. 最小复现后将问题修到所属仓库，首次 JIT 串行执行，测试与测速使用不同缓存。
4. 在目标设备执行；数值参考使用独立原生框架，测速前先过正确性门槛。
5. 记录真实 run、设备、模型与范围。核心或安装约束改变后，旧 PASS 保留为历史，不自动转为新版通过。
6. 生成文档并完成检查。wheel 仅携带运行实现，sdist 携带测试、文档和支持记录。

```bash
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/check_compatibility.py
python tools/run_host_tests.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

[记录格式](../support/README.md) · [数值回归与验收标准](testing.md)
