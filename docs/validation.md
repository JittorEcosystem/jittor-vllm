# 运行验证记录

[English](validation.en.md) · [机器记录](validation.json) · [运行配方](../profiles/qwen3-0.6b-cuda-eager.json)

- 日期：2026-10-30。
- 状态：单卡CUDA功能验证；不是全库、全模型或生产性能验收。
- Adapter：2.0.0.dev2开发代码；运行时核心代码绑定`40d4414f45b89b7cb7f5efdc06ca622b674d772a`。
- 上游：vLLM0.29.0，`98dff2a81d747d1dba01a47f939f48c3526d4206`；Transformers5.13.0。
- 环境：Python3.11、RTX4090、NVCC13.0.88、CUDA runtime13.0.96、Triton3.7.1；完整依赖检查通过。
- 维护者：本仓库维护者；框架API、上游私有接口、依赖、模型、设备或比较协议变化即复查。

## 实际执行

| 场景 | 结果与范围 |
|---|---|
| `doctor --runtime` | 真实Jittor身份、CUDA计算、显存查询、int32 cumsum、非连续dtype view的共享指针/双向写穿、零回退均通过 |
| Tiny Qwen3 独立参考 | 相同权重、输入`[1,7,13,5]`，候选与真实PyTorch2.13.0+cu130均输出`[96,63,84]`；三步全部128词表logprobs最大绝对误差`4.76837158203125e-7` |
| Qwen3-0.6B 离线 | 596,049,920参数全部为Jittor Var且驻留CUDA；生成12token，回退计数增量0 |
| 官方HTTP服务 | API进程与spawned模型worker不同；worker实际参数、身份、设备和fallback验证后才启动HTTP；模型只加载一次 |
| HTTP功能 | health/models、重复completion、中文chat、SSE流式、两prompt批量、有限logprobs、未知模型404均通过 |
| 官方OpenAI SDK | 真实流式客户端返回`法国首都是巴黎。` |
| HTTP基准 | 1次预热后4请求/并发2/每请求16token；64输出token，4成功0失败；使用实际usage与完整测量墙钟 |

实测completion：输入`The capital of France is`，输出
`Paris. The capital of Italy is Rome. The capital of`。
模型为`Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`，
权重SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。
Tiny是另一个合成测试模型，不将其数值对拍扩张为全部预训练模型的数值验收。

HTTP样本吞吐3.78输出token/s，TTFT p50/p95为1.20/1.64秒，总延迟p50/p95为2.54/12.89秒。
这是小样本客户端测量，包含排队、eager执行和客户端开销；性能尚未优化，不能据此声称速度优势。

## 自动回归入口

```bash
python tools/run_host_tests.py
python tools/check_compatibility.py

# 先按 quickstart 配置 shim 和实验环境；显式选中后，缺少前置条件是失败而非skip。
JITTOR_VLLM_TEST_MODEL="$TINY_MODEL_DIR" \
  python -m pytest -q --adapter-suite runtime tests/test_generation_integration.py
JITTOR_VLLM_TEST_BASE_URL=http://127.0.0.1:8000 SERVED_MODEL=qwen3-jittor \
  python -m pytest -q --adapter-suite runtime tests/test_server_integration.py
```

生成回归使用小checkpoint、token IDs及16MiB KV配置；不要直接把这组内存参数套到大模型。
设置`JITTOR_VLLM_TEST_USE_INSTALLED=1`：旧包装器用`-I`；官方API用例保留shim路径、去除checkout路径，在临时目录验证安装包。
HTTP文件的7个真实场景已通过。主机契约、这些功能测试和独立数值参考分别报告，不能互相替代。

## 核心与证据边界

核心修复的CPU core门禁327通过、45跳过、1预期失败；结构失败修正后相关门禁通过。
CUDA定向覆盖dtype-view11项、内存查询3项、cuFFT4项、softmax5项；完整Triton后端文件
23通过、3个多设备用例因仅分配单卡跳过。核心仍在独立本地分支，未合入上游。

[机器记录](validation.json)保存具体结果、原始产物哈希和framework wheel哈希；core及frontend
wheel分别逐文件核对了1166/182个载荷与对应核心代码一致。原始日志、数组、模型和构建产物
在`$JITTOR_LAB_ROOT/_state/vllm-product/20261030/`，不入仓。

未验收：NPU/ROCm/Corex、多卡、量化、LoRA、推测解码、训练、所有官方HTTP路由和生产吞吐。
HTTP启动记录证明worker初始化时无fallback；离线生成另在解码后检查计数，二者口径不混写。

## 安装包复验（2026-10-31）

安装wheel后，使用`-I`从源码树外运行：真实生成integration 1项通过，安装包服务的HTTP integration 7项通过，官方SDK再次返回“法国首都是巴黎。”。16个运行时Python载荷逐文件与当前源码一致。host全量首轮278通过，README插件边界说明补全后失败的1项定向通过；合计279项host契约通过，18项真实runtime用例明确未选中，另15个runtime/integration文件在host收集前排除。


## 官方入口复验（2026-11-01）

状态：已通过上述有限 CUDA 配方；adapter 代码提交 `4369cfcc75821180c11c5764eadc6b605396a1b9`。
核心与上游提交沿用本文固定基线，维护者及复查条件同上。

- 官方 `LLM.generate()`：新回归直接导入 vLLM，无生成包装器；1 项通过。Tiny 模型
  656,256 参数均为 Jittor CUDA Var，三个 token 为 `[96,63,84]`，与原独立参考一致。
  生成前后 worker RPC 的回退计数均为 0；执行模式明确记录为同进程。
- 官方 `vllm serve`：从源码树外启动已安装包，console target 为
  `vllm.entrypoints.cli.main:main`；7 项 HTTP 回归通过。独立 spawn worker 的
  596,049,920 参数全部为 Jittor CUDA Var，全部请求及额外生成后回退计数仍为 0。
  12-token completion 与此前相同；中文回答为“法国首都是巴黎。”。
- Worker 证据通过官方 `--worker-extension-cls` 和 collective RPC 获取；仅测试时在
  loopback 开启开发端点。它不是用户服务的必开配置，也不意味着官方 launcher 增加了
  旧包装器的启动前握手。测试服务及其 worker 已关闭。
- Host 285 项通过；元数据与 wheel/sdist 边界检查通过，16 个已安装运行时文件与源码一致。

第一次服务启动因其他任务占用显存而被上游内存检查拒绝；换到空闲同型设备后完成以上验收。
环境中失效的临时 CUDA 链接已恢复到完整 13.0.88 工具链。原始产物与 SHA256 记录在
[机器记录](validation.json) 的 `upstream_entrypoints_recheck`，不改变 10 月记录的原始入口。

## 自动依赖升级与已安装 2.0.1 复验（2026-11-01）

状态：以下有限范围验收通过，核心已通过 PR #18059 合入 `2.0-refactor`；维护者及复查条件同上。
本次 adapter 为 `2.0.0.dev3`，core/frontend 均为 `2.0.1`，源码固定为
`ee116312ed3448a51c77ab1c9e2abeb45677f7f7`；vLLM 版本与提交、Qwen3-0.6B
模型快照及 FP32/CUDA/eager/TRITON_ATTN 配方保持上述固定身份。

从 core/frontend `2.0.0`、adapter `dev2` 环境正常安装 `dev3` wheel，未使用
`--no-deps` 或强制重装；pip 自动下载公开 codeload 归档、构建并将两项框架依赖升级为
`2.0.1`，无需手动打补丁。PEP 610 来源、前端 `compat` 子目录与归档 SHA256
`df617ceb1d38f9cd9a5a2708ff888a1322c5083a3ae432d74f457cdbac1d72b7` 均核验通过。
已安装 core/frontend 的 1166/182 个运行时文件与该源码逐字节相同；实际导入指向
site-packages，未设置 `JITTOR_SOURCE_ROOT`。CUDA SDK/编译工具链与模型仍须由环境提供。

- 官方 `LLM.generate()` 安装包用例 1 项通过（另 1 项未选中；冷编译共 447.43 秒）。
  Tiny 权重 SHA256 为 `d2f41ad89248c9b7b4d17b77b57e912be06a352604a5501e357d42c945ce9050`，
  固定输入 `[1,7,13,5]` 输出 `[96,63,84]`；656,256 个参数均为 Jittor CUDA Var，
  生成前后 fallback 为 0。这里只与历史独立真实 Torch oracle 的同输入、同权重 token
  结果比较；没有重跑全词表 logprob 对拍，本文历史误差和性能数字不能归到本次提交。
- 官方 `vllm serve` 的 7 项 HTTP 用例通过（1.64 秒）；12-token completion 为
  ` Paris. The capital of Italy is Rome. The capital of`，中文回答为“法国首都是巴黎。”。
  全部请求前后，独立 spawn worker 的 596,049,920 个参数均为 Jittor CUDA Var，
  fallback 均为 0。此次没有重跑独立 OpenAI SDK 客户端验收。
- 环境中的只读 vLLM 载荷缺少 console 文件，使用 pip distlib 按其发行元数据生成
  官方 `vllm.entrypoints.cli.main:main` 入口，无 adapter 包装器。首次服务启动因 Unix
  socket 路径过长失败，设置上游 `VLLM_RPC_BASE_PATH` 为较短的实验状态目录后通过。
  测试专用 loopback RPC 取证完成后服务退出码为 0，父进程及全部子进程均已退出；
  Python resource tracker 报告一次 semaphore 清理警告。

[机器记录](validation.json) 新增 `qwen3-0.6b-installed-2.0.1-cuda-fp32`，历史 run
完整保留；[当前 profile](../profiles/qwen3-0.6b-cuda-eager.json) 指向本次记录。
原始证据在 `$JITTOR_LAB_ROOT/_state/vllm-core-merge/20261101/`，记录包含自动升级日志、
来源与文件核验、API/HTTP 测试、worker 前后证据及各自产物 SHA256。

### 空批次边界修正后的复验（2026-11-02）

保留上游空请求 ValueError 后，重新构建并正常安装 adapter；16 个安装后的运行时文件与
当前源码一致，核心/前端 1348 个文件仍对应 `ee116312`。官方 API 1 项通过（32.04 秒），
官方服务 HTTP 7 项通过（1.45 秒），英文补全与中文聊天符合预期；596049920 个参数
仍全部归属 Jittor CUDA，请求前后 fallback 均为 0，服务退出成功。
22 项 host/device 元数据测试在真实 CUDA 上通过，CPU 模式记录设备跳过。
证据及哈希见当前机器记录的 `post_guard_recheck`；未新增完整独立 oracle 或性能声明。
