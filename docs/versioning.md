# 版本与功能边界

[English](versioning.en.md) · [机器矩阵](../compatibility.json)

本发行候选为`jittor-vllm-adapters==2.0.0.dev3`。adapter激活要求vLLM0.29.0；已测试上游提交为
`98dff2a81d747d1dba01a47f939f48c3526d4206`。实验路径还对两处私有导入适配做精确源码SHA校验。
未知版本或源文件变化会明确拒绝，而不是自动扩大支持范围。

发行依赖也精确声明 `vllm==0.29.0`，不是仅在示例或 constraints 中建议固定版本。
正常安装由依赖解析器约束版本；`--no-deps` 安装和后续环境改动仍由运行时门禁检查。

核心与前端发行版本均为 `2.0.1`；两个依赖直接锁定官方仓库提交
`ee116312ed3448a51c77ab1c9e2abeb45677f7f7` 的 codeload 源码归档，前端使用 `#subdirectory=compat`。
正常 pip 安装会自动构建安装；旧 `2.0.0` 不满足 doctor 元数据门禁。
[核心集成 PR #18059](https://github.com/Jittor/jittor/pull/18059) 已合并到 `2.0-refactor`。
源码来源与版本在 `compatibility.json` 的 `framework_source` 中维护；
历史 extraction 身份不能用作当前依赖。详见[核心前置](framework-prerequisites.md)。
核心发行版本、源码提交、adapter版本、上游库、模型快照和设备环境各自记录，不用一个版本号
替代全部身份。当前验收Python3.11；包语法/依赖下界为Python3.10。

| 信息 | 位置/含义 |
|---|---|
| 实际功能与范围 | [验证记录](validation.md)，单CUDA FP32 text generation/HTTP |
| 可执行参数配方 | [Qwen3-0.6B profile](../profiles/qwen3-0.6b-cuda-eager.json)，要求配套核心及模型 |
| 历史组件证据 | [旧原语profile](../profiles/decoder-primitives-0.29.0.json)，保持原CPU/CUDA三原语身份 |
| 环境约束 | `requirements/engine-0.29.0.constraints.txt`，观测到的Linux/Python3.11依赖闭包 |
| 检查 | `tools/check_compatibility.py`核对元数据、执行guard、profile与记录范围；不代替实际GPU执行 |

adapter在发布替代扩展前检查已安装vLLM元数据，前端发现插件后走官方CLI/Python入口也受
此门禁约束。缺少元数据或任何非0.29.0版本均拒绝；源码checkout也需要安装匹配的发行元数据。0.29新旧Sampler/AsyncOutput接口分别处理，未知签名不
硬套优化。旧FlashAttention路径的5维缓存假设与0.29的4维缓存不同，因此准入配方显式使用TRITON_ATTN。

vLLM默认PyTorch依赖与独立oracle为2.13；候选是Jittor Torch前端，并不因此宣称完整实现了
PyTorch2.13。两侧下游版本一致，参考始终是真实二进制PyTorch。

升级任一上游/框架/模型版本时，应重新执行host负例、runtime contracts、固定模型生成、
独立数值参考以及实际HTTP流程。历史报告保留原提交；修改JSON不会自动获得新验收。

用户保留官方 `vllm serve` 与 `LLM.generate()`。0.29.0 没有 `vllm generate`；
`run-batch` 尚未验收。历史自定义命令仅作维护者验证工具。入口变化须重新验收，
不能继承旧包装器的运行结论。
