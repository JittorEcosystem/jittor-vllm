# 版本与功能边界

[English](versioning.en.md) · [机器矩阵](../compatibility.json)

本发行候选为`jittor-vllm-adapters==2.0.0.dev2`。CLI要求vLLM0.29.0；已测试上游提交为
`98dff2a81d747d1dba01a47f939f48c3526d4206`。实验路径还对两处私有导入适配做精确源码SHA校验。
未知版本或源文件变化会明确拒绝，而不是自动扩大支持范围。

包仍依赖`jittor-torch==2.0.0`，但必须包含[核心前置修复](framework-prerequisites.md)。
核心发行版本、源码提交、adapter版本、上游库、模型快照和设备环境各自记录，不用一个版本号
替代全部身份。当前验收Python3.11；包语法/依赖下界为Python3.10。

| 信息 | 位置/含义 |
|---|---|
| 实际功能与范围 | [验证记录](validation.md)，单CUDA FP32 text generation/HTTP |
| 可执行参数配方 | [Qwen3-0.6B profile](../profiles/qwen3-0.6b-cuda-eager.json)，要求配套核心及模型 |
| 历史组件证据 | [旧原语profile](../profiles/decoder-primitives-0.29.0.json)，保持原CPU/CUDA三原语身份 |
| 环境约束 | `requirements/engine-0.29.0.constraints.txt`，观测到的Linux/Python3.11依赖闭包 |
| 检查 | `tools/check_compatibility.py`核对元数据、执行guard、profile与记录范围；不代替实际GPU执行 |

通用entrypoint本身尚没有覆盖所有历史vLLM版本的统一白名单；CLI精确版本门禁不能被解释为
其他任意导入方式都已取得相同保证。0.29新旧Sampler/AsyncOutput接口分别处理，未知签名不
硬套优化。旧FlashAttention路径的5维缓存假设与0.29的4维缓存不同，因此当前命令拒绝该路径。

vLLM默认PyTorch依赖与独立oracle为2.13；候选是Jittor Torch前端，并不因此宣称完整实现了
PyTorch2.13。两侧下游版本一致，参考始终是真实二进制PyTorch。

升级任一上游/框架/模型版本时，应重新执行host负例、runtime contracts、固定模型生成、
独立数值参考以及实际HTTP流程。历史报告保留原提交；修改JSON不会自动获得新验收。
