# MiniMax-H3 / vLLM-Omni

[English](README.en.md) · [示例索引](../index.md)

状态：历史指南已随仓库提取，独立仓库尚未重新验收。主题为多卡音视频推理服务。

原始内容完整保留在 [source-guide.en.md](source-guide.en.md)，对应 Jittor
`2772b88f5a40cf0130e89d8256556ed2893d4d68`；逐文件来源见 [upstream.json](upstream.json)。
原文中的“已测得”只指原历史环境，不构成本独立发行版本的支持声明。

原指南未提供完整的下游源码/依赖、模型与数据不可变版本锁，因此不能直接按其中
未钉版本的安装命令准备验收环境。维护时先补齐这些身份，统一当前公开 API 与
显式设备分配，再复验真实前反向或推理服务、零回退、结果与性能。

本单元保留上游使用说明；通用扩展桥、张量和设备实现仍归 jittor-torch / Jittor，
不会把这些实现再复制到 adapter 仓库。
