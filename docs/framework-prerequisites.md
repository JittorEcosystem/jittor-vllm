# 核心前置

[English](framework-prerequisites.en.md) · [安装](quickstart.md)

adapter `2.0.0.dev4` 的正常 pip 安装自动安装 Jittor 核心与 Torch 前端 `2.0.2`，
用户无需手动打补丁或准备配套 wheel。通用修复由主仓维护，adapter 只维护 vLLM 专属适配。

当前集成提交为 `10eee84f7f7ab6af26f0e96415297dc40ed3ab9e`，
[PR #18059](https://github.com/Jittor/jittor/pull/18059) 已合并到 `2.0-refactor`。
合并提交为 `7a778fc9812406247781e247df146cc37b6faad0`；固定依赖提交已包含在主分支中，安装后的模型与服务验收见[验证记录](validation.md)。

两个依赖锁定同一个不可变官方仓库归档：

```text
jittor @ https://codeload.github.com/Jittor/jittor/tar.gz/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e
jittor-torch @ https://codeload.github.com/Jittor/jittor/tar.gz/10eee84f7f7ab6af26f0e96415297dc40ed3ab9e#subdirectory=compat
```

`pyproject.toml` 声明这两个依赖；`compatibility.json` 的 `framework_source` 记录来源、
提交和版本。pip 自动构建安装，`2.0.2` 版本身份使旧 `2.0.0` wheel 不再被当成满足依赖。
安装所需网络与构建工具、CUDA SDK 及 shim 配置见[安装指南](quickstart.md)。
这不表示已向 PyPI 发布核心 `2.0.2`。

集成修复包含 cuFFT12 错误枚举与 CUB3 最大值算子编译兼容、
`accelerator.get_memory_info`、非连续 dtype view 的共享存储及写穿，
以及 Triton None 专化、完整 constexpr 签名与缓存/ABI 一致性。
历史设备证据仍绑定原核心 `40d4414f45b89b7cb7f5efdc06ca622b674d772a`；
不以更新安装元数据替换[既有验证记录](validation.md)。

安装后运行 `jittor-vllm doctor --device cuda` 检查版本，
`jittor-vllm doctor --runtime --device cuda` 检查真实 CUDA 契约。
doctor 拒绝不匹配的核心/前端版本；版本通过不等于完整模型与服务验收。

一般 as_strided 布局、split 的 Python 写回归属和 Storage façade 指针仍有独立限制；
当前 KV 路径验证真实 Tensor 指针与所需布局，不声称所有别名 API 完善。

PR [#18060](https://github.com/Jittor/jittor/pull/18060) 补充官方测试需要的受保护导入；实际调用 Inductor 缓存隔离仍明确报不支持。历史模型与服务验收保留原框架提交，新增结果见[官方测试报告](official-tests-2026-11-02.md)。

PR [#18061](https://github.com/Jittor/jittor/pull/18061) 将两个发行包同步升级到 2.0.2：普通 pip 升级实验证实，仅改变源码 URL 不会替换已安装的 2.0.1。
