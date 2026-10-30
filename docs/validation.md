# vLLM拆仓验证

[English](validation.en.md)

2026-10-30；来源为主仓`2772b88f5a40cf0130e89d8256556ed2893d4d68`及独立提取候选
`59f853b756a6ea5362b3c02027f02315b5da8250`。Python 3.11工具环境；精确结果在下方更新。

本次改变包归属、导入路径和测试选择，不改变vLLM适配中的数学实现。host测试使用安装后的
frontend纯Python机制，不通过主仓PYTHONPATH借用代码，不触发JIT。真实运行时用例明确排除。
版本/profile、wheel/sdist内容与全部原vLLM测试保留情况均需核对。

完整vLLM引擎、CUDA/NPU数值与性能未在本次重新验收；历史原语报告保持原测量身份。

实际结果：host **101 passed、18 deselected**；13个真实runtime测试文件在导入前排除。保留原vLLM全部134个test函数，11个运行时Python文件与迁移前逐字节一致。其他项目用例移回其各自归属，因此不与旧聚合仓442项总数直接比较。

打包核验：wheel精确包含11个vLLM运行时Python文件，无其他adapter命名空间、tests或conftest；源码包保留测试/fixture/profile。隔离安装验证唯一`jittor_vllm`入口且import不初始化Jittor。源码包异地解包后仍为101 passed、18 deselected。
