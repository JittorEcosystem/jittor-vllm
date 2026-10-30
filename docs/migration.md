# vLLM独立仓库迁移

[English](migration.en.md)

本仓由原统一提取候选提交`59f853b756a6ea5362b3c02027f02315b5da8250`收缩为vLLM专属仓库。
原本地统一提取副本保留其他项目；本仓当前树不包含它们的实现、测试和教程。
Git历史保留已有提交，不做强推或历史重写。主Jittor工作树未改动。

Python命名空间从`jittor_adapters.vllm`改为`jittor_vllm_adapters`，发行包改为
`jittor-vllm-adapters`。使用`jittor.module_patches`自动发现的调用方无需修改插件名
`jittor_vllm`；直接导入旧路径的开发代码需更新。不要同时安装旧聚合发行物和新包，
以免出现两个同名vLLM entrypoint。其他独立项目应使用各自的包名与entrypoint。

vLLM全部原测试保留，物理上从`tests/vllm`移至`tests`，fixture同步搬动。
通用helper保留独立副本与来源说明；其他库专属测试/外部oracle配置移除。

主仓最终切换仍需移除其vLLM实现、专属测试与配置引用，迁入真正的库级数值harness，
改为依赖本发行物，并完成公开接口、真实设备与安装包验收。其他adapter不在这次切换范围。
