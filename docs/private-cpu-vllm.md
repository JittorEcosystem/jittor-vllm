# 显式启用 vLLM CPU 发行包

[English](private-cpu-vllm.en.md)

仅在单 NUMA 节点、未量化 CPU 配置下同时设置 `JT_BACKEND=cpu` 和
`JITTOR_VLLM_CPU_WHEEL=1`。请从固定归档正常安装 vLLM 0.29.0+cpu。
适配器核对分发版本、PEP 610 归档摘要、实际导入位置和全部 Python 源码，
保留模块版本 0.29.0 以及原有私有接口校验。依赖原生 PyTorch 的 AVX 扩展不能在该路径加载。

CPU 路径按组处理查询头，使用已有前缀和 Jittor 前端更新分页缓存。
量化缓存、滑动窗口、额外注意力偏置以及跨节点绑定不在此范围内。
版本检查仅用于确定能否加载发行包。设备、模型及数值结果需在对应安装上独立验证。
公开验证记录仍使用各自的原始框架版本。

## 在独立环境中安装

默认依赖指向公开的 Core 归档，该版本缺少 CPU 包选择内核时用到的两个 ISA 查询。
在 Python 3.11 的新环境中，设置 `CORE_REPO` 为包含
`compatibility.json` 中 `private_cpu_wheel.framework_commit` 的受控 Git 仓库，
`CPU_WHEEL` 指向原始 wheel，`PROFILE` 指向仓库外尚未创建的目录。

```bash
python tools/materialize_cpu_recipe.py --core "$CORE_REPO" --vllm-wheel "$CPU_WHEEL" --output "$PROFILE"
python -m pip install "$PROFILE"
python -m pip check
```

生成器检查提交、归档 SHA-256 和适配器源码，使用同一提交安装 Core 与 compat。
生成的 `+cpu` 配方含本地来源地址，只能在本地使用。请勿分发或提交。
未取得原件时保持 CPU 路径关闭。不要用版本字符串代替来源核验。
