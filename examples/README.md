# 最小接入示例

[English](README.en.md) · [安装说明](../docs/quickstart.md)

- [offline_inference.py](offline_inference.py)：使用官方 `LLM` / `SamplingParams` Python API。
- [chat_client.py](chat_client.py)：OpenAI 兼容聊天与流式客户端。
- 服务：使用官方 `vllm serve`，完整配方见安装说明。

## Mooncake 本地模型启动候选

在源码 checkout 中执行 `python tools/prepare_mooncake_launcher.py prepare --output-dir /绝对路径/新运行目录`，会生成单独标记的 Adapter 启动副本和逐文件摘要；固定上游原件不变。副本只替换认证前置函数：已有本地模型目录须含可读 JSON `config.json`，不读取 Token，并为子进程设置 Hub/Transformers 离线模式；远端模型仍要求通过环境安全注入 `HF_TOKEN`，再检查真实 Hub 身份和模型访问。Token 不得写入命令行、日志或 PR。

准备工具不会启动服务。候选副本保留原始 Prefill、Decode、KV 配置、代理和 200 请求负载，也保留原始全局 `pkill`/进程组清理：只有在清理已隔离到本次测试、GPU 和传输资源已准入后，才能执行 `MODEL=/本地模型绝对路径 bash /运行目录/run_mooncake_connector.sh`。本候选不是原版官方脚本 PASS；Host 认证检查也不证明模型、KV 传输或整组 Support 通过。

功能用法优先参考[固定版本官方教程](../docs/upstream-guide.md)。接入示例的支持范围见[支持表](../docs/support.md)。测速使用[命名任务](../docs/benchmarks.md)。
