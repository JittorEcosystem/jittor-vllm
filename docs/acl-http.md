# 显式 ACL HTTP/AsyncMP 候选

此实验性入口使用原始 vLLM 0.29 AsyncLLM、AsyncMP EngineCore、uni Worker 和 HTTP 服务。保留模型加载、两个正式 sampler warmup 及请求采样，不替换任何 Engine 方法。仅接收已有 BF16 OPT-125m/basic 单设备 eager 模型合同；同步调度与 EngineCore 进程通信中的异步 HTTP 是不同的概念。

显式设置 JITTOR_VLLM_ACL_HTTP=1、JITTOR_VLLM_ACL_GREEDY_ENGINE=1、JITTOR_VLLM_ACL_BASIC_ENGINE=1、JITTOR_VLLM_EXPERIMENTAL_ENGINE=1、JT_BACKEND=acl、JITTOR_VLLM_PLATFORM=acl、VLLM_USE_V2_MODEL_RUNNER=0、VLLM_ENABLE_V1_MULTIPROCESSING=1、VLLM_WORKER_MULTIPROC_METHOD=spawn，并由调度方明确分配一个真实物理设备及其可见性。此组合不接收独立 private RNG profile。

通过 jittor-vllm serve --experimental --attention-backend FLASH_ATTN --model <原模型资产> 启动。使用原始公共参数解析器和服务器，不添加替代 HTTP 输出。真实 ACL Worker 必须返回 PID/start_ticks/UID、父会话、原始 Core/源码匹配证明、SDK 映射、真实参数驻留及零 fallback 握手。API 父进程不得代替子进程取证；失败异常原样传播，原始 vLLM 上下文负责 shutdown。

Host 验证与 NPU 服务验收分开。CPU loopback/IPC 与原始 CLI 参数解析通过不能证明模型生成、流式输出或任一完整 Support 组通过。模型资产、Tokenizer、输出、并发/取消和自然退出均需对应官方工作流独立验收。非 ACL 路径继续原实现。

入口会在首次 HF 导入之前作用域设置离线模式及子进程 shim，并保持 AsyncMP=1；退出时恢复环境。若预先导入的 HF 缓存了在线策略，必须使用新进程或在首次导入前设置 HF_HUB_OFFLINE=1。模型仍必须是原始 OPT 固定 revision 的合法 HF snapshot，不接受任意目录冒充该模型。
