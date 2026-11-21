# 单卡greedy Engine候选

[English](acl_greedy.en.md)

当前 vLLM 每层缓存的逻辑布局为 `[B,H,N,2*D]`，物理 stride 可以跨层或采用
不同的 H/N 顺序。ACL 接入直接按这四个轴写入原缓存的 K/V 两半，不把缓存换成
Jittor 的五维布局。读取时只 gather 当前请求使用的物理块，转换为
`[used_blocks,2,N,H,D]` 并重映射局部 block table，交给原公开 paged attention。
不展平 K/V 来掩盖维度错误；写入保留原分配及别名，Host 只处理整数元数据。

V1 slot mapping 已使用 Host block-table 元数据计算与显式 ACL 传输。
它的原 registry 注册、key 展开及正式 warmup 顺序保留；ACL 的 compile 接入
预热同一个 provider，计算跨块及 padding 样本、实际传输、同步检查 ACL 驻留并
核对读回值。未支持的 Context Parallel 布局仍拒绝。此接入有固定原文件 SHA 和
调用方代码检查，不给禁用的 Triton 占位函数补假 warmup，也不宣称 Triton ACL 编译。

ModelRunner 查询 AI Core 数量时，`aclGetDeviceCapability` 使用已认证的当前用户
设备 ordinal；例如 mask 为物理卡 3 时传入用户 0。SDK 物理映射与当前 Context
检查继续执行；返回错误或非正数量仍拒绝，不用固定数量替代硬件查询。

第一轮 warmup 的无 seed `q.exponential_()` 保留官方 compat 的
`_exponential_values`：在 `q.device` 上以 `generator=None` 调用 `torch.rand`，
再执行有界逆 CDF `-log(U)`。工厂在无 Generator 时走原实现；ACL 原生 `random`
使用既有全局设备 RNG 状态调用 CANN InplaceUniform，不需要私有 Generator 或
offset 接口。源码存在合法路径不等于实际设备 warmup 已经通过。
入口显式选择既有 FLASH_ATTN Adapter，不修改注意力实现。
新 ACL 开关同时选择既有 SHA/AST 守卫的可选导入加载器：原 GPU Worker 导入
kernel_warmup，后者会提前导入 FlashInfer cache helper。加载器的来源、版本、
所有权守卫及真实消费错误均保留。本入口不需要旧的
`JITTOR_VLLM_EXPERIMENTAL_ENGINE` 模式。
仅在此 ACL 入口中，sparse-MLA helper 将真实 V2 mixed warmup 导入推迟到原有
三个 V2 分支内，避免旧 Runner 的模块导入提前加载未选用的 V2 NaN 统计内核。
真正进入这些分支时仍导入并调用原 provider。此路径的 logits 模块保留原
Inductor/libdevice 导入，不提供 Triton 命名空间或替代 NaN 实现；CUDA 原导入
适配保持不变。
Worker 中另一处相对 `gpu.warmup` 导入同样移入原有唯一
`use_v2_model_runner` 分支，并核对完整 Worker 源码。V1 sampler warmup 的
`elif` 分支及所有 warmup 调用保持原样。

固定0.29.0+cpu工件已有合法的`processed_logits`分支：原profile/warmup仍运行，
首轮使用全局`rand_like`和`exponential_`；只有冗余的第二次私有Generator warmup
由原条件省去。greedy请求直接argmax返回；随机有seed的请求才创建私有Generator。
Engine全局seed仍正常设置，不等于请求seed。此路径不是“无随机数Engine”。

`JITTOR_VLLM_ACL_GREEDY_ENGINE=1`只准入BF16 Qwen3、processed_logits、旧Runner、
单卡uni Worker、eager、同步、无推测配置，并检查五个原运行文件SHA。其它模型模式
仍走原拒绝门；没有替换Generator、随机算子、warmup或CUDA路径。这个显式候选
允许真实设备诊断，不代表模型已验收。原全局RNG、内存snapshot、注意力和退出若
出现问题，必须记录实际首错，不能用配置证明运行成功。

在复用获准宿主入口、设备租约、现有合法Core及隔离运行环境后，执行一次：

```bash
export JITTOR_VLLM_ACL_GREEDY_ENGINE=1
export JT_BACKEND=acl JITTOR_VLLM_PLATFORM=acl
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
python tools/run_acl_greedy_engine.py --model /local/Qwen3-0.6B --execute
```

不加`--execute`只读本地模型配置及参数，不导入Framework。物理分配、mask/user
ordinal、CANN环境和Core/cache身份沿用现有合法入口；本工具不取得锁、不授权设备、
不重建Core、不设外层超时、不重试或发送信号。必要的普通模型算子JIT应在运行
范围中提前声明，不能把它误作Core重建。生成后调用原shutdown；外层必须确认
进程自然退出0并完成设备/缓存清理，不能只认shutdown返回。

Engine通过后优先执行未修改的官方`examples/basic/offline_inference/generate.py`，
它本来就接受Engine选项、`--temperature 0`和`--max-tokens 1`；保留四个原prompt。
原`basic.py`固定OPT-125m及温度0.8，不能拿这个Qwen3 greedy测试冒充其PASS。
原始工作流、官方断言、设备执行及任务组条件仍须独立验收，Support记录不变。
