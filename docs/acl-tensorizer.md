# ACL Tensorizer正式入口

本显式候选绑定Framework和compat提交`79781f2bec39a87d3a133c9166ef98d79a829870`、vLLM 0.29及Tensorizer 2.10.1。通过正式`tensorizer` extra正常安装依赖。原始示例和`vllm serve` CLI保留模型加载、warmup、采样及输出。

先完成安装和Host预检，再在同一安装路径构建匹配的私有ACL Core。构建后移动或重装Framework会破坏源码和路径身份。本轮HTTP修改均为Python；Framework的Meta原生实现需要匹配Core。CPU Core不能替代ACL。API与模型进程分别加载同一个ACL二进制。

设备准入和协作锁由调度方提供。显式选择ACL basic/Tensorizer配置和旧Runner。启动器通过公开接口激活Jittor前端并转交原始参数：示例保持已有单进程路径，服务使用原始AsyncMP/spawn。`--host-check-only`核验安装来源、依赖和本地资产，不导入Core或设备运行时。

序列化目录必须包含真实`model.tensors`及与固定OPT离线快照逐字节一致的配置和Tokenizer文件。原Tensorizer加载器负责格式与参数哈希校验，目录名不能证明来源。通过公开模块补丁事务安装的可回退Hook在原服务上下文返回前检查真实模型Worker回执，保留原异常传播和shutdown流程。

```bash
jittor-vllm-acl --host-check-only example /path/to/original/tensorize_vllm_model.py -- --model facebook/opt-125m serialize --serialized-directory /new/output --suffix official-opt
jittor-vllm-acl example /path/to/original/tensorize_vllm_model.py -- --model facebook/opt-125m serialize --serialized-directory /new/output --suffix official-opt
jittor-vllm-acl example /path/to/original/tensorize_vllm_model.py -- --model facebook/opt-125m deserialize --path-to-tensors /actual/model.tensors
jittor-vllm-acl serve /actual/serialized/checkpoint --load-format tensorizer --dtype bfloat16 --max-model-len 128 --port 8000
```

`libnacl`需要真实兼容的libsodium动态库。本轮环境使用正常安装的pyzmq wheel所携带的动态库，在私有目录同时建立`libsodium.so`和实际ELF SONAME的链接。添加该目录时保留CANN动态库路径，不改写第三方安装文件。

Host小模型测试覆盖真实CPU Meta构造、Tensorizer加载、请求和清理，不代表完整OPT/vLLM AsyncMP/ACL推理、Token生成或Support验收。FakeTensor、动态AOT和分布式模型不在此配置范围内，其他模型、远程资产及LoRA仍需独立验收。
