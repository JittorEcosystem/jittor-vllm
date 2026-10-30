# vLLM 维护入口

[English](vllm.en.md) · [仓库设计](../repository-design.md)

| 要做什么 | 位置 |
|---|---|
| 修改适配实现 | [jittor_adapters/vllm](../../jittor_adapters/vllm) |
| 修改配套测试 | [tests/vllm](../../tests/vllm) |
| 查询版本与历史证据 | [兼容矩阵](../../compatibility.json)，`vllm-integration`与`vllm-029-primitives` |
| 查询固定场景 | [0.29.0原语profile](../../profiles/vllm/decoder-primitives-0.29.0.json) |
| 使用与示例状态 | [examples/vllm](../../examples/vllm/README.md) |

当前没有统一的vLLM运行时版本白名单。profile中的0.29.0是历史组件验证身份，不能据此认为
整个adapter支持所有0.29.0接口；也不能把修改profile当作增加运行时支持。

## 维护命令

```bash
# Python 3.11；已安装匹配frontend或显式JITTOR_COMPAT_SOURCE。
python tools/run_host_tests.py -- tests/vllm -q
python tools/check_compatibility.py --profile profiles/vllm/decoder-primitives-0.29.0.json
```

host命令只验证导入、回滚、缓冲生命周期等协议；实际张量测试明确排除。数值用例需真实
Jittor和目标库环境，按`--adapter-suite runtime`单独运行；缺包/缺设备不能当通过。

## 升级一次vLLM版本

先固定上游commit并审核私有接口变化，再修adapter和版本/源码守卫。运行host负例后，
独立CPU oracle对拍，再验证目标加速卡。原语通过后才进入模型生成、KV cache、调度、
采样、权重加载与服务的端到端验收。模型/数据锁、输出、性能、设备零回退一起记录。
新profile引用自己的新证据，不覆盖旧测量。
