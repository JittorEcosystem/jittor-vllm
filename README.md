# Jittor vLLM Adapters

[English](README.en.md) · [仓库设计](docs/repository-design.md)

**一个下游项目一个仓库。** 本私有仓库只维护vLLM的Jittor适配、配套测试、版本配置和示例。
VERL、Transformers、TensorDict等适配分别在各自仓库维护，不随本包发布。

- GitHub：<https://github.com/uyzhang/jittor-vllm-adapters>
- 发行包：`jittor-vllm-adapters==2.0.0.dev1`，尚未发布发行版。
- Python包：`jittor_vllm_adapters`，不占用其他项目的包名。
- 插件入口：`jittor_vllm` → `jittor_vllm_adapters:register`；entrypoint组仍为公开的`jittor.module_patches`。
- 依赖：`jittor-torch==2.0.0`；原生框架与通用Torch语义留在Jittor仓库。

before-import发现与after-import补丁使用公开事务/所有权机制，import本包不激活vLLM。
原有算子数学未改变。拆分来源见[provenance/extraction.json](provenance/extraction.json)。

## 目录

```text
jittor_vllm_adapters/   vLLM专属实现
tests/                配套host与真实运行时测试、fixtures、独立helper
profiles/             固定上游版本/SHA与场景证据
examples/             使用入口、示例的验收边界
docs/                 设计、版本、验证与主仓迁出说明
tools/                测试运行、版本与打包检查
requirements/         开发与构建工具依赖
.github/workflows/     本项目独立CI
```

## 使用与维护

先在独立环境准备匹配的Jittor/frontend安装产物，然后安装本包：

```bash
python -m pip install .
```

下游vLLM的依赖须按场景单独固定，基础安装不自动装vLLM或真实PyTorch。
[版本说明](docs/versioning.md)和[机器矩阵](compatibility.json)区分运行时guard、历史证据和本仓验收。
**vLLM 0.29.0目前只有历史三个原语的CPU/CUDA L2证据，没有本仓完整引擎或服务验收。**

```bash
# 工具与host契约维护环境为Python 3.11。
python -m pip install -r requirements/host-test.txt -r requirements/build.txt
python tools/run_host_tests.py
python tools/check_compatibility.py --profile profiles/decoder-primitives-0.29.0.json
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

`ARTIFACT_DIR`为仓外目录。host测试读取已安装frontend的公开机制源码而不初始化JIT；
可显式指定`JITTOR_COMPAT_SOURCE`，不猜邻接主仓路径。真实张量/设备用例单独运行，
不得将排除或缺前置条件算作通过。wheel只含vLLM实现，sdist保留测试、profile和文档。

[示例入口](examples/README.md) · [验证记录](docs/validation.md) · [迁移边界](docs/migration.md)

代码许可证为[Apache-2.0](LICENSE.txt)。仓库可见性为私有；GitHub推送不等于PyPI发布。
