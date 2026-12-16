# NPU Agent B 执行器与交接

[English](README.en.md) · [当前交接](HANDOFF.md) · [人工操作](MANUAL_RUN.md)

此目录保存服务器上实际使用的B1/B2代码，不改变Adapter产品实现、Framework依赖或公开支持表。基线为远端main `711d73060e2bfe02f853f871fea2cb3dc3aba63f`。**这个分支的main产品代码不是历史NPU候选；不能用它替换已冻结的安装环境。**

`snapshots/`是逐字节源码保全，包含固定121节点B1运行链、其工具依赖、Native v6及未获批的v7 grammar候选、尚未获批的自动补队列草案、第55组构建阶段、第4组已执行构建阶段和待批零构建续跑。每个文件的原路径、SHA256与验证范围见`CODE_SOURCE_MANIFEST.json`。未提交的人工`basic_batch.py`单独保留，未追认验收。

原始配置、SQLite、日志、模型、Core、stamp、发行环境、ROOT_GO和用户授权记录保留在原服务器；此处不包含可复用的执行许可。快照仍使用原绝对路径及严格身份绑定，**不是解压即运行的便携安装包**。不要运行快照来绕过服务器原入口，也不要改stamp适配新路径。

Host核验（不导入任何快照模块，不调用设备）：

```bash
python3 tools/npu_agent_b_handoff/verify_archive.py
# 只在原服务器上可额外比对原文件：
python3 tools/npu_agent_b_handoff/verify_archive.py --check-server-sources
```

`SERVER_ARTIFACTS.json`是原始证据索引；`STATUS_SNAPSHOT.json`是交接时状态；`B1_CONFIG_STRUCTURE.json`只说明配置结构与节点，不能执行。

真实结果：同一B1控制器自动完成五批121项SCREENING，119项新节点，0项新增正式PASS；第4组新Core合格但HTTP未执行；第55组Core构建未完成。正式Support仍11/69，正式单测456项中433 PASS、23 FAIL。无跨IDE持续运行服务。
