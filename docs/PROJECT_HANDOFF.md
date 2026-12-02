# OGPC 研究交接

第一次项目整改与 HIQL／CRL 补 seed 的联合 goal 已启动，执行依据为[整改方案](project-management/第一次项目整改_2026-12-02.md)。日常工作目录已统一到跟踪 GitHub 的 `main`。此前开发分支、旧本地 main、未提交文档和本地专有研究资料已备份，原有实验产物已逐项核对。证据集中在 `impls/exp/baseline/project_management_rectification_01_20261202/`。训练资源按用户指定采用物理 GPU1、最多两个并行训练进程。

当前主线是离线图构建对冻结目标条件策略的测试时增强，以 EXACT_G4 为固定比较起点。输入为离线记录和已经训练好的完整策略。图的有向可达、策略的局部控制能力、路标状态适配及最终闭环成功分别验证。

当前目录职责与入口见[源码索引](OGPC_SOURCES.md)。已公开的研究结果和本次源码迁移检查见[结果页](RESULTS.md)。配置位于 `configs`，正式协议位于 `docs/plans`，实际运行在配置指定的独立目录中保存输入身份、冻结源码、回合记录和报告。

九种基线及 MQE 的统一恢复入口位于 `impls/agents/frozen.py`。图构建与查询位于 `impls/graphs`，执行时目标选择位于 `impls/controllers`。Giant EXACT_G4 从 `scripts/ogpc.py baseline-study` 直接进入实验编排。环境按原最终目标判成功，Ant 与 Humanoid 的图路标保留代表行的完整状态。

此前蒸馏、续训、动力学和导航学习实现在 `impls/legacy`，已有命令保留对应解析。历史精确复现使用对应运行的冻结源码与已登记输入。当前参数迁移的验收摘要见[来源与验证记录](../experiment_records/graph_migration_validation.json)。

本公开仓库沿用独立的发布历史，重整前版本由标签 `publication-before-graph-construction-20261202` 标识。开发源码来自提交 `964cd582caa662cfb2e88289569c12d6393bca38`。

## 第一次整改的当前进度

版本二配置与共享 seed 实验组已实现，入口用法见[配置运行指南](../configs/README.md)。真实训练预检完成了三身体的分批 seed、同卡并发、完整状态接续和原实现对照。正式 HIQL／CRL 补训在物理 GPU1 双进程队列中进行，六个实验组关联原 seed 0，12 项新增训练各以百万步为目标。

图侧已通过短时工程评估核验 0.5／1 米网格、4／2 米路标、五／九方法、不同回合数、分批 seed 和不同 checkpoint 步数。复用、明确重跑及损坏产物恢复均保留对应证据。工程检查与正式训练的最终完成状态见 `impls/exp/baseline/project_management_rectification_01_20261202/EXECUTION_STATUS.md`。后续正式网格效果比较另行登记。

整改方案的 16 项工程验收已有逐项证据，保存在同一整改运行根的 `requirements.json` 和 `AUDIT.md`。两份真实并行提交已验证同一 seed 共用一个有效结果。登记失败保留原因及目录，最近有效请求保持可用；无显示环境的图登记也已通过。最终全库回归为 334 项测试、35 项跳过。完成的训练可通过 `baseline-study report` 独立读回模型、优化器、数据和实际源码，保存 `analysis/completion_audit.json`。正式百万步任务的最终验收仍待训练完成。
