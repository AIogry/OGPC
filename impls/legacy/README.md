# 历史研究实现

这里集中保存方向收束前的蒸馏、学生续训、动力学预测及早期导航学习研究。开发仓库的迁移前源码由本地标签 `research-before-graph-construction-20261202` 固定。公开仓库的对应发布里程碑为 `publication-before-graph-construction-20261202`。

`agents` 和 `networks` 保留历史学习器，`utils` 保留其数据和监督处理，`evaluation` 保留专项诊断，`experiments` 保留实验编排。原有命令通过 `scripts/legacy/navigation/navigation.py` 和 `scripts/ogpc.py` 的历史命令映射解析到这些包。已经登记的运行继续使用自身的冻结源码。

当前图研究调用 `impls/graphs`、`impls/controllers` 和 `impls/agents/frozen.py`。历史分支需要的公共图与运行能力从当前职责模块导入。历史实验结果索引见 [项目交接](../../docs/PROJECT_HANDOFF.md)。

早期导航框架的 `experiment_records/source_layout.json` 属于更早的一次源码迁移，其两项布局测试在 `9217edc` 基线已有失败。精确历史恢复以对应运行的冻结源码为准。该问题已列入公开的 `experiment_records/graph_migration_validation.json` 验证摘要。
