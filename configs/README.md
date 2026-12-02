# OGPC 实验配置

当前研究入口为 `python scripts/ogpc.py baseline-study`。配置固定研究问题对应的身体、方法、训练 seed、数据域、图规则、配对题库、运行根和设备预算。

| 配置 | 用途 |
|---|---|
| `giant_stitch_exact_g4.json` | 三身体九方法的 seed 0 直达与精确图配对 |
| `giant_stitch_exact_g4_three_seeds.json` | 相同题库与图的多 seed 扩展 |
| `giant_stitch_scale_extension.json` | Giant 上三档尺度配对 |
| `giant_stitch_baselines_seed12.json` | 已完成的 18 项基线补训配方 |
| `ant_stitch_handoff_radius.json` | 图接缝与串联诊断 |
| `ant_local_policy_range.json` | 局部策略适用范围 |
| `giant_stitch_segment_recurrence.json` | 原始轨迹片段复现统计 |

已有配置属于各自登记协议。新研究使用新的运行根，在计划中说明相对 EXACT_G4 的科学变化。登记后的源码、输入身份和结果由运行根保存。

此前蒸馏、续训及导航学习配置仍供 [历史实现](../impls/legacy/README.md) 复现使用。完整研究索引见[项目交接](../docs/PROJECT_HANDOFF.md)，各目录职责见[源码说明](../docs/OGPC_SOURCES.md)。
