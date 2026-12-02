# 交给执行 agent 的提示词

请在 <checkout> 完成 Giant Maze 的三档尺度评估。我想看同一个 baseline 换成 Stitch 数据训练后，在同样的题上表现如何，以及题缩短到一半或四分之一后，哪些方法还能走到目标。

先按 AGENTS.md 和 OGPC 研究 skill 读交接、做静态审查，再按 docs/plans/11-24/giant_stitch_scale_extension.md 执行。范围是 Point、Ant、Humanoid 各九种 baseline，用两种数据训练的现有 seed 0 百万步权重做配对评估。Medium 的结果已有，核验后复用。半 Medium 补齐 Stitch 和缺少的 Navigate 对照。四分之一 Medium 按方案在 Giant 地图上另建冻结题库，两边用完全相同的题。每档按原定时间打分，也从同一轨迹算一份三档都给 17.5 秒的结果。

请用项目现有评估流程，先登记新配置、权重与题库身份，再完成配对预检和正式评估。将逐题轨迹、结果复算、实际回合数和失败记录存到新运行目录。最后给我一张三档的成功率和配对差总表、几句结论，以及 FINDINGS.md 和复核记录的路径。完成后更新项目交接。
