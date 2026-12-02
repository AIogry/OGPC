# 交给执行 agent 的提示词

请在 `<checkout>` 补训 Giant-Stitch 的 GCBC、GCIQL、GCIVL。Point、Ant、Humanoid 都做，每个方法只跑 seed 1 和 2，共 18 个任务。沿用上一轮 Stitch 的数据和各组训练配置，每个从随机初始化训满 100 万次更新。

请用物理 GPU 0 和 GPU 1 并行，各跑一个训练进程，空出一张卡就接下一项。先读项目交接和 OGPC 研究 skill，按 `docs/plans/11-25/giant_stitch_baselines_seed12.md` 执行。在原有 `baseline-study` 入口补齐 seed 和双卡调度支持。正式开跑前核对任务表，短跑确认两张卡确实各有一个训练进程、两个 seed 各自保存，以及断点能正确续跑。已有 seed 0 和其他方法只读，本轮只跑训练阶段。

结束后给我 18 项的完成状态、百万步 checkpoint 清单和运行目录。有没训完的项，写清原因和能续跑的断点。
