# 交给执行 agent 的提示词

请在 <checkout> 完成 Giant-Stitch 的 4 米图路标实验。我想知道 Stitch 训练出来的策略，尤其是 Point GCBC，在拿到图路标后能不能走完整个官方 Giant 长程任务。

先读 AGENTS.md、项目交接和 OGPC 研究 skill，然后按 docs/plans/11-24/giant_stitch_exact_g4.md 执行。用 Point、Ant、Humanoid 各九种 baseline 的现有 Stitch seed 0 百万步权重。每个身体用自己的 Stitch 训练记录建图。沿用 ACTION_G4 里的精确图教师，每步按真实当前状态查约 4 米路标，把它给完整原生策略。环境仍按原最终目标判成功。整个实验只评估冻结策略和图教师。

两臂用同一批已经冻结的官方 Giant 回合。原策略直达的旧结果核验后复用。请沿用项目已有入口，完成静态审查、登记、配对预检、正式评估和独立复算。把结果放进新的运行目录。最后给我一张 27 行的表，列出直达和加图的成功数、配对差、95% 区间及回退情况。单独说说 Point GCBC 加图后怎么样，并给出 FINDINGS.md、逐题账本和复核记录的路径。完成后更新项目交接。
