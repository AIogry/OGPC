# Giant-Stitch 精确图教师三 seed 复测

## 问题与范围

这轮要看精确 4 米图路标带来的收益是否能在三份训练权重上复现，尤其要核查 GCIQL 的表现为何随身体或 seed 变化。上一轮 GCIQL 在 Point、Ant、Humanoid 上的加图成绩分别为 25/100、50/100、84/100，三组直达均为 0/100。这些数字来自同一批任务的 seed 0，作为本轮复测参照。[原方案](giant_stitch_exact_g4.md) · [seed 0 结果](../../../impls/exp/baseline/giant_stitch_exact_g4_20261124/FINDINGS.md)

评估 Point、Ant、Humanoid 各九种算法（CoGHP、GCIVL、GCIQL、HIQL、OTA、QRL、CRL、GCBC、MQE）的 Giant-Stitch 百万步权重，按训练 seed 0、1、2 登记，共 81 个预期槽位。当前仓库已登记的 [Stitch 权重清单](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/stitch_inventory.json) 只覆盖 seed 0。执行者应从新完成的训练批次找到另外两组权重和完成回执，核对训练数据域、seed、步数、flags、源码签名及 checkpoint 哈希。先交出 81 槽位的清单。有缺项时标出具体槽位和原因，继续处理身份已经核验的权重，完整矩阵结论等缺项补齐后再出。本轮只使用已有权重。

## 冻结规则和预算

复用 [seed 0 的官方题库](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/official_bank.json) 和[已审计的三张 Stitch 经验图](../../../impls/exp/baseline/giant_stitch_exact_g4_20261124/analysis/graph_audit.json)。每种身体五项官方任务各 20 回合，编号 660–679。三个训练 seed 共用同一批题和环境／动作随机流，每份权重的两臂用同一物理起点、完整目标、成功半径和时限。成功半径 Point 为 1 米，Ant 和 Humanoid 为 0.5 米。时限分别为 1,000、1,000、4,000 步。

- **NATIVE** 每步用原生完整冻结策略直接追最终目标。
- **EXACT_G4** 每步从真实当前观测查该身体的固定 Stitch 图，沿有向最短路取约 4 米处的完整观测给同一个原生完整策略。图附着、路标读出和无路回退沿用上轮。环境始终按原最终目标判成功，两臂动作温度均为 0。训练更新数为零。

以同一权重同一题的 `EXACT_G4 − NATIVE` 为主比较。完整矩阵共 16,200 回合。seed 0 的 5,400 回合核验后复用，seed 1 和 2 预计新增 10,800 回合，其中两臂各 5,400。登记前按权重、图、题库、环境与评估协议复核已有回合，满足同一条件的结果均可复用，给出实际复用与新跑数量。预检单列。新的正式结果写入 `impls/exp/baseline/giant_stitch_exact_g4_three_seeds_20261124`。

## GCIQL 核查与交付

GCIQL 优先做配对预检和逐题复核，三个身体与三个 seed 均保留在主表。核对模型实际加载的权重与源码、完整观测输入、原生动作接口，以及两臂的终点判定。用原 seed 0 记录做回归。正式结果按身体、seed、任务统计初始无路、执行中回退、有路但未成功、首次命中、超时停滞和路标切换。检查异常是否集中在某个 seed 或某个任务。确认接口有错时保留原记录，登记修正和受影响的条件后重跑。出现低分本身不触发改图或者改路标候选。

交付每份权重的成功数／分母、配对差及救回／损害。汇总表并列三个 seed 的成绩，再给等权平均和最小至最大范围。配对 95% 区间沿用上轮按官方任务内抽题的办法。汇总时每次抽取的题目索引在所有 seed 和两臂共享，区间条件于这三份权重，seed 间波动另由逐 seed 结果反映。从物理 XY 轨迹独立复算首次命中和配对计数。

按 [AGENTS.md](../../../AGENTS.md)、[项目交接](../../PROJECT_HANDOFF.md)和 [OGPC 研究 skill](../../../.agents/skills/ogpc-research/SKILL.md)执行。沿用[基线批次入口](../../../impls/legacy/experiments/stitch_campaign.py)和 [Giant 评估器](../../../impls/evaluation/graph_eval/tasks.py)。当前批次有 seed 0 的硬编码校验，扩展原入口，并复核已有单 seed 行为。静态审查、输入与预算登记、配对预检都完成后再正式运行。在新运行根保存冻结配置、权重／图／题库／源码哈希、实际命令与设备、逐题账本、失败和恢复记录、独立复算及 `FINDINGS.md`，然后更新项目交接。
