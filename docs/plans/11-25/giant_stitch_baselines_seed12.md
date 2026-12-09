# Giant-Stitch 原生基线补训（seed 1／2）

## 范围

补齐 Point、Ant、Humanoid 上 GCBC、GCIQL、GCIVL 的 Giant-Stitch 权重。三种身体沿用上一轮的范围，每个身体和方法各训练 seed 1、2，共 **18 个新训练任务**。每个任务从随机初始化开始，训练 **1,000,000 次优化器更新**，正式预算为 **1,800 万次更新**。训练预检单列。

本轮执行训练阶段。保留原生训练器既有的定期验证、评估与保存设置。EXACT_G4、蒸馏和官方或自建任务的独立评估留待另行安排。已有 seed 0 权重及其他方法的产物保持只读。[上一轮训练协议](../11-23/giant_scale_and_stitch_baselines.md) · [缺项扫描](../../../impls/exp/baseline/giant_stitch_exact_g4_three_seeds_20261124/slots.json)

## 训练配方和运行入口

- 每个身体使用上一轮登记的原始 Giant-Stitch 训练集和验证集，数据集名为 `pointmaze-giant-stitch-v0`、`antmaze-giant-stitch-v0`、`humanoidmaze-giant-stitch-v0`。开跑前逐份核对两个 split 的 SHA-256。每个身体和方法复用上一轮登记的训练器源码及配置模板，保留超参数、采样规则和训练预算。模板来源是 Navigate seed 0 的配置与源码。新训练不加载模板权重；初始化和各随机流按本次训练 seed 及原生训练器的派生规则生成，并记录实际值。[冻结模板与数据清单](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/training_plan.json) · [历史权重清单](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/stitch_inventory.json)
- 在现有 `baseline-study` 入口扩展训练 seed 和设备分配。旧配置将 worker 和物理 GPU 0 绑定，训练任务、输出及续跑检查也按 seed 0 编写。由新配置生成这 18 个训练任务，按数据集、身体、方法和 seed 区分任务、锁、输出及续跑身份，兼容旧 seed 0 路径。把实现留在现有训练编排、训练调用和设备调度模块中。[原训练配置](../../../configs/baseline_training/giant_stitch_baselines.json) · [训练编排](../../../impls/legacy/experiments/stitch_campaign.py) · [训练调用与权重校验](../../../impls/experiments/policy_training/batch.py) · [设备调度](../../../impls/legacy/experiments/point_ant_dispatch.py) · [项目复现规范](../../OGPC_SOURCES.md)
- 新运行根为 `impls/exp/baseline/giant_stitch_baselines_seed12_20261125`。登记计划、18 项任务表、实际训练命令及解析后的配置、源码提交及相关未提交改动的快照、运行环境版本、随机流和数据校验值。正式训练用 `baseline-study execute --phase train`，并指定新配置和运行根。任务失败后，只有通过完整身份和哈希校验的同任务全状态断点可用于续跑；记录失败原因、尝试及所用断点。

## GPU 0 和 GPU 1 并行

以执行机器的物理编号为准，开跑前登记两张卡的 UUID 和占用。一个任务独占一个训练槽，每张卡最多一个本批次训练进程，两卡合计最多两个训练进程。有空闲槽时从同一个待训队列领取任务。每个训练进程只暴露分配到的那张卡，并记录训练器 PID、物理 GPU UUID、JAX 后端和峰值显存。按设备实际可用资源开跑。

正式开跑前，通过同一入口完成以下检查。短训只选本轮矩阵中的条件，使用独立输出目录。

1. 核对展开后的 18 个任务和初始命令，确认两种 seed 能各自初始化、保存和读回。用上一轮的固定权重复核旧 seed 0 路径的身份解析和输出兼容性。
2. 让两张卡同时做短训，其中包含 Humanoid。用实际 PID 和 GPU UUID 确认两卡各有一路训练，同时记录显存和主机内存余量。
3. 在同一设备和固定环境下，对照同一个任务的短程连续训练与中断续跑，核对更新计数、随机流状态和参数；事先登记数值比较标准。验证把另一 seed 的断点交给当前任务会被拒绝。

## 产物与验收

逐项读回 18 个百万步 checkpoint。清单记录每项的 dataset、body、method、seed、最终更新数、路径、SHA-256 及完成回执，并确认现有基线发现入口能按训练身份找到新权重。报告计划数、完成数、失败或待补项、实际设备分配及预检结果，把可复核的入口和账本写进项目交接。[执行 prompt](giant_stitch_baselines_seed12_prompt.md)
