# Giant 迷宫分尺度目标到达评估

2026-11-24 · 待执行方案。比较在 Stitch 和 Navigate 数据上训练的原生百万步策略。Point、Ant、Humanoid 各九种算法，两臂均为 seed 0。同档配对，固定同一物理初态、完整目标观测、环境和动作随机流、时限和成功判据。训练更新数为零。[原协议](../11-23/giant_scale_and_stitch_baselines.md) · [Stitch 已有报告](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/FINDINGS.md) · [Navigate 尺度报告](../../../impls/exp/baseline/giant_local_control_20261123/FINDINGS.md)

建议统称**迷宫路径长度分层评估（Maze Path-Length–Stratified Evaluation）**，三档称为**基准路径尺度（Reference Path-Length Scale）**、**半路径尺度（Half Path-Length Scale）**和**四分之一路径尺度（Quarter Path-Length Scale）**。尺度相对本实验自建 Medium 题组定义，地图始终为 Giant。

| 尺度 | 标称参考路长与题数 | Point／Ant | Humanoid | 模拟时间 |
|---|---|---:|---:|---:|
| 基准（Medium） | 24 米 × 20，32 米 × 20，40 米 × 60 | 700 步 | 2,800 步 | 70 秒 |
| 半尺度（Half Medium） | 12 米 × 20，16 米 × 20，20 米 × 60 | 350 步 | 1,400 步 | 35 秒 |
| 四分之一尺度（Quarter Medium） | 6 米 × 20，8 米 × 20，10 米 × 60 | 175 步 | 700 步 | 17.5 秒 |

Medium 和半尺度使用[原冻结题库](../../../impls/exp/baseline/giant_local_control_20261123/task_bank.json)。核验历史权重、物理题和评估口径后，预计复用 Medium 两臂 5,400 回合及半尺度 Navigate 的 2,200 回合。预计新增半尺度 Stitch 2,700、Navigate 500，以及四分之一尺度两臂 5,400，合计 **8,600 正式回合**。预检单列。执行前逐项盘点后冻结实际新增与复用清单。

四分之一尺度沿用 Giant 可通行格四邻域图，在每条相邻格心边插入一个中点，拆成两条 2 米边。端点可取格心或边中点。用细分图的最短路径长度抽取 6、8、10 米的有向格点对。这样保留原图连通关系，同时能表达 6 和 10 米。用种子 2026112401，按档不放回抽样，每个无序端点对至多选一个方向，排除旧题库及官方端点对的两个方向。三种身体共用端点模板。用原生环境重置生成身体状态和完整目标观测，参数化定位接口以支持世界坐标中点，沿用原重置扰动和起终点至少相距 1.5 倍成功半径的筛选规则。预检确认中点位置和扰动生效。记录实际 XY、标称格路长、直线距离与转弯数，按冻结规则检查合法性并登记候补顺序。标称路长用于建题，实际行走路长和到达步数来自轨迹。

主要结果为每种身体与算法在各档的 Stitch 和 Navigate 成功数／分母、成功率、同题配对差和 95% 区间。Point 成功半径为 1 米，Ant／Humanoid 为 0.5 米，按首次命中计成功。按端点对做配对重采样。另用同一轨迹统一截到 **17.5 秒**报告三档成功率，帮助区分距离与时间预算的影响。各档题库独立，跨档差异按独立任务解释。

执行前按 [AGENTS.md](../../../AGENTS.md) 和 [OGPC 研究 skill](../../../.agents/skills/ogpc-research/SKILL.md) 读交接、审查方案、登记新配置和新运行根。复用 [Giant 任务生成与评估](../../../impls/evaluation/graph_eval/tasks.py) 和 [基线批次流程](../../../impls/legacy/experiments/stitch_campaign.py)，把中点建题放进现有任务生成职责。登记数据、权重、源码、配置和题库标识，以及命令、设备、实际预算和重试。冻结题库后进行配对预检，再正式评估。由逐题轨迹复算首次命中和主表，保存 `FINDINGS.md`、逐题账本及复核记录，并把结论与入口更新到项目交接。建议新运行根为 `impls/exp/baseline/giant_stitch_scale_extension_20261124`。
