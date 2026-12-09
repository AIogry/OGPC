# Giant-Stitch 冻结策略的精确 4 米图路标评估

2026-11-24 · 执行方案。检验用 Giant-Stitch 数据训练的原生策略，得到约 4 米的图路标后，能否更常完成官方 Giant 长程任务。沿用 ACTION_G4 实验中精确图教师的闭环条件，结果记为 `EXACT_G4`。本轮训练更新数为零。[旧 Point／Ant 对照](../../../impls/exp/baseline/action_g4_point_ant_giant_20261119/FINDINGS.md)

## 权重、题库与主比较

使用 [Stitch 权重清单](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/stitch_inventory.json) 中 Point、Ant、Humanoid 的全部九种方法（CoGHP、GCIVL、GCIQL、HIQL、OTA、QRL、CRL、GCBC、MQE），共 27 份 seed 0 百万步 checkpoint。逐模型核验 checkpoint、flags、数据集、训练步数、源码签名和原生适配器。

复用 [已冻结官方题库](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/official_bank.json)，每个身体五项官方任务各 20 回合（660–679），档内使用同一物理初态、实际终点、完整目标观测和环境／动作随机流。Point 成功半径 1 米、时限 1,000 步。Ant 为 0.5 米、1,000 步。Humanoid 为 0.5 米、4,000 步。主指标为时限内首次到达原最终目标成功圈的比例。

| 条件 | 每个控制步的执行 |
|---|---|
| NATIVE | 用冻结完整策略执行 `π(s,g)`，其中 `s` 是真实当前观测，`g` 是原最终目标。 |
| EXACT_G4 | 用 `s,g` 查固定经验图，从有向最短路读取约 4 米路标 `u`，执行同一冻结完整策略 `π(s,u)`。下一步从实际新观测重新查图。 |

两臂均用原生完整策略、动作温度 0。环境的物理目标和成功判定始终用原来的 `g`。本轮主差值为 `EXACT_G4 − NATIVE`，按相同权重和题目配对。旧 Navigate 图教师成绩可引用作背景，其权重、图或回合不同。

## 图与路标

每个身体只用自己的 `*maze-giant-stitch-v0.npz` **训练文件**建一张图，九种方法共享。按 0.5 米 XY 分箱，选 XY 最接近箱内 XY 均值的实录观测为代表，平局按原始行号。边来自同一记录内实际相邻的跨箱转移，按记录方向连边，以代表点之间的平面欧氏距离作为边权，排除跨重置转移。复用旧有向 Dijkstra、平局处理和路标读出。优先附着真实 XY 所在箱，空箱时接受 1 米内最近代表点。

沿有向最短路，从实际 `s` 累计路长，返回首次达到 4 米的代表点的**完整观测**。如果先走到目标节点、起终点在同一节点，给原 `g`。起点或目标无法附着、或图上无有向路线时，也用原 `g`，并分别记录回退原因。Point、Ant、Humanoid 的目标维度用真实数据和环境接口核对，预期为 2／29／69。图只用 XY 选路，Ant 和 Humanoid 的身体分量来自同一实录代表行。地图仅用于诊断。

优先复用 [RouteGraph 和构边逻辑](../../../impls/legacy/utils/point_ant_routes.py)、[附着和路标读出](../../../impls/legacy/utils/stitch_routes.py)、[图教师评估接口](../../../impls/legacy/evaluation/point_ant.py)及 [Giant 官方题库和评估](../../../impls/evaluation/graph_eval/tasks.py)。将硬编码的数据来源和身体适配放回原职责模块处理。Point 先核对历史 Stitch 图的来源与边、代表、读出一致性，再决定是否复用。[历史 Point-Stitch 教师方案](../11-18/action_g4_pointmaze_giant_stitch_20261118.md)

## 预算与验收

- 主比较共 5,400 回合。预计新跑 2,700 个 `EXACT_G4`，并复用 [已有 2,700 个 Stitch NATIVE 回合](../../../impls/exp/baseline/giant_stitch_baselines_seed0_20261123/FINDINGS.md)。复用前核对 checkpoint、环境版本、物理重置、目标、随机流、原生接口、成功半径、时限和逐题账本。核对未通过的原策略条件按同一题库补跑，并记录原因。预检另计。
- 按 [AGENTS.md](../../../AGENTS.md) 和 [OGPC 研究 skill](../../../.agents/skills/ogpc-research/SKILL.md) 完成静态审查、登记和配对预检后再运行。先检查旧 Point 接口回归，核对各身体 (s,g,u) 与动作维度、无路回退、环境仍按原终点评分。将实际命令、设备、配置、源码快照、原始数据／权重／图／题库哈希和预检记录写入新运行根。保留失败和重试记录。
- 总表逐身体和方法给出两臂成功数／分母、配对差、95% 区间、救回／损害。按官方任务内配对回合重采样，区间以这些任务和 seed 0 权重为条件。逐任务另报初始有向可达、回退比例和原因、路标跨度与切换、到达时间或停滞。对 Point GCBC 单独说明图教师是否救回长程任务，并区分图无路与有路仍失败。图诊断用于定位现象，回退或切换和失败的相关性不直接作为因果结论。
- 从保存的物理 XY 轨迹独立复算首次命中和配对计数。保存 `FINDINGS.md`、逐题轨迹和复核账本，回填项目交接。建议运行根为 `impls/exp/baseline/giant_stitch_exact_g4_20261124`。
