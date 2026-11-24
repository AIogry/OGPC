# OGPC 实验的源码与运行路径

进入 OGPC 仓库，激活项目已有的 Python 环境。主入口为 `python scripts/ogpc.py --help`。各阶段分别从下列位置加载实现。路径均相对于仓库根目录。

| 工作 | OGPC 内的运行源码 | 外部输入 |
|---|---|---|
| 第 1 至 3 轮早期诊断 | `scripts/early_diagnostics.py` 选择 `vendor/diagnostics/round1`、`round2` 或 `round3` | 指定实验的任务配置、历史记录、模型和数据 |
| 第 4、5 轮基线与补充实验 | `impls/experiments/baseline*`、`planner_value_study.py`、`impls/utils/baseline_support.py`。构图、环境评估与策略适配从本仓库的第三轮诊断实现加载 | 原始 OGBench 数据、模型和前序实验结果 |
| Navigate 路标、动作蒸馏与资源复核 | `impls/experiments/supervision_decomposition*.py`、`impls/utils/supervision*.py`、`impls/evaluation/supervision*.py`。旧版规划器位于 `vendor/navigate/round4_planner.py` | 查询表、图缓存、已有学生与教师模型、评估记录 |
| Stitch 的跨轨迹选点、路标与学生 | `impls/utils/stitch_routes.py`、`impls/utils/stitch_students.py`，调度和评估见 `impls/experiments/stitch_action.py` 与 `impls/evaluation/stitch_action.py` | Stitch 数据、已有模型与回合记录 |
| Point/Ant Navigate 全基线动作蒸馏 | `scripts/ogpc.py point-ant-action` 调用 `impls/experiments/point_ant_action.py` 与 `point_ant_dispatch.py`。图、教师与学生在 `impls/utils/point_ant_*.py`，回合配对与报告在 `impls/evaluation/point_ant*.py` | 54 个原始 Navigate 教师、两份训练记录及 Point 历史查询、学生和回合 |
| Ant 动作学生续训 | 同一入口的 `register-continuation` 登记新运行，`dispatch --root RUN` 使用冻结源码启动。续训沿用 `point_ant_students.train`，配对评估按检查点步数和 SHA-256 加载，`impls/evaluation/action_continuation_report.py` 从轨迹与拟合记录生成报告 | 父运行中三个 CoGHP 教师的动作标签、同一查询库及 10,000、30,000 步学生。登记身份见新运行的 `parent_inputs.json` |
| Ant 蒸馏失败诊断 A–C | `point-ant-action register-mechanisms` 登记。由 `distillation_mechanisms.py` 调度同帧诊断、五臂评估和动作互换。路标学生和原策略克隆沿用 `point_ant_students.train`，正式结果仍走 `point_ant.evaluate` | Point/Ant 父实验的 Ant 查询、图、标签和冻结 CoGHP，续训实验的 30 万步学生和 620–639 号轨迹 |
| Giant-Stitch 片段复现统计 | `scripts/ogpc.py segment-recurrence`。输入和精确供体检索在 `impls/utils/segment_recurrence*.py` 与 `segment_entry.py`，跨时长统计在 `impls/evaluation/segment_recurrence.py` | Point、Ant、Humanoid 原始 Giant-Stitch 训练记录及对应的 MuJoCo 模型和控制周期 |
| Giant 任务尺度与 Stitch 原生基线 | `scripts/ogpc.py baseline-study` 读取对应配置，`impls/experiments/baseline_campaign.py` 编排。任务库、配对评估和报告在 `impls/evaluation/giant_tasks.py` 与 `baseline_campaign_report.py`，原生训练调用在 `impls/utils/baseline_stitch_training.py` | Giant-Navigate 百万步权重、Giant-Stitch 三种身体训练数据、官方环境及共享局部任务库 |
| Ant Stitch 轨迹连网与策略串联 | `scripts/ogpc.py ant-stitch-handoff`。精确几何与题库在 `impls/utils/stitch_handoff_geometry.py` 和 `ant_stitch_questions.py`，独立读回、原生闭环及报告在 `impls/evaluation/ant_stitch_*.py`。Navigate 对照的权重登记及题库复用在 `impls/experiments/ant_stitch_transfer.py` | AntMaze-Giant-Stitch 完整训练集和验证集、各训练域的 seed 0 百万步权重及父批次登记 |
| Ant 局部策略适用范围 | `scripts/ogpc.py ant-local-policy-range`。同位置身体快照及分档题库在 `impls/utils/ant_local_range_bank.py`，配对执行、顺序确认和独立读回在 `impls/experiments/ant_local_range_dispatch.py` 与 `impls/evaluation/ant_local_range_*.py` | AntMaze-Giant-Navigate 验证集、GCIQL／GCIVL／CRL 的九份 seed 0–2 百万步冻结权重 |
| Ant 单模型离线动力学预测 | `scripts/ogpc.py dynamics-prediction`。网络和训练数据处理在 `impls/utils/dynamics_model.py`，记录动作验证和画图在 `impls/evaluation/dynamics_prediction.py`，登记/训练/报告在 `impls/experiments/dynamics_prediction.py`；独立复核 `impls/evaluation/dynamics_prediction_audit.py` | Giant-Navigate 原始训练记录和仅用于分层的既有迷宫格数据；不加载 policy 或模拟器 |
| 教师训练和恢复 | `vendor/teachers/navigation` 与 `vendor/teachers/mqe` 分别保存原始教师源码、OGBench 环境资源及上游许可。加载器按原始来源标识或签名选择版本并校验文件内容，两个版本分别在独立进程使用 | 教师检查点、训练参数、数据、历史运行清单 |
| 图上的距离与路径来源复核 | `impls/evaluation/stitch_graph_value.py`、`stitch_edge_witnesses.py`、`stitch_control_examples.py` | 图、回合和验证查询等已保存输入 |

OGPC 在 `vendor/diagnostics/history`、`vendor/navigate` 和 `vendor/stitch` 保留历史代码版本的校验依据。旧记录中的源码绝对路径用于辨认实验来源。新启动的工作进程和教师训练子进程从本项目解析源码。训练器由当前 Python 解释器启动，计算环境需要与原教师记录的运行库版本兼容。

## 常用入口

```bash
python scripts/early_diagnostics.py 1 study --help
python scripts/early_diagnostics.py 2 flat_study --help
python scripts/early_diagnostics.py 3 generalization_study --help
python scripts/ogpc.py supervision-decomposition --help
python scripts/ogpc.py stitch-action --help
python scripts/ogpc.py research-report --help
python scripts/ogpc.py point-ant-action status
```

在这台主机，原始数据通常位于 `<dataset-dir>`，最初的基线教师、训练记录及检查点位于 `<baseline-archive>`。拆分之前的第 4、5 轮和 ACTION_G4 结果位于 `<legacy-checkout>/impls/exp/baseline`。新实验写入 OGPC 下配置的 `impls/exp/baseline`，或命令显式指定的输出目录。

`OGPC_BASELINE_ARTIFACTS` 可指向迁移后的前序实验结果根目录。读取前序实验时优先查找本项目已有结果。教师权重、原始数据和个别历史账本使用各自配置或原始清单中的位置；移动这些输入时需对应调整。完整历史报告支持 `research-report --baseline-root PATH --output NEW_DIRECTORY --finalize`。

## 核验范围

迁移时核对了 Navigation 和 MQE 两个源码清单，分别含 179 和 196 个文件，并用相应的真实百万步检查点比较动作。Stitch 用本地源码重建 3,583 个节点、18,918 条边，距离表和下一跳表与原实验逐字节相同。抽取的 512 个 GCIVL 教师动作与保存的标签逐元素相同，五个任务的物理重置状态逐一匹配。用已保存的 2,200 个回合复算了五条件成绩和配对差值。Navigate 的资源复核还逐项比对了 520,000 行路标。这些核对使用原实验的模型和记录。
