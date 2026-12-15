# OGPC 源码职责与运行路径

主入口为 `python scripts/ogpc.py`。`study train` 和 `study graph-eval` 由 [study.py](../impls/experiments/study.py) 校验类型并分派。训练进入 [policy_training/batch.py](../impls/experiments/policy_training/batch.py)，冻结策略的图评估进入 [graph_eval.py](../impls/experiments/graph_eval.py)。版本一协议由 [stitch_campaign.py](../impls/legacy/experiments/stitch_campaign.py) 处理，worker 的命令形式由 [runtime/queue.py](../impls/runtime/queue.py) 按实际冻结源码选择。

## 命令脚本

| 位置 | 用途 |
|---|---|
| [scripts/ogpc.py](../scripts/ogpc.py) | 当前实验统一入口，也转发仍公开的历史子命令 |
| [scripts/data/](../scripts/data/) | OGBench 数据下载 |
| [scripts/legacy/navigation/](../scripts/legacy/navigation/) | 历史导航入口、基线诊断和验证 |
| [scripts/legacy/joint_planner/](../scripts/legacy/joint_planner/) | Joint Planner 批次、Plan Hold、采样、探针和分析 |
| [scripts/legacy/hrm_training/](../scripts/legacy/hrm_training/) | CoGHP／HRM 历史训练和环境启动脚本 |

旧批次执行时，从已登记的冻结源码定位实际 runner 和 evaluator。既有冻结清单中的路径继续用于校验，成熟流程的 Slurm 提交脚本在集群侧维护。

## 配置与实验组

当前新增实验使用版本二配置，实际用法见[运行指南](../configs/README.md)。[configuration.py](../impls/runtime/configuration.py) 统一解析字段与默认值，[groups.py](../impls/runtime/groups.py) 根据共有科学配置登记实验组、追加 seed、核验产物并更新共同索引。每次提交在研究根的 `requests` 下保存固定任务清单，各任务引用稳定的实验组。

批次模块登记与恢复训练，由 [train_one.py](../impls/experiments/policy_training/train_one.py) 运行单个地图／算法／seed 任务并保存 checkpoint。[audit.py](../impls/experiments/policy_training/audit.py) 负责预检、断点校验和完成审计。设备队列支持登记的同卡多进程。正式训练绑定通过预检的源码副本。图评估的条件和模型数量由配置生成，报告按实际回合和有效参数复算。

## 冻结策略与图控制

| 职责 | 维护位置 | 约定 |
|---|---|---|
| 基线算法 | [agents](../impls/agents/) | GCBC、GCIVL、GCIQL、HIQL、CRL、QRL、OTA、CoGHP、MQE 共享注册入口，SAC 保留上游支持 |
| checkpoint 恢复 | [frozen.py](../impls/agents/frozen.py) | 原配置建立完整 agent，恢复参数与状态，核对权重、源码身份和运行库 |
| 网络结构 | [networks](../impls/networks/) | 公共 actor/critic、编码器及 CoGHP、MQE 专用网络 |
| 离线数据 | [data](../impls/data/) | 轨迹边界及原算法采样行为 |
| 构图和查询 | [empirical.py](../impls/graphs/empirical.py)、[paths.py](../impls/graphs/paths.py) | 有向实录边、完整状态代表、接入、确定性路径与路标读出 |
| 测试时控制 | [graph.py](../impls/controllers/graph.py) | 直接追最终目标，或按图选择近期路标后调用完整策略 |
| 图输入登记 | [graph_inputs.py](../impls/experiments/graph_inputs.py) | 核对既定数据域、图配置、缓存和历史对照 |
| 图评估 | [题库与执行](../impls/evaluation/graph_eval/tasks.py)、[图报告](../impls/evaluation/graph_eval/report.py) | 共同物理初态与动作随机流，原最终目标判定，图路标和配对结果复核 |
| 基线报告 | [baseline/report.py](../impls/evaluation/baseline/report.py) | 固定 Giant 协议、权重、回合与配对结果的复核 |
| 共享评估工具 | [物理初态与环境](../impls/evaluation/physics.py)、[回合账本与轨迹复算](../impls/evaluation/ledger.py)、[配对统计](../impls/evaluation/statistics.py) | 为不同评估提供共用的执行和复算能力 |
| 基础设施 | [runtime](../impls/runtime/) | 运行快照、任务队列、物理设备、输入和 checkpoint 来源 |

`agents` 接收状态、策略目标与随机键并生成动作。`controllers` 决定执行时交给策略的目标。图查询可使用 XY 几何，Ant 和 Humanoid 的路标保留代表记录的完整观测。环境继续对原最终目标评分。

## 相关诊断与基础支持

| 工作 | 入口与模块 |
|---|---|
| Giant 官方与局部尺度配对 | `study graph-eval`，`experiments/graph_eval.py`，`evaluation/graph_eval/tasks.py` |
| 策略训练与产物审计 | `study train`，`experiments/policy_training/{batch,train_one,audit}.py` |
| Ant 接缝与串联 | `ant-stitch-handoff`，`experiments/handoff`、`evaluation/handoff`、`graphs/handoff.py` |
| Ant 局部策略范围 | `ant-local-policy-range`，`experiments/local_control`、`evaluation/local_control` |
| 片段复现统计 | `segment-recurrence`，`experiments/recurrence.py`、`evaluation/recurrence/report.py`、`graphs/recurrence` |
| 多尺度轨迹关系统计 | `segment-recurrence --config configs/trajectory_audit/giant_stitch_trajectory_audit.json`；`experiments/trajectory_audit/stages.py` 编排，`data/trajectory_logs.py` 核验记录，`graphs/trajectory_audit/` 处理几何、配对与连续证据，`evaluation/trajectory_audit/report.py` 汇总和复核 |
| checkpoint 迁移对照 | `python -m impls.legacy.evaluation.checkpoint_compatibility run --root RUN` |

## 数据、产物与历史

原始数据由使用者配置到自己的 OGBench 数据目录。旧模型和记录按各运行清单解析。`runtime/artifacts.py` 优先查本项目产物，再查 `OGPC_BASELINE_ARTIFACTS` 或旧 CoGHP 的结果根。新结果保存于 `impls/exp/baseline/<研究名>/`。

历史研究模块集中在 [impls/legacy](../impls/legacy/README.md)。日期计划与已完成结果仍由 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) 索引。运行目录中的源码、协议、checkpoint 和逐回合账本维持各自历史身份。

`vendor/teachers/{navigation,mqe}` 保留原训练和环境版本。当前统一算法的映射见 [graph_source_layout.json](../experiment_records/graph_source_layout.json)，运行时验证见 [provenance.py](../impls/runtime/provenance.py)。该映射核对来源字节、迁移后字节及导入位置以外的语法树。历史环境按原签名加载，当前算法使用显式的 `impls` 包导入。

本次公开版来自开发提交 `964cd582caa662cfb2e88289569c12d6393bca38`，沿用远程发布历史。开发仓库中的迁移前提交为 `9217edc`。公开版迁移前状态由标签 `publication-before-graph-construction-20261202` 标识。兼容性检查摘要见 [结果与兼容性摘要](results/selected-results.md#frozen-policy-graph-implementation-migration) 和 [验证清单](../experiment_records/graph_migration_validation.json)。

## 长期研究功能的目录组织

顶层按职责组织，内部按长期研究功能集中专用模块；不为每次实验复制一套目录。共享数据读取、来源核验、队列等仍在原有位置。只有需要多个专用模块时才建立子包，不要求每个功能层机械地创建同名目录。仅改变参数时修改配置，运行记录仍进入同一个研究根的 requests／groups。

### 轨迹审计调用索引

| 环节 | 位置与用途 |
|---|---|
| 命令 | `python scripts/ogpc.py segment-recurrence`；`experiments/recurrence.py` 按 study_kind 分派，旧片段复现统计入口保留 |
| 配置 | [giant_stitch_trajectory_audit.json](../configs/trajectory_audit/giant_stitch_trajectory_audit.json)，由 `runtime/configuration.py` 校验 |
| 编排 | [stages.py](../impls/experiments/trajectory_audit/stages.py)：登记、输入准备、预检、CPU 调度、结果复用 |
| 几何和证据 | [graphs/trajectory_audit](../impls/graphs/trajectory_audit/)：`geometry.py` 地图和几何；`features.py` 轨迹特征；`relations.py` 配对；`alignment.py/.cpp` 精确对齐；`support.py` 连续见证和图支持 |
| 汇总与复核 | [report.py](../impls/evaluation/trajectory_audit/report.py)：逐项账本、独立复算和报告 |
| 共享依赖 | `data/trajectory_logs.py` 读取与边界；`graphs/recurrence/recurrence_inputs.py` 身体元数据；`runtime` 的配置、实验组、源码快照和队列 |
| 测试 | [tests/graphs/trajectory_audit](../tests/graphs/trajectory_audit/)；运行 `python -m unittest discover -s tests/graphs/trajectory_audit` |
| 协议与产物 | [九项统计协议](plans/12-02/giant-stitch-multiscale-trajectory-audit.md)；`impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/` 和 `groups/` |

2026-12-03 只迁移源码布局、导入和来源登记，未改变九项统计定义。旧请求的冻结源码、缓存、模型和结果保持原身份；执行已接受旧预检的请求时保留完整旧源码，不覆盖为新目录的编排器。新登记使用新路径和新哈希，不把旧缓存伪装成新源码产物。历史文件路径仍可在原 Git 提交及运行快照中找到。

迁移前后路径、源码哈希与行为对照见[验证记录](../experiment_records/trajectory_audit_layout_validation.json)。

全库测试使用 `python -m unittest discover -s tests -t .`，明确项目根，避免历史测试修改搜索路径后将 `tests/runtime` 误认成源码的 `runtime` 包。

统计 01 的长度约束补充仍走上述入口：`statistics=[1]` 仅运行局部重合；`local_windows_m` 扫描轴向窗口，`local_pair_rule=length_ratio` 与 `local_length_ratio` 控制路径长度比。配置解析位于原 runtime 模块，其余实现均在已有 trajectory_audit 子包；不新增代码文件。旧九项默认规则保留。

统计 01 长度约束补充已完成：结果在同一研究根 `requests/request_0002`，通过 `FINDINGS.md`、`analysis/local_overlap_summary.csv` 和 `completion_audit.json` 追溯。`reuse_request` 只引用经过规则、实现和产物核验的完成文件；内存修复使用精确区间去重，不改变匹配账本。


## 训练地图尺度的配置贯通

`study train preview` 是只读入口；参数仍由 `runtime/configuration.py` 统一解析。`experiments/policy_training/batch.py` 负责 `maze_scales` 的环境名、计划键、命令、数据来源和 checkpoint 身份；`runtime/groups.py` 按科学配置分组，`experiments/policy_training/audit.py` 使用相同任务身份核验预检和完成结果。`policy_training/train_one.py` 本身已经按传入环境名加载环境，无须另建 Medium/Large 训练器。

旧 Giant 任务不新增尺度后缀，既有组编号和模型身份保持不变。非 Giant 任务的 `body` 仍是真实身体，`data_key` 区分地图，报告显示完整环境名。历史版本一模板及 Giant 专用图评估保留明确的历史输入约束，不作为新版通用训练的默认数据来源。相关无训练测试在 `tests/runtime/test_experiment_groups.py`；配置示例见 configs/README.md。

训练配方与地图现已独立：`configs/recipes/stitch_baselines.json` 保存可共享的审定配方快照；`policy_training.batch.recipe_source` 读取独立配方或旧运行兼容来源，`runtime/training.py` 从配方命令绑定本轮目标环境。新配方不依赖已完成的 Giant 运行；`maze_scales` 必须显式选择，三个尺度并列。历史 `training_parent` 路径保留以核验旧模型。

Medium／Large 五方法三 seed 的实际配置见 [medium_large_stitch_baselines.json](../configs/baseline_training/medium_large_stitch_baselines.json)，协议见 [2026-12-04 训练计划](plans/12-04/medium_large_stitch_baselines.md)。研究根为 `impls/exp/baseline/medium_large_stitch_baselines`，模型仍写入共享 `experiment_groups`，没有新增运行模块。真实预检发现并修复维护版配置参数的解析顺序；`--agent` 先于所有 `--agent.*`，由已有接口测试覆盖。


## 基线训练的统一登记

`impls/agents/__init__.py:BASELINES` 是可训练方法及其采样器绑定的唯一清单；配置解析、维护中算法配置文件选择和完成审计共享它。`impls/data/__init__.py:SAMPLERS` 是采样器清单，`policy_training/train_one.py` 通过它解析实际数据类，包括 MQEGCDataset。历史恢复别名仍单独保留，不自动作为新 baseline 开放。

`configs/recipes/stitch_baselines.json` 已含九方法、三身体配方。接入说明和接口约定见 configs/README.md；覆盖性与缺失绑定检查在 tests/runtime/test_experiment_groups.py。没有新增按算法命名的训练脚本。

## Giant-Stitch 局部距离对照

`python scripts/ogpc.py local-metric-study` 使用
[`configs/local_metric/giant_stitch_local_metric.json`](../configs/local_metric/giant_stitch_local_metric.json)。
`check` 验证配置。依次执行 `smoke`、`pilot`、`prepare`、`train`、`evaluate` 和 `report`。
评估通过 `--body` 和 `--method` 选择一个冻结的 seed 0 actor。

`--datasets` 指定原始数据目录，`--inputs` 可传入冻结权重清单 JSON（使用已有 artifact 解析器），也兼容原 labserver 备份根目录。两种方式都核验数据、权重和配置摘要。2026-12-07 本机执行见 [协议](plans/12-07/giant_stitch_local_metric_local.md)，结果根为 `impls/exp/baseline/giant_stitch_local_metric/requests/request_0000`；输入副本、源码快照、日志和输出均保存在该请求下。输入清单读取与损坏拒绝测试仍在 `tests/graphs/test_local_metric.py`。

| 职责 | 文件 |
| --- | --- |
| 权重、数据和命令登记 | [study.py](../impls/experiments/local_metric/study.py) |
| 制作正式题库、拟合与运行编排 | [execution.py](../impls/experiments/local_metric/execution.py) |
| DDL 与 QRL／IQE 独立目标 | [training.py](../impls/experiments/local_metric/training.py)，复用 `GCIQEValue` |
| 分层题库与状态恢复 | [bank.py](../impls/evaluation/local_metric/bank.py)、[rollout.py](../impls/evaluation/local_metric/rollout.py)，复用 episode、地图与冻结策略接口 |
| 配对与复算 | [report.py](../impls/evaluation/local_metric/report.py)、[回归测试](../tests/graphs/test_local_metric.py) |
| 运行位置 | `--root` 指定的数据盘目录，保存配置、题库、权重签名、逐查询 CSV、轨迹和汇总 |

## Giant-Stitch XY 子轨迹建图

使用 `python scripts/ogpc.py graph-construction run --config configs/graph_construction/giant_stitch_subtrajectory_xy.json --body point --datasets DATASETS --root RUN_ROOT`。`--datasets` 可由 `OGBENCH_DATASET_DIR` 提供。`graph-construction check --config …` 只解析配置。`run` 从所选机体的训练文件采样完整 episode，逐原始帧用 XY 做离散 Fréchet 匹配，并把单档容差下的极大簇直接组装成端口图。配置字段 `xy_threshold_m` 指定本次容差，示例使用 0.20 米。比较不同容差时，各档分别用独立运行目录。早期稳定簇建图用该次运行的版本一配置和冻结源码复现。

| 职责 | 位置 |
| --- | --- |
| 配置、实验入口和保存产物 | [建图配置](../configs/graph_construction/giant_stitch_subtrajectory_xy.json) · [graph_construction](../impls/experiments/graph_construction/__init__.py) |
| 共享的 episode 加载、距离、匹配与极大簇 | [episodes.py](../impls/data/episodes.py) · [xy.py](../impls/metrics/xy.py) · [clusters.py](../impls/graphs/subtrajectory_clustering/clusters.py) |
| 实录端口、有向片段边和候选接缝 | [subtrajectory_graph.py](../impls/graphs/subtrajectory_graph.py) |
| 工程回归 | `python -m unittest tests.graphs.test_subtrajectory_clustering tests.graphs.test_subtrajectory_graph` |

`RUN_ROOT/<body>/graph.json` 保存单档容差 `xy_threshold_m`、极大簇的中心与成员区间、端口完整观测和原始行号、实录边和接缝候选。`recorded_subtrajectory` 指定同一 episode 的首尾行、控制步数和逐帧 XY 弧长。`candidate_join` 连接不同簇的尾端与头端，权重为端口 XY 距离，后续可执行性由单独验证给出。`request.json` 记录配置、训练文件和源码快照，`FINDINGS.md` 汇总工程计数。档案中的行号从零开始，区间含首尾两行。

## Giant-Stitch 子轨迹聚类

`python scripts/ogpc.py subtrajectory-clustering check` 核对[配置](../configs/subtrajectory_clustering/giant_stitch_subtrajectory_clustering.json)。`run --body point --datasets DATASETS --root RUN_ROOT --require-gpu` 依次训练 AQM SimpleIQE、读回冻结权重并对同一组训练轨迹运行 XY 与 IQE 对照。可用 `train` 单独训练或续跑，用 `xy` 单独检查几何臂。数据目录也可由 `OGBENCH_DATASET_DIR` 提供。Point、Ant、Humanoid 分别运行。试验配置可另存为 JSON 并传给 `--config`，保留各自运行根。

后续 IQE 独立训练及训练改进使用 `iqe-training`（兼容 `iqe_training`）。[运行指南](../configs/README.md#iqe_training)说明如何固定官方 AQM 源码、训练和比较两个 metric 的局部 rollout 排序。

| 职责 | 文件 |
| --- | --- |
| 输入和源码登记、采样及双臂汇总 | [subtrajectory_clustering](../impls/experiments/subtrajectory_clustering/__init__.py) |
| 双头 SimpleIQE 模型与距离训练目标 | [网络](../impls/networks/iqe.py)、[训练](../impls/experiments/local_metric/iqe.py) |
| 逐点度量及其单位 | [XY 欧氏距离](../impls/metrics/xy.py)、[IQE 双向距离](../impls/metrics/iqe.py) |
| 开放端点离散 Fréchet、极大簇、阈值网格稳定性 | [clusters.py](../impls/graphs/subtrajectory_clustering/clusters.py) |
| 对齐穷举、方向、包含和阈值连续性 | [测试](../tests/graphs/test_subtrajectory_clustering.py) |
| 运行产物 | `RUN_ROOT/<body>/` 内的配置登记、`metric/` checkpoint、`xy.json`、`iqe.json`、`comparison.json` |

首版是有限中心和固定阈值网格上的离线 pilot。覆盖率以采样 episode 的实录转移为分母。成员端点引用原始数据行。区间见证可以供下一步构图使用。

## Giant-Stitch AQM 路标对照

使用 `python -m impls.experiments.aqm_comparison.keypoints` 校准路标，`python -m impls.experiments.aqm_comparison.eval_runner` 执行配对评估，`python -m impls.experiments.aqm_comparison.report` 复算回合账本。三个入口均通过 `--baseline` 接收 IQE port graph 对照运行根。校准和评估通过 `--training` 与 `--aqm-networks` 接收 IQE 训练根和已签名的 AQM 网络源码，校准通过 `--datasets` 接收 OGBench 数据目录。评估核对原 Slurm 8095 作业的输入哈希及回合身份。
