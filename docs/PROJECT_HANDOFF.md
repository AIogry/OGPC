# OGPC 研究交接

第一次项目整改与 HIQL／CRL 补 seed 的联合 goal 已启动，执行依据为[整改方案](project-management/第一次项目整改_2026-12-02.md)。日常工作目录已统一到跟踪 GitHub 的 `main`。此前开发分支、旧本地 main、未提交文档和本地专有研究资料已备份，原有实验产物已逐项核对。证据集中在 `impls/exp/baseline/project_management_rectification_01_20261202/`。训练资源按用户指定采用物理 GPU1、最多两个并行训练进程。

当前主线是离线图构建对冻结目标条件策略的测试时增强，以 EXACT_G4 为固定比较起点。输入为离线记录和已经训练好的完整策略。图的有向可达、策略的局部控制能力、路标状态适配及最终闭环成功分别验证。

当前目录职责与入口见[源码索引](OGPC_SOURCES.md)。已公开的研究结果和本次源码迁移检查见[结果索引](RESULTS.md)，早期诊断与报告包见[历史资料](legacy/README.md)。配置位于 `configs`，正式协议位于 `docs/plans`，实际运行在配置指定的独立目录中保存输入身份、冻结源码、回合记录和报告。

现行 `study train` 直接交给[策略训练批次](../impls/experiments/policy_training/batch.py)，`study graph-eval` 由[冻结策略图评估](../impls/experiments/graph_eval.py)编排。训练的单任务入口与审计位于同一训练子包。已有请求的执行签名和 worker 命令按各自冻结源码的目录结构核验。

日常实验仍通过 `scripts/ogpc.py` 启动。数据下载和早期实验脚本按用途归档，路径及旧快照的调用规则见[命令脚本索引](OGPC_SOURCES.md#命令脚本)。

AQM 距离训练与 XY／IQE 子轨迹聚类的 pilot 入口见[子轨迹聚类调用索引](OGPC_SOURCES.md#giant-stitch-子轨迹聚类)。它使用离线训练记录和配对候选，交付稳定区间、实录见证及覆盖率。

XY 片段图通过 `graph-construction` 构建。它使用单档 XY 容差下的极大簇，为中心实录保留首尾端口和有向片段边，并登记按 XY 半径提出的候选接缝。读回方法和文件入口见 [XY 子轨迹建图](OGPC_SOURCES.md#giant-stitch-xy-子轨迹建图)。

九种基线及 MQE 的统一恢复入口位于 `impls/agents/frozen.py`。图构建与查询位于 `impls/graphs`，执行时目标选择位于 `impls/controllers`。Giant EXACT_G4 从 `scripts/ogpc.py study graph-eval` 显式选定配置后进入实验编排。环境按原最终目标判成功，Ant 与 Humanoid 的图路标保留代表行的完整状态。

此前蒸馏、续训、动力学和导航学习实现在 `impls/legacy`，已有命令保留对应解析。历史精确复现使用对应运行的冻结源码与已登记输入。当前参数迁移的验收摘要见[来源与验证记录](../experiment_records/graph_migration_validation.json)。

本公开仓库沿用独立的发布历史，重整前版本由标签 `publication-before-graph-construction-20261202` 标识。开发源码来自提交 `964cd582caa662cfb2e88289569c12d6393bca38`。

## 第一次整改的当前进度

版本二配置与共享 seed 实验组已实现，入口用法见[配置运行指南](../configs/README.md)。真实训练预检完成了三身体的分批 seed、同卡并发、完整状态接续和原实现对照。用户已恢复联合 goal。Humanoid、Ant 的 HIQL／CRL seed 1、2 共八份百万步模型已通过独立发现、完整状态与冻结策略恢复检查；Point 四项仍由原物理 GPU1 双进程队列接续。六个实验组关联原 seed 0，12 项新增训练各以百万步为目标。

图侧已通过短时工程评估核验 0.5／1 米网格、4／2 米路标、五／九方法、不同回合数、分批 seed 和不同 checkpoint 步数。复用、明确重跑及损坏产物恢复均保留对应证据。工程检查与正式训练的最终完成状态见 `impls/exp/baseline/project_management_rectification_01_20261202/EXECUTION_STATUS.md`。后续正式网格效果比较另行登记。

整改方案的 16 项工程验收已有逐项证据，保存在同一整改运行根的 `requirements.json` 和 `AUDIT.md`。两份真实并行提交已验证同一 seed 共用一个有效结果。登记失败保留原因及目录，最近有效请求保持可用；无显示环境的图登记也已通过。最终全库回归为 334 项测试、35 项跳过。完成的训练可通过 `study train report` 独立读回模型、优化器、数据和实际源码，保存 `analysis/completion_audit.json`。正式百万步任务的最终验收仍待训练完成。

## Giant-Stitch 多尺度轨迹审计

用户另行授权按[九项统计协议](plans/12-02/giant-stitch-multiscale-trajectory-audit.md)完成三身体 train／val、11 档容差的全量数据统计。旧联合 goal 的推进保持暂停，已经启动的补训队列继续运行。本统计使用 CPU 8–11，数值库单线程，不调用策略或模拟器闭环，不占用 GPU。

配置为 `configs/trajectory_audit/giant_stitch_trajectory_audit.json`，经已有 `segment-recurrence` 入口进入版本二 `trajectory_audit` 模式。输入、源码和任务登记在 `impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/request_0000`；共有数据与科学配置对应根目录内的组，续跑核验并复用已完成文件。公共队列先完成 Point train，再按依赖安排文件任务；各身体 val 沿用本身体 train 的速度分层。

2026-12-03 已完成全部 66 个组合、594 个统计交付项，并通过逐文件独立复算及最终交付审计。覆盖 22,000 条轨迹、6,622,000 行记录，完整配对证据共 79,784,982 行（包含不同实例、模式和筛选层）。[结果报告](../impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/request_0000/FINDINGS.md) · [交付审计](../impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/request_0000/analysis/delivery_audit.json)。

0.5 米下，训练库地图合格首尾覆盖为 Point 100%、Ant 97.5%、Humanoid 59.09%；整条近重复非单例组分别只涉及 1,087/5,000、2/5,000、2/10,000 条轨迹。局部同向直行覆盖呈不同排序，不能用单一“重复率”概括。三跳候选缺完整单记录见证分别为 804/1,627、807/1,520、497/1,704。图可达与真实连续见证、闭环可控性分别解释，本轮未训练或执行策略。

实际 PID、资源、失败尝试、数值源和缓存复用见运行根 `EXECUTION_STATUS.md` 及请求内 `execution_audit.json`。数值代码固定在已接纳预检版本；调度器更新只覆盖两个编排模块，并核对数值依赖哈希不变。完整 CSV.gz、位置及速度分层明细、图表和原始来源均从报告统一索引。该统计任务执行期间旧 goal 暂停推进，既有训练队列未被修改；用户随后已恢复联合 goal。


## 2026-12-03 研究功能目录整理

经用户授权，将轨迹审计专用代码集中到 `impls/experiments/trajectory_audit/`、`impls/graphs/trajectory_audit/`、`impls/evaluation/trajectory_audit/`，测试集中到 `tests/graphs/trajectory_audit/`。共享的 `data/trajectory_logs.py` 保留。入口、配置和运行根不变；详细调用关系见[源码索引](OGPC_SOURCES.md#轨迹审计调用索引)。目录管理准则已写入 AGENTS.md 和第一次整改文档。

此次只整理结构，未增加片段统计、改变判定或启动研究实验。既有第 04 项仍是整条记录比较，不能据此推断任意局部片段缺少相似见证。后续“同一位置附近的连续片段”研究需另行登记。旧请求按其已接受预检的原冻结源码执行，新请求按新目录登记身份；不修改历史结果或缓存签名。

迁移验收见[结构整理验证记录](../experiment_records/trajectory_audit_layout_validation.json)：三身体各 16 条原预检轨迹的特征与 81 份数值产物逐字节一致，九项统计经过两版独立复算；旧预检来源身份及新源码快照均已核验。

此次验证合计覆盖全库 352 项测试：317 项通过、35 项跳过。首次发现命令未指定项目根，三个 runtime 测试模块与源码包重名未加载；改用完整包名补跑 15 项全部通过，`discover -s tests -t .` 核对全量收集数为 352。完整调用和失败、补跑日志随上述验证记录保存。


## 统计 01 长度约束补充（2026-12-03，已完成）

用户授权仅用 CPU 完成四档全量统计。沿用同一研究根，新增 `requests/request_0001`，只计算统计 01：去掉方向差和累计转角的 30° 限制，改为实际路径长度较长不超过较短的 1.2 倍；轴向窗口为 1、2、3、4 m，距离容差仍为原 11 档。保留同一有向截面、轴向非递减、相邻两格与地图检查。三身体 train/val 共 264 个组合，原 request_0000 只读。

实现仅修改已有代码与配置，没有新增代码文件。真实小样本预检和旧九项回归已通过，后者三身体各 16 条轨迹的特征及 81 份输出与修改前完全一致。执行使用登记核 8–11、最多两个工作进程，无 GPU。初始请求的 `status.json`、`workers/`、`implementation_checks.json` 和 `accepted_preflight.json` 是后续检查入口。旧联合 goal 保持用户要求的暂停状态，不因本统计恢复推进。


统计 01 接续已转入同根 `requests/request_0002`：旧请求的 Humanoid 汇总内存超过 40 GiB，已受控中断并保存全部证据。覆盖率汇总改为先去掉完全相同的区间；判定和原始配对记录不变，独立端点扫描复算保持不变。小样本 51 份产物逐字节一致、原九项 81 份产物回归一致，Point 全量 1m/0.5m 的主表、176 个位置和支持桶逐字段一致。

新增可选 `reuse_request` 只在科学输入、匹配实现、独立复算循环与全部产物哈希一致时引用完成文件；来源登记在新组及任务回执中。Point/Ant 四份已校验复用，Humanoid 两份在修复后版本完成，代码仍全部放在既有模块内，没有新增代码文件。接续与中断详情见新请求 recovery_provenance.json 以及旧请求 memory_scheduling.json；最终以 request_0002 的报告为准，不能把旧请求的中间表视为全量完成。


本补充最终完成 264/264 个组合，六份数据逐账本复算通过，另从原始 XY 重新求和核验全部路径长度分母。0.5 米容差下，训练库的 1/2/3/4 米主覆盖率为 Point 20.87/32.74/29.40/23.71%，Ant 32.16/55.16/55.35/48.33%，Humanoid 40.26/66.44/69.56/65.33%。1 米候选范围内的覆盖率分别为 99.77%、99.36%、97.78%；旧严格直线低值不能当成一般相似片段稀少的证据。严格 0.1 米容差的 4 米 Point 为零，验证库长窗口覆盖明显较低，采样敏感性小样本缺少阳性，均在报告中保留。

[最终报告](../impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/request_0002/FINDINGS.md) · [264 格主表](../impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/request_0002/analysis/local_overlap_summary.csv) · [完成验收](../impls/exp/baseline/giant_stitch_multiscale_trajectory_audit/requests/request_0002/completion_audit.json)。33 项相关测试通过，未新增维护代码文件。旧联合 goal 保持暂停。


## 训练环境尺度补漏（2026-12-03，仅代码与静态验收）

用户要求先修复 Giant 写死问题，并明确禁止启动实验。新版训练支持顶层 `maze_scales=['medium','large']`，通过同一 `baseline-study` 入口生成目标环境、数据路径、任务、共享 seed 实验组和恢复/审计身份。只读 `preview` 不登记、不启动；原生训练器仍复用 `baseline_trainer.py`。跨尺度配方继承需显式 `allow_recipe_transfer`，实际目标数据和模型环境分别核验，不能把 Giant 权重当成 Medium/Large。

静态示例核验了 30 个组合、90 条命令以及 12 份真实输入；这些 seed 仅是接口检查，不是实际训练安排。6 个已登记 Giant 组编号、12 个已有百万步模型的完成回执与元数据保持一致。20 项相关软件测试通过，包含临时合成数据上的跨尺度隔离、分批 seed 归组和错误地图恢复拒绝。证据在原整改根 `maze_scope_audit/`。没有启动任何训练或评估实验，也未进行新的真实 GPU 预检；下一轮的配方、seed 和真实预检需要按正式计划执行。


用户进一步明确：下一轮是 GPU1 上的真实基线训练，Medium/Large/Giant 是并列任务，不能以 CPU 统计或静态预览代替。代码已继续去掉“必须依赖完成父运行”的条件：新配置用 `recipe_plan` 指向共享配方快照，按身体／算法保留原数值；目标尺度独立声明，不需要 Giant 权重或完成回执。旧 `training_parent` / `allow_recipe_transfer` 仅作兼容通道。

独立路径在禁止读取训练运行目录、禁止启动进程的检查中生成了三尺度 45 组、135 条示例命令；六个已登记 Giant 组身份仍相同。21 项软件测试通过。示例 seed 仍不构成正式训练安排，本轮没有启动训练或评估；后续 GPU1 训练需按获准计划完成真实预检。新增的是共享配方配置，不是一次性训练脚本。

2026-12-04 按用户要求发布上述训练入口与共享配方。发布前在 `ogpc`（Python 3.11.15）环境重跑 21 项相关软件测试，均通过，依赖版本与共享配方一致。不同路径和设备编号的只读迁移检查已通过；本轮未启动训练或评估。另一台机器应先同步本版本，再改路径、设备配置并执行当地真实预检。


## 九方法训练入口补齐（2026-12-04，仅软件验收）

用户指出 QRL/CoGHP/OTA/MQE 未完整接入共享训练。现补齐共享配方中的 12 个身体／算法条目，原 15 个条目内容保持不变；MQE 已连接现有专用采样器。可训练算法、配置校验及实际类核验由 agents/BASELINES 同一清单驱动，数据类通过 data/SAMPLERS 加载，配置文件定位到维护中的算法模块。新增方法不再另写启动脚本或另改一份方法白名单。

软件检查覆盖九方法三身体三尺度三示例 seed 的 81 组／243 条命令，MQE 批次标签和随机流恢复、缺采样器拒绝、临时新方法登记，以及原算法和采样器数值源码保持性。原六个 Giant 组身份未变。证据在原整改根 baseline_registry_audit/。本轮未启动训练、更新模型或进行模拟器评估；真实 GPU 数值预检仍待获准执行。


## Medium／Large Stitch 五方法训练启动（2026-12-04）

用户授权本机 GPU1 继续训练 GCBC、GCIQL、GCIVL、HIQL、CRL，Point／Ant／Humanoid，Medium／Large，seed 0／1／2，共 90 项百万步任务。配置为 `configs/baseline_training/medium_large_stitch_baselines.json`，协议为 `docs/plans/12-04/medium_large_stitch_baselines.md`。研究根 `impls/exp/baseline/medium_large_stitch_baselines`，正式清单在 `requests/request_0000`，三个 seed 仍写入共享 `experiment_groups` 的同组子目录。GPU1 双进程，原配方的周期验证和保存节点保留。

启动时预检发现 ml_collections 要求配置文件先于 `--agent.*` 参数，而维护版命令替换后顺序相反；已在原 `_command` 内修复并补回归检查，24 项相关测试通过。原失败预检与源码保留在 `preflight/requests/request_0000`，正式训练未越过门禁。修复后的预检在 `preflight_retry_001/preflight`，本次记录时 GPU1 已观察到两个实际训练 PID，首批 GCBC/GCIQL/GCIVL 短训通过。

后台调度 PID 3821082 已排定预检、正式训练、完成报告三个顺序阶段，任一阶段失败即停止后续阶段。启动时仍在预检，不能把已登记的 90 项写成正式完成或正在百万步训练。实时阶段看研究根 `launcher_status.json`，日志看 `launch.log`；启动核验与修复说明见 `startup_audit.json`。本次没有新增长期运行脚本。

## Giant-Stitch 局部距离对照（2026-12-07）

研究分支的交接记录称，另一台 labserver 上的 `local-metric-study` 完成了 Point、Ant、Humanoid 各九个 seed 0 actor 的共享题库评估。入口、配置和模块见 [源码索引](OGPC_SOURCES.md#giant-stitch-局部距离对照)。DDL 和 QRL／IQE 每机体各训练 50,000 次更新。汇总从保存的物理 XY 轨迹独立复算了 331,776 个首次到达结果。完整四容差和保留量分析在运行根的 `FINDINGS.md`、`analysis/` 和逐 actor 账本中。

本机将按合并后的同一科学配置独立执行，远端既有成绩不计入本机完成数。


### 本机合并与启动（2026-12-07）

已将 `research/local-metric-giant-stitch`（f239727）合入 main，保留本地 Medium/Large 配置及修复；合并提交 dbbb5c5，本机输入兼容提交 4afc3b6。读取 GCRL 下 `metric.md` 和 `local-metric-ddl-qrl.md`，按分支原科学配置独立运行，不复用 labserver 成绩。`--inputs` 增加直接接受签名权重清单的能力，数学实现与预算不变。29 项相关测试通过，27 份 actor 和六份数据哈希核验通过。

本机运行根为 `impls/exp/baseline/giant_stitch_local_metric/requests/request_0000`。三身体各八条状态恢复 smoke 已通过，记录时进入 Ant 的独立 400 查询 pilot。GPU0 单进程、CPU8–15，调度 PID 1764696；随后自动完成其余 pilot、题库冻结、六个 50,000 步模型、27 actor 评价与报告。实时状态看 `launcher_status.json`，不能把本段启动记录当最终完成状态。所有阶段使用 4afc3b6 冻结源码；输入文档副本和哈希、阶段命令、逐步轨迹、恢复及失败证据保留在该请求。

GPU0 首次入场被旧 512 MiB 空闲占用阈值拒绝，未启动计算；已核实占用来自桌面图形进程，重启使用“无计算客户端且空闲至少 8,000 MiB”的检查及既有 GPU 锁。GPU1 原 Medium/Large 队列保留原进程与冻结源码，启动核对时为 88/90 完成、两个 Humanoid Large CRL 正在运行。新实验不会改写这些产物。
