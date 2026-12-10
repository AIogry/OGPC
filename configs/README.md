# OGPC 实验配置与运行

日常工作在仓库的 `main` 分支进行，入口为 `python scripts/ogpc.py study <类型> <操作>`。在本机先运行 `conda activate ogpc`，使用项目的 Python 3.11.15 数值环境。历史运行记录中的 `brain_nav` 是这些运行实际使用的环境。

## iqe_training

该类别包括 IQE 初次训练、训练方式改进及训练版本的配对评估。[Giant-Stitch 配置](iqe_training/giant_stitch_rollout.json)用各机体的 train 训练 IQE，从对应 val 构建局部题库。每个区域运行 10 个起点与 10 个目标的全组合，每条 rollout 至多 256 个控制步，从同一条轨迹计算 0.2 米与 0.5 米首次到达时间。GCBC、GCIQL、GCIVL 使用 seed 0 的百万步冻结权重。IQE 用官方 Ant Giant 配方，总预算为 100 万次更新，保存 10 万、25 万、50 万、75 万及 100 万次更新的 checkpoint。

### 在另一台 Linux 机器复跑

首先获取本次 OGPC 提交并在独立检出中运行。设置本机绝对路径即可使用同一配置。以下命令从 OGPC 的冻结检出根运行，先激活本机的 `ogpc` 环境。

官方训练模块的导入另外需要 OmegaConf、FileLock、TensorBoard、PyTorch／torchvision、FastAPI 和 Uvicorn。可在本机实验环境补齐，例如使用 `python -m pip install 'omegaconf==2.3.0' filelock tensorboard fastapi uvicorn`。需要 PyTorch 时可用 `python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu`，IQE 更新由 OGPC 的 JAX CUDA 环境执行。

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ubisoft/ubisoft-laforge-aqm.git "$AQM_SRC"
git -C "$AQM_SRC" sparse-checkout set python experiments/1_run/linux/aqm
git -C "$AQM_SRC" fetch --depth 1 origin d59948541b4ed438903711250ec9dd5685b9329d
git -C "$AQM_SRC" checkout --detach d59948541b4ed438903711250ec9dd5685b9329d

export MUJOCO_GL=egl
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/ogpc.py iqe_training check
python scripts/ogpc.py iqe_training smoke --body point \
  --aqm-source "$AQM_SRC" --datasets "$OGBENCH_DATASET_DIR" \
  --inputs "$ACTOR_INPUTS" --root "$IQE_RUN"
for body in point ant humanoid; do
  python scripts/ogpc.py iqe_training run --body "$body" \
    --aqm-source "$AQM_SRC" --datasets "$OGBENCH_DATASET_DIR" \
    --inputs "$ACTOR_INPUTS" --root "$IQE_RUN" || exit $?
done
python scripts/ogpc.py iqe_training report --root "$IQE_RUN"
```

`AQM_SRC` 是官方源码独立检出的绝对路径，`OGBENCH_DATASET_DIR` 指向六份 Giant-Stitch train／val NPZ，`IQE_RUN` 是本机实验目录。 `ACTOR_INPUTS` 接受已有的 OGPC 历史备份根，或带有 `selected` 列表的冻结策略清单 JSON。清单沿用 `local-metric-study` 的格式。跨机器时将各项 `artifacts` 指到本机对应的 `flags.json` 与 `params_1000000.pkl` 目录，并保留清单中的内容摘要和数据身份。

三个机体也可分配各自 GPU，分别执行 `run --body`，随后从同一 `IQE_RUN` 汇总。中断后可用同一条命令从该机体最后一个完整存档续跑。每个策略目录含逐查询分数、首次到达控制步数、停止原因、原始轨迹以及 `comparison.json`。根目录汇总写入 `FINDINGS.md`。

## 目录与选择规则

| 目录 | 用途 |
|---|---|
| `baseline_training/` | 为建图实验训练或补齐冻结策略 |
| `graph_evaluation/` | 图评估和可显式选择的历史建图对照，包括两份 EXACT_G4 原协议 |
| `trajectory_audit/`、`local_metric/`、`subtrajectory_clustering/` | 轨迹审计、距离评估、子轨迹聚类 |
| `handoff/`、`local_policy_range/` | 图上的策略接续与局部控制评估 |
| `recipes/` | 跨实验复用的训练配方 |
| `legacy/` | 按功能归档的早期非建图实验 |

`study train` 和 `study graph-eval` 的 `preview`、`prepare`、`preflight` 通过 `--config` 显式选择协议。带历史协议的短测先 `prepare`，随后用 `execute --phase preflight`。 `execute`、`status` 和 `report` 通过 `--root` 读取已登记配置。已有请求按原配置和已登记的冻结源码运行，worker 使用冻结版本提供的命令格式。

## 当前配置

| 配置 | 用途 |
|---|---|
| [giant_stitch_hiql_crl.json](baseline_training/giant_stitch_hiql_crl.json) | HIQL／CRL 三身体 seed 1、2 的百万步补训，物理 GPU1 双进程 |
| [medium_large_stitch_baselines.json](baseline_training/medium_large_stitch_baselines.json) | 五方法、三身体、Medium／Large Stitch、seed 0／1／2，共 90 项百万步训练，物理 GPU1 双进程 |
| [graph_evaluation.json](graph_evaluation/graph_evaluation.json) | 配置贯通的工程验收示例，五方法、三身体、少量回合和短时限 |

这些配置使用 `schema_version: 2`。其他日期实验的配置保留各自历史协议，已有运行按其冻结版本复核。

## 训练

以下命令会执行真实预检或训练，应先核对配置中的输入、设备和输出位置。

```bash
python scripts/ogpc.py study train preflight --config configs/baseline_training/giant_stitch_hiql_crl.json
python scripts/ogpc.py study train prepare --config configs/baseline_training/giant_stitch_hiql_crl.json --seeds 1 2
python scripts/ogpc.py study train execute --root impls/exp/baseline/giant_stitch_hiql_crl --phase train
python scripts/ogpc.py study train status --root impls/exp/baseline/giant_stitch_hiql_crl
python scripts/ogpc.py study train report --root impls/exp/baseline/giant_stitch_hiql_crl
```

`preflight` 验证输入、分批 seed、同卡进程数、保存、停止恢复和原训练实现的一致性。正式训练使用验收回执指向的源码副本。每次执行保留完整命令、运行库、设备和源码证据。

全部任务完成后，`report` 还会直接读回签名 checkpoint，核对参数、优化器计数、随机流、数据哈希、原生完成回执及实际执行的冻结源码，保存 `analysis/completion_audit.json`。复用的模型按其原执行记录检查。

新训练的共享配方由 `recipe_plan` 指定，旧运行仍可用 `training_parent` 追溯历史模板；两者互斥。`training_overrides` 可明确指定更新预算、保存及评估周期，`agent_overrides` 可覆盖模板中已有的算法参数。未知字段、错误类型和不合法的预算会在启动任务前报错。数据、模板和实际保存的参数会再次核对。

## 图评估

```bash
python scripts/ogpc.py study graph-eval prepare --config configs/graph_evaluation/graph_evaluation.json
python scripts/ogpc.py study graph-eval execute --root impls/exp/baseline/configured_graph_evaluation --phase preflight
python scripts/ogpc.py study graph-eval execute --root impls/exp/baseline/configured_graph_evaluation
python scripts/ogpc.py study graph-eval report --root impls/exp/baseline/configured_graph_evaluation
```

`methods`、`bodies`、`seeds` 定义权重清单。`conditions` 定义每个控制条件，`primary_comparison` 按“左条件减右条件”指定主要比较。图条件使用 `controller: exact_graph`，并明确填写 `graph_bin_m`、`lookahead_m` 和 `attach_limit_m`。直达条件使用 `controller: native`。

`weight_inventories` 指定现有权重清单，`checkpoint_step` 指定实际加载步数。`episodes_per_task`、`episode_start`、`task_seed` 和 `max_steps` 决定任务及预算。图评估使用 CPU，成功判定沿用官方环境，时限可设置到官方上限以内。统计使用 `bootstrap_seed` 和 `bootstrap_replicates`。

图缓存依据身体、训练文件内容、网格规则和构图实现标识。同一张图可以用于多个路标距离。每个回合记录实际控制参数、图和权重身份。报告从物理轨迹复算成功，并按实际状态逐步重新查询图，核对执行时的路标。

## 分批补 seed 与结果位置

一份科学配置对应一个稳定实验组。训练 seed 清单单独登记，补 seed 时程序会找到原来的组。`groups_root` 默认为 `impls/exp/baseline/experiment_groups`。

```text
<groups_root>/<身体>_<方法>_<配置编号>/
├── config.json
├── tasks.json
├── seed_000/
│   ├── result.json
│   └── attempt_000/
├── seed_001/
├── seed_002/
├── status.json
└── FINDINGS.md
```

原 seed 0 可以通过已验证的来源记录接入。`reference.json` 指向原产物，已有 checkpoint 保持可追溯。每次提交的配置、任务清单和日志保存在 `run_root/requests/request_XXXX`，任务引用对应实验组。`run_root/FINDINGS.md` 是各实验组的共同入口，`active_request.json` 标明最近成功登记的提交。登记失败会保留目录、状态和原因，下一次登记使用新的请求编号。

补 seed 时使用相同配置和 `groups_root`，通过 `prepare --seeds ...` 指定本次要运行的 seed。同一组的科学配置有内容标识，改变数据、训练配方、控制条件等设置会登记相应的新组。报告与进程数量等执行设置分别记录。

| `mode` | 行为 |
|---|---|
| `resume` | 核验已完成结果，有有效断点时接续，缺少产物时执行对应任务 |
| `reuse` | 只接受已经通过核验的完成产物，缺失或损坏时明确报错 |
| `fresh` | 新提交在相同 seed 目录下建立新的 attempt，保留旧尝试 |

重复执行同一个已完成提交会核验并返回结果。明确重跑时，先用 `prepare --mode fresh` 创建新提交。中途停止的工程验收可使用 `stop_after_step`，总训练预算仍由 `train_steps` 指定。

## CPU 轨迹关系统计

[giant_stitch_trajectory_audit.json](trajectory_audit/giant_stitch_trajectory_audit.json) 使用版本二 `trajectory_audit` 类型，经已有的 `segment-recurrence` 入口执行。它读取原始轨迹，不需要方法清单、策略训练 seed 或 GPU。

```bash
python scripts/ogpc.py segment-recurrence register --config configs/trajectory_audit/giant_stitch_trajectory_audit.json
python scripts/ogpc.py segment-recurrence prepare --root impls/exp/baseline/giant_stitch_multiscale_trajectory_audit
python scripts/ogpc.py segment-recurrence preflight --root impls/exp/baseline/giant_stitch_multiscale_trajectory_audit
python scripts/ogpc.py segment-recurrence execute --root impls/exp/baseline/giant_stitch_multiscale_trajectory_audit
python scripts/ogpc.py segment-recurrence report --root impls/exp/baseline/giant_stitch_multiscale_trajectory_audit
```

首次登记后按同一请求接续。`cpu_workers` 限制文件任务并发，`cpu_cores` 指定允许使用的核，库内线程另由 `threads_per_worker` 限制。队列先完成 Point train；各身体的 val 依赖本身体 train 的速度分层。共有配置、数据及数值实现确定组目录，已完成文件在校验后复用。

正式计算绑定接纳的预检源码。调度器调整可以单独记录为编排文件替换，所有数值依赖哈希仍须与预检相等。后续预检不会覆盖已接纳的正式来源。报告使用保存的账本独立复算，并将原始签名结果与带关联键的 CSV、图和 Markdown 导出分别保留。

完整命令会进行真实 CPU 计算。当前协议要求 train 用于速度标定，半径清单须包含记录移除分析所用的 0.5 米档，浮点边界容差固定为协议规定的 1e-9 米。

## 来源与复核

登记后的配置、任务和输入身份固定保存。运行进程使用独立源码副本。恢复会核对产物哈希、算法、数据、seed、步数和必要的优化器／随机流状态。观察训练时结合状态页、真实进程和日志，周期评估阶段的 GPU 利用率可以降低。

完整研究安排见[项目交接](../docs/PROJECT_HANDOFF.md)，源码职责见[源码说明](../docs/OGPC_SOURCES.md)，本次验收要求见[第一次项目整改方案](../docs/project-management/第一次项目整改_2026-12-02.md)。

轨迹审计的统计 01 补充：当前 `giant_stitch_trajectory_audit.json` 选择 `statistics: [1]`、`local_pair_rule: "length_ratio"`、`local_length_ratio: 1.2`、`local_windows_m: [1,2,3,4]`。窗口长度与 `radius_cm` 距离容差独立。较长实际路径不超过较短的 1.2 倍，取消方向差及累计转角限制；同一有向截面和轴向非递减条件不变。原 request_0000 保留原九项配置；新提交进入同一研究根的新 request。原九项配置可用 `statistics: [1,2,3,4,5,6,7,8,9]`、`local_pair_rule: "straight"`、`local_windows_m: [1]`。

补充报告的主覆盖率仍以全部记录路径长度为分母；`eligible_windows.csv` 另列有完整轴向窗口的候选范围，主表中的 `coverage_fraction_of_eligible` 是该候选范围内的匹配覆盖比例。这是解释分母的诊断，不改变距离或长度匹配规则。

统计 01 可用可选的 `reuse_request` 指向同一研究根内的明确旧请求目录。只有输入、地图、科学参数、匹配实现、独立复算循环和产物哈希均一致时，才引用已完成文件，并在新组登记来源及特征缓存只读链接；未完成或设置不同的文件按新请求计算。不能用研究根的活动指针代替明确请求目录。


## Stitch 基线训练的地图尺度

版本二 `study train` 训练通过 `maze_scales` 选择 `medium`、`large`、`giant`。新共享配方入口必须显式填写尺度；只有旧 `training_parent` 配置保留省略时的 Giant 默认值，用于兼容旧身份。环境全名由身体、尺度和 Stitch 数据域生成，参与数据路径、模型身份、任务键、恢复校验和报告；不能只替换输入文件名。

在已有完整训练配置中可使用以下片段（seed 数量和正式预算另由研究计划确定）：

```json
{
  "recipe_plan": "configs/recipes/stitch_baselines.json",
  "bodies": ["point", "ant", "humanoid"],
  "methods": ["gcbc", "gcivl", "gciql", "hiql", "crl"],
  "maze_scales": ["medium", "large"],
  "physical_gpus": [1],
  "processes_per_gpu": 2
}
```

这对应每个 seed 30 个任务。Medium/Large 有独立实验组；同一环境和配方分次增加 seed 仍进入同组。新组目录为 `身体_尺度_方法_配置编号/seed_XXX/`；旧 Giant 组保留原路径和编号。

推荐新训练使用 `recipe_plan: "configs/recipes/stitch_baselines.json"`，不填写 `training_parent`。共享配方按身体／算法组织，Medium、Large、Giant 并列选择，不需要 `allow_recipe_transfer`，也不要求先完成任何 Giant 训练。快照保存已有审定配方的相同数值、软件版本和来源；执行时不访问原训练目录、完成回执或模型。环境在配方中是尺度占位符，实际数据及目标环境由本轮配置绑定。`training_overrides` / `agent_overrides` 用于明确覆盖配方参数。

`training_parent` 只保留为旧运行的兼容来源；仅在使用这种历史来源跨尺度取配方时，才需显式 `allow_recipe_transfer=true`。该旧兼容限制不是新训练的默认路径。已有权重始终不能跨地图改名复用。配方源哈希在预检各阶段和正式训练间核对，不能用不同版本的配方共用一份预检回执。

只读检查使用：

```bash
python scripts/ogpc.py study train preview --config 配置文件.json
```

`preview` 展示完整任务、数据路径、原配方环境、实际目标环境、命令和设备设置，不创建实验组，不启动训练或模拟器。`prepare` 会登记，`preflight` 会进行真实短训，因此两者不等同于只读预览。新地图正式训练必须取得覆盖其方法、数据及尺度的真实预检回执，旧 Giant 回执不能代替。

2026-12-03 的修复仅执行静态预览、只读输入核验和软件测试：90 条示例命令无碰撞，12 个 Medium/Large 输入文件完整，6 个旧 Giant 组编号和 12 个百万步模型元数据保持一致。三个示例 seed 仅用于接口验收，不代表下一轮实际训练分配。证据见 `impls/exp/baseline/project_management_rectification_01_20261202/maze_scope_audit/`。

独立配方入口已做三尺度并列的只读验收：45 个组合、135 条示例命令，在禁止读取任何训练运行目录并禁止启动子进程的测试下通过；六个既有 Giant 组身份不变。当前用户要求是 GPU1 的新基线训练，CPU 只读检查只用于代码验收，不是对训练请求的替代。本轮仍按“先修复、不启动实验”执行。


## 在另一台机器新开训练

同步包含共享配方的完整代码版本（含 `vendor/teachers`），准备兼容的 Python、CUDA 与配方记录的依赖版本。新实验选择 `recipe_plan`，不需要复制本机旧训练目录。修改配置中的 `raw_directory`、`run_root`、`groups_root`、`design`、GPU 编号和 CPU 配额；真实预检回执应在新机器生成。先用 `study train preview` 检查目标环境和命令，再按批准的计划登记、预检、训练。

代码已通过迁移到不同目录（含空格）、改数据/输出路径及 GPU 编号的只读预览检查。这不等于已在另一台机器完成 GPU 数值训练验证。将旧运行整体搬迁后直接续训另需处理绝对路径和来源记录，不能只改新配置路径。


## 九种基线与后续扩展

共享配方现覆盖 GCBC、GCIQL、GCIVL、HIQL、CRL、QRL、CoGHP、OTA、MQE 的三种身体，共 27 份身体／算法配方。上面的五方法配置只是选择示例；新增四种同样使用 `study train preview/prepare/preflight/execute/report`，不需要独立启动脚本。

训练方法由 `impls/agents/__init__.py` 的 `BASELINES` 统一登记算法模块、类和所需采样器，配置允许值、命令绑定、实际加载和完成审计都从这里读取。采样器由 `impls/data/__init__.py` 的 `SAMPLERS` 登记并按需加载：GCBC/GCIQL/GCIVL/CRL/QRL 使用 GCDataset，HIQL 使用 HGCDataset，CoGHP 使用 MultiHGCDataset，OTA 使用 OTAHGCDataset，MQE 使用 MQEGCDataset。统一入口保留各方法自己的采样规则，MQE 的多步目标及偏移标签不由通用采样器替代。

新增 baseline 的接入步骤：

1. 在 `impls/agents` 实现或适配算法，模块导出 `get_config`，Agent 满足 `create/update/total_loss/sample_actions` 及 `rng/network/config` 的训练状态约定。若算法不符合当前更新或保存接口，先实现适配并验证，不能仅登记名字就宣称支持。
2. 在 `BASELINES` 中登记模块、类、采样器。配置白名单和训练器不再另外维护算法清单。配置文件从维护中的算法模块读取，不要求把新算法再复制到 vendor 中。
3. 有新采样方式时，在 `impls/data` 实现并登记到 `SAMPLERS`，提供可恢复随机状态及所需 batch 字段；已有采样器可直接引用。
4. 为支持的身体提供经核验的共享配方、软件来源和输入维度；缺少配方的身体会在预览/登记时拒绝，不自动填占位配方。当前九方法三身体的完整配方覆盖由测试固定验收。
5. 运行 `tests.runtime.test_experiment_groups` 等接口检查，再在获准实验后完成 GPU 数值、来源对照和完整状态接续预检。新增上游实现也须补来源与兼容性证据，不能绕过统一审计。

2026-12-04 软件验收覆盖 81 组／243 条示例命令、全部算法与采样器接口、MQE 所需标签及采样随机流恢复，并用临时新增登记项检查配置是否自动识别新方法。没有执行参数更新、训练或模拟器评估。示例 seed 不构成实际训练安排。
