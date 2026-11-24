# 重现这轮 checkpoint 诊断

本文件对应 `diagnostics_20261115_giant_checkpoint`。主结论见 `REPORT.md`，逐假设状态见 `analysis/hypothesis_ledger.json`。所有实验都是已训参数的推理与模拟器诊断，没有优化器更新。下列重跑命令会重新执行实验，应选择新的输出目录；本轮交付时没有启动重跑。

## 输入、运行环境与正式协议

代码目录：`/home/eai/Research/Navigation/baselines`。

本轮输出：`/data/qijunrong/06-RL/offline-rl/exp/baseline/diagnostics_20261115_giant_checkpoint`。

只读 baseline campaign：

- `/data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_v1_20261030_s012`
- `/data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_mqe_v1_20261110_s012`

每个模型使用自身 campaign 的冻结算法/环境源码与 `params_1000000.pkl`，不导入当前 CoGHP 开发源码。完整路径、checkpoint/flags 哈希、源码清单、原 runtime 和数据身份都在 `inventory.json`；checkpoint 需与原 sidecar 的 SHA256 一致。原任务回合来自对应 artifacts 的 `eval_episodes.csv`，只比较 step=1000000。

Python：`/home/eai/Tools/miniforge3/envs/brain_nav/bin/python`，3.11.15。本轮 JAX/JAXlib 0.10.2、Flax 0.12.7、Optax 0.2.8、NumPy 2.4.6、MuJoCo 3.10.0、Gymnasium 1.3.0。全部包版本在 inventory 的 `source_verification.*.runtime.pip_freeze`。图表使用 Matplotlib 3.11.0 和系统 Noto Sans CJK SC 字体。

模型在 GPU 上训练，**原正式评测 `eval_on_cpu=1`**。本轮原策略复现及闭环干预全部用 `_cpu` phase，policy temperature=0，保留原回合 seeds、目标、初始状态及时间预算。Ant/Point 为1000步，Humanoid为4000步，每模型5任务×50回合。screen/point_field/goal_alias_scores 的 critic 批量查询使用 GPU；point_field 的原 actor 动作仍按 CPU 查询。

所有数据已经位于 `/data/qijunrong/06-RL/offline-rl/data/raw_ogbench`。诊断加载各环境的 giant validation 数据并核验身份；不下载或改写数据。跨机器重跑需要复制原 campaign、冻结源码、checkpoint、配置、原 CSV 和数据，并在新配置/清单中显式更新路径；仅复制报告不包含这些大文件。

## 重跑完整分析

在代码目录使用原 Python 环境。`AUDIT_RUN` 必须是不存在的新路径；runner 拒绝覆盖现有结果与 scheduler。CPU阶段默认6个亲和性隔离的进程，GPU阶段固定每卡最多2个，启动前检查剩余显存；关闭 JAX 预分配。CPU runner 也会调用 `nvidia-smi` 记录硬件，故需有驱动访问权限。

```bash
cd /home/eai/Research/Navigation/baselines
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/eai/Research/Navigation/baselines
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MUJOCO_GL=egl
AUDIT_PY=/home/eai/Tools/miniforge3/envs/brain_nav/bin/python
AUDIT_RUN=/data/qijunrong/06-RL/offline-rl/exp/baseline/diagnostics_giant_reproduction_YYYYMMDD_unique

"$AUDIT_PY" -m diagnostics.cli inventory --config configs/giant_checkpoint_audit.json --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.study --campaign "$AUDIT_RUN" --source-name reproduction_source --cpu-workers 6

"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase point_field --source-name reproduction_source
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase point_counterfactual_cpu --source-name reproduction_source --cpu-workers 4
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase action_gain2_cpu --source-name reproduction_source --cpu-workers 4
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase local_witness_cpu --source-name reproduction_source --cpu-workers 6

"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase oracle_route_cpu --tag oracle_near_cpu --env-prefix pointmaze --oracle-lookahead 2 --source-name reproduction_source --cpu-workers 6
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase point_counterfactual_cpu --tag point_counterfactual_long_cpu --counterfactual-prefix 100 --source-name reproduction_source --cpu-workers 4
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase oracle_route_cpu --tag oracle_matched_scale_cpu --env-prefix pointmaze --oracle-lookahead 4 --source-name reproduction_source --cpu-workers 6
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase local_scale_cpu --source-name reproduction_source --cpu-workers 6
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase goal_alias_scores --source-name reproduction_source

JAX_PLATFORMS=cpu "$AUDIT_PY" -m diagnostics.report --campaign "$AUDIT_RUN"
JAX_PLATFORMS=cpu "$AUDIT_PY" -m diagnostics.verify --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m unittest discover -s tests
```

study 的默认顺序是 screen → native_cpu → goal_alias_cpu → oracle_route_cpu。后续步骤必须在依赖的原回合/局部见证完成后运行。报告是该固定矩阵的汇总器：未完成全部13阶段时会明确报缺少数据，不生成部分结果冒充完整报告。`REPRODUCE.md`、`RESEARCH_DIRECTION.md` 为随代码交付的人工说明；在新输出中可复制这两个文件以补全报告相对链接。新 campaign 不会有本次初期 GPU 协议更正文件，相关历史说明只适用于本次交付。

每个 worker 的 `identity.json` 保存实际参数、设备、模型身份和诊断源码哈希；`*_scheduler.json` 保存实际命令、PID身份、起止时间与并发槽位。若某阶段失败，应保留其输出，在新的 campaign 中重新运行；不自动删旧结果或覆盖重试。

## 本轮阶段及冻结代码

重跑以上流程使用最终整理代码。要逐字核对历史实现，应按下表检查对应的只读源码快照及 `*_manifest.json`；worker identity 的源码哈希已与这些快照匹配。最终代码仅在报告/验证工具、入口默认CPU协议、local_scale的解释文字和指标名称上有后续整理，旧输出和历史快照保留。

| 阶段目录 | 模型数 | 历史快照 | 目的 |
|---|---:|---|---|
| screen | 33 | analysis_source | 硬不变量、粗排序、goal分量、单步重放、动作标量一致性 |
| native_cpu | 33 | cpu_analysis_source | 原正式逐回合复现 |
| goal_alias_cpu | 18 | cpu_analysis_source | 仅改变Ant/Humanoid目标非XY分量 |
| oracle_route_cpu | 33 | cpu_analysis_source | 地图格心路线指令 |
| point_field | 6 | point_field_source | QRL/MQE一步动作排序、真实后继与学习V |
| point_counterfactual_cpu | 6 | point_intervention_source | 25步前缀干预后恢复原策略 |
| action_gain2_cpu | 6 | point_intervention_source | 完整任务动作倍速对照 |
| local_witness_cpu | 33 | local_witness_source | 真实动作生成并复验局部可达目标 |
| oracle_near_cpu | 15 | adaptive_validation_source | Point连续路线2m前视 |
| point_counterfactual_long_cpu | 6 | adaptive_validation_source | 同一案例100步前缀干预 |
| oracle_matched_scale_cpu | 15 | adaptive_validation_source | Point连续路线4m前视 |
| local_scale_cpu | 15 | local_scale_source | Point径向目标尺度及可达见证 |
| goal_alias_scores | 18 | goal_alias_scoring_source | 现有value选择已执行的双分支 |

`final_analysis_source` 保存交付版代码及本说明，用于重建报告、复核与后续重跑。原始模型的 `source` 与本表的诊断代码快照是两类不同来源，均记录哈希。

## 选择规则、计数和解释

- 静态探针：每模型1024组，probe seed=173321，32个raw replay查询。硬准度量检查与环境距离准确性分开。粗排序只比较BFS差距至少4格的真实状态。
- Point field：QRL/MQE各3seed，每模型2560个真实状态—任务goal查询；26个候选包括原actor动作、零动作、16个方向与8个轴/角动作。真实模拟器后继仍由**学习V**打分。
- 反事实：每task按episode顺序取前2个原失败、前1个原成功；从最早满足50步低位移窗口的停滞位置介入，扫描至500步，否则在100步。具体判据和每个选中时刻见 `point_counterfactual*/JOB/interventions/protocol.json` 与冻结源码。原prefix用相同actor随机流精确重放，然后干预25或100步，再恢复原策略，总预算不增加。
- 共有62个选定案例：35个失败（QRL14、MQE21）和27个成功控制。8条件×2种前缀=992条continuation。随机扰动3次，匹配动作界和持续步数，未匹配净位移；不能声称完全排除了无模型逃逸。
- Local witness：每环境25/50步各24个验证集起点，seed=173324；目标由当前模拟器执行数据动作生成，并重新初始化重放确认。模型间使用共同样本，计数1584次见证检查，不能当作1584个独立任务。
- Local scale：沿25步见证端点方向取半径1/2/3/4/5/7m；参考控制实际到达才纳入，不使用被测策略结果筛选。控制预算为参考到达步数×4，限8–160步。参考控制可能沿障碍滑动；并非严格直线或最短路证书。
- 前视4m由25步见证位移中位数约3.81m启发，在4m结果出来前确定；这属于探索性适应设计，不是独立测试集上的预注册最优参数。
- Value双分支选择只复用原/alias两条CPU执行结果。初始value高者获选，容差 `1e-5*(1+max(abs(V0),abs(V1)))` 内保留原分支。事后双分支oracle使用真实结局；不能部署。当前V并不保证是这条执行分支的on-policy价值。
- 全任务格式30000回合 = (33+18+33+6+15+15)×250；992条反事实、局部实验和静态查询另计。3个训练seed是统计重复层级，不能用大量episode替代训练重复。

## 协议更正和保留的限制

初期26个GPU native模型结果保存在 `native/`；它们是后端敏感性对照，不进入正式报告的CPU配对统计。`study_status.json` 的中断是主动停止误用的后端，最终完成状态应看CPU及后续各scheduler；详见 `protocol_correction.json`。初期批量vmap也曾改变动作数值，正式诊断改为传入动态agent的 `jax.lax.map` 保留标量算子形状，screen逐模型核验动作完全一致。

原Ant数据单步重放仍有小偏差，起因未完全隔离；不能据此断言原数据错位。Humanoid观测为69维派生特征，恢复物理状态使用数据qpos/qvel。局部可达目标在当前模拟器重新生成，从而不把历史原端点误当必达真值。

旧local_scale结果中的 `wrong_initial_direction` 只表示动作对目标径向的投影小于0，不能证明动作非最优。最终代码将名称改为 `away_initial_direction`；历史数据未改写，主报告使用的到达率不受影响。

独立验证重新读取原CSV、checkpoint/flags/源码/验证集哈希、全任务轨迹、反事实原策略控制及阶段覆盖。30000条完整轨迹以float32保存，成功边界检查采用1e-5的舍入带；本轮有2个终点落在该带内，其原环境success flag和原CSV复现保留。验证通过只确认实验记录及来源自洽，不证明研究假设或新方法优越。
