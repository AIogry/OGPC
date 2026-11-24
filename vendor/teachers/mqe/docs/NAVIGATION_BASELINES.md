# Navigation baseline campaign

本目录在官方 OGBench reference implementations 上接入 OTA 与 CoGHP。
正式 study 为 configs/navigation_baselines_v1.json，共 216 runs：
8 methods × 9 navigation datasets × seeds 0,1,2。

## 固定协议

- 方法：GCBC、GCIVL、GCIQL、QRL、CRL、HIQL、OTA（base recipe）、CoGHP。
- 环境：pointmaze、antmaze、humanoidmaze 各 medium/large/giant，全部使用 navigate-v0。
- 训练：每次 1,000,000 updates；保留方法自身默认 batch size 和逐环境超参数。
- 评测：每 100,000 updates、全部五个任务、每任务 50 episodes、temperature=0、无额外动作噪声、CPU evaluation。Step 1 的评测仅用于初始诊断。
- Checkpoint：800,000、900,000、1,000,000；包含 optimizer、target networks、policy RNG、train/validation sampler RNG。
- 评分：每个 seed 内平均 800k/900k/1M 的 overall success，再对三个独立训练 seed 计算 mean 和 sample SD。缺失 seed 时不报告完整组统计。
- 硬件：仅 physical GPU 0，两个并发训练进程；关闭 JAX 显存预分配。
- 不自动混入旧 campaign 或文献中的 published scores。

## 源码与算法保真

- 原始六方法：seohongpark/ogbench 1d4140997f60c52c6fb0702ec100dc988b18c548。
- OTA：ota-v/ota-v 38bc596c7bff21e4d2dbf05f2f197f03622ab544。
- CoGHP：wlsdn9350/CoGHP 8f362e9f86bf97fdbc9ce36d1b7b73b024e18b36。
- 上游对照代码、许可证和哈希在 tests/reference/；每个配置的 recipe_provenance 保存原始命令和出处。
- 环境刻意固定为当前 CoGHP 研究仓库使用的 vendored OGBench，以便后续新算法对比。provenance/environment_source.json 保存逐文件哈希和来源；环境没有从正在变化的研究目录动态导入。
- CoGHP 官方仅提供 PointMaze/AntMaze 的上述导航配方。HumanoidMaze 配方标注 untuned_transfer：固定沿用同难度 AntMaze 配方，不宣称官方调优配置。
- 保留官方算法和 sampler 语义，仅将训练/验证随机数改为独立 Generator。CoGHP 原始 random-goal target 分支也保留；本 study actor_p_randomgoal=0，不启用该分支。
- 此代码使用现有 brain_nav Python 3.11 环境；provenance/runtime_versions.json 记录准备时的全部包版本。每次运行另存实际版本，未升级共享环境。
- 相同 updates 不代表相同样本处理量或计算量；日志记录 transitions_processed、运行时间和参数数量。

## 执行

以下命令从仓库根目录运行。既有 campaign 必须沿用已冻结的 study 和 source。

~~~bash
baseline_python=/home/eai/Tools/miniforge3/envs/brain_nav/bin/python
baseline_root=/data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_v1_20261030_s012

# 只查看216条命令；不启动训练。
"$baseline_python" scripts/run_baselines.py \
  --study configs/navigation_baselines_v1.json --run-root "$baseline_root" --dry-run

# 创建只读源码快照，计算18个数据文件的SHA256，不启动训练。
"$baseline_python" scripts/run_baselines.py \
  --study configs/navigation_baselines_v1.json --run-root "$baseline_root" --prepare

# 启动/继续尚未开始的任务。GPU 0和并发2已写入study。
"$baseline_python" scripts/run_baselines.py \
  --run-root "$baseline_root" --gpus 0 --workers-per-gpu 2 --execute

# 只读取和校验正式结果。
"$baseline_python" scripts/run_baselines.py --run-root "$baseline_root" --summarize
~~~

启动器在 campaign 父目录持有互斥锁，防止重复启动。运行使用冻结 source，而非开发目录。
任何失败停止后续派发；已运行的另一个任务可完成。
修复后重试需显式选择方法/环境并指定新的 attempt，不会自动覆盖失败记录。
新的代码或实验配置必须使用新的 campaign，以保持来源一致。
checkpoint 的严格校验包括模型配置、环境、训练 seed 和 source signature；
独立重评/续训还应核对 campaign.json 的数据哈希与 reproducibility.json 的随机流设置。

## 输出结构

~~~text
baseline/navigation_v1_20261030_s012/
  campaign.json                  # 完整study、数据哈希、源码清单
  source/                        # 只读代码快照
  launcher_runtime.json          # PID、硬件、并发、运行状态
  launchers/                     # 启动历史
  attempt_selection.json         # 当前采用的attempt
  results.csv                    # 每个run状态及三个精确step的分数
  summary.csv                    # 完整3-seed组的mean/sample SD
  results.txt                    # 可读汇总
  verification/                  # 本次准备阶段测试报告和smoke日志
  runs/<method>/<environment>/seed_000/attempt_000/
    run.json                     # 命令、PID、时间、来源、退出状态
    stdout.log
    mplconfig/
    artifacts/
      flags.json
      reproducibility.json
      model_parameter_counts.json
      checkpoint_metadata.json
      train.csv
      eval.csv
      eval_episodes.csv          # 每个评测episode的seed、成功、长度
      params_800000.pkl
      params_900000.pkl
      params_1000000.pkl
      checkpoint_800000.json    # 对应checkpoint哈希与metadata
      checkpoint_900000.json
      checkpoint_1000000.json
      completion.json
      wandb/                    # offline日志（如启用）
~~~

每个源文件、数据文件和checkpoint可追溯。run.json与completion.json均确认完成、
三个checkpoint及其校验均通过、三个精确step分数齐全后，才作为 completed result 纳入统计。
训练使用已有本地数据；路径缺失会报错，不会启动自动下载。

## 验证

~~~bash
PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
  "$baseline_python" -m unittest discover -s tests -p 'test_baseline_*.py' -v

"$baseline_python" scripts/verify_baseline_runtime.py \
  --families pointmaze,antmaze,humanoidmaze --output /tmp/baseline-agents.json

"$baseline_python" scripts/verify_baseline_runtime.py --skip-agents \
  --check-environments --dataset-dir /data/qijunrong/06-RL/offline-rl/data/raw_ogbench \
  --output /tmp/baseline-environments.json
~~~

synthetic smoke 的缩小网络与batch仅验证接口，不作为实验结果。正式启动前另外使用
真实数据、正式网络宽度/batch，在 GPU 0 双进程完成入口训练、评测和保存验证。

## 2026-11-02 调度器恢复

2026-10-31 20:35:26（北京时间），ToDesk Session 被旧版 GPU 占用检查视为冲突。
CRL / AntMaze-medium / seed 0 在创建训练子进程之前被拦截；
当时在运行的 QRL 正常完成后，调度器于 21:42:17 退出。

恢复仅调整调度层。原 campaign.json、study、source/ 下训练源码与数据指纹保持不变。
新的调度器副本单独保存在 campaign/launcher_sources/20261102_todesk/run_baselines.py，
并将自身 SHA256 记录到启动历史中。已完成的31个run及93个checkpoint直接保留。

恢复命令：

~~~bash
"$baseline_python" "$baseline_root/launcher_sources/20261102_todesk/run_baselines.py" \
  --run-root "$baseline_root" --gpus 0 --workers-per-gpu 2 \
  --allow-gpu-executable /opt/todesk/bin/ToDesk_Session \
  --allow-gpu-executable /opt/todesk/bin/ToDesk \
  --allow-gpu-executable /opt/todesk/bin/ToDesk_Service \
  --retry-failed --execute
~~~

--retry-failed 仅为已失败的任务选择新的 attempt，不覆盖原失败记录，也不重跑已完成任务。
本次只有 CRL / AntMaze-medium / seed 0 切换为 attempt_001；其余任务保持原 attempt。
同样参数配合 --dry-run 仅预览，不写入 attempt_selection.json。

ToDesk 例外按受信任的绝对可执行文件路径及实际进程身份识别，不绑定固定 PID，
因此支持断开与重连。其他未允许的 GPU compute 进程仍受占用检查约束；
训练失败、NaN 或 checkpoint 校验失败仍会停止新任务派发。
