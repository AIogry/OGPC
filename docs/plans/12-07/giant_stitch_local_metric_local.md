# Giant-Stitch local metric 本机执行

2026-12-07 用户授权：将 `research/local-metric-giant-stitch` 合入 main，阅读 `/home/eai/GCRL/metric.md` 与 `/home/eai/GCRL/local-metric-ddl-qrl.md`，在本机启动。两份输入文档以内容哈希和副本保存在请求目录。本文只登记本机路径、资源和执行范围；科学参数采用分支的 [原配置](../../../configs/local_metric/giant_stitch_local_metric.json)。文档中 labserver 的既有成绩不作为本机结果。

## 范围

在 Point、Ant、Humanoid 的 Giant-Stitch 训练记录上，各训练 DDL 与 QRL/IQE 50,000 次更新，metric seed 0，共六个模型、300,000 次更新。最终采用固定 50,000 步模型，保留 10,000、25,000 步诊断。actor 为九方法各自冻结的 seed 0 百万步模型，共 27 个条件，不更新 actor。

按现有实现，Ant 首先做状态恢复 smoke 和 20×20 查询 pilot，另外两身体也各做独立 smoke 与 pilot。每身体从 pilot 校准候选后，冻结 32 个校准起点、96 个评价起点，每起点六个跨记录候选和两个同记录未来参照，合计每 actor 1,024 查询、全批 27,648 查询。三个 metric 共用每个 actor 的执行答案；每身体九个 actor 共用题库。

执行最多 64 步，主预算 32 步、附报 16/64 步。预设半径 0.1/0.25/0.5/1.0 m 全部报告。经过官方位置阈值仍记录，真实终止和截断保留。主指标只纳入评价起点的六个跨记录候选，比较 Precision@2、匹配 oracle、随机参照和相对 XY 的配对区间；同轨参照与校准数据分开。按起点及运动状态配对组重采样。一个 metric seed 的区间不覆盖训练随机性。

六份 train/val 与 27 份 actor 清单逐项核验 SHA-256。真实恢复检查 qpos/qvel、原生观测和目标，保持原策略接口。地图仅用于候选诊断，执行数据不进入距离训练。本轮不实现完整图、片段对齐、接缝执行或额外距离改进。

## 本机执行与结果

- 数据：`/data/qijunrong/06-RL/offline-rl/data/raw_ogbench`，只读。
- 权重来源：原 Giant-Stitch seed 0 `stitch_inventory.json`；通过既有来源解析器生成本机输入清单，原权重不搬迁、不改写。
- 研究根：`impls/exp/baseline/giant_stitch_local_metric`；本次为 `requests/request_0000`。
- GPU：物理 GPU0，最多一个工作进程，禁止预占全卡；CPU 限核 8–15，数值库单线程。GPU1 原 Medium/Large 队列保持原配置和冻结源码。
- 使用既有 `scripts/ogpc.py local-metric-study` 的 check、smoke、pilot、prepare、train、evaluate、report 阶段。各阶段独立子进程，避免不同 teacher 环境导入混用。执行源码用现有 snapshot 工具冻结。
- 保存源码与输入身份、完整启动命令、实际设备与 PID、阶段日志、逐步轨迹、逐查询 CSV、checkpoint 和最终独立复算。阶段失败则停止后续任务，保留所有产物；不调整半径或删掉失败候选以通过检查。

本机启动兼容修改仅使 `--inputs` 能接受权重清单文件，原备份根目录用法继续保留。评估与训练数学实现不变。源分支合并、原工作区保护和回归记录放在 `impls/exp/baseline/local_metric_integration_20261207`。
