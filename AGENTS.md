# OGPC 仓库协作

这里是从 `/home/eai/Research/CoGHP` 独立出来的 OGPC。开始工作时先读[研究交接](docs/PROJECT_HANDOFF.md)。设计、实现、审查实验或更新结果时，使用仓库内的 [OGPC 研究 skill](.agents/skills/ogpc-research/SKILL.md)。只做阅读或准备时，以本次请求为工作范围。

持续开发在本仓库进行。先找到已有入口和负责这个问题的模块，再决定改动位置。实验计划、阶段、结果目录可以带日期；长期维护的运行代码按职责组织。旧项目中的冻结记录保留原身份。

- 提交实验前固定独立的运行源码目录。作业启动、导入和续跑都使用该请求的冻结版本，日常开发在单独的检出中继续。[运行源码隔离](docs/project-management/project-management.md#42-运行源码与日常开发隔离)
- 共享代码、脚本和通用配置禁止写入机器专属的绝对路径。各机器在仓库外管理数据、checkpoint、输出和环境路径，通过命令行参数或环境变量传入。Slurm 启动脚本留在 labserver。[跨机器规则](docs/project-management/project-management.md#6-开发发布与跨机器同步)

当前主线是离线图构建对冻结目标条件策略的测试时增强，以 EXACT_G4 为固定比较起点。基线算法与恢复接口在 `impls/agents`，图在 `impls/graphs`，执行时目标选择在 `impls/controllers`，评估在 `impls/evaluation`，运行基础设施在 `impls/runtime`。完整职责见 [源码索引](docs/OGPC_SOURCES.md)。历史研究实现在 `impls/legacy`，迁移须保留旧 checkpoint 的配置、状态与动作行为。

同一功能目录内，包含多个专用模块的长期研究功能集中到同名子包，例如 `experiments/trajectory_audit`、`graphs/trajectory_audit`、`evaluation/trajectory_audit`。子包按研究功能命名，不按某轮实验或日期命名；共享能力保留在原职责位置，不要求每层建立同名目录。参数变化只改配置，补跑进入同一研究根的请求和实验组。新增或迁移模块时，同步更新 `docs/OGPC_SOURCES.md` 中的入口、配置、模块、共享依赖、测试和结果索引。

文档按用途存放。长期规则见[项目管理规范](docs/project-management/project-management.md)。整改方案与工程验收在 `docs/project-management/`，供执行的实验协议在 `docs/plans/`，结果与分析在 `docs/results/`，由 [结果索引](docs/RESULTS.md) 导航。早期资料和冻结证据在 [docs/legacy/](docs/legacy/README.md)。移动档案时同步更新现行配置、调用路径和复现索引，并核对内容哈希。
