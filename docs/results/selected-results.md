# Selected OGPC results

## Segment recurrence in Giant-Stitch

Each query is a recorded window. Donors come from a different trajectory of the same body and have the same control-step length. Matching allows XY translation and compares signed net displacement. Ant and Humanoid must also match entry and exit physical state within specified tolerances. Point uses displacement alone. Rates weight each exact duration from 1 to 100 steps equally.

| Body | Queries with a donor / sampled queries | Weighted recurrence |
| --- | ---: | ---: |
| Point | 39,999 / 40,000 | 99.995% |
| Ant | 1,122 / 40,000 | 1.279% |
| Humanoid | 200 / 80,000 | 0.206% |

These are support statistics for candidate recorded segments under the matching criteria. [Configuration](../../configs/trajectory_audit/giant_stitch_segment_recurrence.json)

## AntMaze-Giant-Stitch trajectory connectivity

In the training library of 5,000 traces, the minimum XY distance threshold at which a single connected component reaches each coverage target was as follows.

| Trajectories in the component | Minimum radius |
| --- | ---: |
| 90% | 1.278320 mm |
| 95% | 1.462067 mm |
| 100% | 9.605331 mm |

The closed-loop study evaluated nine frozen seed-0 policies on the same registered task bank. At the largest radius, all 31,878 edge pairs started inside the 10 cm handoff tolerance. The largest weak component of the successful tested edges for any method contained 30 traces. On the multi-handoff cases, the paired final-goal counts were 130/288 for chained control and 246/288 for direct control over two seams, and 59/288 versus 279/288 over four seams. These results characterize the registered skeleton edges, frozen checkpoints, and tested chains. [Configuration](../../configs/handoff/ant_stitch_handoff_radius.json)

## PointMaze-Giant-Stitch action distillation

On the registered five tasks, native GCIVL succeeded in 0/200 episodes. The exact graph teacher succeeded in 153/200. The student trained using mixed goals and full-graph supervision succeeded in 566/600 evaluations across three student seeds. The query intervention changed goal source, distance, and coverage together. [Study and matched controls](../legacy/11-18/stitch_results.md)

## Frozen-policy graph implementation migration

The graph-construction refactor was verified on the existing trained policies before publication. All 126 registered Navigate and Stitch checkpoints restored the same complete state and produced identical scalar and batched actions on the fixed queries. Three complete empirical graphs reproduced the original graph arrays, full-state representatives, distance tables and next-hop files byte for byte. Recomputed paired statistics agreed for the original 5,400 Giant-Stitch episodes.

Eighteen full direct/EXACT_G4 episodes across Point, Ant and Humanoid and GCBC, GCIQL and MQE reproduced all 33,419 actions and physical XY positions. The normal `baseline-study` entry point also passed 54 paired preflight episodes. These checks used CPU execution. The development regression suite ran 320 tests, with 283 passing, 35 skipped and two previously failing historical source-layout tests. The baseline and migration source identities and evidence hashes are recorded in the [validation summary](../../experiment_records/graph_migration_validation.json).

## 有向可达性与近程控制

早期调查汇总了 Giant-Navigate 的近程 XY 到达数据。评估从可恢复的验证状态出发，并用真实动作重放证实目标可达。不同身体与策略的局部到达表现见原分析的结果表。原文的后半部分另有跨身体解释和待验证假设。[近程评估与原始分析](../legacy/experiments/directed_reachability_20261119.md#已有近程评估)
