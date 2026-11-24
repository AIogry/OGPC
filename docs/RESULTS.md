# Selected OGPC results

## Segment recurrence in Giant-Stitch

Each query is a recorded window. Donors come from a different trajectory of the same body and have the same control-step length. Matching allows XY translation and compares signed net displacement. Ant and Humanoid must also match entry and exit physical state within specified tolerances. Point uses displacement alone. Rates weight each exact duration from 1 to 100 steps equally.

| Body | Queries with a donor / sampled queries | Weighted recurrence |
| --- | ---: | ---: |
| Point | 39,999 / 40,000 | 99.995% |
| Ant | 1,122 / 40,000 | 1.279% |
| Humanoid | 200 / 80,000 | 0.206% |

These are support statistics for candidate recorded segments under the matching criteria. [Configuration](../configs/giant_stitch_segment_recurrence.json)

## AntMaze-Giant-Stitch trajectory connectivity

In the training library of 5,000 traces, the minimum XY distance threshold at which a single connected component reaches each coverage target was as follows.

| Trajectories in the component | Minimum radius |
| --- | ---: |
| 90% | 1.278320 mm |
| 95% | 1.462067 mm |
| 100% | 9.605331 mm |

The closed-loop study evaluated nine frozen seed-0 policies on the same registered task bank. At the largest radius, all 31,878 edge pairs started inside the 10 cm handoff tolerance. The largest weak component of the successful tested edges for any method contained 30 traces. On the multi-handoff cases, the paired final-goal counts were 130/288 for chained control and 246/288 for direct control over two seams, and 59/288 versus 279/288 over four seams. These results characterize the registered skeleton edges, frozen checkpoints, and tested chains. [Configuration](../configs/ant_stitch_handoff_radius.json)

## PointMaze-Giant-Stitch action distillation

On the registered five tasks, native GCIVL succeeded in 0/200 episodes. The exact graph teacher succeeded in 153/200. The student trained using mixed goals and full-graph supervision succeeded in 566/600 evaluations across three student seeds. The query intervention changed goal source, distance, and coverage together. [Study and matched controls](11-18/stitch_results.md)
