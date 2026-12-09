# OGPC

Offline Goal-Conditioned Policy Composition studies how offline graph construction can improve the long-horizon execution of a frozen goal-conditioned policy. EXACT_G4 provides the reproducible starting point. The current execution chain builds an empirical graph from offline records, queries a waypoint from the current state, and supplies that waypoint to the complete frozen policy.

See the [source responsibilities](docs/OGPC_SOURCES.md), [research handoff](docs/PROJECT_HANDOFF.md), and [selected results and compatibility validation](docs/RESULTS.md).

## Start here

Use Python 3.11. The graph smoke checks require NumPy and SciPy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python scripts/ogpc.py --help
python scripts/ogpc.py study --help
python -m unittest discover -s tests/graphs
python -m unittest discover -s tests/runtime
```

Simulator experiments additionally use JAX, Flax, MuJoCo and the packages listed in [the training requirements](impls/requirements.txt). Recorded checkpoints require their registered runtime versions. The configurations retain their experiment settings. Copy a configuration and set its input and output paths for your machine. Obtain offline datasets from [OGBench](https://github.com/seohongpark/ogbench) and supply the checkpoints and run artifacts referenced by the protocol.

For the full suite, use `python -m unittest discover -s tests -t .` in the registered runtime. The explicit top-level directory keeps test packages distinct from historical source packages with the same names.

## Implementation

| Directory | Responsibility |
|---|---|
| `impls/agents` | Baseline algorithms, registration and complete frozen-policy restoration |
| `impls/networks` | Shared and algorithm-specific network definitions |
| `impls/data` | Offline episode boundaries and sampling |
| `impls/graphs` | Empirical graph construction, attachment and route queries |
| `impls/controllers` | Test-time waypoint selection |
| `impls/evaluation` | Task banks, paired rollouts, diagnostics and statistics |
| `impls/experiments` | Configuration-driven study orchestration |
| `impls/runtime` | Worker queues, source snapshots, checkpoint and input identities |
| `impls/utils` | Small shared tools and historical import compatibility |
| `impls/legacy` | Earlier distillation, continuation and navigation-learning studies |
| `impls/exp` | Local run outputs |

GCBC, GCIVL, GCIQL, HIQL, CRL, QRL, OTA, CoGHP and MQE share the maintained algorithm registry. The frozen adapter preserves each checkpoint's original configuration and training identity. `vendor/teachers` retains the historical source and environment witnesses used for verification.

## Configuration-driven execution

The maintained training and graph-evaluation interfaces use `schema_version: 2` and the typed `study train` and `study graph-eval` commands. Methods, bodies, seeds, graph resolution, lookahead distance, episode counts and checkpoint steps are explicit configuration values. Repeated seed submissions reference shared experiment groups. See the [configuration and execution guide](configs/README.md).

The [graph evaluation configuration](configs/graph_evaluation/graph_evaluation.json) is a short engineering acceptance example. The [HIQL/CRL configuration](configs/baseline_training/giant_stitch_hiql_crl.json) registers the approved seed-completion batch. Input data and checkpoints are resolved from their recorded identities.

## Experiments

| Question | Entry point | Configuration |
|---|---|---|
| Does exact graph guidance improve frozen policies? | `python scripts/ogpc.py study --help` | [Giant-Stitch EXACT_G4](configs/graph_evaluation/giant_stitch_exact_g4.json) |
| Does the improvement persist across training seeds? | `python scripts/ogpc.py study --help` | [Three-seed protocol](configs/graph_evaluation/giant_stitch_exact_g4_three_seeds.json) |
| How does performance vary with task scale? | `python scripts/ogpc.py study --help` | [Three-scale comparison](configs/graph_evaluation/giant_stitch_scale_extension.json) |
| Can recorded motion segments be matched? | `python scripts/ogpc.py segment-recurrence --help` | [Segment recurrence](configs/trajectory_audit/giant_stitch_segment_recurrence.json) |
| Can frozen policies execute trajectory handoffs? | `python scripts/ogpc.py ant-stitch-handoff --help` | [Ant handoff](configs/handoff/ant_stitch_handoff_radius.json) |

## Provenance and validation

The implementation was synchronized from development commit `964cd582caa662cfb2e88289569c12d6393bca38`. This public repository continues its existing publication history. The previous public state is identified by `publication-before-graph-construction-20261202`.

The [source mapping](experiment_records/graph_source_layout.json) verifies the original and relocated baseline implementations. The [validation summary](experiment_records/graph_migration_validation.json) records checks on 126 existing checkpoints, three rebuilt graphs, 5,400 historical episodes, 18 complete trajectory replays and 54 paired preflight episodes. The historical source-layout limitations and their original checks remain documented in that migration summary. The first project rectification subsequently tests the frozen-layout contract with isolated fixtures and retains the archived numerical update comparison.

The public repository contains source, configurations and selected aggregate evidence. Raw datasets, pretrained checkpoints and full rollout ledgers are external inputs. Set `OGPC_BASELINE_ARTIFACTS` to your compatible historical result archive when required by a protocol.

## Attribution

OGPC builds on [CoGHP](https://arxiv.org/abs/2602.03389) and [OGBench](https://github.com/seohongpark/ogbench). See the [repository license](LICENSE) and the licenses in the vendored source trees.
