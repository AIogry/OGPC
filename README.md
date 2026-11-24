# OGPC

Offline Goal-Conditioned Policy Composition studies how an agent can reuse short segments of offline experience to reach new goals. The project compares routes assembled from recorded transitions, closed-loop execution by frozen goal-conditioned policies, and distillation into policies that output actions directly.

## Start here

Use Python 3.11. The smoke check was verified with NumPy 2.4 and SciPy 1.17. This CPU smoke check exercises trajectory boundaries, directed paths, and waypoint readout on synthetic inputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.4,<2.5" "scipy>=1.17,<1.18"
python scripts/ogpc.py --help
python -m unittest tests.test_supervision_decomposition tests.test_navigate_routes
```

Simulator experiments additionally use JAX, Flax, MuJoCo, and the packages listed in [the training requirements](impls/requirements.txt). The CUDA JAX extra there is for GPU training. The [Navigation](vendor/teachers/navigation) and [MQE](vendor/teachers/mqe) source trees preserve the separate implementations used to load their checkpoints.

## Experiments

| Question | Entry point | Configuration |
| --- | --- | --- |
| Can a nearby segment be found in another recording? | `python scripts/ogpc.py segment-recurrence --help` | [Giant-Stitch recurrence](configs/giant_stitch_segment_recurrence.json) |
| Do geometrically linked Ant trajectories compose in closed loop? | `python scripts/ogpc.py ant-stitch-handoff --help` | [Ant Stitch handoff](configs/ant_stitch_handoff_radius.json) |
| How much of a graph teacher's performance is retained by an action student? | `python scripts/ogpc.py point-ant-action --help` | [Point and Ant distillation](configs/point_ant_action.json) |

See [selected results and their evaluation scope](docs/RESULTS.md) and the [PointMaze ACTION_G4 study](docs/11-18/README.md).

The experiment configurations preserve the recorded run settings. To run them on another machine, copy the relevant configuration and point its data and run paths to your own inputs. Obtain the offline datasets from [OGBench](https://github.com/seohongpark/ogbench). Set `OGPC_BASELINE_ARTIFACTS` to your archive of compatible checkpoints and recorded runs when a protocol uses them. The public repository contains source, configurations, and selected aggregate evidence. Raw datasets, pretrained checkpoints, and full rollout ledgers are external inputs.

## Attribution

OGPC builds on [CoGHP](https://arxiv.org/abs/2602.03389) and [OGBench](https://github.com/seohongpark/ogbench). See the [repository license](LICENSE) and the licenses in the vendored source trees.
