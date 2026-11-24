# MQE navigation baseline

The separate campaign `navigation_mqe_v1_20261110_s012` adds MQE on PointMaze, AntMaze, and HumanoidMaze, each at medium, large, and giant sizes. Seeds 0, 1, and 2 produce 27 runs. Its configuration is `configs/navigation_mqe_v1.json`; outputs belong under `/data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_mqe_v1_20261110_s012`.

As of preparation on 2026-11-10, this campaign is waiting for `navigation_v1_20261030_s012` to finish. Preparation uses CPU validation; the existing campaign retains its two GPU 0 workers. After the predecessor completes, the gate and launcher verify GPU availability and start exactly two formal MQE workers on GPU 0. The follow-up monitor must observe each worker's first full-model `UPDATE_OK` before reporting a successful launch. There is no separate GPU diagnostic run during preparation or before those formal updates.

The study's `dependency` record pins the predecessor campaign path, manifest SHA-256 `f95d32d68ce313c5d152d2d00a98ee73f84bbf3ea9954d599d1fd1707d1e6635`, source signature `6e329b7ce3d2439d064f3f5e18d00122df7a71914639e21cf5288d828b77c2ce`, and a requirement for all 216 runs to succeed. The queue must validate this identity and completion requirement before launching MQE; a changed manifest or a different campaign cannot satisfy it.

## Hyperparameter sources

The official implementation is pinned to [WJ2003B/mqe-release, commit 04c2697405233e4313fab43e05bd4d95f1b3e111](https://github.com/WJ2003B/mqe-release/tree/04c2697405233e4313fab43e05bd4d95f1b3e111). The clean local checkout's README, `impls/hyperparameters.sh`, and `impls/scripts/visual_env_run.sh` contain no MQE navigation recipes; the last script runs TMD. Their hashes are recorded in `source_audit` in the campaign configuration.

The paper supplies the missing BC coefficients. The same family-specific value applies to all three requested sizes. [Paper v3, Appendix D.3, Table 3](https://arxiv.org/html/2511.07730v3#A4.SS3)

| Environment family | `alpha` |
| --- | ---: |
| PointMaze | 0.03 |
| AntMaze navigate | 0.1 |
| HumanoidMaze | 0.01 |

The network and sampling settings below agree with the pinned code defaults. [Paper v3, Appendix D.3, Table 2](https://arxiv.org/html/2511.07730v3#A4.SS3)

| Setting | Value |
| --- | --- |
| Batch size | 256 |
| Actor and representation MLP widths | 512, 512, 512 |
| Latent dimension | 512 |
| MRN components | 8 |
| Discount | 0.995 |
| Waypoint discount `lambda_` | 0.95 |
| Next-state waypoint probability | 0.2 |

Every other parameter retains its [official `get_config()` value](https://github.com/WJ2003B/mqe-release/blob/04c2697405233e4313fab43e05bd4d95f1b3e111/impls/agents/mqe.py#L311-L363). In particular, learning rate is `3e-4`, LINEX clipping threshold `t` is `5`, and `diag_backup` is `0.5`. The comment at upstream line 338 recommends `0.2–0.4` for locomotion, but does not choose a value for any of these tasks. The paper's hyperparameter tables do not resolve that ambiguity. This campaign keeps `0.5` and records it as a code default; it does not claim that value was tuned by the authors for these tasks. The provenance label is `paper_table_3_plus_official_code_defaults`.

Only `alpha` is overridden by the study. Batch size, dimensions, discounts, goal probabilities, and all optimizer settings are inherited from the pinned agent. The internal `dataset_class` name changes from upstream `GCDataset` to `MQEGCDataset` so MQE's waypoint sampler does not change any existing baseline's sampling behavior.

## Protocol and interpretation

Training uses one million updates. Evaluation runs every 100k updates with 50 episodes per official task, temperature zero, and CPU policy evaluation. Preserve the 800k, 900k, and 1M checkpoints. Average the three checkpoint scores within each training seed, then report mean and sample standard deviation across the three seeds. The paper uses the same final three state-based evaluation steps and 50 episodes, but reports eight training seeds and standard errors. [Paper v3, Appendices D.4–D.5](https://arxiv.org/html/2511.07730v3#A4.SS4)

Use the same frozen CoGHP environment implementation, raw OGBench data, deterministic episode seeds, fixed validation batches, and evaluator as the original baseline campaign. A new frozen source snapshot records the MQE addition; the predecessor's snapshot and completed results remain unchanged. The runner hashes data and records source/configuration identity, dependencies, resolved model settings, and checkpoint integrity. Results from this campaign should be described as a reproduction under the shared local protocol, not copied paper results.

MQE processes 256 million sampled transitions over one million updates. Equal update counts across methods therefore do not imply equal data reuse or compute. It computes pairwise distances across batches, so the central distance operation scales approximately with `ensemble_size × batch_size² × latent_dim`. A fully materialized float32 difference tensor at the official dimensions would be about 256 MiB before accounting for other intermediates and gradients; compiler fusion may change actual memory use. Actual two-worker GPU capacity will be checked by the first formal updates after the predecessor finishes; an initialization or memory failure requires attention. Do not increase the batch size to match another method without defining a separate experiment.

## Port fidelity and validation

The port adds a dedicated agent, representation modules, and waypoint sampler. The original shared baseline samplers and scientific configurations remain unchanged. It preserves the upstream losses, action-invariance term, diagonal/off-diagonal backup weighting, actor objective, and RNG split order. Independent NumPy sampler streams integrate with the existing complete-state checkpoint format.

One upstream edge case is deliberately preserved: its goal-mixture denominator adds `1e-6`, so a nominal trajectory-goal probability of one can very rarely choose a random dataset index. Returned offsets still describe the trajectory candidate. That can produce a cross-trajectory goal with an inconsistent offset. The port records and tests the behavior instead of silently fixing it during a paper comparison. Non-navigation discrete/pixel branches are outside this campaign's validated scope.

`tests/reference/mqe_manifest.json` pins the reference files and their hashes. The configuration tests check the 27-run matrix, paper BC coefficients, inherited defaults, protocol parity, provenance, and checkpoint command flags. The separate port tests compare reference sampling and agent behavior on CPU. Run the relevant checks with the existing `brain_nav` Python:

```sh
python -B -m unittest discover -s tests -p 'test_mqe*.py' -v
```

CPU tests establish integration and source fidelity. They do not establish full-size GPU memory capacity, training convergence, or achieved success rates. Launch readiness and completion are determined by the campaign's actual preflight and run records.
