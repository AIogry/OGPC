# Navigation baseline integration audit

The 2026-10-30 campaign covers GCBC, GCIVL, GCIQL, QRL, CRL, HIQL, OTA, and CoGHP on PointMaze, AntMaze, and HumanoidMaze at medium, large, and giant sizes. Seeds are 0, 1, and 2: 216 independent training runs. Two worker processes share physical GPU 0. Each run retains checkpoints at 800,000, 900,000, and 1,000,000 updates.

## Runtime and data inspected

The existing `brain_nav` Python environment imported JAX 0.10.2, NumPy 2.4.6, Flax 0.12.7, Optax 0.2.8, Gymnasium 1.3.0, and MuJoCo 3.10.0. Import compatibility alone does not validate an algorithm update; the verification commands below exercise updates and serialization separately.

All 18 requested train/validation files exist under `/data/qijunrong/06-RL/offline-rl/data/raw_ogbench`. NPY array headers and the terminal arrays were inspected without loading observations or hashing the archives. Every file has matching observation/action/terminal row counts, binary terminal flags, and a final terminal observation.

| Family and size | Observation / action dimensions | Valid training transitions | Valid validation transitions | Training trajectories |
| --- | --- | ---: | ---: | ---: |
| PointMaze medium / large | 2 / 2 | 1,000,000 | 100,000 | 1,000 |
| PointMaze giant | 2 / 2 | 1,000,000 | 100,000 | 500 |
| AntMaze medium / large | 29 / 8 | 1,000,000 | 100,000 | 1,000 |
| AntMaze giant | 29 / 8 | 1,000,000 | 100,000 | 500 |
| HumanoidMaze medium / large | 69 / 21 | 2,000,000 | 200,000 | 1,000 |
| HumanoidMaze giant | 69 / 21 | 4,000,000 | 400,000 | 1,000 |

Validation has one tenth of the training trajectories. Raw archives contain one additional final observation per trajectory; these rows must not be sampled as transition starts. All files use ZIP compression, so `np.load(..., mmap_mode=...)` does not memory-map their arrays. The compact dataset representation avoids a full duplicate next-observation array. Campaign provenance performs the separate full-file SHA-256 pass.

## Fidelity and comparability decisions

- The environment implementation is the deliberately frozen CoGHP research environment for both the new method and these baselines. Record the vendored source and actual import path. This is a rerun under the common local protocol, not an exact claim to reproduce a published table that used another environment revision.
- Preserve method-specific batch sizes and tuned configuration. CRL uses other batch entries as contrastive negatives; changing its batch size changes its training objective. One million updates is the common budget, not equal numbers of sampled transitions or equal compute. Record elapsed training time and each method's batch size.
- Official HumanoidMaze datasets have more transitions than PointMaze and AntMaze, and HumanoidMaze giant has more than medium/large. Keep official data sizes and document them.
- The official CoGHP source does not provide a HumanoidMaze recipe. Any AntMaze recipe transferred to HumanoidMaze must be labeled as transferred and untuned. It must not be described as the authors' tuned HumanoidMaze setting.
- OTA requires its own high-value option sampler. `abstraction_factor` and `subgoal_steps` serve different roles. Keep the upstream target calculation rather than replacing it with a conventional n-step return.
- The official CoGHP random-actor-goal branch has unusual target ordering and clipping behavior. It is preserved for source fidelity. This campaign uses `actor_p_randomgoal=0`, so that branch is not exercised. The relevant future-goal path must retain far-to-near subgoal order and trajectory boundaries.
- Fixed-batch validation must pass an explicit policy/loss key. Every original OGBench agent accepts `total_loss(batch, grad_params, rng=None)`. Validation and rollout RNG streams must remain independent of the training sampler and agent update RNG.
- Score each training seed using the mean of the 800k, 900k, and 1M evaluations, averaging official tasks within each checkpoint. Report mean and sample standard deviation across three training seeds. Episodes, tasks, and checkpoints are not independent training repeats.
- Campaign checkpoints preserve agent parameters, optimizer state, policy RNG, both sampler RNGs, update count, and experiment/source identity in one atomic payload with a SHA-256 sidecar. Restore validates the identity and checksum; the continuation check compares the next sampled batch and next update. Full-run bitwise continuation still requires the same environment, dependencies, and deterministic runtime settings.

## Verification commands

From this repository root, use the same `brain_nav` Python selected by the runner:

```sh
python -m unittest discover -s tests -p 'test_baseline_reproducibility.py' -v
python scripts/verify_baseline_runtime.py --families pointmaze,antmaze,humanoidmaze --output /tmp/baseline-agent-checks.json
python scripts/verify_baseline_runtime.py --skip-agents --check-environments --dataset-dir /data/qijunrong/06-RL/offline-rl/data/raw_ogbench --output /tmp/baseline-data-env-checks.json
```

The script forces JAX to CPU. Optional environment construction uses EGL on physical GPU 0 because the vendored maze initializes a renderer even for state observations; the available runtime has no usable OSMesa context. Its small hidden dimensions and batch size are only for integration checks and are never used as experiment recipes. It checks finite losses/gradients/parameters, one update, deterministic fixed-key loss and action output, checkpoint state roundtrip, and the next update after restore. The unittest suite checks sampling RNG isolation, exclusion of invalid compact rows, future-goal boundary handling, far-to-near CoGHP targets, and seeded evaluation independent of video episodes. The data/environment audit verifies all nine environment dimensions, one transition, repeated seeded resets, and all 18 archive shapes and counts.

These are integration and reproducibility checks, not evidence that training converges or that the implementation matches published performance. The separate upstream comparison tests check port fidelity on identical parameters, batches, and keys.

## Executed verification, 2026-10-30

- All seven reproducibility tests passed in `brain_nav`, including rejection of checkpoint overwrite, identity mismatch, and corrupted payloads.
- All 24 combinations of eight agents and three observation/action morphologies passed the synthetic CPU update, validation, action, and both checkpoint-format checks. Full-state restoration reproduced the next training batch, next validation batch, and next parameter/optimizer update exactly on CPU.
- All 18 local dataset archive inspections and all nine environment creation/reset/step checks passed. EGL was explicitly pinned to GPU 0 for environment construction; no JAX GPU training was involved in these checks.

Machine-readable execution reports were written to `/tmp/baseline-agent-checks.json` and `/tmp/baseline-data-env-checks.json` during integration. They should be copied into the campaign's preflight artifacts when the frozen campaign is prepared. Full-size GPU memory/performance and a complete training-entry-point smoke run are separate launcher checks.
