# Historical dual-value experiment record

This record describes the frozen experiments before framework integration. Old entry paths below are historical; use `scripts/navigation.py` for current work.

# Full-state dual-value engineering pilot

This is the first runnable implementation of the November 10–11 design. It is
separate from historical NavigationAgent experiments. It is an engineering pilot,
not the registered G0/G1/G2 comparison.

Implemented:

- Full 29-dimensional goal predicates, quaternion sign invariance, and raw
  episode indexing (the final row can be a goal/next state, never an action source).
- Explicit PCG64 450/25/25 episode split; fit-only preprocessing, graph, label
  pools and empirical local envelope. Official validation is not read.
- Actual full-state first hits and witnessed variable-duration route/adjust
  labels; terminal labels belong to adjust only; exact index deduplication.
- Route/adjust 80/20 sampling, uniform near/mid/far route bands, then uniform
  fit episode, physical visit and label. Low and MQE sampling streams are separate.
- Local actor/value learner: three-token GELU Mixer, no final-goal input, full
  goal rewards/masks, GCIVL and local AWR, legacy pre-update head EMA convention.
- Independent HRM BC proposal: 128-dimensional tokens, configurable mixer
  width and H/L, complete BPTT, final 29-dimensional state output.
- MQE critic: separate state/state-action twin representations, 8-component
  MRN, real multistep offsets, 20% one-step mixing, all B×B pairs, diagonal loss
  and matched action invariance. Reference:
  `WJ2003B/mqe-release@04c2697405233e4313fab43e05bd4d95f1b3e111`.
- Stable candidate prefixes and G0/G1/G2 scoring functions with invalid masks.
  No proposal retries or replacement draws.
- Frozen source snapshots, physical GPU occupancy check and UUID binding,
  finite-metric checks, CSVs and complete checkpoints with reload verification.
- Uncalibrated local teacher/generated-mean probes from calibration-select
  episodes, with physical state restoration, original XY termination disabled,
  100-step local budgets and per-component errors.

Engineering choices recorded in `flags.json`: all Euclidean state coordinates
are standardized from fit data with a 1e-3 scale floor; quaternion coordinates are
unit-normalized with largest-component sign canonicalization and not z-scored.
The proposal training density has fixed unit diagonal variance. Proposal decoding
normalizes nonzero quaternions and checks observed fit joint ranges with a small
explicit margin; this is not a calibrated physical-validity guarantee.

The two 100k checkpoints have now undergone a complete frozen 200-task
evaluation with temperature/threshold selection, independent audit, g-only,
K=1/4/8 scoring and G2 eta controls. Both failed the registered local-domain
calibration gate; the preregistered temperature=.1/rho_min=.1 diagnostic matrix
was still completed. These are measured results for two checkpoints, not the
proposed five-seed training study. AWR/score-gradient high actor variants remain
unimplemented. Full-state success must be distinguished from XY success.
Use `--resume-checkpoint` to continue a trusted local checkpoint into a new run
directory; `--steps` is the target total update count. All three model/optimizer/
constant trees and four sampler RNG streams are restored. Dataset, split, pool,
normalization, model settings, dependency versions, numerical environment and
training source hashes must match. The checkpoint SHA and each learner's counter
are checked before continuation; provenance is written to `resume.json`.

CPU contracts:

```bash
JAX_PLATFORMS=cpu /home/eai/Tools/miniforge3/envs/brain_nav/bin/python -m unittest tests.test_round1_pilot tests.test_round1_resume tests.test_round1_runtime -v
```

Use `scripts/train_dual_value_pilot.py --help`. `--prepare-only` builds fit-only
data without GPU use. A training invocation requires a new run directory, checks
the selected physical GPU is unoccupied, freezes actual source (including local
changes), and re-executes from that snapshot. GPU access requires a host process
in the desktop sandbox configuration used for this project.

`scripts/run_dual_value_parallel.py` manages exactly two workers (seeds 0 and 1)
on one GPU. It checks the initially empty GPU, holds a shared launcher lock,
prepares the cache once, freezes a separate source copy for each run, and only
allows its verified child PID/start-time/script/run-directory identities when
admitting the second worker. JAX preallocation is disabled. Separate worker logs
and `campaign.json` distinguish normal completion from nonzero or signal exits;
failed workers are not automatically restarted. `--seed0-checkpoint` continues
seed 0 while seed 1 starts fresh. No numerical training implementation changes
are introduced by this launcher.

Evaluation entry point: `scripts/evaluate_dual_value_round1.py`. It shares one
source ZIP, freezes tasks/probes before inference, runs the two seeds on GPU1,
and packs trajectories in one NPZ per seed. `scripts/summarize_dual_value_eval.py`
produces the report; `scripts/verify_round1_eval_outputs.py` checks saved actual
GPU outputs. The 2026-11-11 run completed all 4,000 closed-loop rollouts and
20,385 planning decisions; actual initial candidate prefixes were exactly equal
across K/scorers, with no budget/termination inconsistencies. The independent
raw-action replay control also found imperfect reproduction of dataset future
states despite exact initial observations; its cause is not yet isolated.

Results: `/data/qijunrong/06-RL/offline-rl/exp/dual_value_100k_complete_eval_20261111/report.html`.

The subsequent periodic-replanning diagnosis is complete:
`scripts/run_periodic_q_study.py` and `scripts/report_periodic_q_study.py`.
The controller now has opt-in `success_mode='xy'` and `replan_interval` options;
defaults preserve the original full-state execution. Tests cover interruption
before subgoal completion, actual-state replanning, XY-only terminal events,
zero-step candidate exclusion, and signed-score monotonicity. The signed G2
variant retains rho^2*progress for nonnegative progress and uses progress/rho^2
for negative progress; it is a structural diagnostic, not an optimality claim.

Two unchanged 100k models completed 2,338 XY rollouts (167 active tasks, seven
conditions). Q1 at intervals 100/50/25/10 succeeded on 69/67/63/55 of 334 trials.
At interval 25, Q0/Q1/Q2/signed succeeded on 69/63/62/61. Initial generated
candidates exactly matched the original 100k outputs, showing that fit-only
scratch diagnosis weights were not used for navigation. Every recorded rollout
passed first-XY-stop and periodic-budget verification.

The 12-checkpoint proposal audit compared fixed fit/held-out banks; a 512-sample,
1,000-update scratch fit reduced fit-subset wall predictions to zero but left
held-out wall rates around 32%. Labels were real, in free cells, and preprocessing
roundtrips were accurate. This distinguishes representational capacity from
generalization, without claiming a uniquely identified cause. Results and
theoretical scope:
`/data/qijunrong/06-RL/offline-rl/exp/dual_value_periodic_q_study_20261111/report.html`.

Independent high-value validation is also complete. Entry points are
`scripts/run_high_value_validation.py`, `scripts/run_exit_value_diagnostic.py`
(separately registered follow-up), and `scripts/report_high_value_validation.py`.
The two MQE critics were continued from 100k to 200k with their optimizer and
sampler state restored; actors and low values remained at 100k. The 150k/200k
files are critic-only checkpoints, not replacements for the original full bundle.

The benchmark freezes 80 XY-active tasks, four real future states and four HRM
candidates per query, plus 1024 real-state geometry queries. Each candidate is
actually executed for up to 25 steps, followed by a common privileged map-based
reference policy. Real candidates also receive direct nominal-state continuation
tests. The resulting costs are fixed-reference costs, not optimal values or
learned-planner success rates. Equal failures and near-equal times are not forced
into ranking labels. A follow-up uses real neighboring-exit commands on the 60
non-same-cell tasks to distinguish directional choices from future-time offsets.

MQE geometry ranking stayed around 74.9% from 100k to 200k, while the Euclidean-
conflict subset improved from 47.1% to 54.0% (query-averaged). Nominal real-state
reference-cost ranking moved from 65.9% to 67.9%; Q0 exit-choice outcome ordering
moved from 68.0% to 72.3%. The original HRM-candidate Q ordering remained weak.
Episode-block intervals and all baseline/coverage qualifications are in the
report. This supports some useful learned structure, not a universal validity or
actor-optimization guarantee. Main and exit trajectories passed first-hit/budget
checks; low-value predictions stayed exactly identical across all critic stages.

Results: `/data/qijunrong/06-RL/offline-rl/exp/high_value_validation_200k_20261111/report.html`.
