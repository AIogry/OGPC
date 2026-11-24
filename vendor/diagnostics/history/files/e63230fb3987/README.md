# Offline GCRL checkpoint diagnostics

## Task direction, empirical connectivity and policy portfolios (2026-11-15)

The third study uses `configs/generalization_audit.json` and all eight methods on
PointMaze giant. `empirical_graph` builds a directed graph only from observed
training transitions; `generalization_study` runs task reversal, graph guidance,
fixed-component and switching-policy comparisons. `direction_confirmation` and
`portfolio_controls` register adaptive confirmations and mechanism controls.

`generalization_analysis --mode mine` analyzes saved trajectories and actual
training coverage; modes `report` and `verify` produce the final evidence report
and independently verify physical traces and graph provenance.
`portfolio_decision_audit` reconstructs the sampled actions and switching rules.
Exact commands, original evaluation assumptions and extra-memory/model costs are
documented in that campaign's `REPRODUCE.md`. New neural-network training is not
performed. Historical results and frozen execution sources remain unchanged.

## Flat-method mechanism expansion (2026-11-15)

The additional CRL/GCIQL/GCIVL study uses `configs/flat_mechanisms.json`.
`flat_history` audits all three map sizes, `flat_probe` inspects 27 giant
checkpoints, and `flat_study` performs paired PointMaze CPU reproduction plus
finite action-decoding pilots and disjoint-episode confirmation. `retrieval_study`
adds explicitly labelled GCIVL training-transition retrieval controls.
`flat_sampling` measures temporal goal-sampling distributions from actual training
episode boundaries. No model training or map-guided action selection is performed.

Build its report with `python -m diagnostics.flat_report --campaign RESULTS` and
verify it using `python -m diagnostics.flat_verify --campaign RESULTS` after the
six `flat_decode_audit` checks. Exact replay commands are in that campaign's
`REPRODUCE.md`. This study has a separate output directory; it does not replace
the earlier strong-baseline diagnosis or alter original baseline inputs.

The existing commands below describe the first strong-baseline campaign.

Analysis code for completed navigation baselines. Frozen algorithms, checkpoints
and original evaluation results are read-only inputs. All diagnostic outputs go
to a new campaign below the supplied baseline results root.

## Scope

The first campaign covers AntMaze-, HumanoidMaze- and PointMaze-Giant. It inventories
all completed methods, excludes GCBC from dedicated analysis, and selects competitive
methods plus HIQL/OTA architectural comparisons. No optimizer updates are performed.

Use the frozen algorithm source recorded by each checkpoint. Inference workers do
not import the changing CoGHP development agents. Environment, success criterion,
episode limits, evaluation seeds and policy temperature remain those of the supplied
baseline; interventions are labelled separately and never replace official scores.

## Entry points

```bash
python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase screen
JAX_PLATFORMS=cpu python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase native_cpu
JAX_PLATFORMS=cpu python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase goal_alias_cpu
JAX_PLATFORMS=cpu python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase oracle_route_cpu
```

The campaign config registers query counts and hypotheses. The launcher freezes this
analysis source, caps concurrency at two workers per physical GPU, reserves desktop
headroom, and records process identities. Set `PYTHONDONTWRITEBYTECODE=1` to keep input
source trees immutable. Python runtime is the same `brain_nav` environment recorded
by the baseline campaigns. No data download is required or allowed.

Original flags set `eval_on_cpu=1`, despite GPU training. Always use the `_cpu`
rollout phases for official reproduction. Bare `native`/`goal_alias`/`oracle_route`
are retained only for explicitly labelled GPU backend controls. `screen`,
`point_field`, and `goal_alias_scores` use GPU critic queries. The first diagnostic
campaign records the correction in `protocol_correction.json`; its completed GPU
rollouts are not used as official reproductions.

Create a new campaign with `python -m diagnostics.cli inventory --config
configs/giant_checkpoint_audit.json --campaign NEW_DIRECTORY`. Then run
`python -m diagnostics.study --campaign NEW_DIRECTORY`. The defaults screen the
models on GPU and reproduce/intervene on CPU. Each scheduler refuses existing
result directories and preserves a frozen source snapshot. Use a new directory
for a new protocol rather than editing old results.

Adaptive follow-ups are implemented in `point_counterfactual.py`, `point_field.py`,
`local_witness.py`, `local_scale.py`, and `goal_alias_scores.py`. Exact commands and
source snapshots for the completed campaign are documented in its `REPRODUCE.md`.
Rebuild the report with `python -m diagnostics.report --campaign RESULTS`, and
independently audit arrays and source identities with `python -m diagnostics.verify
--campaign RESULTS`.

## Interpretation rules

1. Checksum/configuration/runtime checks precede causal claims.
2. Quasimetric nonnegativity/triangle tests concern the architecture, not accuracy
   of the learned environmental distances. Learned Bellman boundary residuals are
   approximate objectives rather than unconditional architectural invariants.
3. Benchmark success uses XY. Equivalent-goal perturbations keep XY fixed and alter
   only non-XY goal components. Sensitivity alone is not a failure; paired rollouts
   are needed to see whether it changes success or route quality.
4. Oracle route scaffolding is privileged and uses cell-center waypoints. It tests
   whether the same controller benefits from known routing. It is not a deployable
   method or a guaranteed optimal dynamics oracle; body-prototype/interface effects
   are alternatives when scaffolding fails.
5. Geodesic cell distance is a geometric proxy. It does not certify return ordering
   in Ant/Humanoid dynamics. Compare actual executed outcomes when possible.
6. Raw replay checks reconstruct qpos/qvel; Humanoid observations are derived 69D
   features, not a qpos/qvel concatenation. Do not infer an action-index error without
   comparing offsets and checking state reconstruction.
7. Record competing explanations and negative results. HRM is a possible follow-up,
   not an assumed solution. New training or a change to the main scientific protocol
   requires user approval.
