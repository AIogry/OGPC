# Offline GCRL checkpoint diagnostics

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
python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase native
python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase goal_alias
python -m diagnostics.worker --campaign RESULTS --job JOB_ID --phase oracle_route
```

The campaign config registers query counts and hypotheses. The launcher freezes this
analysis source, caps concurrency at two workers per physical GPU, reserves desktop
headroom, and records process identities. Set `PYTHONDONTWRITEBYTECODE=1` to keep input
source trees immutable. Python runtime is the same `brain_nav` environment recorded
by the baseline campaigns. No data download is required or allowed.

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
