# Navigation experiment configuration

Round 5 isolates native RL actor/value learning on all three giant environments:

```bash
python scripts/navigation.py actor-value-study prepare
python scripts/navigation.py actor-value-study execute
python scripts/navigation.py actor-value-study status
```

`baseline_actor_value_study.json` fixes the interventions, budgets and confirmation
rules. The finite runner waits for Round 4 to release GPU1, executes real-model
contracts, and then runs matched-data training and CPU evaluations. Numerical
interventions live in `impls/agents/baseline_actor_value.py`; no graph teacher is
used. See `docs/experiments/baseline_actor_value_study_20261116.md` for the protocol.

`python scripts/navigation.py research-report` builds the provisional portable
research dossier in `docs/11-17` from completed records only. The copied
`tools/verify_package.py` runs with standard Python on another host; it verifies
relative resources, copied evidence, case scores and paired statistics without
the original experiment tree. A passing package check does not complete the
research goal or substitute for the campaign's full trajectory verification.

`audit-actor-weights prepare/execute/worker` runs the registered read-only CPU
weight/gradient diagnostic. Its source and protocol are frozen in the specified
output directory. It does not update models or collect task rollouts.

`actor-weight-isolation prepare/execute/status/report/verify` uses
`baseline_weight_isolation.json` for the fixed four-condition HIQL Point
supplement. It follows the main campaign's active-attempt pointer, waits for
GPU1, verifies reusable controls, and runs its own real-model preflight. Its
maximum is12 model conditions×50k updates, with no adaptive expansion.

`planner-value-study prepare/execute/status/report/verify` runs the second bounded
control from `planner_value_supervision.json`. It reuses the12 original Round4
predictors, adds12 frozen-value-weighted predictors (maximum360k new updates),
and tests all variants on new episodes50..89. It waits for the single-head
isolation queue, so the three GPU1 queues execute sequentially.

`verify-research-inputs` independently checks original campaign manifests,
baseline source files, datasets, checkpoints, flags and required package versions.
Use it again in the final audit after all registered work completes; it does not
replace the separate physical-trajectory verifier.

The fourth-round baseline mechanism study uses the same entry point:

```bash
python scripts/navigation.py baseline-study prepare --config configs/baseline_mechanism_study.json
python scripts/navigation.py baseline-study execute
python scripts/navigation.py baseline-study status
python scripts/navigation.py baseline-study report
```

It freezes the new intervention modules and the previous baseline diagnostic
dependency. All nine baseline methods are inventoried across three giant maze
environments. The configuration permits training only on physical GPU1; closed-loop
evaluation uses CPU. Original source trees, checkpoints and datasets are read-only.
The finite campaign uses equal-budget continuation controls, explicit pilot and
confirmation phases, and a separate Point start-goal transfer bank. Generated output
belongs in the configured ignored `impls/exp/baseline` root. Use `preflight --root NEW`
for a short pipeline check; it is not a scientific performance run.

Run commands from the repository root with the project Python environment.
The full-state workflow has one entry point:

```bash
python scripts/navigation.py --help
python scripts/navigation.py --show-config
python scripts/navigation.py train --help
python scripts/navigation.py compare --help
```

`goal_planning.json` supplies dataset locations, the dataset digest, training
defaults, comparison budgets and named input runs. `--config PATH` selects a
complete configuration **before** the command. Command arguments override the
training defaults. Relative configuration paths resolve against the project
root, independently of the shell's working directory.

```bash
# New output directories must not already exist.
python scripts/navigation.py train --run-root impls/exp/runs/goal_planning/seed_000 --steps 10000
python scripts/navigation.py train-seeds --campaign-root impls/exp/runs/goal_planning/base
python scripts/navigation.py compare --campaign-root impls/exp/runs/goal_planning/comparison
python scripts/navigation.py evaluate --campaign-root impls/exp/runs/goal_planning/evaluation
python scripts/navigation.py replanning --campaign-root impls/exp/runs/goal_planning/replanning
python scripts/navigation.py validate-values --campaign-root impls/exp/runs/goal_planning/values
```

These examples launch real work; the repository integration itself does not run
them. The checked-in default inputs reference the completed November campaigns.
`compare` restores the complete base checkpoint and its independent MQE
continuation, replays the MLP proposal's missing batches, then trains both
proposals on identical batches. `comparison.target_steps` and `milestones`
control its budget. Input checkpoints must satisfy the registered lineage and
source checks. The base-evaluation, periodic and critic diagnostic protocols
retain their original 100k/200k checkpoint definitions; changing those
scientific protocols requires an explicit implementation and protocol revision.

To use a different input run, set an `inputs` entry to a registered ID from
`experiment_records/index.json`, or an explicit `{"path": "/absolute/run/path"}`.
Set `paths.cache` to a new location when changing the data/preprocessing
contract. Do not overwrite a historical cache or edit its manifest.

Reports and diagnostics use the same entry point:

```bash
python scripts/navigation.py report --help
python scripts/navigation.py report-replanning /absolute/completed/campaign
python scripts/navigation.py report-values /absolute/completed/campaign
python scripts/navigation.py evaluate-comparison --campaign /absolute/completed/campaign --merge
python scripts/navigation.py audit-positions --campaign /absolute/evaluation --output impls/exp/diagnostics/positions.json
python scripts/navigation.py check-replay --help
python scripts/navigation.py check-replay-step --help
python scripts/navigation.py check-action-alignment --help
python scripts/navigation.py verify-outputs --help
```

New runs store resolved configuration with their source snapshot, plus their
protocol/flags, data hashes, RNG states, checkpoint sidecars and status. Child
workers execute that frozen source and configuration. Source changes after
registration are rejected. Resuming a completed base training run uses
`train --resume-checkpoint PATH --steps TOTAL --run-root NEW_DIRECTORY`.
The comparison runner's `--resume` is a worker restart within its original
frozen campaign; its `--help` describes the worker arguments.

## Repository conventions

- Put numerical models in `impls/networks`, losses/updates in `impls/agents`,
  data/checkpoint/runtime helpers in `impls/utils`, and evaluation in
  `impls/evaluation`.
- Add workflow commands to `scripts/navigation.py`; workflow orchestration
  belongs in `impls/experiments`. Avoid new top-level one-off launch scripts.
- Express seeds, budgets and input locations in configuration. Name modules by
  their responsibilities, not a date, trial number or training length.
- Keep generated output under ignored `impls/exp/` or an explicit external run
  root. Register useful completed campaigns in `experiment_records/index.json`.
- Preserve frozen source, raw results and checkpoints. Update a report by
  explicitly running its report command, not by editing historical evidence.

## Layout compatibility

`experiment_records/framework_before_integration.zip` retains the pre-migration
source. `source_layout.json` records original and replacement SHA256 digests and
the complete replacement training dependency set. Only those reviewed pairs
are accepted; unknown old versions, altered replacements and unregistered new
training files are rejected. Historical cache manifests are retained verbatim
when their non-code contract and registered source migration agree.

If numerical code is changed later, create a new experiment/protocol instead of
refreshing this migration map to silence a checkpoint mismatch. For exact
historical reproduction, use the run's own frozen source and original entry
path. The map records a one-time layout migration, not general compatibility
between arbitrary model revisions.

The older `joint_planner_*.json` configurations and `scripts/run_study.py` retain
their established interface for the existing navigation-agent studies.
