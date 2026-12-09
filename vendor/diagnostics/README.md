# OGPC baseline diagnostics

The three `roundN` directories contain runnable editions of the final giant-checkpoint, flat-mechanism and generalization diagnostics. They retain each round's own worker, runner and rollout implementation. Historical inventories still identify the original navigation or MQE teacher. The loader verifies the teacher in `vendor/teachers` and opens the original checkpoint and dataset in place.

From the checkout, invoke a module with the same arguments as its original `python -m diagnostics.MODULE` command. For example, these commands show the available arguments without starting jobs.

```sh
python scripts/legacy/navigation/early_diagnostics.py 1 study --help
python scripts/legacy/navigation/early_diagnostics.py 2 flat_study --help
python scripts/legacy/navigation/early_diagnostics.py 3 generalization_study --help
```

Each round ships its matching JSON under `roundN/configs`. Select a new campaign directory when registering an inventory. The Round 3 config uses the original Round 1 and 2 native trajectories as input data. The lightweight launcher also works with an absolute script path from a different working directory. For interactive imports, put the chosen `vendor/diagnostics/roundN` and the checkout root on `PYTHONPATH` before starting Python. Run separate Python processes for different rounds or teacher implementations.

`history/manifests` preserves the original hash manifests for 16 early diagnostic source snapshots and 19 baseline study and audit snapshots. That includes stage-specific versions that predate the final editions. Each manifest maps relative filenames to SHA-256 digests. `history/index.json` maps every digest to its exact file inside OGPC. Unchanged files already published under `docs/legacy/11-16/evidence` are referenced there. The remaining unique historical files are under `history/files`. These directories preserve original historical bytes, including historical filenames and paths. New workers run the local editions. The separate `history/legacy_hrm_interface_review` directory holds the code quoted in the historical report.

The later baseline studies use the Round 3 runtime through `scripts/legacy/navigation/navigation.py`. Their new campaigns write frozen source manifests alongside their outputs. A configured predecessor under `impls/exp/baseline` is read from this checkout when present. `OGPC_BASELINE_ARTIFACTS` can point to an existing baseline experiment directory. The original CoGHP experiment directory remains the host default for historical results.
