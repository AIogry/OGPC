"""Read-only history audit for CRL, GCIQL and GCIVL; standard library only.

Example: python -m diagnostics.flat_history --baseline-root BASELINE --output out.json
The command never loads a checkpoint or imports an accelerator runtime.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from impls.utils.ogpc_sources import local_teacher_source

METHODS = ("crl", "gciql", "gcivl")
BODIES = ("antmaze", "humanoidmaze", "pointmaze")
SIZES = ("medium", "large", "giant")
LATE_STEPS = (800000, 900000, 1000000)


def digest(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    if value in (None, ""):
        return None
    val = float(value)
    return val if math.isfinite(val) else str(value)


def mean_sd(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def paired_episodes(episodes: list[dict], early_step: int, final_step: int) -> dict:
    def index(step):
        selected = [r for r in episodes if int(r["step"]) == step]
        result = {(int(r["task_id"]), int(r["episode"])): r for r in selected}
        if len(result) != len(selected):
            raise ValueError(f"Duplicate episode keys at step {step}")
        return result

    early, final = index(early_step), index(final_step)
    common = sorted(early.keys() & final.keys())
    matched = [k for k in common if early[k]["environment_seed"] == final[k]["environment_seed"]]
    transitions = Counter((int(float(early[k]["success"])), int(float(final[k]["success"]))) for k in matched)
    return {
        "early_step": early_step, "final_step": final_step,
        "early_episodes": len(early), "final_episodes": len(final),
        "same_episode_keys": early.keys() == final.keys(),
        "all_environment_seeds_match": early.keys() == final.keys() and len(matched) == len(common),
        "matched_episode_count": len(matched), "unmatched_common_episode_count": len(common) - len(matched),
        "rescued_early_failure_to_final_success": transitions[0, 1],
        "harmed_early_success_to_final_failure": transitions[1, 0],
        "both_success": transitions[1, 1], "both_failure": transitions[0, 0],
        "note": "These are recorded CPU evaluation outcomes, not new policy rollouts. Pairing requires identical task, episode and environment_seed.",
    }


def gcivl_range_timeline(train: list[dict], config: dict) -> dict:
    gamma = float(config["discount"])
    if config.get("gc_negative") and 0 <= gamma < 1:
        lower, upper = -1.0 / (1.0 - gamma), 0.0
    elif 0 <= gamma < 1:
        lower, upper = 0.0, 1.0 / (1.0 - gamma)
    else:
        raise ValueError(f"Cannot construct bounded return reference for discount {gamma}")
    scale = 1.0 / (1.0 - gamma)
    timeline = []
    for row in train:
        entry = {"step": int(row["step"]), "training_elapsed_seconds": number(row.get("time/total_time"))}
        for split in ("training", "validation"):
            data = {k: number(row.get(f"{split}/value/{k}")) for k in ("v_min", "v_mean", "v_max", "value_loss")}
            data["actor_adv_mean"] = number(row.get(f"{split}/actor/adv"))
            extrema = [v for k in ("v_min", "v_max") if isinstance(v := data[k], (int, float))]
            data["max_abs_value_over_return_scale"] = max(map(abs, extrema)) / scale if extrema else None
            data["below_return_lower_bound"] = isinstance(data["v_min"], (int, float)) and data["v_min"] < lower - 1e-5
            data["above_return_upper_bound"] = isinstance(data["v_max"], (int, float)) and data["v_max"] > upper + 1e-5
            entry[split] = data
        timeline.append(entry)
    summaries = {}
    for split in ("training", "validation"):
        def first(predicate):
            return next((x["step"] for x in timeline if predicate(x[split])), None)
        valid = [x for x in timeline if x[split]["max_abs_value_over_return_scale"] is not None]
        extreme = max(valid, key=lambda x: x[split]["max_abs_value_over_return_scale"]) if valid else None
        summaries[split] = {
            "first_below_return_lower_bound_step": first(lambda x: x["below_return_lower_bound"]),
            "first_above_return_upper_bound_step": first(lambda x: x["above_return_upper_bound"]),
            "first_abs_value_over_2x_return_scale_step": first(lambda x: (x["max_abs_value_over_return_scale"] or 0) > 2),
            "first_abs_value_over_10x_return_scale_step": first(lambda x: (x["max_abs_value_over_return_scale"] or 0) > 10),
            "largest_observed_scale": None if extreme is None else {"step": extreme["step"], **extreme[split]},
            "final": timeline[-1][split],
        }
    return {
        "discount": gamma, "gc_negative": config.get("gc_negative"),
        "reference_discounted_return_bounds": [lower, upper], "reference_return_scale": scale,
        "semantics": "For gc_negative=True, frozen dataset code supplies rewards in {-1,0} and masks in {0,1}; realizable discounted returns lie in [-1/(1-gamma),0]. These are reference bounds, not enforced output constraints. Logged values are minibatch extrema, not whole-state-space extrema. Small excursions alone do not establish instability or a cause of failure; 2x/10x are descriptive screening thresholds.",
        "summary": summaries, "timeline": timeline,
    }


def audit_run(root: Path, key: str, attempt: int) -> dict:
    method, environment, seed_name = key.split("/")
    artifacts = root / "runs" / key / f"attempt_{attempt:03d}" / "artifacts"
    flags = json.loads((artifacts / "flags.json").read_text())
    completion = json.loads((artifacts / "completion.json").read_text())
    if completion.get("status") != "completed":
        raise ValueError(f"Selected attempt is not completed: {artifacts}")
    evaluation = rows(artifacts / "eval.csv")
    train = rows(artifacts / "train.csv")
    episodes = rows(artifacts / "eval_episodes.csv")
    by_step = {int(r["step"]): r for r in train}
    if len(by_step) != len(train) or len({r["step"] for r in evaluation}) != len(evaluation):
        raise ValueError(f"Duplicate history steps: {artifacts}")
    curve = []
    for row in sorted(evaluation, key=lambda r: int(r["step"])):
        step = int(row["step"])
        curve.append({"step": step, "success": float(row["evaluation/overall_success"]),
                      "task_success": {k.removeprefix("evaluation/"): float(v) for k, v in row.items() if k.startswith("evaluation/task") and k.endswith("_success")},
                      "evaluation_duration_seconds": number(row.get("evaluation/duration_seconds")),
                      "training_elapsed_seconds": number(by_step.get(step, {}).get("time/total_time"))})
    scheduled = [x for x in curve if x["step"] > 1]
    if not scheduled:
        raise ValueError(f"No trained evaluations: {artifacts}")
    early, final = scheduled[0], scheduled[-1]
    best_score = max(x["success"] for x in scheduled)
    best = [x for x in scheduled if x["success"] == best_score]
    late = [x for x in curve if x["step"] in LATE_STEPS]
    if len(late) != len(LATE_STEPS):
        raise ValueError(f"Missing planned late evaluations: {artifacts}")
    config = flags["agent"]
    nonfinite = []
    for row in train:
        for k, value in row.items():
            try:
                val = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                nonfinite.append({"step": int(row["step"]), "metric": k, "value": value})
    result = {
        "method": method, "environment": environment, "seed": int(seed_name.split("_")[-1]),
        "attempt": attempt, "artifacts": str(artifacts), "completion_status": completion["status"],
        "evaluation_protocol": {k: flags.get(k) for k in ("eval_on_cpu", "eval_temperature", "eval_episodes", "eval_interval", "eval_tasks", "fixed_validation_batch")},
        "saved_checkpoints": sorted(p.name for p in artifacts.glob("params_*.pkl")),
        "file_hashes": {name: digest(artifacts / name) for name in ("flags.json", "eval.csv", "train.csv", "eval_episodes.csv", "completion.json")},
        "early": early, "final": final,
        "late": {"steps": list(LATE_STEPS), "mean_success": statistics.mean(x["success"] for x in late), "evaluations": late},
        "best_scheduled_evaluations": best,
        "best_success": best_score,
        "final_minus_early_success": final["success"] - early["success"],
        "eval_curve": curve,
        "early_final_pairing": paired_episodes(episodes, early["step"], final["step"]),
        "goal_sampling_config": {k: v for k, v in config.items() if k.startswith(("actor_p_", "value_p_")) or k in ("actor_geom_sample", "value_geom_sample", "dataset_class", "discount", "gc_negative", "batch_size")},
        "actor_value_config": {k: config.get(k) for k in ("actor_loss", "alpha", "expectile", "const_std", "layer_norm", "actor_hidden_dims", "value_hidden_dims")},
        "nonfinite_training_values": nonfinite,
        "training_metric_snapshots": {str(step): {k: number(v) for k, v in by_step[step].items() if k.startswith(("training/", "validation/", "time/"))} for step in sorted({early["step"], *LATE_STEPS}) if step in by_step},
    }
    if method == "gcivl":
        result["gcivl_value_range"] = gcivl_range_timeline(train, config)
    if method == "crl":
        batch_size = int(config["batch_size"])
        trivial = 1 - 1 / batch_size
        result["crl_binary_accuracy_control"] = {
            "batch_size": batch_size, "all_negative_binary_accuracy": trivial,
            "positive_pair_fraction": 1 / batch_size,
            "semantics": "Frozen CRL code uses a B-by-B identity label matrix. Predicting every pair negative obtains (B-1)/B binary accuracy. This is not a task-success metric; categorical retrieval accuracy is recorded separately.",
            "timeline": [{"step": int(row["step"]), **{split: {
                "binary_accuracy": number(row.get(f"{split}/critic/binary_accuracy")),
                "binary_accuracy_minus_all_negative": float(row[f"{split}/critic/binary_accuracy"]) - trivial,
                "categorical_accuracy": number(row.get(f"{split}/critic/categorical_accuracy")),
                "contrastive_loss": number(row.get(f"{split}/critic/contrastive_loss")),
            } for split in ("training", "validation")}} for row in train],
        }
    return result


def aggregate(runs: list[dict]) -> list[dict]:
    groups = []
    for method in METHODS:
        for body in BODIES:
            for size in SIZES:
                env = f"{body}-{size}-navigate-v0"
                group = [r for r in runs if r["method"] == method and r["environment"] == env]
                if len(group) != 3:
                    raise ValueError(f"Expected three seeds for {method}/{env}, got {len(group)}")
                delta = [r["final_minus_early_success"] for r in group]
                paired = [r["early_final_pairing"] for r in group]
                groups.append({
                    "method": method, "environment": env, "seeds": [r["seed"] for r in group],
                    "early_success": mean_sd([r["early"]["success"] for r in group]),
                    "final_success": mean_sd([r["final"]["success"] for r in group]),
                    "late_success": mean_sd([r["late"]["mean_success"] for r in group]),
                    "retrospective_best_success": mean_sd([r["best_success"] for r in group]),
                    "final_minus_early": mean_sd(delta),
                    "final_by_seed": {str(r["seed"]): r["final"]["success"] for r in group},
                    "seed_count_final_not_lower_than_early": sum(d >= 0 for d in delta),
                    "seed_count_final_decline_at_least_10pp": sum(d <= -0.1 + 1e-10 for d in delta),
                    "early_final_all_environment_seeds_match": all(p["all_environment_seeds_match"] for p in paired),
                    "paired_rescued": sum(p["rescued_early_failure_to_final_success"] for p in paired),
                    "paired_harmed": sum(p["harmed_early_success_to_final_failure"] for p in paired),
                    "paired_count": sum(p["matched_episode_count"] for p in paired),
                })
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.baseline_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to replace prior audit: {output}")
    if output == root or root in output.parents:
        raise ValueError("Output must be outside immutable baseline input root")
    selection_path = root / "attempt_selection.json"
    selection = json.loads(selection_path.read_text())
    runs = []
    for method in METHODS:
        for body in BODIES:
            for size in SIZES:
                for seed in range(3):
                    key = f"{method}/{body}-{size}-navigate-v0/seed_{seed:03d}"
                    if key not in selection:
                        raise KeyError(f"Missing explicitly selected run: {key}")
                    runs.append(audit_run(root, key, int(selection[key])))
    groups = aggregate(runs)
    teacher = local_teacher_source(root / "source")
    result = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_root": str(root), "analysis_code": digest(Path(__file__)),
        "input_manifest": {name: digest(root / name) for name in ("attempt_selection.json", "campaign.json", "results.csv", "summary.csv")},
        "frozen_metric_definition_sources": {name: digest(teacher / name) for name in ("impls/agents/crl.py", "impls/agents/gciql.py", "impls/agents/gcivl.py", "impls/utils/datasets.py")},
        "scope": {"methods": list(METHODS), "bodies": list(BODIES), "sizes": list(SIZES), "seeds": [0, 1, 2], "run_count": len(runs), "saved_checkpoint_count": sum(len(r["saved_checkpoints"]) for r in runs), "all_selected_runs_completed": True, "all_evaluations_on_cpu": all(r["evaluation_protocol"]["eval_on_cpu"] == 1 for r in runs), "nonfinite_training_entry_count": sum(len(r["nonfinite_training_values"]) for r in runs)},
        "interpretation_limits": [
            "All data are historical logs; no checkpoint inference, environment rollout or training was performed.",
            "Early means the first scheduled post-initialization evaluation (100k in this campaign), not the untrained step-1 row. Best is retrospective across recorded trained evaluations and is not an unbiased model-selection improvement; all tied best steps are retained.",
            "Final means last recorded checkpoint (1M); late means exactly 800k/900k/1M. Original campaign summary uses late mean, not final.",
            "All 27 method/environment groups are retained, including improvements and absent deterioration; 10pp is only a descriptive screen.",
            "Map-size comparisons jointly change map, dataset, evaluation tasks and sometimes hyperparameters; they are not causal horizon ablations.",
            "Matching task/episode/environment_seed supports paired historical comparisons; trajectories were not re-executed by this tool.",
            "Only 800k/900k/1M weights are present; early eval logs do not imply early checkpoints can be restored.",
            "GCIVL value-range violations concern predictions; neither small violations nor large scales alone identify the cause of policy failure.",
            "Near-one normalized actor Q loss in CRL/GCIQL is not evidence of no learning: the frozen implementation divides -mean(Q) by stop_gradient(mean(abs(Q))).",
        ],
        "groups": groups, "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"output": str(output), "runs": len(runs), "groups": len(groups), "all_evaluations_on_cpu": result["scope"]["all_evaluations_on_cpu"], "nonfinite_training_entries": result["scope"]["nonfinite_training_entry_count"]}))


if __name__ == "__main__":
    main()
