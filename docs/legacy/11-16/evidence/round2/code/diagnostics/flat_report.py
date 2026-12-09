"""Aggregate the frozen flat-mechanism campaign and render its report.

Strict mode requires all 27 probes and the finite flat_study to be completed.
For an explicitly labelled preview use --allow-partial --output-dir OUTSIDE_CAMPAIGN.
This module reads saved results only; it does not run policies or training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("crl", "gciql", "gcivl")
BODIES = ("antmaze", "humanoidmaze", "pointmaze")
HORIZONS = (1, 25, 100, 500)
DECODERS = ("noise_iid", "noise_hold10", "random_local", "q_local", "q_grid")
RETRIEVAL = ("retrieval_adv", "retrieval_random", "retrieval_mean")
LABELS = {"noise_iid": "独立噪声", "noise_hold10": "保持10步噪声", "random_local": "局部随机", "q_local": "局部最大Q", "q_grid": "全局网格最大Q", "retrieval_adv": "检索转移＋V优势", "retrieval_random": "检索动作随机选", "retrieval_mean": "检索动作取均值"}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"count": 0, "mean": None, "median": None, "p25": None, "p75": None}
    return {"count": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "p25": float(np.quantile(a, .25)), "p75": float(np.quantile(a, .75))}


def matched_future(summary, path):
    """Use exactly the same unclipped 500-step starts at every horizon.

    The Q normalization denominator is recomputed on this common subset for
    each horizon; filtering already-normalized full-stratum ratios is wrong.
    """
    with np.load(path, allow_pickle=False) as loaded:
        a = {key: loaded[key] for key in loaded.files}
    long_mask = (a["requested_offset"] == 500) & (a["actual_offset"] == 500)
    common = np.sort(a["start_index"][long_mask])
    if len(np.unique(common)) != len(common):
        raise ValueError("Duplicate matched starts: " + str(path))
    if not len(common):
        raise ValueError("No unclipped 500-step queries: " + str(path))
    result = {"common_start_count": len(common), "common_start_indices": common.tolist(),
              "common_start_sha256": hashlib.sha256(common.astype("<i8").tobytes()).hexdigest(),
              "selection": "Start indices with requested_offset=actual_offset=500; identical starts retained for actual offsets 1/25/100/500.",
              "normalization": "Each horizon uses mean(abs(min twin Q at clipped actor action)) + 1e-6 on this common subset. Output-space Q gradient includes action-clipping derivative; BC gradient is alpha*(raw mean-data action). These are not network-parameter gradients.",
              "horizons": {}}
    alpha = float(summary["config"]["alpha"])
    for horizon in HORIZONS:
        mask = (a["requested_offset"] == horizon) & (a["actual_offset"] == horizon) & np.isin(a["start_index"], common)
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(a["start_index"][ids])]
        if not np.array_equal(a["start_index"][ids], common):
            raise ValueError(f"Missing shared starts at horizon {horizon}: {path}")
        row = {"queries": len(ids), "actor_data_l2": stats(a["actor_data_l2"][ids]),
               "actor_native_norm": stats(a["actor_native_norm"][ids])}
        if summary["method"] in ("crl", "gciql"):
            q = np.min(a["critic_actor_heads"][ids], axis=-1).astype(np.float64)
            denominator = float(np.mean(np.abs(q)) + 1e-6)
            q_gradient = -a["q_mean_gradient"][ids].astype(np.float64) / denominator
            bc_gradient = alpha * (a["actor_mean"][ids].astype(np.float64) - a["data_action"][ids].astype(np.float64))
            q_norm, bc_norm = np.linalg.norm(q_gradient, axis=-1), np.linalg.norm(bc_gradient, axis=-1)
            defined = bc_norm > 1e-12
            ratio = q_norm[defined] / bc_norm[defined]
            cosine_defined = (q_norm * bc_norm) > 1e-12
            cosine = np.sum(q_gradient[cosine_defined] * bc_gradient[cosine_defined], axis=-1) / (q_norm[cosine_defined] * bc_norm[cosine_defined])
            row.update(q_normalization_denominator=denominator,
                       normalized_q_output_gradient_norm=stats(q_norm), bc_output_gradient_norm=stats(bc_norm),
                       q_to_bc_output_gradient_ratio=stats(ratio),
                       ratio_undefined_count=int((~defined).sum()),
                       loss_gradient_cosine=stats(cosine),
                       loss_gradient_negative_cosine_fraction=float(np.mean(cosine < 0)) if len(cosine) else None)
        else:
            advantage = a["next_value_heads"][ids].astype(np.float64).mean(-1) - a["value_heads"][ids].astype(np.float64).mean(-1)
            log_weight = alpha * advantage
            weights = np.exp(np.minimum(log_weight, np.log(100.)))
            square = float(np.square(weights).sum())
            ess = float(weights.sum()) ** 2 / square if square else 0.
            row.update(awr_advantage=stats(advantage), awr_clipped_weight=stats(weights),
                       awr_near_zero_fraction=float(np.mean(weights < 1e-3)),
                       awr_cap100_fraction=float(np.mean(log_weight >= np.log(100.))),
                       awr_effective_sample_fraction=ess / len(ids))
        result["horizons"][str(horizon)] = row
    return result


def action_energy(path, records):
    with np.load(path, allow_pickle=False) as data:
        actions = data["actions"].astype(np.float64)
        offsets = data["action_offsets"]
    if len(offsets) != len(records) + 1 or offsets[-1] != len(actions):
        raise ValueError("Trajectory offsets differ from record count: " + str(path))
    output = {}
    for i, row in enumerate(records):
        start, stop = int(offsets[i]), int(offsets[i + 1])
        if stop - start != row["steps"]:
            raise ValueError("Actual action count differs from recorded steps")
        squared = np.sum(actions[start:stop] ** 2, axis=-1)
        output[row["task"], row["episode"]] = {"mean_squared_norm": float(squared.mean()), "sum_squared_norm": float(squared.sum()), "steps": len(squared)}
    return output


def pair_condition(root, phase, summary_path, native_energy_cache):
    summary = read(summary_path)
    job = summary["job"]
    native = read(root / "native_cpu" / job / "records.json")
    records = read(summary_path.parent / "records.json")
    native_index = {(r["task"], r["episode"]): r for r in native}
    if job not in native_energy_cache:
        native_energy_cache[job] = action_energy(root / "native_cpu" / job / "trajectories.npz", native)
    native_energy = native_energy_cache[job]
    intervention_energy = action_energy(summary_path.parent / "trajectories.npz", records)
    seen = set()
    paired = []
    for row in records:
        key = row["task"], row["episode"]
        if key in seen:
            raise ValueError(f"Duplicate rollout episode {phase}/{job}/{key}")
        seen.add(key)
        baseline = native_index[key]
        for name in ("env_seed", "actor_seed", "initial_state", "goal", "policy_goal"):
            if baseline[name] != row[name]:
                raise ValueError(f"Paired intervention differs in {name}: {phase}/{job}/{key}")
        paired.append((baseline, row))
    if len(records) != summary["episodes"]:
        raise ValueError("Summary/record episode-count mismatch")
    before = np.asarray([a["success"] for a, _ in paired], bool)
    after = np.asarray([b["success"] for _, b in paired], bool)
    if not np.isclose(after.mean(), summary["success_rate"], atol=1e-12):
        raise ValueError("Summary/record success mismatch")
    changes = {}
    for metric in ("steps", "best_grid_distance", "final_grid_distance", "path_length", "tail_100_displacement", "cell_transitions"):
        changes[metric] = stats([b[metric] - a[metric] for a, b in paired])
    non_success = {}
    def metrics(rows, energy):
        keys = [(r["task"], r["episode"]) for r in rows]
        return {
            "best_grid_progress_cells": float(np.mean([r["initial_grid_distance"] - r["best_grid_distance"] for r in rows])),
            "best_grid_progress_fraction": float(np.mean([(r["initial_grid_distance"] - r["best_grid_distance"]) / r["initial_grid_distance"] for r in rows if r["initial_grid_distance"] > 0])),
            "final_grid_distance_cells": float(np.mean([r["final_grid_distance"] for r in rows])),
            "never_left_start_cell_fraction": float(np.mean([r["never_left_start_cell"] for r in rows])),
            "actual_action_mean_squared_norm_per_episode": float(np.mean([energy[k]["mean_squared_norm"] for k in keys])),
            "actual_action_mean_squared_norm_per_step": sum(energy[k]["sum_squared_norm"] for k in keys) / sum(energy[k]["steps"] for k in keys),
        }
    non_success["native"] = metrics([a for a, _ in paired], native_energy)
    non_success["intervention"] = metrics([b for _, b in paired], intervention_energy)
    non_success["delta"] = {k: non_success["intervention"][k] - v for k, v in non_success["native"].items()}
    return {"phase": phase, "split": "confirmation" if phase.startswith("confirm_") else "pilot",
            "job": job, "method": job.split("__")[0], "seed": int(job.rsplit("__s", 1)[1]),
            "decoder": summary["decoder"], "episode_count": len(records),
            "episode_indices": sorted({r["episode"] for r in records}),
            "native_success": float(before.mean()), "intervention_success": float(after.mean()),
            "delta": float(after.mean() - before.mean()), "rescued": int(np.sum(~before & after)),
            "harmed": int(np.sum(before & ~after)), "both_success": int(np.sum(before & after)),
            "pairing_checks": {name: True for name in ("env_seed", "actor_seed", "initial_state", "goal", "policy_goal")},
            "paired_metric_changes": changes,
            "paired_non_success_metrics": non_success,
            "metric_scope": "Grid progress is (initial minus best attained BFS-cell distance), normalized by initial distance for the fraction. It is a privileged descriptive metric, not a control input. Action squared norm uses only saved physically executed actions, no inactive padding; per-episode and per-step weighting are separated.",
            "records_sha256": sha(summary_path.parent / "records.json"),
            "source_summary": str(summary_path.relative_to(root)),
            "scope": "Actions do not use map information or simulated future transitions. MazeGraph is used only for post-hoc trajectory metrics; inherited raw-summary oracle_scope is not applicable to this intervention."}


def reference_hiql(history):
    root = Path(history["baseline_root"])
    selection_path = root / "attempt_selection.json"
    if not selection_path.exists():
        return {"available": False, "reason": "Original historical source unavailable."}
    selection = read(selection_path)
    controls = []
    for seed in range(3):
        key = f"hiql/antmaze-giant-navigate-v0/seed_{seed:03d}"
        p = root / "runs" / key / f"attempt_{selection[key]:03d}" / "artifacts"
        flags = read(p / "flags.json")
        with (p / "train.csv").open(newline="") as stream:
            row = list(csv.DictReader(stream))[-1]
        controls.append({"seed": seed, "step": int(row["step"]), "discount": flags["agent"]["discount"],
                         "gc_negative": flags["agent"]["gc_negative"],
                         "validation_value": {k: float(v) for k, v in row.items() if k.startswith("validation/value/")},
                         "train_csv_sha256": sha(p / "train.csv"), "flags_sha256": sha(p / "flags.json")})
    return {"available": True, "method": "hiql", "env": "antmaze-giant-navigate-v0", "runs": controls,
            "scope": "A scale reference from original logs, not a controlled architecture ablation; objectives and training recipes differ."}


def collect(root, allow_partial):
    config, history, inventory = read(root / "config.json"), read(root / "history.json"), read(root / "inventory.json")
    expected = {r["id"] for r in inventory["selected"]}
    if len(expected) != 27:
        raise ValueError("Expected 27 selected giant checkpoints")
    study = read(root / "flat_study_status.json") if (root / "flat_study_status.json").exists() else {"status": "missing"}
    problems, probes, native, conditions = [], [], [], []
    for job in sorted(expected):
        p = root / "flat_probe" / job
        if not all((p / name).exists() for name in ("status.json", "summary.json", "arrays.npz")) or read(p / "status.json")["status"] != "completed":
            problems.append("incomplete_probe:" + job)
            continue
        summary = read(p / "summary.json")
        probes.append({"job": job, "method": summary["method"], "env": summary["env"], "seed": int(job.rsplit("__s", 1)[1]),
                       "source_summary": str((p / "summary.json").relative_to(root)), "summary": summary,
                       "arrays_sha256": sha(p / "arrays.npz"), "matched_future": matched_future(summary, p / "arrays.npz")})
    for body in BODIES:
        hashes = {p["matched_future"]["common_start_sha256"] for p in probes if p["env"].startswith(body)}
        if len(hashes) > 1:
            raise ValueError("Common horizon start sets differ across seeds/methods: " + body)
    expected_native = {job for job in expected if "pointmaze" in job}
    for job in sorted(expected_native):
        p = root / "native_cpu" / job
        if not (p / "summary.json").exists() or not (p / "status.json").exists() or read(p / "status.json")["status"] != "completed":
            problems.append("incomplete_native:" + job)
            continue
        summary = read(p / "summary.json")
        if not summary.get("episode_reproduction", {}).get("all_success_and_lengths_exact"):
            raise ValueError("Original native episode reproduction failed: " + job)
        native.append(summary)
    promotions = read(root / "promotion_decisions.json") if (root / "promotion_decisions.json").exists() else {"decisions": [], "status": "pending"}
    retrieval_protocol = read(root / "adaptive_retrieval_protocol.json") if (root / "adaptive_retrieval_protocol.json").exists() else None
    retrieval_status = read(root / "retrieval_study_status.json") if (root / "retrieval_study_status.json").exists() else {"status": "missing"}
    retrieval_promotion = read(root / "retrieval_promotion.json") if (root / "retrieval_promotion.json").exists() else None
    if study.get("status") != "completed":
        problems.append("flat_study_not_completed")
    if not (root / "promotion_decisions.json").exists():
        problems.append("promotion_decisions_missing")
    required_phases = {}
    for decoder in DECODERS:
        methods = METHODS if not decoder.startswith("q_") else METHODS[:2]
        required_phases["pilot_" + decoder + "_cpu"] = {j for j in expected_native if j.split("__")[0] in methods}
    for decision in promotions["decisions"]:
        if decision["promoted"]:
            phase = "confirm_" + decision["method"] + "_" + decision["decoder"] + "_cpu"
            required_phases[phase] = {j for j in expected_native if j.startswith(decision["method"] + "__")}
    if retrieval_protocol is not None:
        if retrieval_status.get("status") != "completed":
            problems.append("retrieval_study_not_completed")
        if retrieval_promotion is None:
            problems.append("retrieval_promotion_missing")
        for decoder in RETRIEVAL:
            required_phases["pilot_" + decoder + "_cpu"] = {j for j in expected_native if j.startswith("gcivl__")}
        if retrieval_promotion and retrieval_promotion["promoted"]:
            required_phases["confirm_gcivl_retrieval_adv_cpu"] = {j for j in expected_native if j.startswith("gcivl__")}
    native_energy_cache = {}
    for phase, jobs in required_phases.items():
        for job in sorted(jobs):
            p = root / phase / job
            if not (p / "summary.json").exists() or not (p / "status.json").exists() or read(p / "status.json")["status"] != "completed":
                problems.append("incomplete_rollout:" + phase + "/" + job)
                continue
            conditions.append(pair_condition(root, phase, p / "summary.json", native_energy_cache))
    groups = []
    for split in ("pilot", "confirmation"):
        for method in METHODS:
            for decoder in (*DECODERS, *RETRIEVAL):
                rows = [r for r in conditions if (r["split"], r["method"], r["decoder"]) == (split, method, decoder)]
                if not rows:
                    continue
                rows.sort(key=lambda r: r["seed"])
                non_success = {part: {metric: float(np.mean([r["paired_non_success_metrics"][part][metric] for r in rows])) for metric in rows[0]["paired_non_success_metrics"][part]} for part in ("native", "intervention", "delta")}
                groups.append({"split": split, "method": method, "decoder": decoder, "seed_count": len(rows),
                               "all_three_seeds": len(rows) == 3, "native_mean": float(np.mean([r["native_success"] for r in rows])),
                               "intervention_mean": float(np.mean([r["intervention_success"] for r in rows])),
                               "mean_gain": float(np.mean([r["delta"] for r in rows])),
                               "seed_gains": [r["delta"] for r in rows], "seeds_improved": sum(r["delta"] > 0 for r in rows),
                               "paired_episodes": sum(r["episode_count"] for r in rows),
                               "rescued": sum(r["rescued"] for r in rows), "harmed": sum(r["harmed"] for r in rows),
                               "paired_non_success_metrics": non_success, "seeds": rows})
    if not allow_partial and problems:
        raise RuntimeError("Refusing final report before completion: " + "; ".join(problems))
    decoder_audits = [read(p) for p in sorted((root / "analysis" / "decoder_audits").glob("*/summary.json")) if (p.parent / "status.json").exists() and read(p.parent / "status.json")["status"] == "completed"]
    return {"schema_version": 1, "complete": not problems, "preview": allow_partial, "incomplete_items": problems,
            "campaign": str(root), "config": config, "study_status": study,
            "source_hashes": {name: sha(root / name) for name in ("config.json", "history.json", "inventory.json")},
            "counts": {"historical_models": len(history["runs"]), "probes": len(probes), "probe_queries": sum(p["summary"]["total_queries"] for p in probes),
                       "native_models": len(native), "native_episodes": sum(n["episodes"] for n in native),
                       "intervention_models": len(conditions), "intervention_episodes": sum(r["episode_count"] for r in conditions)},
            "history_groups": history["groups"], "hiql_scale_reference": reference_hiql(history),
            "probes": probes, "native": native, "intervention_groups": groups, "promotion_decisions": promotions,
            "adaptive_retrieval": {"protocol": retrieval_protocol, "status": retrieval_status, "promotion": retrieval_promotion},
            "decoder_post_audits": decoder_audits,
            "goal_sampling": read(root / "analysis" / "goal_sampling.json") if (root / "analysis" / "goal_sampling.json").exists() else None}, history


def figures(output, aggregate, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = "Noto Sans CJK SC" if "Noto Sans CJK SC" in available else "DejaVu Sans"
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130, "savefig.dpi": 180})
    directory = output / "analysis" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    colors = ("#2878a6", "#d17a22", "#4b9866")
    files = []

    def save(fig, name):
        if aggregate["preview"]:
            fig.text(.5, .005, "预览：实验未全部完成时不作最终结论", ha="center", color="#b65020", fontsize=9)
        fig.savefig(directory / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        files.append("analysis/figures/" + name)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.1]}, constrained_layout=True)
    for r in history["runs"]:
        if r["method"] == "crl" and r["environment"] == "pointmaze-medium-navigate-v0":
            curve = [v for v in r["eval_curve"] if v["step"] > 1]
            axes[0].plot([v["step"] / 1000 for v in curve], [v["success"] * 100 for v in curve], "o-", ms=4, color=colors[r["seed"]], label=f"seed {r['seed']}")
    axes[0].set(title="CRL PointMaze-medium：三个seed均明显退化", xlabel="训练更新步数（千）", ylabel="成功率（%）", ylim=(0, 100))
    axes[0].legend(frameon=False)
    grid = np.zeros((9, 3))
    names = []
    for i, (body, size) in enumerate((b, s) for b in BODIES for s in ("medium", "large", "giant")):
        names.append(body.replace("maze", "").capitalize() + " / " + size)
        for j, method in enumerate(METHODS):
            g = next(g for g in history["groups"] if g["method"] == method and g["environment"] == f"{body}-{size}-navigate-v0")
            grid[i, j] = 100 * g["final_minus_early"]["mean"]
    im = axes[1].imshow(grid, cmap="RdBu", vmin=-40, vmax=40, aspect="auto")
    axes[1].set(xticks=range(3), xticklabels=[m.upper() for m in METHODS], yticks=range(9), yticklabels=names, title="完整对照：1M − 100k（百分点）")
    for i in range(9):
        for j in range(3):
            axes[1].text(j, i, f"{grid[i,j]:+.1f}", ha="center", va="center", color="white" if abs(grid[i,j]) > 23 else "black")
    fig.colorbar(im, ax=axes[1], label="三个seed平均变化", fraction=.04)
    save(fig, "01_history_and_controls.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)
    for ax, body in zip(axes, BODIES):
        for r in history["runs"]:
            if r["method"] == "gcivl" and r["environment"] == body + "-giant-navigate-v0":
                timeline = r["gcivl_value_range"]["timeline"]
                ax.plot([x["step"] / 1000 for x in timeline], [x["validation"]["v_mean"] for x in timeline], color=colors[r["seed"]], label=f"seed {r['seed']}")
        ax.axhspan(-200, 0, color="#a7c6aa", alpha=.3, label="回报参考范围[-200,0]")
        ax.axhline(0, color="gray", lw=.7)
        ax.set_yscale("symlog", linthresh=200)
        ax.set(title="GCIVL " + body.replace("maze", "").capitalize() + "-giant", xlabel="训练更新步数（千）", ylabel="验证V均值（分段对数坐标）")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "02_gcivl_value_scale.png")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for row, method in enumerate(METHODS[:2]):
        for col, body in enumerate(BODIES):
            ax = axes[row, col]
            probes = [p for p in aggregate["probes"] if p["method"] == method and p["env"].startswith(body)]
            for probe in probes:
                vals = [probe["matched_future"]["horizons"][str(h)]["q_to_bc_output_gradient_ratio"]["median"] for h in HORIZONS]
                ax.plot(range(4), vals, "o-", color=colors[probe["seed"]], label=f"seed {probe['seed']}")
            ax.axhline(1, color="gray", ls="--", lw=.8)
            ax.set_yscale("log")
            n = probes[0]["matched_future"]["common_start_count"] if probes else 0
            ax.set(xticks=range(4), xticklabels=HORIZONS, title=f"{method.upper()} / {body.replace('maze','').capitalize()}（同起点n={n}）", xlabel="轨迹中的真实未来步数", ylabel="Q项／BC项梯度范数比（中位数）")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("同一批起点比较监督跨度：动作／actor输出空间梯度，非参数梯度", fontsize=12)
    save(fig, "03_matched_future_signal.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True, constrained_layout=True)
    panels = [("crl", DECODERS), ("gciql", DECODERS), ("gcivl", DECODERS[:3]), ("gcivl", RETRIEVAL)]
    for ax, (method, decoders) in zip(axes.flat, panels):
        for split, shift, color, label in (("pilot", -.12, "#9b9b9b", "探索0–9回合"), ("confirmation", .12, "#2673a8", "确认10–49回合")):
            for j, decoder in enumerate(decoders):
                group = next((g for g in aggregate["intervention_groups"] if (g["split"], g["method"], g["decoder"]) == (split, method, decoder) and g["all_three_seeds"]), None)
                if group is None:
                    continue
                xs = [j + shift + (seed - 1) * .035 for seed in range(3)]
                ax.scatter(xs, np.array(group["seed_gains"]) * 100, s=26, color=color, alpha=.8)
                ax.plot([j + shift - .09, j + shift + .09], [group["mean_gain"] * 100] * 2, color=color, lw=3)
            ax.scatter([], [], color=color, label=label)
        ax.axhline(0, color="black", lw=.8)
        adaptive = "（探索性追加）" if decoders == RETRIEVAL else ""
        ax.set(title=method.upper() + " / PointMaze-giant" + adaptive, xticks=range(len(decoders)), xticklabels=[LABELS[d] for d in decoders], ylabel="相对相同回合原策略的提升（百分点）")
        ax.tick_params(axis="x", labelrotation=30)
        ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("动作选择不使用地图、不模拟未来、不训练：点为3个seed，横线为均值", fontsize=12)
    save(fig, "04_action_interventions.png")
    return files


def percent(x):
    return f"{100*x:.1f}%"


def make_report(output, data, history, figure_paths):
    count = data["counts"]
    title = "CRL / GCIQL / GCIVL：从训练、监督与动作选择重新定位瓶颈"
    lines = ["# " + title, "", "> " + ("临时预览；尚未完成的实验不作最终结论。" if data["preview"] else "完成版；结果来自冻结checkpoint与原训练日志，没有训练更新。"), "",
             "这轮把问题从high actor／规划接口扩展到三个更基础的环节：训练是否保持有效、价值是否提供可用的局部信号、策略是否把已有信息变成了好动作。低成功率不再作为排除一个方法的理由。", "",
             f"历史部分包含{count['historical_models']}个模型（3方法×3形态×3地图规模×3seed）；冻结探针完成{count['probes']}/27个giant模型、{count['probe_queries']:,}个查询。PointMaze原策略完成{count['native_models']}/9个模型、{count['native_episodes']:,}个回合复现，动作干预已有{count['intervention_episodes']:,}个回合。", "",
             "## 1. 训练更多，离线指标更好，实际导航却可能更差", "",
             "CRL PointMaze-medium的三个seed在100k时平均成功率69.2%，1M时降到30.7%。早晚使用完全相同的评测环境seed：750个配对回合里316个早期成功后来失败，只有27个早期失败后来成功。它不是只在giant地图上出现的长程困难。", "",
             "同时，验证contrastive loss平均只从0.006879变到0.006872，categorical accuracy从2.47%变到2.96%。这些常用离线指标没有提示闭环能力的大幅丢失。值得研究的问题是：训练目标持续改善的内容，是否仍是行动真正需要的内容。", "",
             "完整对照也很重要：CRL的Ant/Humanoid六组从100k到1M均净提高。训练越久越差并不是所有方法／环境的共同规律。下面右图保留所有27组，而不是只展示最坏案例。", "",
             f"![训练退化与完整负例对照]({figure_paths[0]})", "",
             "CRL日志里约99.9023%的binary accuracy并不代表高质量任务判断：batch_size=1024时，将1024×1024身份标签的每一对都预测为负，就有1023/1024≈99.9023%的准确率。近1的归一化actor Q loss也不能解释为没有学习，其数值受损失归一化公式影响。", "",
             "100k权重没有保存，当前不能直接交换早晚actor／critic来定位责任；这一机制实验需要后续受控复现。最佳历史分数是事后诊断，不是已经实现的无偏早停收益。", "",
             "## 2. GCIVL存在严重值尺度漂移，但它不能解释全部失败", "",
             "GCIVL AntMaze-giant使用{-1,0}奖励和gamma=0.995，对应可实现折扣回报参考范围[-200,0]。三个seed的1M验证V均值却约为11,385、12,053、9,750；值域极值超过参考尺度的100倍，验证value loss达到约17万–28万。预测网络并没有硬性值域约束，但这个量级已值得针对性检查。", "",
             "这里需要看时间顺序：Ant-giant在100k时成功率已经接近0，而验证值域超过10倍尺度的时间分别是480k、455k、545k。后期漂移可能破坏监督，却不能单独解释最早的失败。Point-giant同样几乎全失败，但没有同等级值膨胀；这是一条重要反证。", "",
             f"![GCIVL值尺度与不同形态对照]({figure_paths[1]})", ""]
    if data["hiql_scale_reference"]["available"]:
        ref = data["hiql_scale_reference"]["runs"]
        vmins = [r["validation_value"]["validation/value/v_min"] for r in ref]
        losses = [r["validation_value"]["validation/value/value_loss"] for r in ref]
        lines += [f"同量级参考：HIQL Ant-giant同样使用gamma=.995及负奖励，其1M验证v_min为{min(vmins):.2f}至{max(vmins):.2f}，value loss为{min(losses):.2f}至{max(losses):.2f}。这表明略微越过-200与GCIVL的巨大漂移应分别讨论；不同算法的损失定义与训练配方仍不同，这不是纯架构消融。", ""]
    lines += ["## 3. 远目标是否还能提供动作层面的有效指导", "",
              "探针从验证轨迹取未来1、25、100、500步的目标。直接比较原分组会混入轨迹末尾截断：标为500步的目标，有时实际上只有几十步。因此下图只保留真实还有500步的共同起点，并在每个跨度重新计算Q归一化分母。三个seed分别展示。", "",
              "纵轴是归一化Q项与BC项对动作／actor原始均值输出的梯度范数比。它衡量局部输出空间中两个目标的相对作用，不等于参数梯度，不表示哪个方向一定正确，也不能单凭比值大就推断优化有益。轨迹未来步数不是最短路距离，更不是当前策略达到目标所需步数。", "",
              f"![共同起点的跨度监督诊断]({figure_paths[2]})", "",
              "| 方法／形态 | 共同起点数 | 1步梯度比中位数（seed 0/1/2） | 500步梯度比中位数（seed 0/1/2） |", "|---|---:|---|---|"]
    for method in METHODS[:2]:
        for body in BODIES:
            probes = sorted([p for p in data["probes"] if p["method"] == method and p["env"].startswith(body)], key=lambda p: p["seed"])
            if not probes:
                continue
            vals = [[p["matched_future"]["horizons"][str(h)]["q_to_bc_output_gradient_ratio"]["median"] for p in probes] for h in (1, 500)]
            lines.append(f"| {method.upper()}／{body.replace('maze','')} | {probes[0]['matched_future']['common_start_count']} | " + " / ".join(f"{x:.3g}" for x in vals[0]) + " | " + " / ".join(f"{x:.3g}" for x in vals[1]) + " |")
    if data["goal_sampling"] is not None:
        lines += ["", "实际目标采样跨度也做了数据检查：依据训练集真实轨迹边界，每环境新抽25万次，并复刻原uniform／geometric时间公式。下表中的value仅指条件于‘未来轨迹目标’分支的分布，不能当成全部value训练目标。", "",
                  "| 形态 | actor平均未来步数 | value未来分支平均步数 | actor超过500步 | value未来分支超过500步 |", "|---|---:|---:|---:|---:|"]
        for env, row in data["goal_sampling"]["environments"].items():
            actor, value = row["actor_uniform_future"], row["value_conditional_geometric_future"]
            lines.append(f"| {env.split('-')[0]} | {actor['mean']:.1f} | {value['mean']:.1f} | {percent(actor['fraction_over_500'])} | {percent(value['fraction_over_500'])} |")
        lines += ["", "CRL的value目标全部来自该未来分支；GCIQL/GCIVL还混合20%当前目标、30%随机目标，未来分支占50%。随机目标没有统一的同轨迹未来步数，因此不能简单把上表理解成value只见短目标。跨度差异为监督匹配提供了具体线索，尚未证明它是失败原因。[采样原始结果](analysis/goal_sampling.json)。"]
    lines += ["", "观察到的模式是：GCIQL的相对Q指导随跨度显著减弱，500步时Ant/Humanoid的比值中位数约0.06–0.08，Point约0.66–0.79；CRL也下降，但程度和绝对尺度不同。这提示检查归一化、目标采样和动作监督的匹配关系。它还不能证明‘长目标没有梯度’：比值同时受Q项、BC项和归一化分母影响；跨度也伴随目标位置、状态与行为变化。", "",
              "GCIVL没有Q actor损失，所以没有放进上面的Q／BC比值图。其AWR使用V(next,g)−V(s,g)并进行指数加权。下表展示真实500步目标、相同起点子集的权重分布；每格保留seed0/1/2。", "",
              "| GCIVL形态 | 权重接近0（<0.001） | 权重触及100上限 | 有效样本比例 |", "|---|---|---|---|"]
    for body in BODIES:
        probes = sorted([p for p in data["probes"] if p["method"] == "gcivl" and p["env"].startswith(body)], key=lambda p: p["seed"])
        if probes:
            values = [" / ".join(percent(p["matched_future"]["horizons"]["500"][key]) for p in probes) for key in ("awr_near_zero_fraction", "awr_cap100_fraction", "awr_effective_sample_fraction")]
            lines.append(f"| {body.replace('maze','')} | " + " | ".join(values) + " |")
    lines += ["", "Ant的权重几乎被推向‘接近0’或‘顶到100’两个极端，显示出值得追踪的监督形态；但有效样本比例不是正确性指标，较高ESS也不代表权重方向正确。Point没有同等级值膨胀却也失败，仍需分别测试监督与执行原因。", "",
              "## 4. 不训练，只改变动作选择，能否释放已有能力", "",
              "五个固定干预分别是每步独立噪声、持续10步的噪声、局部候选随机选、局部候选最大Q、全局网格候选最大Q。所有动作选择都不读取地图、不模拟未来转移、不更新模型参数，最终目标、起点、环境seed、actor seed和回合预算保持配对一致。分析代码会读取地图来计算事后轨迹指标，这不参与动作选择。", "",
              "先用每任务episode 0–9做探索：三seed平均至少提高10个百分点，且至少两个seed改善，才进入episode 10–49的确认。确认时不改干预参数。这是同一benchmark内、分开回合的确认，训练seed和任务仍相同，不等于跨任务泛化。", "",
              f"![动作干预配对结果]({figure_paths[3]})", "",
              "| 阶段 | 方法 | 动作方式 | 配对原策略 | 干预 | 平均变化 | 三seed变化（百分点） | 救回／损害 |", "|---|---|---|---:|---:|---:|---|---:|"]
    for g in data["intervention_groups"]:
        if not g["all_three_seeds"]:
            continue
        lines.append(f"| {'确认' if g['split']=='confirmation' else '探索'} | {g['method'].upper()} | {LABELS[g['decoder']]} | {percent(g['native_mean'])} | {percent(g['intervention_mean'])} | {100*g['mean_gain']:+.1f}pp | " + " / ".join(f"{100*x:+.1f}" for x in g["seed_gains"]) + f" | {g['rescued']}／{g['harmed']} |")
    confirmations = [g for g in data["intervention_groups"] if g["split"] == "confirmation" and g["all_three_seeds"]]
    if confirmations:
        lines += ["", "确认阶段的观察：", ""]
        for g in confirmations:
            lines += [f"- {g['method'].upper()}＋{LABELS[g['decoder']]}：配对原策略{percent(g['native_mean'])}，干预{percent(g['intervention_mean'])}，平均{100*g['mean_gain']:+.1f}个百分点；{g['seeds_improved']}/3个seed改善。这是该固定干预在保留回合上的结果。"]
        lines += ["", "CRL的持续扰动能改善这批任务，说明原本的失败有一部分可以通过改变行动过程解除；它仍远未达到普遍解决giant任务的程度。另一方面，探索阶段局部最大Q让CRL从34.7%降到22.7%，全局网格最大Q降到0.7%；GCIQL/GCIVL在初始噪声／动作候选干预中没有救回成功回合。现有结果不支持‘只要更充分最大化当前Q，就会出现大幅改善’这一解释。"]
    elif data["complete"]:
        lines += ["", "本轮没有完整确认的提升；若没有干预达到预设晋级标准，不将探索阶段的波动描述为已稳定改善。"]
    else:
        lines += ["", "确认阶段尚未完成，目前不能把探索阶段的提升描述为已确认收益。"]
    if data["adaptive_retrieval"]["protocol"] is not None:
        lines += ["", "**探索性追加：把GCIVL的V接到训练转移检索上。** GCIVL没有Q，因而不能用上述Q动作搜索检查其策略提取。观察初始结果后，我们追加了三个检索解码条件；这不是最初预先登记的一组实验。每步只从训练npz按XY寻找32个最近的实际转移，再分别按V(s_i′,g)−V(s_i,g)选动作、均匀随机选动作、或将32个动作取均值。三种条件使用相同候选构造规则，轨迹分叉后查询状态可以不同。", "",
                  "这是对actor的纯检索替换，没有原actor动作候选或原策略兜底，不是标准GCIVL只调一个超参数。邻居的实际后继是当前状态后果的代理，不能当成当前状态执行候选动作的真实模拟器结果。XY近邻可能忽略非XY状态差异、甚至跨越障碍；动作均值也不一定是数据中真实记录过的动作。索引不使用验证数据，动作选择不使用地图。", "",
                  "追加实验复用已用于初始探索的episode0–9；仅优势检索达到平均+10pp且至少两个seed改善时，才在GCIVL尚未用于此选择的episode10–49确认。指标和晋级记录见[追加协议](adaptive_retrieval_protocol.json)、[追加晋级结果](retrieval_promotion.json)。这提供针对GCIVL策略提取的另一个检查，但仍不等于证明V本身足以可靠规划。"]
    lines += ["", "**0成功也要继续看实际行为。** 下表保留CRL确认和GCIVL检索探索中的进度、停滞与动作规模。每格为配对原策略→干预，均为三个seed平均。最佳路线进度=(初始格子距离−过程中最小格子距离)/初始距离；它衡量曾经接近了多少，不能保证能到终点。动作平方范数只从实际执行轨迹计算，排除批处理padding。", "",
              "| 方法／条件 | 最佳路线进度 | 最终距目标（格） | 从未离开起点格比例 | 每步动作平方范数 |", "|---|---:|---:|---:|---:|"]
    for g in data["intervention_groups"]:
        if not g["all_three_seeds"] or not (g["split"] == "confirmation" or g["decoder"] in RETRIEVAL):
            continue
        before, after = g["paired_non_success_metrics"]["native"], g["paired_non_success_metrics"]["intervention"]
        fields = []
        for key in ("best_grid_progress_fraction", "final_grid_distance_cells", "never_left_start_cell_fraction", "actual_action_mean_squared_norm_per_step"):
            formatter = percent if "fraction" in key else lambda x: f"{x:.3g}"
            fields.append(formatter(before[key]) + "→" + formatter(after[key]))
        lines.append(f"| {g['method'].upper()}／{LABELS[g['decoder']]} | " + " | ".join(fields) + " |")
    retrieval_groups = [g for g in data["intervention_groups"] if g["decoder"] in RETRIEVAL and g["all_three_seeds"]]
    if len(retrieval_groups) == 3 and all(g["intervention_mean"] == 0 for g in retrieval_groups):
        lines += ["", "三个检索条件最终均为0成功，没有晋级确认。上表仍能区分它们是否移动得更多、是否曾经更接近目标；这些变化不应被0成功率抹掉，也不能升级为已解决任务。当前结论只是否定这三个具体局部检索解码器已打通giant任务，并未排除多步拼接或更合适的支持域建模。"]
        indexed = {g["decoder"]: g["paired_non_success_metrics"] for g in retrieval_groups}
        adv, random, mean = indexed["retrieval_adv"], indexed["retrieval_random"], indexed["retrieval_mean"]
        lines += ["", f"具体而言，随机检索把从未离开起点格的比例从{percent(random['native']['never_left_start_cell_fraction'])}降到{percent(random['intervention']['never_left_start_cell_fraction'])}，但仍未到达终点；优势检索的最佳路线进度从{percent(adv['native']['best_grid_progress_fraction'])}降到{percent(adv['intervention']['best_grid_progress_fraction'])}；动作均值检索则有{percent(mean['intervention']['never_left_start_cell_fraction'])}的回合从未离开起点格。三种同为0%的条件，行为机制显然不同。"]
    audits = data["decoder_post_audits"]
    if audits:
        mismatches = sum(a["saved_action_check"]["mismatch_count"] for a in audits)
        ties = [a["ties"]["exact_max_multiple_distinct_action_fraction"] for a in audits]
        lines += ["", f"另对局部最大Q的{len(audits)}个模型抽样复算了{sum(a['queries'] for a in audits):,}条真实执行前状态：保存动作与重算选择有{mismatches}条不一致。不同动作恰好并列最高Q的比例为{min(ties):.1%}–{max(ties):.1%}；因此在这批抽样状态中，没有证据将结果归因于并列时取第一项。裁剪产生的重复动作并列另行统计，不能与方向不同的动作平局混淆。此检查针对样本，不能证明所有未抽取状态都没有平局。"]
    lines += ["", "这些干预有明确的解释边界：", "",
              "- 最大Q候选可能落在数据支持不足的动作区域；分数更高不等于真实效果更好。全局Q网格没有random_grid对照，不能把其变化单独归因于价值判断。", 
              "- q_local与random_local使用相同候选构造规则，但轨迹分叉后面对的状态不同；动作裁剪会产生重复候选，random_local按候选项均匀采样。精确Q并列时argmax选择第一项，抽样事后检查见上文。",
              "- 独立噪声与保持噪声只匹配裁剪前边际标准差0.25，并不匹配实际动作能量、位移或轨迹。两者差异只能作为时间相关扰动有影响的线索。",
              "- 噪声有效不代表策略已经学会多模态规划，也不证明HRM是必要方案。原actor使用固定方差；本实验没有学习新的分布。",
              "- 原始flat rollout summary继承的oracle_scope字段是公共模板，不适用于本轮动作干预；以protocol.json和本报告的实际执行语义为准。", "",
              "## 5. 下一步可以沿哪些更广的研究问题推进", "",
              "以下方向尚未在本轮执行，不能写成已得到的实验结论。", "",
              "| 方向 | 要区分的解释 | 下一项有辨识力的实验 |", "|---|---|---|",
              "| 数据片段拼接（stitching） | 数据里有分段路径，但训练没有学会跨轨迹组合；或根本缺少可靠连接 | 数据支持图／多步路径检索与真实局部可执行性联合检查，区分连通性与策略组合能力 |",
              "| 数据支持域 | 高Q候选真实有效，还是在利用外推误差 | 记录候选与数据动作支持程度，加入同候选随机、受支持约束及价值无关对照 |",
              "| 离线指标与早停 | 指标漏掉actor退化，还是critic发生决策相关变化 | 受控复现保留早期checkpoint，交叉交换actor／critic，设置独立模型选择任务 |",
              "| 策略模式与持续性 | 单峰均值产生坏动作，还是短期动作缺少持续性 | 学习分模式动作／短动作段，并与等计算、等扰动预算的简单方法对比 |",
              "| 值稳定性 | 值域漂移破坏AWR监督，还是与初始失败并存 | 有界参数化／目标稳定化的受控重训，跟踪漂移发生前后的局部任务能力 |",
              "| 监督跨度 | 长跨度目标缺少可用动作信号，还是数据目标本身多解 | 分跨度采样与多步监督消融，保留相同状态子集、数据量和训练预算 |", "",
              "这里暂不以引入HRM作为前提。先找出可重复、能被定向修复的机制，再决定迭代推理结构应承担哪一部分工作。", "",
              "## 复现与证据入口", "",
              "- [复现说明](REPRODUCE.md)", "- [原始历史审计](history.json)", "- [冻结模型选择与来源](inventory.json)",
              "- [预先保存的实验配置](config.json)", "- [结构化汇总及逐seed结果](analysis/aggregate.json)",
              "- [晋级决策](promotion_decisions.json)", "- [独立完整性核验](analysis/verification.json)", "",
              "- [Q候选并列与保存动作的事后审计目录](analysis/decoder_audits/)", "",
              "本报告不会把GPU静态探针当成CPU闭环复现。PointMaze原策略以原CPU配置逐回合检查成功和长度；干预配对同时核对初始状态、环境seed、actor seed及目标。原checkpoint、数据和训练日志均保持只读。"]
    if data["preview"]:
        lines += ["", "预览尚未完成项目：", "", *["- " + p for p in data["incomplete_items"]]]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    reproduce = """# 复现说明

所有方法使用原来训练好的1M checkpoint。本轮训练更新数为0。历史分析使用原始eval.csv、eval_episodes.csv、train.csv和flags.json；按attempt_selection.json选择有效attempt。CRL Ant-medium seed0的有效attempt是001。

## 环境与输入

使用原brain_nav Python环境及冻结的source/impls、source/ogbench。原数据与checkpoint路径、哈希见inventory.json；原训练软件版本见历史baseline的campaign.json。分析代码入口为diagnostics；报告源代码和此次运行使用的冻结probe_source／rollout_source应一起保存。

下面是本机可用的命令模板。将AUDIT_RUN末尾替换为一个尚不存在的目录名；禁止覆盖本次结果，也不要把输出写回原baseline目录。跨机器复现需迁移原冻结源码、数据、checkpoint、原CSV并显式更新配置路径。

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/eai/Research/Navigation/baselines
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MUJOCO_GL=egl
AUDIT_PY=/home/eai/Tools/miniforge3/envs/brain_nav/bin/python
AUDIT_RUN=/data/qijunrong/06-RL/offline-rl/exp/baseline/diagnostics_flat_reproduction_UNIQUE
"$AUDIT_PY" -m diagnostics.cli inventory --config /home/eai/Research/Navigation/baselines/configs/flat_mechanisms.json --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.flat_history --baseline-root /data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_v1_20261030_s012 --output "$AUDIT_RUN/history.json"
"$AUDIT_PY" -m diagnostics.runner --campaign "$AUDIT_RUN" --phase flat_probe --source-name probe_source
"$AUDIT_PY" -m diagnostics.flat_study --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.retrieval_study --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.flat_sampling --campaign "$AUDIT_RUN"
for AUDIT_METHOD in crl gciql; do
  for AUDIT_SEED in 0 1 2; do
    AUDIT_JOB="${AUDIT_METHOD}__pointmaze-giant-navigate-v0__s${AUDIT_SEED}"
    "$AUDIT_PY" -m diagnostics.flat_decode_audit --campaign "$AUDIT_RUN" --job "$AUDIT_JOB" --output "$AUDIT_RUN/analysis/decoder_audits/$AUDIT_JOB" --queries 256 --seed 173329
  done
done
"$AUDIT_PY" -m diagnostics.flat_report --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.flat_verify --campaign "$AUDIT_RUN"
```

inventory命令接收--config及--campaign，并将配置和冻结模型来源写入新目录。flat_probe在GPU上进行静态网络查询；CPU rollout继续使用原eval_on_cpu=1。GPU调度上限为每GPU两个worker；flat_study通过runner以4个CPU worker运行。CPU亲和性和具体命令保存在scheduler及日志中。不得将GPU探针的数值恒等检查解释成CPU轨迹复现。

## 查询和选择规则

27个冻结模型：CRL/GCIQL/GCIVL × Ant/Humanoid/Point giant × seeds0/1/2。每模型512个固定验证起点，四种未来跨度和一个随机目标分组，共2560次查询。未来目标截断及真实offset保存在arrays.npz。报告比较跨度时只取actual_offset=500的共同起点，再严格匹配actual_offset=1/25/100/500；每个跨度用该共同子集重新计算mean(abs(minQ))+1e-6，不能直接过滤原全分组已经归一化的比值。

报告中的梯度是动作／actor均值输出空间梯度，包含动作裁剪导数。BC项使用固定单位方差下alpha*(raw_mean-data_action)。未乘actor Jacobian、未跨batch累积，所以不是参数梯度诊断。GCIVL使用其原始V(next,g)-V(s,g)的AWR形式，诊断以float64稳定计算权重并截断到100，不重放float32优化步骤。

PointMaze原策略：每任务50回合，5任务，9模型共2250回合。干预探索使用每任务episode0–9；三seed平均至少提高10个百分点、至少两个seed改善才晋级。确认使用从未用于该晋级决策的episode10–49，保持干预参数。原策略和干预逐回合核对env_seed、actor_seed、initial_state、goal及policy_goal；成功和长度的原始复现检查存于native summary。确认回合与探索回合分开汇报，不将筛选后的探索均值当确认收益。

五种干预固定为noise_iid、noise_hold10、random_local、q_local、q_grid。前两者裁剪前std=.25，后者保持10步。局部候选为actor动作加{-0.25,0,0.25}二维笛卡尔积后裁剪；全局候选是原actor动作与25个绝对动作格点{-1,-.5,0,.5,1}²的并集，按候选项保留，并非对actor动作作全局网格偏移。Q类用双头最小值打分；GCIVL无Q因此不参与Q类。动作选择不使用地图或模拟未来转移，MazeGraph只用于事后指标。并列argmax遵循原实现首项规则，裁剪可能产生重复候选。完整协议在每个condition的protocol.json。

retrieval_study是观察初始结果后的探索性追加，并非初始预注册。它仅运行GCIVL Point三个seed，使用训练npz的非终止转移建立XY近邻索引；K=32。retrieval_adv按原online twin-mean V(next,g)-V(s,g)选记录动作；retrieval_random在相同候选项中随机选；retrieval_mean取动作均值。它纯粹替换actor，没有native候选。候选后继来自邻居训练状态，是当前状态动作后果的近似代理。探索episode0–9已被第一阶段使用；仅adv达到预设阈值时确认GCIVL episode10–49。协议、晋级和状态分别在adaptive_retrieval_protocol.json、retrieval_promotion.json、retrieval_study_status.json，代码冻结在retrieval_source。

## 文件与完成条件

- config.json：范围、查询seed、预先固定的干预和晋级规则。
- history.json：81个模型的历史曲线、全部27组、paired early/final、关键输入哈希。
- flat_probe/JOB/{arrays.npz,summary.json,status.json}：冻结模型探针。
- native_cpu、pilot_*、confirm_*：CPU闭环records、trajectories、协议和summary。
- promotion_decisions.json：探索后的机械晋级结果。
- adaptive_retrieval_protocol.json、retrieval_promotion.json：探索性追加的规则与晋级。
- analysis/goal_sampling.json：每环境25万次、使用真实训练轨迹边界的目标时间采样；flat_sampling拒绝覆盖已有输出。
- analysis/aggregate.json：共同起点重算结果、原始summary链接、所有seed和配对检验。
- analysis/verification.json：flat_verify生成的独立审计；报告生成成功不替代该检查。
- probe_source、rollout_source及manifest：运行时冻结代码。

flat_report默认必须等27个probe、9个native、全部pilot、所有获准confirm及flat_study完成才生成最终版；存在追加检索协议时，还必须等待retrieval_study及相应pilot／confirm完成。开发预览可用--allow-partial --output-dir OUTSIDE_CAMPAIGN，必须写到独立目录；不能把半成品写进正式campaign。图和Markdown使用相对链接。

历史表里的final是1M，late是800k/900k/1M均值，best是事后最高值。100k权重未保存，无法凭日志恢复早期策略。数值范围检查使用奖励和discount对应的参考界，不能给CRL logits强加回报界，也不能把gamma=.99方法直接使用[-200,0]尺度。新训练、跨轨迹图拼接、策略模式学习和稳定化消融尚未执行；局部训练转移检索已作为探索性追加执行。
"""
    (output / "REPRODUCE.md").write_text(reproduce)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve()
    output = args.output_dir.resolve() if args.output_dir else root
    if args.allow_partial and (output == root or root in output.parents):
        raise ValueError("A partial preview must be written outside the campaign")
    data, history = collect(root, args.allow_partial)
    output.mkdir(parents=True, exist_ok=True)
    paths = figures(output, data, history)
    data["figures"] = paths
    data["report_source_sha256"] = sha(Path(__file__))
    write(output / "analysis" / "aggregate.json", data)
    make_report(output, data, history, paths)
    from .report import render_html
    render_html(output)
    print(json.dumps({"output": str(output), "complete": data["complete"], "preview": data["preview"], "counts": data["counts"], "figures": paths}, ensure_ascii=False))


if __name__ == "__main__":
    main()
