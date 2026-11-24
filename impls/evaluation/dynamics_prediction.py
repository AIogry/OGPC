"""Offline recorded-action, free-rollout evaluation for action-conditioned dynamics."""
from pathlib import Path
import numpy as np


def evaluate_windows(params, rollout, obs, actions, indices, normalization, batch_size=512,
                     metadata=None):
    import jax
    indices = np.asarray(indices, dtype=np.int64)
    predicted = []
    for begin in range(0, len(indices), batch_size):
        block = indices[begin:begin + batch_size]
        action_sequence = actions[block[:, None] + np.arange(10)]
        predicted.append(np.asarray(jax.device_get(rollout(params, obs[block], action_sequence))))
    predicted = np.concatenate(predicted)
    if not np.isfinite(predicted).all():
        raise FloatingPointError('Invalid prediction, including near-zero quaternion')
    scale = normalization['delta_scale']
    metrics, detail = {}, {}
    for h in (1, 5, 10):
        result = predicted[:, h - 1]
        target = obs[indices + h].copy()
        sign = np.where(np.sum(result[:, 3:7] * target[:, 3:7], axis=1) < 0, -1., 1.)
        target[:, 3:7] *= sign[:, None]
        diff = result - target
        xy_error = np.linalg.norm(diff[:, :2], axis=1)
        velocity_error = np.linalg.norm(diff[:, 15:29], axis=1)
        q1 = result[:, 3:7] / np.maximum(np.linalg.norm(result[:, 3:7], axis=1, keepdims=True), 1e-12)
        q2 = target[:, 3:7] / np.maximum(np.linalg.norm(target[:, 3:7], axis=1, keepdims=True), 1e-12)
        orientation = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q1 * q2, axis=1)), 0, 1)))
        mse_per_window = np.mean((diff / scale) ** 2, axis=1)
        xy_keep = np.linalg.norm(obs[indices, :2] - target[:, :2], axis=1)
        # Extrapolates the *observed* previous step. No hidden simulator state.
        xy_linear = np.linalg.norm(obs[indices, :2] + h * (obs[indices, :2] - obs[indices - 1, :2]) - target[:, :2], axis=1)
        hold_state = obs[indices].copy()
        qsign = np.where(np.sum(hold_state[:, 3:7] * target[:, 3:7], axis=1) < 0, -1., 1.)
        hold_state[:, 3:7] *= qsign[:, None]
        hold_mse = np.mean(((hold_state - target) / scale) ** 2, axis=1)
        linear_state = hold_state.copy()
        linear_state[:, :2] += h * (obs[indices, :2] - obs[indices - 1, :2])
        linear_mse = np.mean(((linear_state - target) / scale) ** 2, axis=1)
        def summary(values):
            return {'mean': float(np.mean(values)), 'median': float(np.median(values)),
                    'p90': float(np.quantile(values, .9))}
        row = {'windows': int(len(indices)), 'normalized_mse': float(mse_per_window.mean()),
               'baseline_hold_normalized_mse': float(hold_mse.mean()),
               'baseline_linear_xy_normalized_mse': float(linear_mse.mean()),
               'xy_error_m': summary(xy_error), 'orientation_error_deg': summary(orientation),
               'velocity_l2': summary(velocity_error),
               'baseline_xy_keep_m': summary(xy_keep), 'baseline_xy_constant_displacement_m': summary(xy_linear)}
        if metadata is not None:
            group = {}
            for name, mask in metadata.items():
                mask = np.asarray(mask, dtype=bool)
                group[name] = {'windows': int(mask.sum()),
                               'xy_error_m': summary(xy_error[mask]) if mask.any() else None,
                               'orientation_error_deg': summary(orientation[mask]) if mask.any() else None,
                               'velocity_l2': summary(velocity_error[mask]) if mask.any() else None}
            row['strata'] = group
        metrics[str(h)] = row
        detail['xy_error_' + str(h)] = xy_error.astype(np.float32)
        detail['orientation_deg_' + str(h)] = orientation.astype(np.float32)
        detail['velocity_l2_' + str(h)] = velocity_error.astype(np.float32)
        detail['normalized_mse_' + str(h)] = mse_per_window.astype(np.float32)
        detail['baseline_hold_normalized_mse_' + str(h)] = hold_mse.astype(np.float32)
        detail['xy_keep_' + str(h)] = xy_keep.astype(np.float32)
        detail['xy_linear_' + str(h)] = xy_linear.astype(np.float32)
    return metrics, detail


def diagnostic_strata(indices, obs, train_indices, maze):
    """Truth map is used only to label wall-distance strata, never for model fit."""
    point = obs[indices, :2]
    walls = np.argwhere(np.asarray(maze) == 1)
    centers = np.stack([walls[:, 1], walls[:, 0]], axis=1) * 4. - 4.
    wall_distance = np.full(len(indices), np.inf)
    for center in centers:
        outside = np.maximum(np.abs(point - center) - 2., 0.)
        wall_distance = np.minimum(wall_distance, np.linalg.norm(outside, axis=1))
    train_bins = np.floor(obs[train_indices, :2] / .5).astype(np.int32)
    _, inv, counts = np.unique(train_bins, axis=0, return_inverse=True, return_counts=True)
    threshold = float(np.quantile(counts[inv], .25))
    lookup = {tuple(x): int(v) for x, v in zip(*np.unique(train_bins, axis=0, return_counts=True))}
    support = np.array([lookup.get(tuple(x), 0) for x in np.floor(point / .5).astype(np.int32)])
    speed = np.linalg.norm(obs[indices, 15:17], axis=1)
    return {'all': np.ones(len(indices), dtype=bool),
            'near_wall_xy_le_0_5m': wall_distance <= .5,
            'away_from_wall_xy_gt_0_5m': wall_distance > .5,
            'xy_bin_low_fit_support': support <= threshold,
            'xy_bin_not_seen_in_fit': support == 0,
            'planar_speed_lt_0_5': speed < .5,
            'planar_speed_ge_0_5': speed >= .5}, {'xy_support_25th_percentile': threshold,
               'wall_rule': 'XY point to registered wall boxes; distance <= 0.5m; geometry is diagnostic only'}


def episode_bootstrap(indices, episode_ids, detail, seed=20261123107, repeats=2000):
    rng = np.random.default_rng(seed)
    eps = np.unique(episode_ids[indices])
    out = {}
    for name, values in detail.items():
        per_episode = np.array([np.mean(values[episode_ids[indices] == ep]) for ep in eps])
        draws = rng.choice(per_episode, size=(repeats, len(eps)), replace=True).mean(axis=1)
        out[name] = {'mean': float(per_episode.mean()), 'ci95': [float(x) for x in np.quantile(draws, [.025, .975])],
                     'episode_count': int(len(eps))}
    return out


def plot_history(history, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = [x['step'] for x in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained')
    for split, color in [('train', '#176cb1'), ('validation', '#c03b30')]:
        axes[0].plot(steps, [x[split]['1']['normalized_mse'] for x in history], label=split, color=color)
        axes[1].plot(steps, [x[split]['10']['xy_error_m']['mean'] for x in history], label=split, color=color)
    axes[0].set(title='One-step normalized MSE', xlabel='Gradient updates', ylabel='MSE (training delta scales)')
    axes[0].set_yscale('log')
    axes[1].set(title='10-step XY prediction error', xlabel='Gradient updates', ylabel='Mean endpoint error (m)')
    for ax in axes:
        ax.grid(alpha=.25); ax.legend()
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170); plt.close(fig)
