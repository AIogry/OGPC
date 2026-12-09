"""Verified episode representations and common replay calculations."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from impls.runtime.artifacts import read


def body_of(record):
    return record['env'].split('maze-')[0]


def key_for(row, bank):
    if bank == 'official':
        return int(row['task']), int(row['episode'])
    return tuple(row['init_ij']), tuple(row['goal_ij'])


@dataclass
class Evaluation:
    root: Path
    record: dict
    bank: str
    result: dict
    summary: dict
    rows: list
    keys: list

    @property
    def success(self):
        return np.array([r['success'] for r in self.rows], dtype=bool)

    @property
    def steps(self):
        return np.array([r['steps'] for r in self.rows], dtype=int)

    @property
    def dt(self):
        return float(self.summary['step_seconds'])


def replay_trajectory(ev, common_seconds, reused, *, motion_diagnostics=False):
    """Recompute continuous-coordinate first hits from raw trace arrays, preserving trace row order."""
    receipt = ev.result
    ledger = ev.root/receipt['records']
    raw_rows = read(ledger)
    cap = ev.summary['max_episode_steps']
    cutoff = round(common_seconds/ev.dt)
    radius = ev.summary['radius']
    trace = ledger.parent/ev.summary['trajectory']
    with np.load(trace, allow_pickle=False) as arrays:
        xy = arrays['physical_xy']
        actions = arrays['actions']
        xy_offsets = arrays['observation_offsets']
        action_offsets = arrays['action_offsets']
    if (cutoff > cap or action_offsets.size != len(raw_rows)+1 or action_offsets[0] != 0 or
            action_offsets[-1] != len(actions) or xy.shape != (xy_offsets[-1], 2) or
            not np.isfinite(xy).all() or not np.isfinite(actions).all()):
        raise ValueError(f'Invalid raw trace arrays at {trace}')
    checks = {}
    for index, row in enumerate(raw_rows):
        lower, upper = xy_offsets[index:index+2]
        action_start, action_end = action_offsets[index:index+2]
        path = xy[lower:upper]
        steps = len(path)-1
        target = np.asarray(row['physical_goal'], dtype=np.float64)
        offset = path[1:].astype(np.float64)-target
        hits = np.nonzero(offset[:, 0]**2+offset[:, 1]**2 <= radius**2)[0]
        first = int(hits[0])+1 if hits.size else None
        if (not 1 <= steps <= cap or steps != row['steps'] or action_end-action_start != steps or
                not np.array_equal(path[0], row['initial_state'][:2]) or not np.array_equal(path[-1], row['final_xy']) or
                not np.array_equal(actions[action_start], row['first_action']) or
                first != row['first_hit_step'] or (first is not None and first != steps) or
                (first is None and steps != cap) or bool(hits.size) != row['success'] or
                np.hypot(*(path[0]-target)) < 1.5*radius or row['environment_terminated'] != bool(hits.size)):
            raise ValueError(f'Independent raw array replay disagrees with {ledger} at episode {index}')
        delta = np.diff(path, axis=0)
        checked = dict(
            model_id=ev.record['id'], body=body_of(ev.record), method=ev.record['method'],
            domain=ev.record['env'].split('-')[-2], bank=ev.bank, reused=reused,
            pair_id=row['pair_id'], init_ij=row['init_ij'], goal_ij=row['goal_ij'],
            env_seed=row['env_seed'], actor_seed=row['actor_seed'],
            physics_sha256=row['paired_physics_sha256'], grid_distance_m=row['grid_distance_m'],
            trace_episode_index=index, trace_xy_start=int(lower), trace_xy_end=int(upper),
            steps=steps, first_hit_step=first, native_cap_steps=cap, common_cap_steps=cutoff,
            native_success=first is not None, common_success=first is not None and first <= cutoff,
            native_failure='timeout' if first is None else None,
            actual_initial_xy=path[0].tolist(), actual_goal_xy=target.tolist(),
            actual_final_xy=path[-1].tolist(), trajectory_distance_m=float(np.hypot(delta[:, 0], delta[:, 1]).sum()))
        if motion_diagnostics:
            goal_distance = np.linalg.norm(path.astype(np.float64)-target, axis=1)
            final_window = path[-(round(10/ev.dt)+1):].astype(np.float64)
            window_extent = float(np.linalg.norm(final_window-final_window[0], axis=1).max())
            checked.update(task=row['task'], episode=row['episode'], initial_grid_distance=row['initial_grid_distance'],
                           final_grid_distance=row['final_grid_distance'], best_grid_distance=row['best_grid_distance'],
                           start_goal_distance_m=float(goal_distance[0]), final_goal_distance_m=float(goal_distance[-1]),
                           best_goal_distance_m=float(goal_distance.min()), last_10s_max_displacement_m=window_extent,
                           stagnated=first is None and window_extent <= .5)
        checks[key_for(row, ev.bank)] = checked
    return checks
