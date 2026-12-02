#!/usr/bin/env python3
"""Post-hoc CPU replay control, independent of calibrated evaluation choices.

Restore exactly the evaluation's qpos/qvel state, replay unchanged stored raw
actions, and compare the full state with the witnessed raw trajectory endpoint.
This checks implementation and dynamical reproducibility; it never trains or
selects temperatures, thresholds, checkpoints, or controller conditions.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'impls')]

import numpy as np
import ogbench
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.goal_spec import GoalSpec, errors, reached

from impls.legacy.experiments import settings as settings
DEFAULT_CAMPAIGN = settings.run('base_evaluation')
DEFAULT_DATA = settings.path('data')
ERROR_NAMES = ('xy', 'height', 'orientation', 'joints', 'linear_velocity', 'angular_velocity', 'joint_velocity')


def run(campaign, dataset, output):
    started = time.monotonic()
    protocol = json.loads((campaign/'protocol.json').read_text())
    probe_path = campaign/'probes.json'
    if sha256(probe_path) != protocol['probe_manifest_sha256']:
        raise ValueError('Frozen probe manifest hash differs.')
    if sha256(dataset) != protocol['dataset_sha256']:
        raise ValueError('Raw dataset hash differs from frozen evaluation registration.')
    probes = json.loads(probe_path.read_text())['calibration_audit']
    spec = GoalSpec(**protocol['goal_spec'])
    bounds = np.asarray([getattr(spec, name) for name in ERROR_NAMES])
    with np.load(dataset, allow_pickle=False) as raw:
        observations = np.asarray(raw['observations'])
        actions = np.asarray(raw['actions'])
        if not np.array_equal(observations, np.concatenate([raw['qpos'], raw['qvel']], axis=-1)):
            raise ValueError('Raw observation is not the recorded qpos/qvel.')
        ends = np.flatnonzero(raw['terminals'])
    episodes = np.repeat(np.arange(len(ends)), np.diff(np.r_[-1, ends]))
    env = ogbench.make_env_and_datasets('antmaze-giant-navigate-v0', env_only=True,
                                      terminate_at_goal=False, max_episode_steps=2000)
    records = []
    try:
        for number, probe in enumerate(probes):
            s, g = int(probe['start_index']), int(probe['teacher_goal_index'])
            if not s < g or episodes[s] != episodes[g] or episodes[s] != probe['source_episode']:
                raise ValueError('Probe action witness crosses an episode boundary.')
            initial, goal = observations[s], observations[g]
            np.testing.assert_array_equal(initial, np.asarray(probe['initial'], initial.dtype))
            np.testing.assert_array_equal(goal, np.asarray(probe['teacher_goal'], goal.dtype))
            if reached(initial, goal, spec):
                raise ValueError('Expected active teacher probe.')
            env.reset(seed=int(probe['reset_seed']))
            env.unwrapped.set_state(initial[:15].astype(float), initial[15:].astype(float))
            env.unwrapped.set_goal(goal_xy=goal[:2])
            observed = np.asarray(env.unwrapped.get_ob())
            initial_abs = float(np.max(np.abs(observed-initial)))
            replay_errors = [errors(observed, initial)]
            first_hit = None
            observation_deviation = []
            for action_index in range(s, g):
                # No clipping, normalization, policy call, or reset between actions.
                observed, _, terminated, truncated, _ = env.step(actions[action_index].copy())
                observed = np.asarray(observed)
                if not np.isfinite(observed).all():
                    raise FloatingPointError('Replay generated a nonfinite simulator state.')
                if terminated or truncated:
                    raise RuntimeError('Unexpected termination before the recorded witness endpoint.')
                step = action_index-s+1
                replay_errors.append(errors(observed, observations[action_index+1]))
                observation_deviation.append(float(np.max(np.abs(observed-observations[action_index+1]))))
                if first_hit is None and reached(observed, goal, spec):
                    first_hit = step
            endpoint = errors(observed, goal)
            records.append({
                'probe_id': int(probe['probe_id']), 'source_episode': int(probe['source_episode']),
                'start_index': s, 'teacher_goal_index': g, 'witness_steps': g-s,
                'duration_stratum': probe.get('duration_stratum'),
                'body_error_stratum': probe.get('body_error_stratum'),
                'reset_seed': int(probe['reset_seed']),
                'initial_max_absolute_error': initial_abs, 'initial_matches_at_1e6': initial_abs <= 1e-6,
                'ever_full_success': first_hit is not None, 'first_full_step': first_hit,
                'endpoint_full_success': bool(reached(observed, goal, spec)),
                'endpoint_errors': endpoint.tolist(),
                'endpoint_components_within_tolerance': (endpoint <= bounds).tolist(),
                'endpoint_max_normalized_error': float(np.max(endpoint/bounds)),
                'endpoint_max_absolute_observation_error': observation_deviation[-1],
                'first_step_errors': replay_errors[1].tolist(),
                'max_per_component_trajectory_error': np.max(replay_errors, axis=0).tolist(),
                'per_step_errors_against_recording': np.asarray(replay_errors).tolist(),
                'maximum_absolute_trajectory_error': max(observation_deviation),
                'raw_action_max_abs': float(np.max(np.abs(actions[s:g]))),
            })
            if (number+1) % 25 == 0:
                print(json.dumps({'completed': number+1, 'total': len(probes),
                                  'endpoint_successes': sum(r['endpoint_full_success'] for r in records),
                                  'ever_successes': sum(r['ever_full_success'] for r in records)}), flush=True)
    finally:
        env.close()
    endpoint_errors = np.asarray([r['endpoint_errors'] for r in records])
    component_pass = endpoint_errors <= bounds
    summary = {
        'probes': len(records), 'source_episodes': len({r['source_episode'] for r in records}),
        'all_initial_states_match_at_1e6': all(r['initial_matches_at_1e6'] for r in records),
        'maximum_initial_absolute_error': max(r['initial_max_absolute_error'] for r in records),
        'endpoint_full_successes': sum(r['endpoint_full_success'] for r in records),
        'ever_full_successes': sum(r['ever_full_success'] for r in records),
        'endpoint_full_success_rate': float(np.mean([r['endpoint_full_success'] for r in records])),
        'ever_full_success_rate': float(np.mean([r['ever_full_success'] for r in records])),
        'total_replayed_environment_steps': sum(r['witness_steps'] for r in records),
        'endpoint_errors_by_component': {
            name: {'mean': float(endpoint_errors[:, i].mean()), 'median': float(np.median(endpoint_errors[:, i])),
                   'p95': float(np.quantile(endpoint_errors[:, i], .95)), 'max': float(endpoint_errors[:, i].max()),
                   'tolerance': float(bounds[i]), 'within_tolerance': int(component_pass[:, i].sum())}
            for i, name in enumerate(ERROR_NAMES)},
        'by_duration': {name: {'probes': len(rows),
                              'endpoint_successes': sum(r['endpoint_full_success'] for r in rows),
                              'ever_successes': sum(r['ever_full_success'] for r in rows)}
                        for name in sorted({r['duration_stratum'] for r in records})
                        for rows in [[r for r in records if r['duration_stratum'] == name]]},
        'wall_seconds': time.monotonic()-started,
    }
    result = {
        'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'purpose': 'post-hoc raw-action replay control; not used for any calibration or model selection',
        'campaign': str(campaign), 'dataset': str(dataset), 'dataset_sha256': protocol['dataset_sha256'],
        'probes_sha256': sha256(probe_path), 'protocol_sha256': sha256(campaign/'protocol.json'),
        'script': str(Path(__file__).resolve()), 'script_sha256': sha256(__file__),
        'goal_spec': spec.to_dict(), 'source_split': 'calibration_audit',
        'restored_state': 'qpos[15] and qvel[14], exactly matching frozen evaluation; no other simulator fields restored',
        'action_semantics': 'unchanged raw actions[start_index:teacher_goal_index], replay continues after a first hit to the original endpoint',
        'non_observation_state_limitation': 'Raw data do not provide simulator integration state such as solver warm-start fields; no hidden state was reconstructed or altered.',
        'execution': {'JAX_PLATFORMS': os.environ['JAX_PLATFORMS'], 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],
                      'uses_learned_policy': False, 'trains_parameters': False},
        'summary': summary, 'records': records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing replay diagnostic: {output}')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=settings.path('diagnostics')/'replay.json')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.campaign, args.dataset, args.output)


if __name__ == '__main__':
    main()
