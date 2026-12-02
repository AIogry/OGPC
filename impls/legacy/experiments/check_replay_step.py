#!/usr/bin/env python3
"""Adjacent raw-action replay and local simulator metadata; CPU-only diagnostic."""
import argparse
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import time

# This import establishes CPU-only environment variables before simulation.
from impls.legacy.experiments.check_replay import (ROOT, DEFAULT_CAMPAIGN, DEFAULT_DATA, ERROR_NAMES,
                                 GoalSpec, errors, reached, sha256, np, ogbench)


from impls.legacy.experiments import settings as settings

def run(campaign, dataset, output, full_replay):
    started = time.monotonic()
    protocol = json.loads((campaign/'protocol.json').read_text())
    if sha256(campaign/'probes.json') != protocol['probe_manifest_sha256']:
        raise ValueError('Frozen probe manifest changed.')
    if sha256(dataset) != protocol['dataset_sha256']:
        raise ValueError('Raw dataset changed.')
    probes = json.loads((campaign/'probes.json').read_text())['calibration_audit']
    spec = GoalSpec(**protocol['goal_spec'])
    bounds = np.array([getattr(spec, name) for name in ERROR_NAMES])
    with np.load(dataset, allow_pickle=False) as raw:
        obs = raw['observations']
        actions = raw['actions']
        keys = {name: {'shape': list(raw[name].shape), 'dtype': str(raw[name].dtype)} for name in raw.files}
    env = ogbench.make_env_and_datasets('antmaze-giant-navigate-v0', env_only=True,
                                      terminate_at_goal=False, max_episode_steps=2000)
    import mujoco
    from gymnasium.envs.mujoco import MujocoEnv
    m = env.unwrapped.model
    metadata = {
        'versions': {name: importlib.metadata.version(name) for name in ('mujoco', 'gymnasium', 'numpy')},
        'mujoco_runtime_version': mujoco.mj_versionString(),
        'frame_skip': int(env.unwrapped.frame_skip), 'timestep': float(m.opt.timestep),
        'control_dt': float(env.unwrapped.dt), 'integrator': int(m.opt.integrator),
        'integrator_name': str(mujoco.mjtIntegrator(int(m.opt.integrator))),
        'solver': int(m.opt.solver), 'solver_name': str(mujoco.mjtSolver(int(m.opt.solver))),
        'iterations': int(m.opt.iterations), 'tolerance': float(m.opt.tolerance),
        'disableflags': int(m.opt.disableflags),
        'nq': int(m.nq), 'nv': int(m.nv), 'na': int(m.na),
        'actuator_ctrlrange': m.actuator_ctrlrange.tolist(),
        'set_state_implementation': inspect.getsource(MujocoEnv.set_state),
        'npz_arrays': keys, 'raw_action_min': float(actions.min()), 'raw_action_max': float(actions.max()),
        'raw_action_abs_greater_than_one': int(np.count_nonzero(np.abs(actions) > 1.)),
        'raw_action_equal_boundary_one': int(np.count_nonzero(np.abs(actions) == 1.)),
        'clip_interpretation': 'Range/boundary counts describe stored actions; they do not prove the original collection clipping procedure.',
        'local_dataset_sidecars': sorted(p.name for p in dataset.parent.iterdir()
                                         if p.suffix.lower() in ('.json', '.txt', '.md', '.yaml', '.yml')),
        'dataset_generator_version_available_in_npz': False,
        'dataset_source_url_in_local_loader': 'https://rail.eecs.berkeley.edu/datasets/ogbench',
        'code_hashes': {name: sha256(ROOT/name) for name in
                       ('ogbench/locomaze/ant.py', 'ogbench/locomaze/maze.py', 'ogbench/locomaze/assets/ant.xml', 'ogbench/utils.py')},
        'repository_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    }
    records = []
    try:
        for probe in probes:
            s = int(probe['start_index'])
            initial, target = obs[s], obs[s+1]
            env.reset(seed=int(probe['reset_seed']))
            env.unwrapped.set_state(initial[:15].astype(float), initial[15:].astype(float))
            env.unwrapped.set_goal(goal_xy=target[:2])
            initial_error = float(np.max(np.abs(env.unwrapped.get_ob()-initial)))
            contacts_before = int(env.unwrapped.data.ncon)
            warmstart_before = float(np.linalg.norm(env.unwrapped.data.qacc_warmstart))
            actual, _, terminated, truncated, _ = env.step(actions[s].copy())
            if terminated or truncated:
                raise RuntimeError('Unexpected one-step termination.')
            difference = np.asarray(actual)-target
            component_errors = errors(actual, target)
            records.append({
                'probe_id': int(probe['probe_id']), 'source_episode': int(probe['source_episode']),
                'start_index': s, 'next_index': s+1, 'initial_max_absolute_error': initial_error,
                'full_success': bool(reached(actual, target, spec)), 'errors': component_errors.tolist(),
                'qpos_difference': difference[:15].tolist(), 'qvel_difference': difference[15:].tolist(),
                'qpos_max_absolute_error': float(np.max(np.abs(difference[:15]))),
                'qvel_max_absolute_error': float(np.max(np.abs(difference[15:]))),
                'qpos_l2_error': float(np.linalg.norm(difference[:15])),
                'qvel_l2_error': float(np.linalg.norm(difference[15:])),
                'contacts_before_step': contacts_before, 'contacts_after_step': int(env.unwrapped.data.ncon),
                'qacc_warmstart_norm_before_step': warmstart_before,
                'action': actions[s].tolist(),
            })
    finally:
        env.close()
    e = np.asarray([r['errors'] for r in records])
    full = json.loads(full_replay.read_text())
    same_time = {}
    for k in (1, 2, 5, 10, 25, 50):
        sequences = [np.asarray(row['per_step_errors_against_recording'])[k]
                     for row in full['records'] if row['witness_steps'] >= k]
        if sequences:
            values = np.asarray(sequences)
            same_time[str(k)] = {'available_trajectories': len(values),
                                'within_full_tolerance': int(np.all(values <= bounds, axis=-1).sum()),
                                'component_mean_error': values.mean(0).tolist()}
    summary = {
        'probes': len(records), 'full_successes': sum(r['full_success'] for r in records),
        'full_success_rate': float(np.mean([r['full_success'] for r in records])),
        'all_initial_exact': all(r['initial_max_absolute_error'] == 0 for r in records),
        'errors_by_component': {name: {'mean': float(e[:, i].mean()), 'median': float(np.median(e[:, i])),
                                      'p95': float(np.quantile(e[:, i], .95)), 'max': float(e[:, i].max()),
                                      'within_tolerance': int(np.sum(e[:, i] <= bounds[i]))}
                               for i, name in enumerate(ERROR_NAMES)},
        'coordinate_error_cdf': {component: {str(tolerance): int(sum(r[component+'_max_absolute_error'] <= tolerance
                                                                       for r in records))
                                           for tolerance in (1e-6, 1e-4, 1e-2, .1, .5, 1.)}
                                 for component in ('qpos', 'qvel')},
        'coordinate_max_error': {component: max(r[component+'_max_absolute_error'] for r in records)
                                 for component in ('qpos', 'qvel')},
        'same_time_full_state_agreement_during_original_multistep_replay': same_time,
        'multi_step_summary': full['summary'],
        'wall_seconds': time.monotonic()-started,
    }
    result = {
        'purpose': 'post-hoc CPU one-step raw-action replay control; never used to select model, threshold or temperature',
        'dataset_sha256': protocol['dataset_sha256'], 'probes_sha256': sha256(campaign/'probes.json'),
        'script_sha256': sha256(__file__), 'helper_script_sha256': sha256(ROOT/'impls/legacy/experiments/check_replay.py'),
        'metadata': metadata, 'goal_spec': spec.to_dict(), 'summary': summary, 'records': records,
        'interpretation': ['Nonzero one-step differences demonstrate an immediate transition mismatch; longer replay can additionally accumulate error.',
                           'The available files do not establish the data-generator MuJoCo version or complete solver integration state.',
                           'Runtime version mismatch, missing solver integration state, model details, or other unrecorded factors remain hypotheses; this experiment does not isolate their causes.'],
    }
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'metadata': {k: metadata[k] for k in ('versions', 'frame_skip', 'timestep', 'control_dt', 'raw_action_min', 'raw_action_max', 'raw_action_abs_greater_than_one', 'raw_action_equal_boundary_one', 'npz_arrays', 'local_dataset_sidecars')}, 'summary': summary}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=settings.path('diagnostics')/'replay_step.json')
    parser.add_argument('--full-replay', type=Path, default=settings.path('diagnostics')/'replay.json')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.campaign, args.dataset, args.output, args.full_replay)


if __name__ == '__main__':
    main()
