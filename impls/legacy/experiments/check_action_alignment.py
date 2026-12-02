#!/usr/bin/env python3
"""CPU diagnostic of raw action index offsets; never changes the main evaluation."""
import json
from pathlib import Path
from impls.legacy.experiments.check_replay import (ROOT, DEFAULT_CAMPAIGN, DEFAULT_DATA, ERROR_NAMES,
                                 GoalSpec, errors, reached, sha256, np, ogbench)


from impls.legacy.experiments import settings as settings

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=settings.path('diagnostics')/'action_alignment.json')
    args=parser.parse_args()
    campaign=args.campaign
    dataset=args.dataset
    protocol = json.loads((campaign/'protocol.json').read_text())
    if sha256(campaign/'probes.json') != protocol['probe_manifest_sha256']:
        raise ValueError('Frozen probe hash differs.')
    if sha256(dataset) != protocol['dataset_sha256']:
        raise ValueError('Raw dataset hash differs.')
    probes = json.loads((campaign/'probes.json').read_text())['calibration_audit']
    with np.load(dataset, allow_pickle=False) as raw:
        obs, actions = raw['observations'], raw['actions']
        ends = np.flatnonzero(raw['terminals'])
    episode = np.repeat(np.arange(len(ends)), np.diff(np.r_[-1, ends]))
    spec = GoalSpec(**protocol['goal_spec'])
    bounds = np.asarray([getattr(spec, name) for name in ERROR_NAMES])
    env = ogbench.make_env_and_datasets('antmaze-giant-navigate-v0', env_only=True,
                                      terminate_at_goal=False, max_episode_steps=2000)
    rows = []
    try:
        for probe in probes:
            s = int(probe['start_index'])
            if s == 0 or episode[s-1] != episode[s] or episode[s+1] != episode[s]:
                continue
            row = {'probe_id': probe['probe_id'], 'source_episode': probe['source_episode'],
                   'start_index': s, 'variants': {}}
            for offset in (-1, 0, 1):
                env.reset(seed=int(probe['reset_seed']))
                env.unwrapped.set_state(obs[s, :15].astype(float), obs[s, 15:].astype(float))
                env.unwrapped.set_goal(goal_xy=obs[s+1, :2])
                np.testing.assert_array_equal(env.unwrapped.get_ob(), obs[s])
                actual, _, terminated, truncated, _ = env.step(actions[s+offset].copy())
                if terminated or truncated:
                    raise RuntimeError('Unexpected one-step termination.')
                e = errors(actual, obs[s+1])
                row['variants'][str(offset)] = {
                    'full_success': bool(reached(actual, obs[s+1], spec)), 'errors': e.tolist(),
                    'normalized_component_rms': float(np.sqrt(np.mean((e/bounds)**2))),
                    'qpos_l2_error': float(np.linalg.norm(actual[:15]-obs[s+1, :15])),
                    'qvel_l2_error': float(np.linalg.norm(actual[15:]-obs[s+1, 15:])),
                }
            rows.append(row)
    finally:
        env.close()
    offsets = (-1, 0, 1)
    score = np.asarray([[r['variants'][str(offset)]['normalized_component_rms'] for offset in offsets] for r in rows])
    summary = {
        'paired_probes': len(rows),
        'by_action_offset': {str(offset): {
            'full_successes': sum(r['variants'][str(offset)]['full_success'] for r in rows),
            'mean_normalized_component_rms': float(score[:, i].mean()),
            'median_normalized_component_rms': float(np.median(score[:, i])),
            'mean_qpos_l2_error': float(np.mean([r['variants'][str(offset)]['qpos_l2_error'] for r in rows])),
            'mean_qvel_l2_error': float(np.mean([r['variants'][str(offset)]['qvel_l2_error'] for r in rows])),
            'lowest_rms_count': int(np.sum(np.argmin(score, axis=1) == i)),
        } for i, offset in enumerate(offsets)},
        'current_action_lower_rms_than_previous': int(np.sum(score[:, 1] < score[:, 0])),
        'current_action_lower_rms_than_next': int(np.sum(score[:, 1] < score[:, 2])),
    }
    generator = settings.path('generator')
    project = generator.parents[2]
    result = {
        'purpose': 'post-hoc action-index alignment diagnostic; not used for model/calibration selection',
        'raw_dataset_sha256': protocol['dataset_sha256'], 'probes_sha256': sha256(campaign/'probes.json'),
        'script_sha256': sha256(__file__),
        'method': 'Restore identical s_t separately for each offset, execute unchanged actions[t-1], actions[t], actions[t+1], compare every resulting state with raw s_(t+1).',
        'source_evidence': {
            'local_generator': str(generator), 'local_generator_sha256': sha256(generator),
            'generator_lines': {'action_noise_and_clip': [163, 166], 'env_step': 168,
                                'store_old_ob_action_and_prev_physics': [177, 181],
                                'advance_ob': 183, 'float32_conversion': [199, 207]},
            'local_upstream_commit': '1d4140997f60c52c6fb0702ec100dc988b18c548',
            'local_upstream_package_version': '1.2.1', 'local_upstream_mujoco_requirement': '>=3.1.6',
            'dataset_creation_runtime_version': 'unknown; no metadata in supplied NPZ or sidecars',
            'ant_xml_identical_to_local_upstream': sha256(ROOT/'ogbench/locomaze/assets/ant.xml') == sha256(project/'ogbench/locomaze/assets/ant.xml'),
            'ant_py_identical_to_local_upstream': sha256(ROOT/'ogbench/locomaze/ant.py') == sha256(project/'ogbench/locomaze/ant.py'),
            'interpretation': 'The local generator code is supporting evidence for action indexing and clipping, not a verified dataset-production commit.'},
        'summary': summary, 'records': rows,
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
