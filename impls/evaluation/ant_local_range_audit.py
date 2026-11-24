"""Read back frozen Ant tasks and independently score saved physical trajectories."""
import hashlib
import json
from pathlib import Path

import numpy as np

from impls.utils.baseline_support import read, sha
from impls.utils.ogpc_sources import local_teacher_source


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def audit_bank(root, cfg):
    """Bind each accepted physical question to the original validation archive."""
    directory = root / 'bank'
    manifest_path = directory / 'manifest.json'
    manifest = read(manifest_path)
    for name, digest in manifest['files'].items():
        _require(sha(directory / name) == digest, f'Frozen bank file changed: {name}')

    archive = Path(cfg['validation_archive'])
    _require(sha(archive) == cfg['validation_sha256'], 'Validation archive changed')
    with np.load(archive, allow_pickle=False) as data:
        observations, qpos, qvel = (data[k] for k in ('observations', 'qpos', 'qvel'))
        terminals = np.flatnonzero(data['terminals'].reshape(-1))
    _require(qpos.shape == (len(observations), 15) and qvel.shape == (len(observations), 14)
             and np.array_equal(observations, np.column_stack((qpos, qvel))),
             'Validation archive observations are not the registered qpos/qvel frames')
    _require(len(terminals) == cfg['screen_validation_episodes'] + cfg['confirm_validation_episodes']
             and terminals[-1] == len(qpos) - 1, 'Validation episode layout changed')
    starts = np.r_[0, terminals[:-1] + 1]
    rng = np.random.Generator(np.random.PCG64(cfg['bank_seed']))
    permuted = rng.permutation(len(terminals))
    split = cfg['screen_validation_episodes']
    phase_episodes = {'screen': permuted[:split].tolist(), 'confirm': permuted[split:].tolist()}
    _require(all(list(manifest['phase_episode_ids'][p]) == ids for p, ids in phase_episodes.items()),
             'Frozen validation phase split differs from PCG64 registration')

    banks = {}
    case_ids = set()
    for phase, limit in [('screen', cfg['screen_cases_per_shell']), ('confirm', cfg['borderline_total_cases'])]:
        for shell, (lo, hi) in enumerate(zip(cfg['distance_edges_m'], cfg['distance_edges_m'][1:])):
            path = directory / f'{phase}_shell_{shell:02d}.npz'
            with np.load(path, allow_pickle=False) as archive_data:
                data = dict(archive_data)
            valid = data['valid'].astype(bool)
            _require(len(valid) == limit and np.array_equal(data['slot'], np.arange(limit)),
                     f'Slot sequence changed: {path}')
            ids = data['case_id'].tolist()
            _require(len(set(ids)) == limit and not case_ids.intersection(ids), f'Duplicate case identity: {path}')
            case_ids.update(ids)
            a, g = data['anchor_row'][valid], data['goal_row'][valid]
            ea, eg = data['anchor_episode'][valid], data['goal_episode'][valid]
            _require(np.all(a > starts[ea]) and np.all(a < terminals[ea]) and
                     np.all(starts[eg] <= g) and np.all(g <= terminals[eg]) and np.all(ea != eg) and
                     np.isin(ea, phase_episodes[phase]).all() and np.isin(eg, phase_episodes[phase]).all(),
                     f'Frame or episode membership changed: {path}')
            xy, goal = data['initial_observations'][valid, :, :2], data['goal_xy'][valid]
            _require(np.array_equal(xy[:, 0], xy[:, 1]) and np.array_equal(xy[:, 0], qpos[a, :2]) and
                     np.array_equal(data['initial_observations'][valid, 1], observations[a]) and
                     np.array_equal(goal, qpos[g, :2]) and np.array_equal(data['goal_observation'][valid], observations[g]),
                     f'Start or full native goal identity changed: {path}')
            distance = np.linalg.norm(xy[:, 0] - goal, axis=1)
            _require(np.all((distance > lo) & (distance <= hi)) and
                     np.allclose(data['distance'][valid], distance, rtol=1e-13, atol=0) and
                     np.allclose(data['excess_distance'][valid], distance - cfg['success_radius_m'],
                                 rtol=1e-13, atol=1e-14),
                     f'Boundary or actual distance changed: {path}')
            _require(np.isfinite(data['initial_observations'][valid]).all() and
                     np.isfinite(data['integration_states'][valid]).all(),
                     f'Invalid frozen accepted simulator state: {path}')
            for i in np.flatnonzero(valid):
                _require(data['goal_sha256'][i] == _digest(data['goal_observation'][i]) and
                         all(digest == _digest(value) for digest, value in
                             zip(data['integration_sha256'][i], data['integration_states'][i])),
                         f'Frozen per-case state digest changed: {path} slot {i}')
            banks[phase, shell] = data
    return banks, manifest


def audit_registration(root, cfg):
    protocol = read(root / 'protocol.json')
    for name, digest in protocol['registered_files'].items():
        _require(sha(root / name) == digest, f'Registered input changed: {name}')
    weights = read(root / 'weights.json')
    _require(sha(weights['source_inventory']) == weights['source_inventory_sha256'] ==
             cfg['inventory_sha256'], 'Registered source inventory changed')
    models = {model['id']: model for model in weights['selected']}
    _require(len(models) == len(weights['selected']) == len(cfg['methods']) * len(cfg['policy_seeds'])
             and {(r['method'], r['seed']) for r in models.values()} ==
             {(method, seed) for method in cfg['methods'] for seed in cfg['policy_seeds']},
             'Registered checkpoint cohort differs')
    for model in models.values():
        _require(model['env'] == cfg['dataset'] and model['updates'] == cfg['checkpoint_step'] and
                 sha(model['checkpoint']) == model['checkpoint_sha256'] and
                 sha(Path(model['artifacts']) / 'flags.json') == model['flags_sha256'],
                 f'Weight domain, step, checkpoint or flags changed: {model["id"]}')
    source = read(root / 'evaluation_source.json')
    manifest = root / source['source'] / 'manifest.json'
    _require(sha(manifest) == source['manifest_sha256'],
             'Frozen evaluation source manifest changed')
    source['runner_sha256'] = read(manifest)['impls/evaluation/ant_local_range_rollouts.py']
    for model_id, model in models.items():
        evidence = weights['evidence'][model_id]
        for file, digest in evidence.items():
            if file == 'local_teacher_source':
                # The project resolver recognizes the registered variant across source snapshots.
                _require(local_teacher_source(model) ==
                         local_teacher_source(digest, model['source_signature']),
                         f'Teacher source changed: {model_id}')
            else:
                _require(sha(Path(model['artifacts']) / file) == digest,
                         f'Training receipt changed: {model_id}/{file}')
    return models, source


def audit_shard(root, summary_path, bank, bank_sha256, cfg, models, source, *, preflight=False):
    """Recompute every first arrival from authoritative XY, including frame zero."""
    summary = read(summary_path)
    shard = summary_path.parent
    phase, shell, condition = (summary[k] for k in ('phase', 'shell', 'condition'))
    model_id = summary['model_id']
    zero = model_id == 'zero'
    if not zero:
        identity = models[model_id]
        for k in ('method', 'seed', 'checkpoint_sha256', 'flags_sha256', 'source_signature'):
            _require(summary[k] == identity[k], f'Checkpoint identity differs in {summary_path}: {k}')
    else:
        _require(summary['method'] == 'zero' and all(summary[k] is None for k in
                 ('seed', 'checkpoint_step', 'checkpoint_sha256', 'flags_sha256', 'source_signature')),
                 f'Zero torque control carries a policy identity: {shard}')
    _require(summary['dataset'] == cfg['dataset'] and summary['temperature'] == cfg['temperature'] and
             (zero or summary['checkpoint_step'] == cfg['checkpoint_step']) and
             summary['validation_sha256'] == cfg['validation_sha256'] and
             summary['protocol_sha256'] == sha(root / 'protocol.json') and
             summary['source_manifest_sha256'] == source['manifest_sha256'] and
             summary['runner_sha256'] == source['runner_sha256'] and
             summary['evaluation_source_sha256'] == sha(root / 'evaluation_source.json') and
             summary['platform'] == summary['jax_platform'] == 'cpu' and bool(summary['devices']) and
             all('cpu' in device.lower() for device in summary['devices']) and
             summary['cuda_visible_devices'] in ('', None) and summary['preflight'] == preflight and
             summary['passed'] and summary['simulator'] == 'antmaze-giant-v0' and
             summary['max_steps'] == cfg['max_steps'] and summary['step_seconds'] == cfg['step_seconds'] and
             summary['success_radius_m'] == cfg['success_radius_m'],
             f'Shard domain, device, protocol or environment differs: {shard}')
    begin, end = summary['start'], summary['stop']
    _require(0 <= begin < end <= len(bank['slot']), f'Shard slot window corrupted: {shard}')
    expected = [i for i in range(begin, end) if bank['valid'][i]]
    initial_index = cfg['start_conditions'].index(condition)
    _require(summary['bank_sha256'] == bank_sha256,
             f'Dispatched question bank differs: {shard}')
    ledger, trace_path = shard / 'episodes.jsonl', shard / 'trajectories.npz'
    _require(summary['record_sha256'] == sha(ledger) and summary['trajectory_sha256'] == sha(trace_path),
             f'Rollout artifacts changed: {shard}')
    with ledger.open() as stream:
        records = [json.loads(line) for line in stream]
    _require([row['case_index'] for row in records] == expected and len(records) == summary['episodes'],
             f'Shard lacks exact registered cases within the requested slot window: {shard}')
    with np.load(trace_path, allow_pickle=False) as traces:
        offsets, action_offsets = traces['offsets'], traces['action_offsets']
        xy, actions = traces['xy'], traces['actions']
    n = len(records)
    _require(offsets.shape == action_offsets.shape == (n + 1,) and
             int(offsets[0]) == int(action_offsets[0]) == 0 and int(offsets[-1]) == len(xy) and
             int(action_offsets[-1]) == len(actions) == summary['control_steps'] and
             (np.diff(offsets) >= 1).all() and (np.diff(action_offsets) >= 0).all() and
             np.array_equal(np.diff(offsets) - 1, np.diff(action_offsets)) and
             xy.shape == (len(xy), 2) and actions.shape == (len(actions), 8) and
             np.isfinite(xy).all() and np.isfinite(actions).all() and (abs(actions) <= 1).all() and
             (not zero or np.all(actions == 0)), f'Trace offsets or action constraints failed: {shard}')
    radius = cfg['success_radius_m']
    scores = {}
    for ordinal, row in enumerate(records):
        i = row['case_index']
        before, after = int(offsets[ordinal]), int(offsets[ordinal + 1])
        sampled = xy[before:after]
        initial = bank['initial_observations'][i, initial_index]
        bank_xy, goal = initial[:2], bank['goal_xy'][i]
        steps = len(sampled) - 1
        _require((row['phase'], row['shell'], row['condition'], row['case_id'], row['anchor_row'], row['goal_row'],
                  row['reset_seed'], row['action_seed']) ==
                 (phase, shell, condition, bank['case_id'][i], bank['anchor_row'][i], bank['goal_row'][i],
                  bank['env_seed'][i], bank['actor_seed'][i]) and
                 row['initial_integration_sha256'] == bank['integration_sha256'][i, initial_index] and
                 row['initial_qpos_sha256'] == _digest(initial[:15]) and
                 row['initial_qvel_sha256'] == _digest(initial[15:]) and
                 row['goal_observation_sha256'] == bank['goal_sha256'][i] and
                 row['goal_xy_unchanged'] is True and row['native_goal_dimension'] == 29 and
                 np.array_equal(sampled[0], bank_xy) and np.array_equal(row['initial_xy'], bank_xy) and
                 np.array_equal(row['goal_xy'], goal) and row['steps'] == steps,
                 f'Physical question identity differs: {shard} case {i}')
        delta = sampled - goal
        hits = np.flatnonzero((delta * delta).sum(axis=1) <= radius ** 2)
        hit = int(hits[0]) if len(hits) else None
        _require(hit == row['hit_step'] and hit != 0 and
                 (steps == hit and row['termination'] == 'success' if hit is not None
                  else steps == cfg['max_steps'] and row['termination'] == 'horizon'),
                 f'First hit, zero-step exclusion or stop rule differs: {shard} case {i}')
        scores[i] = dict(hit_step=hit, steps=steps, termination=row['termination'],
                         shard=str(shard.relative_to(root)), ordinal=ordinal)
    audited_readouts = {str(h): sum(row['hit_step'] is not None and row['hit_step'] <= h
                                   for row in scores.values()) for h in cfg['readout_steps']}
    _require(audited_readouts == summary['readout_successes'], f'Shard readout totals changed: {shard}')
    return (phase, model_id, condition, shell), scores, summary


def audit_preflight(root, banks, bank_manifest, cfg, models, source):
    expected = {(m, c, s) for m in [*models, 'zero']
                for c in cfg['start_conditions'] for s in cfg['preflight_shells']}
    totals = dict(rounds=0, actions=0, replay_actions=0, preparation_resets=0,
                  stabilization_actions=0, replay_resets=0)
    hashes = {}
    found = set()
    for summary_path in sorted((root / 'preflight').glob('**/summary.json')):
        meta = read(summary_path)
        shell = meta['shell']
        bank = banks['screen', shell]
        digest = bank_manifest['files'][f'screen_shell_{shell:02d}.npz']
        key, scores, summary = audit_shard(root, summary_path, bank, digest, cfg, models, source,
                                           preflight=True)
        phase, model, condition, _ = key
        actual = model, condition, shell
        _require(phase == 'screen' and actual not in found and actual in expected and
                 summary['start'] == 0 and summary['stop'] == cfg['preflight_cases_per_shell'],
                 f'Unexpected, repeated or misplaced preflight: {summary_path}')
        found.add(actual)
        path = summary_path.with_name('preflight.json')
        proof = read(path)
        _require(summary['preflight_sha256'] == sha(path) and proof['passed'] and
                 proof['all_physical_goals_unchanged'] and proof['all_native_goals_29'] and
                 proof['cases'] == len(scores) == len(proof['rows']) and
                 proof['steps_replayed'] == sum(row['steps'] for row in scores.values()),
                 f'Native preflight replay receipt changed: {path}')
        arm = cfg['start_conditions'].index(condition)
        with np.load(path.with_name('trajectories.npz'), allow_pickle=False) as trace:
            actions, offsets = trace['actions'], trace['action_offsets']
        for row, slot in zip(proof['rows'], sorted(scores), strict=True):
            state = bank['initial_observations'][slot, arm]
            score = scores[slot]
            _require(row['case_id'] == bank['case_id'][slot] and row['condition'] == condition and
                     row['integration_sha256'] == bank['integration_sha256'][slot, arm] and
                     np.array_equal(row['qpos'], state[:15]) and np.array_equal(row['qvel'], state[15:]) and
                     np.array_equal(row['full_policy_goal'], bank['goal_observation'][slot]) and
                     np.array_equal(row['physical_goal'], bank['goal_xy'][slot]) and
                     row['reset_seed'] == bank['env_seed'][slot] and row['action_seed'] == bank['actor_seed'][slot] and
                     np.array_equal(row['first_action'], actions[offsets[score['ordinal']]]) and
                     row['replay_steps'] == score['steps'] and row['xy_bitwise_equal'] and row['native_first_action_equal'],
                     f'Fixed-action replay witness differs: {path} slot {slot}')
        hashes[str(path.relative_to(root))] = sha(path)
        totals['rounds'] += meta['episodes']
        totals['actions'] += meta['control_steps']
        totals['replay_actions'] += meta['preflight_replay_controls']
        totals['preparation_resets'] += meta['slot_setup_resets']
        totals['stabilization_actions'] += meta['slot_stabilization_controls']
        totals['replay_resets'] += meta['preflight_replay_resets']
    _require(found == expected, 'Missing native preflight checkpoint/start/shell receipt')
    return dict(**totals, receipts_sha256=hashes)
