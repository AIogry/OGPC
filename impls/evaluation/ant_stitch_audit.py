"""Independently score saved Ant intervention trajectories against the frozen bank."""
from pathlib import Path

import numpy as np

from impls.utils.baseline_support import read, sha


def commands(question, condition, cfg):
    entry = cfg['entry_steps'], cfg['entry_radius']
    follow = cfg['follow_steps'], cfg['success_radius']
    rng = question['rng']
    final = question['goal_row']
    if condition == 'stitch':
        return question['source_row'], [
            ('entry', 1, question['target_row'], rng['approach'], *entry),
            ('final', None, final, rng['continuation'], *follow),
        ]
    if condition == 'b_original':
        return question['target_row'], [('final', None, final, rng['continuation'], *follow)]
    hops = question['hops']
    route_start = hops[0]['source_row']
    if condition == 'direct':
        if rng['direct'] != rng['continuations'][-1]:
            raise ValueError('Unpaired route terminal streams')
        return route_start, [
            ('final', None, final, rng['direct'], len(hops) * (entry[0] + follow[0]), follow[1]),
        ]
    if condition != 'composed':
        raise ValueError(f'Unknown condition {condition}')
    order = []
    for i, seam in enumerate(hops):
        order.append(('entry', i + 1, seam['target_row'], rng['approaches'][i], *entry))
        if i + 1 < len(hops):
            order.append(('follow', i + 1, hops[i + 1]['source_row'], rng['continuations'][i], *follow))
    order.append(('final', None, final, rng['continuations'][-1], *follow))
    return route_start, order


def _squared(xy, goal):
    d = xy - goal
    return d[..., 0] ** 2 + d[..., 1] ** 2


def _first(xy, goal, radius, start, end):
    ix = np.flatnonzero(_squared(xy[start:end + 1], goal) <= radius ** 2)
    return None if not len(ix) else start + int(ix[0])


def _require(flag, message):
    if not flag:
        raise ValueError(message)


def episode(record, question, physical_xy, actions, raw_xy, levels, cfg, dt):
    condition = record['condition']
    initial, order = commands(question, condition, cfg)
    cost = record['steps']
    _require(record['initial_row'] == initial and record['reset_count'] == 1 and
             record['reset_seed'] == question['rng']['reset'] and
             record['radius_ids'] == question['radius_ids'] and record['goal_row'] == question['goal_row'],
             'initial state, seed, goal or radius identity differs')
    _require(physical_xy.shape == (cost + 1, 2) and actions.shape == (cost, 8) and
             np.isfinite(physical_xy).all() and np.isfinite(actions).all() and
             (np.abs(actions) <= 1).all() and np.array_equal(physical_xy[0], raw_xy[initial]),
             'trace shape, state restoration or action boundaries differ')
    _require(record['max_steps'] == sum(step[4] for step in order) >= cost >= 0,
             'rollout exceeds the registered cumulative horizon')
    _require(record['initial_physics']['sim_time'] == 0 and
             np.isclose(record['final_physics']['sim_time'], cost * dt, rtol=0., atol=1e-9),
             'physics time differs from the single-restoration step accounting')
    goal_first = _first(physical_xy, raw_xy[question['goal_row']], cfg['success_radius'], 0, cost)
    _require(record['final_goal_hit_step'] == goal_first and
             record['final_goal_success'] == (goal_first is not None), 'final-goal score differs from XY')
    stages = record['stages']
    _require(0 < len(stages) <= len(order), 'missing or extra stages')
    start = 0
    for i, stage in enumerate(stages):
        kind, hop, row, seed, cap, tolerance = order[i]
        end = stage['end_step']
        observed = tuple(stage[k] for k in ('kind', 'hop', 'goal_row', 'actor_seed', 'cap', 'tolerance'))
        _require(observed == order[i] and stage['start_step'] == start and start <= end <= min(cost, start + cap),
                 'stage order, goal, stream or step window differs')
        first = _first(physical_xy, raw_xy[row], tolerance, start, end)
        _require(stage['hit_step'] == first and (first is None or end == first) and
                 (stage['status'] == 'reached') == (first is not None), 'stage hit differs from XY')
        if kind == 'entry':
            dist_sq = float(_squared(physical_xy[start], raw_xy[row]))
            _require(np.isclose(stage['seam_distance_squared'], dist_sq, rtol=1e-14, atol=0.) and
                     np.isclose(stage['seam_distance'], np.sqrt(dist_sq), rtol=1e-14, atol=0.) and
                     stage['within_radius_ids'] == [r for r in question['radius_ids'] if dist_sq <= levels[r]],
                     'actual seam distance or radius membership differs')
        if i + 1 < len(stages):
            before, after = stage['physical_before_switch'], stage['physical_after_switch']
            _require(first is not None and before == after and
                     np.isclose(before['sim_time'], end * dt, rtol=0., atol=1e-9),
                     'switch state or physics time differs')
        start = end

    last = stages[-1]
    complete = len(stages) == len(order) and last['status'] == 'reached'
    _require(start == cost and record['success'] == complete, 'terminal stage or joint score differs')
    reason = record['exit_reason']
    if complete:
        _require(reason == 'success' and record['first_failure'] is None, 'incorrect success exit reason')
    else:
        _require(record['first_failure'] == dict(kind=last['kind'], hop=last['hop'], reason=reason),
                 'incorrect first failure attribution')
        if reason == 'stage_timeout':
            _require(last['status'] == reason and last['end_step'] - last['start_step'] == last['cap'] and
                     not record['environment_terminated'] and not record['environment_truncated'],
                     'timeout occurred before the registered cap')
        elif reason in ('environment_terminated', 'environment_truncated'):
            _require(record[reason] and last['status'] in (reason, 'reached'),
                     'unsubstantiated environment exit')
        else:
            raise ValueError(f'Unexpected exit reason {reason}')
    return record


def shard(folder, records_expected, model, identity, raw_xy, levels, cfg):
    folder = Path(folder)
    summary = read(folder / 'summary.json')
    training_dataset = cfg.get('weight_training_dataset', cfg['dataset'])
    for field in ('checkpoint_sha256', 'source_signature', 'flags_sha256'):
        _require(summary[field] == model[field], f'Shard {field} differs from verified checkpoint')
    _require(summary['input_identity'] == identity and summary['dataset_sha256'] == identity['dataset_sha256'] and
             summary['seed'] == cfg['model_seed'] and summary['checkpoint_step'] == cfg['checkpoint_step'] and
             summary['model_id'] == model['id'] and summary['method'] == model['method'] and
             summary['weight_training_dataset'] == model['env'] == training_dataset and
             summary['radius_squared'] == {str(k): v for k, v in levels.items()} and
             summary['temperature'] == 0 and summary['platform'] == 'cpu' and not summary['preflight'] and
             summary['cuda_visible_devices'] in ('', None) and summary['devices'] and
             all('cpu' in device.lower() for device in summary['devices']),
             'formal shard domain, temperature, radius, seed or device differs')
    records_file, trace_file = folder / 'records.json', folder / 'trajectories.npz'
    _require(summary['records_sha256'] == sha(records_file) and summary['trajectory_sha256'] == sha(trace_file),
             'shard artifact digest differs')
    raw = read(records_file)
    expected = {(q['question_id'], arm): q for q in records_expected
                for arm in (('composed', 'direct') if 'hops' in q else ('stitch', 'b_original'))}
    _require(set(expected) == {(r['question_id'], r['condition']) for r in raw} and
             len(expected) == len(raw) == summary['episodes'], 'duplicate, missing or unexpected conditions')
    scores = {}
    with np.load(trace_file, allow_pickle=False) as traces:
        xy, actions = traces['physical_xy'], traces['actions']
        obs_ix, act_ix = traces['observation_offsets'], traces['action_offsets']
        _require(obs_ix.shape == act_ix.shape == (len(raw) + 1,) and obs_ix[0] == act_ix[0] == 0 and
                 obs_ix[-1] == len(xy) and act_ix[-1] == len(actions) == summary['control_steps'] and
                 (np.diff(obs_ix) >= 1).all() and (np.diff(act_ix) >= 0).all() and
                 (np.diff(obs_ix) == np.diff(act_ix) + 1).all(), 'trajectory offsets or step totals differ')
        for i, record in enumerate(raw):
            key = record['question_id'], record['condition']
            episode(record, expected[key], xy[obs_ix[i]:obs_ix[i + 1]], actions[act_ix[i]:act_ix[i + 1]],
                    raw_xy, levels, cfg, summary['environment']['dt'])
            scores[key] = record
    for question in records_expected:
        if 'hops' in question:
            key = question['question_id']
            _require(scores[key, 'composed']['initial_physics'] == scores[key, 'direct']['initial_physics'],
                     f'Paired route arms did not restore the same physical state: {key}')
    return scores, summary
