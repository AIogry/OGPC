"""Independent paired-trace audit and registered statistics for Phase A.

This module does not alter the frozen training/evaluation implementation. Its
bootstrap conditions on the three trained models and resamples paired episodes
within each model/task; it does not treat episodes as training repetitions.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import pickle
import numpy as np

from impls.utils.baseline_support import read, write, sha, stamp, dependencies

CONTRASTS = [('TA4', 'T25'), ('W4', 'TA4'), ('LE4', 'W4'),
             ('S4', 'LE4'), ('G4', 'S4'), ('G4', 'GLEGACY')]


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def audit_training(root, output=None):
    root = Path(root)
    dependencies(root)
    cfg = read(root / 'config.json')
    campaign = read(root / 'campaign.json')
    for name, key in [('config.json', 'config_sha256'), ('protocol.json', 'protocol_sha256'),
                      ('jobs.json', 'job_registry_sha256'), ('source_manifest.json', 'source_manifest_sha256')]:
        demand(sha(root / name) == campaign[key], 'Registration changed: ' + name)
    preflights = []
    for job in read(root / 'jobs.json'):
        if 'preflight' not in job['kind']:
            continue
        out = root / job['output']
        demand(read(out / 'status.json')['status'] == 'completed', 'Incomplete preflight')
        summary = read(out / 'summary.json')
        demand(summary['passed'], 'Failed preflight')
        if job['kind'] == 'gpu_preflight':
            demand(summary['visible_gpu_uuid'] == cfg['gpu_slots'][job['slot']]['uuid'], 'GPU identity differs')
            demand(summary['legacy_128_update_parameter_max_error'] <= 1e-6, 'Legacy update mismatch')
        else:
            demand(summary['cases'] == 15 and all(x['actions_bitwise_equal'] and x['observations_bitwise_equal']
                   for x in summary['rows']), 'Old physical reproduction incomplete')
        preflights.append({'id': job['id'], 'summary_sha256': sha(out / 'summary.json')})
    first = read(root / 'jobs/preflight_gpu0/summary.json')
    demand(first['initial_parameter_sha256_by_seed'] == read(root / 'jobs/preflight_gpu1/summary.json')
           ['initial_parameter_sha256_by_seed'], 'Cross-device initial parameters differ')
    with np.load(root / 'inputs/queries.npz') as z:
        offset, scale = z['offset'], z['scale']
    expected_streams, expected_rng_states = {}, {}
    batch_root = root / 'analysis/batch_streams'
    batch_root.mkdir(exist_ok=True)
    for seed in cfg['seeds']:
        rng = np.random.default_rng(cfg['sampling_seed'] + seed)
        digest = hashlib.sha256()
        per_batch = np.empty((cfg['training_updates'], 32), np.uint8)
        for step in range(1, cfg['training_updates']+1):
            encoded = rng.integers(cfg['training_queries'], size=cfg['batch_size']).astype(np.int64).tobytes()
            digest.update(encoded)
            per_batch[step-1] = np.frombuffer(hashlib.sha256(encoded).digest(), np.uint8)
            if step in cfg['milestones']: expected_rng_states[(seed,step)] = rng.bit_generator.state
        expected_streams[str(seed)] = digest.hexdigest()
        batch_path = batch_root / f'seed{seed}.npz'
        if batch_path.exists():
            with np.load(batch_path) as z: demand(np.array_equal(z['sha256_bytes'], per_batch), 'Reconstructed batch hashes changed')
        else:
            np.savez_compressed(batch_path, sha256_bytes=per_batch, steps=np.arange(1,cfg['training_updates']+1))
    models = []
    for condition in cfg['new_label_conditions']:
        label_hash = sha(root / 'labels' / condition / 'labels.npz')
        demand(label_hash == read(root / 'labels' / condition / 'metadata.json')['labels_sha256'], 'Label cache changed')
        for seed in cfg['seeds']:
            out = root / 'jobs' / f'train__{condition}__s{seed}'
            s, p = read(out / 'summary.json'), read(out / 'protocol.json')
            demand(read(out / 'status.json')['status'] == 'completed', 'Training incomplete')
            demand(s['updates'] == p['updates'] == 30000 and p['parameter_count'] == 133890, 'Training budget/capacity differs')
            demand(p['labels_sha256'] == label_hash and p['queries_sha256'] == cfg['query_sha256'], 'Training input differs')
            demand(p['initial_parameter_sha256'] == s['initial_parameter_sha256'] ==
                   first['initial_parameter_sha256_by_seed'][str(seed)], 'Initialization differs')
            demand(s['common_query_indices_sha256'] == expected_streams[str(seed)], 'Query stream differs')
            demand(p['visible_gpu_uuid'] in {x['uuid'] for x in cfg['gpu_slots']}, 'Unauthorized GPU identity')
            demand(p['batch_size'] == 256 and p['learning_rate'] == .0003 and p['execution_model_updates'] == 0,
                   'Optimizer/executor contract differs')
            history = read(out / 'history.json')
            demand([x['step'] for x in history] == [1] + list(range(1000, 30001, 1000)), 'Learning curve incomplete')
            demand(all(np.isfinite(x['batch_loss']) for x in history), 'Nonfinite optimization')
            demand([x['step'] for x in s['checkpoints']] == [10000, 30000], 'Wrong checkpoints')
            for row in s['checkpoints']:
                cp = out / row['file']
                demand(sha(cp) == row['sha256'] == read(cp.with_suffix('.json'))['sha256'], 'Checkpoint changed')
                with cp.open('rb') as stream:
                    payload = pickle.load(stream)
                demand(payload['steps'] == row['step'] and payload['seed'] == seed and payload['condition'] == condition,
                       'Checkpoint identity differs')
                demand(payload['rng_state'] == expected_rng_states[(seed,row['step'])], 'Saved sampling RNG differs from declared stream')
                demand(int(payload['optimizer_state'][0].count) == row['step'], 'Adam update count differs from checkpoint step')
                demand(np.array_equal(payload['offset'], offset) and np.array_equal(payload['scale'], scale), 'Normalization changed')
                leaves = []
                def walk(v):
                    if hasattr(v, 'items'):
                        for child in v.values(): walk(child)
                    else: leaves.append(np.asarray(v))
                walk(payload['params'])
                demand(sum(x.size for x in leaves) == 133890 and all(np.isfinite(x).all() for x in leaves), 'Invalid model parameters')
            models.append({'condition': condition, 'seed': seed, 'summary_sha256': sha(out / 'summary.json'),
                           'checkpoints': s['checkpoints'], 'gpu_uuid': p['visible_gpu_uuid']})
    result = {'verified_at': stamp(), 'passed': True, 'auditor_sha256': sha(Path(__file__)),
              'preflights': preflights, 'new_networks': len(models), 'updates': 450000,
              'batch_streams_recomputed': expected_streams, 'models': models}
    result['per_batch_hashes'] = {p.name:sha(p) for p in batch_root.glob('seed*.npz')}
    result['per_batch_hash_scope'] = 'Core A recorded a hash of the complete ordered byte stream and checkpoint RNG states. Individual batch hashes are reconstructed here from the registered RNG, checked against that complete-stream hash and both saved milestone RNG states; they are not falsely presented as extra original training logs.'
    write(output or root / 'analysis/training_audit.json', result)
    return result


def replay_cases(root, cases):
    """Replay stored actions, not a recomputed policy; verify exact simulator success."""
    from impls.utils.baseline_support import policy_for
    results = []
    groups = defaultdict(list)
    for case in cases: groups[case['model']].append(case)
    for model, selected in groups.items():
        p = policy_for(root, model, platform='cpu')
        try:
            for case in selected:
                out = Path(root) / case['output']
                row = read(out / 'records.json')[case['record_index']]
                with np.load(out / 'trajectories.npz') as z:
                    i = case['record_index']
                    obs = z['observations'][z['observation_offsets'][i]:z['observation_offsets'][i+1]]
                    act = z['actions'][z['action_offsets'][i]:z['action_offsets'][i+1]]
                s, info = p.env.reset(seed=row['env_seed'], options={'task_id': row['task']})
                if case.get('bank_path'):
                    bank=read(case['bank_path'])
                    entry=next(x for x in bank['records'] if x['bank_pair_id']==row['bank_pair_id'])
                    p.env.unwrapped.set_state(np.asarray(entry['start'],np.float64),np.zeros_like(p.env.unwrapped.data.qvel))
                    p.env.unwrapped.set_goal(goal_xy=np.asarray(entry['goal'],np.float64))
                    s=p.env.unwrapped.get_ob();info['goal']=np.asarray(entry['goal'],np.float64)
                demand(np.array_equal(np.asarray(s, np.float32), obs[0]), 'Replay initial observation mismatch')
                demand(np.array_equal(info['goal'], row['goal']), 'Replay goal mismatch')
                terminated = truncated = False
                for t, a in enumerate(act):
                    s, _, terminated, truncated, info = p.env.step(a)
                    demand(np.array_equal(np.asarray(s, np.float32), obs[t+1]), 'Stored action replay observation differs')
                    demand(not (terminated or truncated) or t == len(act)-1, 'Replay stops before saved endpoint')
                demand((terminated or truncated) and bool(info['success']) == row['success'], 'Replay outcome differs')
                results.append({**case, 'actions_replayed': len(act), 'observations_bitwise_equal': True,
                                'terminated': bool(terminated), 'truncated': bool(truncated), 'success': bool(info['success']),
                                'final_physics_distance_m': float(np.linalg.norm(p.env.unwrapped.get_xy()-np.asarray(row['goal'])[:2]))})
        finally:
            p.env.close()
    return results


def study_cohort(root, split, study):
    cfg = read(root / 'config.json')
    if study == 'A':
        allocation = read(root / 'protocol.json')['allocation']['A_' + split]
        jobs = read(root / 'jobs.json')
        contrasts = CONTRASTS
    else:
        registration = read(root / 'extensions' / study / 'protocol.json')
        cfg.update(conditions=registration['conditions'], core_executors=registration['executors'])
        if study in ('C_bank','C_bank_action'):
            bank=read(root/'extensions/C_bank/bank.json')
            allocation=[min(r['episode'] for r in bank['records']),max(r['episode'] for r in bank['records'])]
        else:allocation = registration['allocation'][split]
        jobs = read(root / 'extensions' / study / 'jobs.json')
        contrasts = registration.get('comparison_pairs',[['SPOOL4','NATIVE'],['G4','NATIVE'],['G4','SPOOL4']])
    return cfg, allocation, [j for j in jobs if j['kind'] == 'eval' and j['split'] == split], contrasts


def result_suffix(study, split):
    return split if study == 'A' else study + '_' + split


def audit_extension_training(root, study='SPOOL4'):
    root = Path(root)
    cfg = read(root/'config.json')
    registration = root/'extensions'/study/'protocol.json'
    base = read(root/'analysis/training_audit_full.json')
    label_path = root/'labels'/study/'labels.npz'
    meta = read(root/'labels'/study/'metadata.json')
    demand(sha(label_path) == meta['labels_sha256'] and meta['fallbacks'] == 0, 'Extension labels invalid')
    models = []
    for seed in cfg['seeds']:
        out = root/'jobs'/f'train__{study}__s{seed}'
        p, s = read(out/'protocol.json'), read(out/'summary.json')
        demand(read(out/'status.json')['status'] == 'completed', 'Extension training incomplete')
        demand(p['extension_protocol_sha256'] == sha(registration), 'Extension registration changed')
        demand(p['labels_sha256'] == meta['labels_sha256'] and p['queries_sha256'] == cfg['query_sha256'], 'Extension data differs')
        demand(p['updates'] == s['updates'] == 30000 and p['parameter_count'] == 133890, 'Extension training budget/capacity differs')
        demand(s['common_query_indices_sha256'] == base['batch_streams_recomputed'][str(seed)], 'Extension query stream differs')
        demand(p['initial_parameter_sha256'] == read(root/'jobs/preflight_gpu0/summary.json')['initial_parameter_sha256_by_seed'][str(seed)], 'Extension initialization differs')
        demand(p['visible_gpu_uuid'] in {x['uuid'] for x in cfg['gpu_slots']}, 'Extension GPU identity differs')
        demand(s['batch_index_hashes_sha256'] == sha(out/'batch_index_hashes.npz'), 'Extension batch cache changed')
        with np.load(out/'batch_index_hashes.npz') as a, np.load(root/'analysis/batch_streams'/f'seed{seed}.npz') as b:
            demand(np.array_equal(a['sha256_bytes'], b['sha256_bytes']) and np.array_equal(a['steps'], b['steps']), 'Per-batch query fingerprints differ')
        for row in s['checkpoints']:
            cp = out/row['file']
            demand(sha(cp) == row['sha256'] == read(cp.with_suffix('.json'))['sha256'], 'Extension checkpoint changed')
            with cp.open('rb') as stream: payload = pickle.load(stream)
            demand(payload['condition'] == study and payload['steps'] == row['step'] and int(payload['optimizer_state'][0].count) == row['step'], 'Extension checkpoint/update count mismatch')
        demand([x['step'] for x in s['checkpoints']] == [10000,30000], 'Extension milestones differ')
        models.append({'seed':seed,'protocol_sha256':sha(out/'protocol.json'),'summary_sha256':sha(out/'summary.json'),
                       'checkpoints':s['checkpoints'],'actual_per_batch_fingerprints_match_core_stream':True})
    result = {'passed':True,'verified_at':stamp(),'study':study,'auditor_sha256':sha(Path(__file__)),
              'networks':len(models),'updates':len(models)*30000,'models':models}
    write(root/f'analysis/training_audit_{study}.json',result)
    return result


def audit_split(root, split, study='A'):
    root = Path(root)
    dependencies(root)
    cfg, allocation, jobs, _ = study_cohort(root, split, study)
    demand(len(jobs) == len(cfg['conditions'])*len(cfg['core_executors'])*len(cfg['seeds']), 'Evaluation matrix incomplete')
    inventory = {x['id']: x for x in read(root / 'inventory.json')['selected']}
    bank=read(root/'extensions/C_bank/bank.json') if study in ('C_bank','C_bank_action') else None
    bank_lookup={(r['task'],r['episode']):r for r in bank['records']} if bank else None
    matched, verified, boundary_cases = {}, [], []
    total_steps = total_episodes = 0
    for job in jobs:
        out = root / job['output']
        demand(read(out / 'status.json')['status'] == 'completed', 'Incomplete job: ' + job['id'])
        p, s, rows = (read(out / f'{name}.json') for name in ['protocol', 'summary', 'records'])
        demand(p['backend'] == 'cpu' and all('cpu' in d for d in p['policy_devices']), 'CPU evaluation contract changed')
        demand(p['model'] == job['model'] and p['condition'] == job['condition'] and p['split'] == result_suffix(study, split), 'Evaluation identity mismatch')
        demand(p['max_episode_steps'] == 1000 and p['goal_tolerance'] == 1. and p['temperature'] == 0., 'Task contract changed')
        demand(p['replan_period'] == 1 and p['parameter_updates'] == 0, 'Execution contract changed')
        demand(p['physical_task_unchanged'] == (bank is None), 'Task override contract differs')
        direct=p.get('interface')=='direct_action_student'
        demand(p['original_checkpoint_sha256'] == inventory[job['model']]['checkpoint_sha256'], 'Executor changed')
        if p['planner_checkpoint']:
            demand(sha(p['planner_checkpoint']) == p['planner_checkpoint_sha256'], 'Planner identity changed')
        if direct:
            demand(sha(p['direct_action_checkpoint'])==p['direct_action_checkpoint_sha256'], 'Direct actor identity changed')
            demand(s['frozen_executor_deployment_queries']==0 and s['direct_student_deployment_queries']==s['physical_policy_queries'], 'Direct interface still calls old executor')
        keys = {(r['task'], r['episode']) for r in rows}
        expected = set(bank_lookup) if bank else {(t, e) for t in range(1, 6) for e in range(allocation[0], allocation[1]+1)}
        demand(keys == expected and len(keys) == len(rows), 'Missing/duplicated/out-of-window episodes')
        with np.load(out / 'trajectories.npz') as z:
            obs, act, oo, ao = [z[k] for k in ['observations', 'actions', 'observation_offsets', 'action_offsets']]
        with np.load(out / 'commands.npz') as z:
            commands, handoffs, co = [z[k] for k in ['commands', 'final_goal_handoff', 'action_offsets']]
        demand(np.isfinite(obs).all() and np.isfinite(act).all() and np.isfinite(commands).all(), 'Nonfinite physical values')
        demand(np.all(np.abs(act) <= 1.+1e-6), 'Invalid action bound')
        demand(len(oo) == len(ao) == len(rows)+1 and np.array_equal(ao, co), 'Offset counts differ')
        demand(oo[0] == ao[0] == 0 and oo[-1] == len(obs) and ao[-1] == len(act) == len(commands) == len(handoffs), 'Offset extent differs')
        demand(np.all(np.diff(oo) > 0) and np.all(np.diff(ao) > 0), 'Unordered physical offsets')
        failures = defaultdict(int)
        for i, row in enumerate(rows):
            trace = obs[oo[i]:oo[i+1]]
            command = commands[ao[i]:ao[i+1]]
            n = int(ao[i+1]-ao[i])
            demand(n == row['steps'] and len(trace) == n+1 and 1 <= n <= 1000, 'Invalid episode length')
            demand(np.array_equal(trace[0], np.asarray(row['initial_state'], np.float32)), 'Initial state mismatch')
            demand(row['goal'] == row['policy_goal'], 'Environment and original policy goal mixed')
            if bank:
                entry=bank_lookup[(row['task'],row['episode'])]
                demand(row['bank_pair_id']==entry['bank_pair_id'] and row['goal']==entry['goal'] and row['initial_state']==entry['start'], 'Bank position/identity differs')
                demand(row['bank_sha256']==sha(root/'extensions/C_bank/bank.json') and row['bank_covered_at_1m']==entry['covered_at_1m'], 'Bank coverage/cache differs')
            goal = np.asarray(row['goal'])
            distances = np.linalg.norm(trace-goal, axis=1)
            near = np.flatnonzero(np.abs(distances[1:]-1.) <= 1e-5)
            if len(near): boundary_cases.append({'model': job['model'], 'output': job['output'], 'record_index': i,
                                                 'task': row['task'], 'episode': row['episode'], 'near_steps': (near+1).tolist(),
                                                 'bank_path':p.get('bank_path')})
            demand(not np.any(distances[1:-1] < 1.-1e-5), 'Episode continued after success')
            demand(not row['success'] or distances[-1] <= 1.+1e-5, 'False success')
            demand(row['success'] or distances[-1] >= 1.-1e-5, 'Missed success')
            demand(row['success'] or n == 1000, 'Failure before the original budget')
            expected_handoff = np.linalg.norm(np.asarray(goal, np.float32)-trace[:-1], axis=1) <= 1.
            if job['condition'] == 'NATIVE' or direct:
                demand(np.array_equal(command, np.broadcast_to(np.asarray(goal, np.float32), command.shape)), 'Native commands differ')
                expected_handoff[:] = False
            demand(np.array_equal(handoffs[ao[i]:ao[i+1]], expected_handoff), 'Handoff flags differ')
            if expected_handoff.any():
                demand(np.array_equal(command[expected_handoff], np.broadcast_to(np.asarray(goal, np.float32), command[expected_handoff].shape)), 'Handoff command differs')
            demand(row['diagnostic']['final_goal_handoff_steps'] == int(expected_handoff.sum()), 'Handoff summary mismatch')
            key = (job['model'], row['task'], row['episode'])
            identity = [row[k] for k in ['env_seed', 'actor_seed', 'initial_state', 'goal']]
            if bank:identity.append(row['bank_initial_physics_sha256'])
            demand(key not in matched or matched[key] == identity, 'Pairing mismatch')
            matched[key] = identity
            if not row['success']:
                failures['budget_exhausted'] += 1
                failures['never_left_start_cell'] += int(row['never_left_start_cell'])
                failures['tail100_displacement_below025m'] += int(row['tail_100_displacement'] < .25)
                failures['entered_within2_grid_cells'] += int(row['best_grid_distance'] <= 2)
            total_steps += n
        total_episodes += len(rows)
        demand(s['successes'] == sum(r['success'] for r in rows) and s['episodes'] == len(rows), 'Aggregate counts differ')
        demand(abs(s['success_rate'] - s['successes']/len(rows)) < 1e-12, 'Aggregate rate differs')
        demand(s['physical_policy_queries'] == len(act) and s['command_cache_sha256'] == sha(out / 'commands.npz'), 'Command ledger differs')
        verified.append({'id': job['id'], 'model': job['model'], 'condition': job['condition'], 'episodes': len(rows),
                         'successes': s['successes'], 'steps': len(act), 'failure_descriptors': dict(failures),
                         'artifacts': {n: sha(out / n) for n in ['records.json', 'trajectories.npz', 'commands.npz', 'protocol.json', 'summary.json']}})
    replays = replay_cases(root, boundary_cases)
    models = sorted({j['model'] for j in jobs})
    for model in models:
        demand(sha(inventory[model]['checkpoint']) == inventory[model]['checkpoint_sha256'], 'Frozen executor hash changed')
    result = {'passed': True, 'verified_at': stamp(), 'auditor_sha256': sha(Path(__file__)), 'split': split,
              'episodes': total_episodes, 'environment_steps': total_steps, 'matched_tasks': len(matched),
              'boundary_replays': replays, 'verified_evaluations': verified, 'original_models_unchanged': models,
              'termination_scope': 'All saved records stop at success or1000steps. Float32 tolerance-boundary cases are replayed in the original simulator. Termination/truncation flags were not saved by the frozen evaluator; timeout and success descriptors here are derived, not raw flags.',
              'physics_scope': 'Array and pairing checks cover all episodes. Independent physical replay covers the listed boundary cases plus90 old preflight cases; it is not a new-policy replay of every episode.',
              'failure_scope': 'Overlapping descriptive categories, not a causal partition. Tail displacement threshold0.25m is exploratory.'}
    result['study'] = study
    write(root / f'analysis/trace_audit_{result_suffix(study, split)}.json', result)
    return result


def summarize_split(root, split, study='A'):
    root = Path(root)
    cfg, _, jobs, contrasts = study_cohort(root, split, study)
    conditions = cfg['conditions']
    summary = {'analyzed_at': stamp(), 'split': split, 'study': study, 'bootstrap_replicates': 10000,
               'bootstrap_seed': cfg['bootstrap_seed'], 'scope': 'Paired episode bootstrap within fixed model seed and task, with equal seed/task weights; not an interval over independent training runs.', 'executors': {}}
    for method in cfg['core_executors']:
        rows = {}
        for seed in cfg['seeds']:
            for c in conditions:
                model = f'{method}__{cfg["environment"]}__s{seed}'
                job = next(j for j in jobs if j['model'] == model and j['condition'] == c)
                path = root / job['output']
                rows[(seed, c)] = read(path / 'records.json')
        means, seeds, by_task, totals = [], {}, {}, {}
        for c in conditions:
            seeds[c] = {str(seed): float(np.mean([r['success'] for r in rows[(seed, c)]])) for seed in cfg['seeds']}
            by_task[c] = {str(t): float(np.mean([r['success'] for seed in cfg['seeds'] for r in rows[(seed, c)] if r['task'] == t])) for t in range(1, 6)}
            means.append(float(np.mean(list(seeds[c].values()))))
            totals[c] = {'successes': sum(r['success'] for seed in cfg['seeds'] for r in rows[(seed, c)]),
                         'episodes': sum(len(rows[(seed, c)]) for seed in cfg['seeds']),
                         'mean_steps_all_episodes': float(np.mean([r['steps'] for seed in cfg['seeds'] for r in rows[(seed, c)]])),
                         'final_goal_handoff_steps': sum(r['diagnostic']['final_goal_handoff_steps'] for seed in cfg['seeds'] for r in rows[(seed, c)])}
        rng = np.random.default_rng(cfg['bootstrap_seed'])
        bootstrap = np.zeros((10000, len(conditions)))
        outcomes = []
        for seed in cfg['seeds']:
            for task in range(1, 6):
                columns = [sorted((r for r in rows[(seed, c)] if r['task'] == task), key=lambda r:r['episode']) for c in conditions]
                demand(all([r['episode'] for r in col] == [r['episode'] for r in columns[0]] for col in columns), 'Statistics pairing differs')
                a = np.asarray([[r['success'] for r in col] for col in columns], float).T
                draw = rng.integers(len(a), size=(10000, len(a)))
                bootstrap += a[draw].mean(axis=1)/(len(cfg['seeds'])*5)
                outcomes.append(a)
        outcome = np.concatenate(outcomes)
        means = np.asarray(means)
        def contrast(new, old):
            i, j = conditions.index(new), conditions.index(old)
            difference = bootstrap[:, i]-bootstrap[:, j]
            return {'new': new, 'reference': old, 'difference_pp': float(100*(means[i]-means[j])),
                    'conditional_paired_ci95_pp': (100*np.quantile(difference, [.025, .975])).tolist(),
                    'conditional_one_sided95_lower_pp': float(100*np.quantile(difference, .05)),
                    'rescued': int(np.sum((outcome[:,i] == 1) & (outcome[:,j] == 0))),
                    'harmed': int(np.sum((outcome[:,i] == 0) & (outcome[:,j] == 1))),
                    'seed_differences_pp': {str(s): 100*(seeds[new][str(s)]-seeds[old][str(s)]) for s in cfg['seeds']}}
        primary = [contrast(a,b) for a,b in contrasts]
        native, g4 = (conditions.index('NATIVE') if 'NATIVE' in conditions else None), conditions.index('G4')
        gain = means[g4]-means[native] if native is not None else None
        recovery = {}
        for c in conditions:
            i = conditions.index(c)
            d = contrast(c, 'G4')
            ratio = float((means[i]-means[native])/gain) if gain is not None and gain >= .1 else None
            recovery[c] = {'recovery': ratio, 'G4_gain_pp': float(100*gain) if gain is not None else None, 'difference_to_G4': d,
                           'point_retains_most': ratio is not None and ratio >= .8 and means[i]-means[g4] >= -.05,
                           'conditional_noninferiority': d['conditional_one_sided95_lower_pp'] > -5,
                           'cross_training_seed_equivalence': 'Not established by this fixed-model episode bootstrap.',
                           'recovery_scope': 'Not calculated without a native reference on this same episode window.' if native is None else 'Same-window native reference.'}
        summary['executors'][method] = {'mean_success': dict(zip(conditions, means.tolist())), 'seed_success': seeds,
            'task_success': by_task, 'counts_and_execution': totals, 'primary_contrasts': primary, 'recovery': recovery}
    write(root / f'analysis/paired_statistics_{result_suffix(study, split)}.json', summary)
    return summary


def review_pilot(root):
    root = Path(root)
    training = audit_training(root)
    audit = audit_split(root, 'pilot')
    stats = summarize_split(root, 'pilot')
    phase0 = read(root / 'readonly_analysis.json')
    attachment = next(r for r in phase0['adjacent_label_comparisons'] if r['new'] == 'G4' and r['reference'] == 'GLEGACY')
    difference = {m: next(x for x in d['primary_contrasts'] if x['new'] == 'G4' and x['reference'] == 'GLEGACY')
                  for m,d in stats['executors'].items()}
    demand(all(abs(x['difference_pp']) <= 5 for x in difference.values()), 'Large attachment shift requires review before release')
    review = {'reviewed_at': stamp(), 'allow_confirmation': True, 'reviewer_source_sha256': sha(Path(__file__)),
              'training_audit_sha256': sha(root / 'analysis/training_audit.json'),
              'trace_audit_sha256': sha(root / 'analysis/trace_audit_pilot.json'),
              'paired_statistics_sha256': sha(root / 'analysis/paired_statistics_pilot.json'),
              'G4_vs_GLEGACY': difference, 'attachment_label_changes': attachment,
              'decision': 'Release every one of the48 preregistered confirmation jobs, including zero-success arms. No condition, endpoint, learning rule or episode allocation changed.',
              'reason': 'Legacy update parity and90 old-case physical reproductions pass. G4 preserves the original routing tie rule; the actual-bin attachment changes labels as registered, with small mean change and no>5pp pilot mean deviation. Rare large label changes remain reported, not discarded.',
              'conditional_followup': 'The large G4/S4 pilot gap motivates the registered SPOOL4 control. Its claim will use its own unused episodes, after the fixed A confirmation.'}
    write(root / 'analysis/pilot_review.json', review)
    req = read(root / 'requirements.json')
    for row in req['items']:
        if row['id'] == 'A.15_networks': row.update(status='completed', evidence='analysis/training_audit.json')
    write(root / 'requirements.json', req)
    write(root / 'progress.json', {'updated_at': stamp(), 'status': 'active', 'phase': 'A_confirmation_released',
          'last_goal_turn_classification': 'progress', 'completed_networks': training['new_networks'],
          'audited_pilot_episodes': audit['episodes'], 'next_required': ['Run all48 confirmation jobs', 'Audit confirmation and paired statistics',
          'SPOOL4 conditional confirmation', 'B/C decisions and registered work', 'Final H1-H6 findings and scope audit']})
    return review


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['review-pilot', 'audit', 'statistics', 'extension-training'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=['pilot', 'confirmation'], default='confirmation')
    parser.add_argument('--study', choices=['A', 'SPOOL4', 'C_reuse', 'C_action', 'C_bank', 'C_bank_action'], default='A')
    args = parser.parse_args()
    if args.action == 'review-pilot': result = review_pilot(args.root)
    elif args.action == 'audit': result = audit_split(args.root, args.split, args.study)
    elif args.action == 'extension-training': result = audit_extension_training(args.root, args.study)
    else: result = summarize_split(args.root, args.split, args.study)
    print({k:v for k,v in result.items() if k in ('passed', 'allow_confirmation', 'episodes', 'split', 'reviewed_at')})
