"""Prepare, fit, evaluate and verify a registered local-metric comparison."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from impls.evaluation.local_metric.bank import Records, QuerySampler, episode_partitions
from impls.evaluation.local_metric.report import (
    compare, independent_precision, query_rows, readback, save_csv,
)
from impls.evaluation.local_metric.rollout import run, save_traces
from impls.experiments.local_metric.study import actor_record, open_policy, paths, verify_data
from impls.runtime.artifacts import read, sha, status, write


def prepare(args, cfg, base):
    pilot = base / 'pilot'
    audit = read(pilot / 'audit.json')
    if not audit['valid'] or audit['queries'] != cfg['pilot_anchors'] * cfg['pilot_targets']:
        raise ValueError('Complete the registered pilot before freezing the formal bank')
    plan = read(pilot / 'calibration_plan.json')
    folder = base / 'bank'
    manifest = folder / 'manifest.json'
    if manifest.is_file():
        bank = read(manifest)
        if bank['configuration'] != cfg or bank['pilot_audit_sha256'] != sha(pilot / 'audit.json'):
            raise ValueError('Existing bank differs from configuration or pilot')
        for filename, digest in bank['files'].items():
            if sha(folder / filename) != digest:
                raise ValueError(f'Bank has changed: {filename}')
        return
    folder.mkdir(parents=True, exist_ok=True)
    train, val = paths(args.datasets, args.body)
    record = actor_record(args.inputs, args.body, 'gcbc', cfg['actor_seed'])
    data_identity = verify_data(record, train, val)
    data = Records.load(train)
    policy = open_policy(record, args.platform)
    widths = cfg['pilot_bounds_m'][args.body]
    phases = episode_partitions(len(data.end), cfg['sampling_seed'])
    rows, counts, phase_sets = [], {}, {}
    try:
        for phase, n in [('calibration', cfg['calibration_anchors']),
                         ('evaluation', cfg['evaluation_anchors'])]:
            sampler = QuerySampler(data, policy.env, phases[phase],
                                   cfg['sampling_seed'] + len(rows), cfg['sampling_stride'])
            sampled, counts[phase] = sampler.sample(n, cfg['cross_targets'], max(cfg['radii_m']),
                                                     widths, phase, plan=plan)
            phase_sets[phase] = {r['anchor_episode'] for r in sampled}
            for row in sampled:
                row['group'] += len(rows)
                row['query'] += len(rows)
            rows.extend(sampled)
    finally:
        policy.env.close()
    pilot_episodes = {r['anchor_episode'] for r in read(pilot / 'queries.json')}
    if (phase_sets['evaluation'] & phase_sets['calibration']
            or (phase_sets['evaluation'] | phase_sets['calibration']) & pilot_episodes):
        raise ValueError('A source episode crossed the pilot, calibration or evaluation boundary')
    if any(len(phase_sets[p]) != n for p, n in [('calibration', cfg['calibration_anchors']),
                                               ('evaluation', cfg['evaluation_anchors'])]):
        raise ValueError('Unexpected number of unique start episodes')
    frame_rows = np.unique([r[k] for r in rows for k in ('anchor', 'target')])
    temp = folder / 'frames.tmp.npz'
    np.savez_compressed(temp, frame_rows=frame_rows, observation=data.observation[frame_rows],
                        qpos=data.qpos[frame_rows], qvel=data.qvel[frame_rows])
    temp.replace(folder / 'frames.npz')
    write(folder / 'queries.json', rows)
    write(manifest, dict(configuration=cfg, data=data_identity, counts=counts,
                         pilot_audit_sha256=sha(pilot / 'audit.json'),
                         files={f: sha(folder / f) for f in ('queries.json', 'frames.npz')}))
    status(folder, 'completed', queries=len(rows), body=args.body, counts=counts)


def evaluate(args, cfg, base):
    from impls.experiments.local_metric.training import scores

    folder = base / 'bank'
    manifest = read(folder / 'manifest.json')
    if manifest['configuration'] != cfg:
        raise ValueError('Evaluation would use a changed query protocol')
    for filename, digest in manifest['files'].items():
        if sha(folder / filename) != digest:
            raise ValueError(f'Evaluation bank failed readback: {filename}')
    record = actor_record(args.inputs, args.body, args.method, cfg['actor_seed'])
    for part, identity in manifest['data'].items():
        if record['dataset_identity'][part]['sha256'] != identity['sha256']:
            raise ValueError(f'{args.method} used different data')
    trained = read(base / 'models/completion.json')
    if trained['data'] != manifest['data']:
        raise ValueError('Metric training and evaluation dataset identities differ')
    identity = dict(actor=record, models=trained['models'], bank=sha(folder / 'manifest.json'))
    output = base / 'actors' / args.method
    done = output / 'completion.json'
    if done.is_file():
        previous = read(done)
        if previous['identity'] != identity:
            raise ValueError('Completed actor execution identity changed')
        if any(sha(output / name) != value for name, value in previous['files'].items()):
            raise ValueError('Completed actor files no longer match published digests')
        return
    output.mkdir(parents=True, exist_ok=True)
    queries = read(folder / 'queries.json')
    with np.load(folder / 'frames.npz', allow_pickle=False) as archive:
        frame_rows = archive['frame_rows']
        frame = SimpleNamespace(observation=archive['observation'], qpos=archive['qpos'], qvel=archive['qvel'])
    index = {int(orig): idx for idx, orig in enumerate(frame_rows)}
    compact = [dict(row, anchor=index[row['anchor']], target=index[row['target']]) for row in queries]
    distances = scores(cfg, base / 'models',
                       frame.observation[[r['anchor'] for r in compact]],
                       frame.observation[[r['target'] for r in compact]])
    policy = open_policy(record, args.platform)
    try:
        traces, seconds = run(policy, frame, compact, max(cfg['budgets']), cfg['batch_rollout'], output)
    finally:
        policy.env.close()
    save_traces(output / 'trajectories.npz', traces)
    audit = readback(output / 'trajectories.npz', queries, traces, cfg['radii_m'], cfg['budgets'])
    rows = query_rows(queries, traces, cfg['radii_m'], cfg['budgets'], distances)
    results, strata = compare(rows, cfg)
    for result in results:
        expected = independent_precision(rows, result['metric'], result['budget'],
                                         result['radius_m'], result['keep'])
        if (result['hits'] != expected['hits'] or result['selected'] != expected['selected']
                or not np.isclose(result['oracle_precision'], expected['oracle'] / expected['selected'])
                or not np.isclose(result['oracle_any'], expected['any'] / result['anchors'])
                or not np.isclose(result['random_precision'], expected['all_hits'] / expected['all_candidates'])):
            raise ValueError('Independent precision and oracle counts differ')
    save_csv(output / 'queries.csv', rows)
    write(output / 'comparison.json', results)
    write(output / 'strata.json', strata)
    write(output / 'diagnostics.json', diagnostics(rows, cfg))
    write(output / 'audit.json', dict(audit, seconds=seconds, independent_comparison=len(results)))
    names = ('trajectories.npz', 'trajectories.json', 'queries.csv', 'comparison.json',
             'strata.json', 'diagnostics.json', 'audit.json')
    write(done, dict(identity=identity, files={name: sha(output / name) for name in names}))
    status(output, 'completed', **audit, seconds=seconds)


def diagnostics(rows, cfg):
    from scipy.stats import spearmanr

    conditions = []
    for budget in cfg['budgets']:
        for radius in cfg['radii_m']:
            key = f'hit_{budget}_{radius:g}m'
            for cross in (True, False):
                bank = [r for r in rows if r['phase'] == 'evaluation' and r['cross'] == cross]
                hits = [r for r in bank if r[key] is not None]
                correlations = {}
                for name in ('xy', 'ddl', 'qrl_iqe'):
                    x, y = [r[name] for r in hits], [r[key] for r in hits]
                    correlations[name] = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
                conditions.append(dict(budget=budget, radius_m=radius, cross=cross, queries=len(bank),
                                       success=len(hits), spearman_on_hits=correlations,
                                       mean_min_error_m=float(np.mean([r['min_error_m'] for r in bank])),
                                       mean_last_error_m=float(np.mean([r['last_error_m'] for r in bank]))))
    return conditions


def execute(args, cfg):
    root = args.root
    base = root / args.body
    if args.phase == 'prepare':
        prepare(args, cfg, base)
    elif args.phase == 'train':
        from impls.experiments.local_metric.training import fit

        bank = read(base / 'bank/manifest.json')
        if bank['configuration'] != cfg:
            raise ValueError('Metric training configuration differs from frozen protocol')
        train, val = paths(args.datasets, args.body)
        if any(sha(Path(v['path'])) != v['sha256'] for v in bank['data'].values()):
            raise ValueError('Metric training data changed after registration')
        fit(cfg, train, val, base / 'models', bank['data'])
    elif args.phase == 'evaluate':
        if not args.method:
            raise ValueError('Provide an actor --method')
        evaluate(args, cfg, base)
    elif args.phase == 'report':
        from impls.evaluation.local_metric.report import summarize
        summarize(root, cfg)
