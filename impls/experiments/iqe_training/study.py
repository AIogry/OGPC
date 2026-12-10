"""Train AQM IQE and compare its local rankings with XY on shared policy rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from impls.evaluation.local_metric.bank import Records
from impls.evaluation.local_metric.iqe_rollout import compare, first_hits, make_queries
from impls.evaluation.local_metric.rollout import load_traces, run, save_traces
from impls.experiments.local_metric.study import actor_record, open_policy, paths
from impls.runtime.artifacts import read, sha, status, write


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/iqe_training/giant_stitch_rollout.json'


def report(root, config, bodies):
    table = ['# Giant-Stitch IQE / XY rollout comparison', '',
             '| Body | Policy | Radius (m) | Reached / queries | Comparable pairs | XY agreement | IQE agreement |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for body in bodies:
        for method in config['methods']:
            folder = root / body / method
            entry = read(folder / 'completion.json')
            for filename, digest in entry.items():
                if sha(folder / filename) != digest:
                    raise ValueError(f'Changed evaluation output: {folder / filename}')
            for result in read(folder / 'comparison.json'):
                def rate(metric):
                    value = result['metrics'][metric]['order_accuracy']
                    return f'{value:.1%}' if value is not None else '—'

                table.append(f'| {body} | {method} | {result["radius_m"]:g} | '
                             f'{result["reached"]}/{result["queries"]} | {result["comparable"]} | '
                             f'{rate("xy_m")} | {rate("iqe")} |')
    table.extend(['', 'Per-policy comparison files include first-hit time and success by distance band.', ''])
    output = root / ('FINDINGS.md' if len(bodies) > 1 else f'FINDINGS-{bodies[0]}.md')
    output.write_text('\n'.join(table), encoding='utf-8')
    return output


def require_backend(platform):
    import jax

    if jax.default_backend() != platform:
        raise RuntimeError(f'Expected {platform} JAX backend, found {jax.default_backend()}')


def fit_and_score(args, config, body, train_file, output, smoke, starts, goals):
    from impls.experiments.iqe_training import aqm

    require_backend(args.platform)
    iqe, recipe = aqm.train(args.aqm_source, config['aqm_commit'], f'{body}maze-giant-stitch',
                            config['iqe_seed'], train_file, output / 'metric', smoke=smoke)
    write(output / 'aqm_config.json', recipe)
    return aqm.distances(iqe, starts, goals)


def evaluate(record, platform, config, folder, frames, compact, queries, scores):
    require_backend(platform)
    policy = open_policy(record, platform)
    try:
        traces, seconds = run(policy, frames, compact, config['rollout_steps'],
                             config['rollout_batch_size'], folder)
    finally:
        policy.env.close()
    trajectory = folder / 'trajectories.npz'
    save_traces(trajectory, traces)
    rows = first_hits(queries, traces, scores, config['radii_m'])
    if rows != first_hits(queries, load_traces(trajectory), scores, config['radii_m']):
        raise ValueError(f'Rollout first-hit times differ after readback at {folder}')
    write(folder / 'queries.json', rows)
    write(folder / 'comparison.json', compare(rows, config))
    write(folder / 'completion.json', {name: sha(folder / name) for name in
          ('queries.json', 'comparison.json', 'trajectories.npz', 'trajectories.json')})
    status(folder, 'completed', queries=len(rows), rollout_seconds=seconds)


def execute(args, config, body):
    smoke = args.phase == 'smoke'
    train_file, val_file = paths(args.datasets, body)
    digests = {key: sha(file) for key, file in (('train', train_file), ('validation', val_file))}
    records = {method: actor_record(args.inputs, body, method, config['policy_seed'])
               for method in config['methods']}
    for method, record in records.items():
        if any(record['dataset_identity'][key]['sha256'] != digest for key, digest in digests.items()):
            raise ValueError(f'{body} {method} data identity differs from configured archives')

    output = args.root / body
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(config=config, smoke=smoke, platform=args.platform, data=digests, actors=records,
                    source=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    jax=version('jax'))
    request = output / 'request.json'
    if request.is_file() and identity != read(request):
        raise ValueError(f'Existing request identity differs at {output}')
    write(request, identity)
    validation = Records.load(val_file)
    queries = make_queries(validation, config)
    write(output / 'bank_summary.json', dict(
        queries=len(queries), regions=config['regions'],
        min_xy_m=min(row['xy_m'] for row in queries), max_xy_m=max(row['xy_m'] for row in queries)))
    if smoke:
        # Exercise the full bank and roll out a near, middle and far goal in each region.
        block = config['states_per_region'] * config['goals_per_region']
        count = config['goals_per_region']
        sample = []
        for i in range(0, len(queries), block):
            ordered = sorted(queries[i:i + count], key=lambda row: row['xy_m'])
            sample.extend(ordered[j] for j in (0, count // 2, count - 1))
        queries = sample
    bank = output / 'queries.json'
    if bank.exists() and read(bank) != queries:
        raise ValueError(f'Existing query bank differs at {bank}')
    write(bank, queries)
    indices = np.unique([(row['anchor'], row['target']) for row in queries])
    frames = SimpleNamespace(observation=validation.observation[indices], qpos=validation.qpos[indices],
                             qvel=validation.qvel[indices])
    compact = [dict(row, anchor=int(np.searchsorted(indices, row['anchor'])),
                    target=int(np.searchsorted(indices, row['target']))) for row in queries]
    del validation
    left = frames.observation[[row['anchor'] for row in compact]]
    right = frames.observation[[row['target'] for row in compact]]
    status(output, 'training', queries=len(queries), smoke=smoke)
    # Each actor must import the OGBench source from its own frozen environment.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                             max_tasks_per_child=1) as workers:
        scores = workers.submit(fit_and_score, args, config, body, train_file, output, smoke, left, right).result()
        for method, record in records.items():
            folder = output / method
            folder.mkdir(exist_ok=True)
            done = folder / 'completion.json'
            if done.is_file():
                if any(sha(folder / name) != digest for name, digest in read(done).items()):
                    raise ValueError(f'Changed completed rollout output at {folder}')
                continue
            status(output, 'rollout', method=method)
            workers.submit(evaluate, record, args.platform, config, folder, frames, compact, queries, scores).result()
    status(output, 'completed', queries=len(queries), smoke=smoke)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'smoke', 'run', 'report'))
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--datasets', type=Path, default=os.environ.get('OGBENCH_DATASET_DIR'))
    parser.add_argument('--inputs', type=Path, help='Signed checkpoint inventory or local backup root')
    parser.add_argument('--aqm-source', type=Path, help='Clean checkout of the pinned official AQM commit')
    parser.add_argument('--body', choices=read(DEFAULT)['bodies'])
    parser.add_argument('--platform', choices=('cpu', 'gpu'), default='gpu')
    args = parser.parse_args(argv)
    config = read(args.config)
    if set(config) != set(read(DEFAULT)):
        parser.error('Unexpected or missing experiment configuration keys')
    low, high = config['initial_distance_m']
    if not 0 < max(config['radii_m']) < low < high:
        parser.error('The initial-distance band must lie above both arrival radii')
    if args.phase == 'check':
        print(json.dumps(config, indent=2))
        return
    if args.root is None:
        parser.error('--root is required')
    bodies = [args.body] if args.body else config['bodies']
    if args.phase == 'report':
        print(report(args.root, config, bodies))
        return
    if not all((args.aqm_source, args.datasets, args.inputs)):
        parser.error('Execution requires --aqm-source, --datasets, and --inputs')
    args.aqm_source = args.aqm_source.resolve()
    args.datasets = args.datasets.resolve()
    args.inputs = args.inputs.resolve()
    args.root = args.root.resolve() / 'smoke' if args.phase == 'smoke' else args.root.resolve()
    os.environ.setdefault('JAX_PLATFORMS', 'cpu' if args.platform == 'cpu' else 'cuda')
    from impls.runtime.locks import dispatcher_lock
    for body in bodies:
        (args.root / body).mkdir(parents=True, exist_ok=True)
        with dispatcher_lock(args.root / body):
            execute(args, config, body)
    print(report(args.root, config, bodies))
