"""Run the paired XY / IQE subtrajectory clustering pilot."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import numpy as np

from impls.data.episodes import episode_layout
from impls.graphs.subtrajectory_clustering.clusters import cluster, coverage, stable_clusters
from impls.metrics import iqe, xy
from impls.runtime.artifacts import read, sha, status, write

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'configs/subtrajectory_clustering/giant_stitch_subtrajectory_clustering.json'
DIMS = {'point': 2, 'ant': 29, 'humanoid': 69}
SOURCES = ('scripts/ogpc.py', 'impls/data/episodes.py', 'impls/runtime/artifacts.py',
           'impls/experiments/subtrajectory_clustering.py', 'impls/experiments/local_metric/iqe.py',
           'impls/graphs/subtrajectory_clustering/clusters.py', 'impls/networks/iqe.py',
           'impls/metrics/iqe.py', 'impls/metrics/xy.py')


def resolve(path):
    config, schema = read(path), read(DEFAULT)
    if config.keys() != schema.keys() or config['schema_version'] != 2:
        raise ValueError('Expected schema version 2')
    for section in ('metric', 'clustering'):
        if not isinstance(config[section], dict) or config[section].keys() != schema[section].keys():
            raise ValueError(f'Unexpected or missing fields in {section}')
    metric, clustering = config['metric'], config['clustering']
    for fields, keys in ((metric, ('seed', 'width', 'batch_size', 'updates')),
                         (clustering, ('seed', 'episodes', 'frame_stride', 'anchor_every', 'max_centers', 'min_support'))):
        for name in keys:
            if type(fields[name]) is not int or fields[name] < (0 if name == 'seed' else 1):
                raise ValueError(f'Invalid integer {name}')

    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    for fields, name in ((metric, 'checkpoints'), (clustering, 'lengths_m'),
                         (clustering, 'xy_thresholds'), (clustering, 'iqe_thresholds')):
        values = fields[name]
        if not isinstance(values, list) or not values or not all(map(positive, values)) or values != sorted(set(values)):
            raise ValueError(f'{name} must be a strictly increasing list of positive values')
    if not all(type(value) is int for value in metric['checkpoints']) or metric['checkpoints'][-1] != metric['updates']:
        raise ValueError('Checkpoint steps must be integers and end at the training budget')
    for name in ('xy_thresholds', 'iqe_thresholds'):
        if clustering[name][-1] < 2 * clustering[name][0]:
            raise ValueError(f'{name} cannot measure a factor-two lifespan')
    if not positive(metric['far_push']) or not positive(clustering['min_member_m']):
        raise ValueError('Expected positive far push and member length')
    if not 2 <= clustering['min_support'] <= clustering['episodes']:
        raise ValueError('Support must count at least two distinct episodes within the pilot sample')
    return config


def records(path, body):
    with np.load(path, allow_pickle=False) as archive:
        observations = np.asarray(archive['observations'], dtype=np.float32)
        terminals = archive['terminals']
    if observations.shape != (len(terminals), DIMS[body]) or terminals.ndim != 1:
        raise ValueError(f'Unexpected {body} observation or terminal shape: {path}')
    if not np.isfinite(observations).all() or not np.isin(terminals, (0, 1)).all():
        raise ValueError(f'Invalid observation or terminal values: {path}')
    starts, ends, _ = episode_layout(terminals)
    return observations, starts, ends


def sample_episodes(starts, ends, config):
    eligible = np.flatnonzero(ends > starts)
    count = config['episodes']
    if len(eligible) < count:
        raise ValueError(f'Expected {count} episodes with transitions, found {len(eligible)}')
    rng = np.random.default_rng(config['seed'])
    chosen = sorted(rng.choice(eligible, size=count, replace=False))
    stride = config['frame_stride']
    return {int(episode): np.r_[np.arange(starts[episode], ends[episode], stride), ends[episode]]
            for episode in chosen}


def sweep(observations, episodes, config, name, unit, score):
    thresholds = config[f'{name}_thresholds']
    centers, rungs = cluster(observations, episodes, config, score, thresholds)
    stable = stable_clusters(rungs, thresholds)

    def measures(groups):
        covered, eligible = coverage(groups, episodes)
        return dict(clusters=len(groups), covered_transitions=covered, sampled_transitions=eligible,
                    transition_coverage=covered / eligible)

    return centers, dict(
        threshold_unit=unit,
        threshold_scan=[dict(threshold=epsilon, **measures(rung)) for epsilon, rung in zip(thresholds, rungs)],
        stable_summary=measures(set(members for members, _, _, _ in stable)),
        stable_clusters=[dict(center=asdict(center), members=[asdict(member) for member in members],
                              first_threshold=lower, last_threshold=upper)
                         for members, center, lower, upper in stable],
    )


def execute(args, config, output, files):
    train_file, val_file = files
    identity = dict(body=args.body, configuration=config, files={p.name: sha(p) for p in files},
                    sources={name: sha(ROOT / name) for name in SOURCES})
    request = output / 'request.json'
    if request.exists() and read(request) != identity:
        raise ValueError(f'Configuration, input or code changed for {output}. Use a new run root.')
    write(request, identity)
    observations, starts, ends = records(train_file, args.body)
    episodes = sample_episodes(starts, ends, config['clustering'])
    checkpoint = None
    scores = {'xy': (xy.UNIT, xy.row_cost(observations))}
    if args.phase != 'xy':
        import jax
        from impls.experiments.local_metric.iqe import encoder, train
        if args.require_gpu and not any(device.platform == 'gpu' for device in jax.devices()):
            raise RuntimeError('The assigned GPU is unavailable to JAX')
        validation, _, validation_ends = records(val_file, args.body)
        checkpoint = train(observations, ends, validation, validation_ends, config['metric'],
                           identity, output / 'metric')
        status(output, 'metric_ready', checkpoint=checkpoint, device=jax.default_backend())
        if args.phase == 'train':
            return
        rows = np.concatenate(list(episodes.values()))
        scores['iqe'] = (iqe.UNIT, iqe.row_cost(observations, rows, encoder(checkpoint, config['metric']['width'])))
    results = {}
    for name, (unit, score) in scores.items():
        status(output, 'clustering', point_cost=name)
        centers, results[name] = sweep(observations, episodes, config['clustering'], name, unit, score)
    candidates = [dict(episode=e, first=int(episodes[e][i]), last=int(episodes[e][j])) for e, i, j in centers]
    for name, result in results.items():
        write(output / f'{name}.json', result)
    summary = dict(body=args.body, checkpoint=checkpoint, train_rows=len(observations),
                   train_episodes=len(ends), sampled_episodes={e: rows for e, rows in episodes.items()},
                   candidate_centers=candidates, modes={key: value['stable_summary'] for key, value in results.items()})
    write(output / ('xy_comparison.json' if args.phase == 'xy' else 'comparison.json'), summary)
    status(output, 'complete', modes=list(results), centers=len(centers))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check', 'train', 'run', 'xy'))
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--datasets', type=Path, default=os.environ.get('OGBENCH_DATASET_DIR'))
    parser.add_argument('--body', choices=DIMS)
    parser.add_argument('--require-gpu', action='store_true')
    args = parser.parse_args(argv)
    config = resolve(args.config)
    if args.phase == 'check':
        print(json.dumps(config, indent=2))
        return
    if args.body is None or args.root is None or args.datasets is None:
        parser.error('execution requires --body, --root and --datasets (or OGBENCH_DATASET_DIR)')
    name = f'{args.body}maze-giant-stitch-v0'
    files = tuple(args.datasets / f'{name}{suffix}.npz' for suffix in ('', '-val'))
    if not all(path.is_file() for path in files):
        parser.error(f'expected train and validation archives {files}')
    output = args.root.resolve() / args.body
    output.mkdir(parents=True, exist_ok=True)
    # Use the lab's existing dispatcher lock on Linux. Windows is for local pilot checks.
    if os.name == 'nt':
        execute(args, config, output, files)
    else:
        from impls.runtime.locks import dispatcher_lock
        with dispatcher_lock(output):
            execute(args, config, output, files)
