"""Run the Giant-Stitch P0 metric diagnostic on one body, with CPU-only JAX."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from impls.data import trajectory_logs
from impls.data.episodes import STITCH_OBSERVATION_DIMS
from impls.graphs.trajectory_audit.geometry import Grid
from impls.metrics import iqe, xy
from impls.runtime.artifacts import read, sha, status, write

from .geometry import quaternion_yaw, sample_segments
from .pairs import sample_pairs
from .scoring import restore, row_metrics
from .statistics import auc_table, distribution, ratio, segment_metrics, triangle_metrics


ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/metric_test/giant_stitch_metric_test.json'
MAZE_SOURCE = ROOT / 'ogbench/locomaze/maze.py'
YAW_SOURCE = {
    'point': 'unavailable',
    'ant': 'observations[:, 3:7], verified identical to qpos',
    'humanoid': 'qpos[:, 3:7], because get_ob omits the free-root orientation',
}


def resolve(path):
    config, schema = read(path), read(DEFAULT)
    if config.keys() != schema.keys() or config['schema_version'] != 2:
        raise ValueError('Expected metric-test schema version 2')
    for section in ('bucket_caps', 'geometry', 'pairs', 'checkpoint'):
        if config[section].keys() != schema[section].keys():
            raise ValueError(f'Unexpected or missing fields in {section}')
    for numbers in (config['bucket_caps'].values(), config['strides'], config['segment_spans_steps'],
                    [config['per_episode_cap'], config['audit_samples_per_bucket'], config['triangle_triplets'],
                     config['pairs']['row_pool'], config['pairs']['source_limit'], config['checkpoint']['batch_size']]):
        if not numbers or not all(type(number) is int and number > 0 for number in numbers):
            raise ValueError('Expected positive integer sampling budgets')
    for sequence in ('segment_spans_steps', 'strides'):
        if config[sequence] != sorted(set(config[sequence])) or len(config[sequence]) == 0:
            raise ValueError(f'Expected increasing values for {sequence}')
    if config['segment_spans_steps'][0] < 2:
        raise ValueError('A segment needs at least one interior frame')
    if config['checkpoint']['width'] != 512 or config['checkpoint']['step'] != 1000000:
        raise ValueError('P0 expects the released width-512 million-update checkpoint')
    low, high = config['geometry']['turn_eta_range']
    pmin, pmax = config['pairs']['xy_range_m']
    if not 0 < low <= high <= 1 or not 0 < pmin <= pmax < 2 or not 0 < config['pairs']['match_tolerance_m'] <= pmax - pmin:
        raise ValueError('Invalid turn or matched-pair bounds')
    if not 0.0 < config['geometry']['local_eta'] <= 1 or config['geometry']['turn_window_steps'] < 1:
        raise ValueError('Invalid local progress rules')
    return config


def position_record(row, observations, starts, ends):
    episode = int(np.searchsorted(ends, row))
    return dict(row=int(row), episode=episode, frame=int(row - starts[episode]),
                xy_m=observations[row, :2].tolist())


def score_segments(segments, scores, observations, starts, ends, strides):
    for bucket, records in segments.items():
        for record in records:
            a, b = record['start'], record['end']
            middle = a + record.get('far_offset', (b - a) // 2)
            record['positions'] = {name: position_record(row, observations, starts, ends)
                                   for name, row in (('start', a), ('mid', middle), ('end', b))}
            record['metrics'] = {}
            for name, score in scores.items():
                result = segment_metrics(score, a, b, strides, record.get('far_offset'))
                if bucket in ('straight', 'obstacle_turn'):
                    result['reverse_delta'] = float(score(b, a))
                    result['forward_reverse'] = ratio(result['delta'], result['reverse_delta'])
                record['metrics'][name] = result


def score_matches(matches, scores, observations, starts, ends):
    by_label = {'wall_separated': [], 'open_corridor': []}
    for match_id, match in enumerate(matches):
        a = match['source']
        match['metrics'] = {}
        for name, score in scores.items():
            wall, free = float(score(a, match['wall'])), float(score(a, match['open']))
            reverse_wall, reverse_free = float(score(match['wall'], a)), float(score(match['open'], a))
            match['metrics'][name] = dict(wall_open=ratio(wall, free), reverse_wall_open=ratio(reverse_wall, reverse_free))
        for field, bucket in (('wall', 'wall_separated'), ('open', 'open_corridor')):
            b = match[field]
            record = dict(match_id=match_id, wall_cross=field == 'wall', match_gap_xy_m=match['match_gap_xy_m'],
                          start=position_record(a, observations, starts, ends),
                          end=position_record(b, observations, starts, ends),
                          chord_mid_xy_m=((observations[a, :2].astype(float) + observations[b, :2]) / 2).tolist(),
                          metrics={name: dict(delta=float(score(a, b)), reverse_delta=float(score(b, a)))
                                   for name, score in scores.items()})
            by_label[bucket].append(record)
    return by_label


def sample_split(args, config, split, archive, prepared, receipt, grid, encode, output):
    begin = time.monotonic()
    status(output, 'preparing_archive', split=split)
    info = trajectory_logs.prepare(archive, prepared, args.body, MAZE_SOURCE.parent)
    if info['sha256'] != receipt['data']['train' if split == 'train' else 'validation']:
        raise ValueError(f'Archive digest differs from the checkpoint training request: {archive}')
    if info['incomplete_tail_rows'] or any(info['nonfinite_values'].values()):
        raise ValueError(f'Expected complete finite trajectories: {archive}')
    observations, starts, ends = (np.load(prepared / f'{field}.npy', mmap_mode='r', allow_pickle=False)
                                  for field in ('observations', 'starts', 'ends'))
    if observations.shape[1] != STITCH_OBSERVATION_DIMS[args.body]:
        raise ValueError('Observation layout differs from the registered Stitch body')
    yaw = None
    if args.body == 'ant':
        yaw = quaternion_yaw(observations[:, 3:7])
    if args.body == 'humanoid':
        qpos = np.load(prepared / 'qpos.npy', mmap_mode='r', allow_pickle=False)
        yaw = quaternion_yaw(qpos[:, 3:7])
    if encode is None:
        encode, identity = restore(args.checkpoint, args.aqm_networks, config['checkpoint'], observations)
        write(output / 'checkpoint.json', identity)

    rngs = [np.random.default_rng(seed) for seed in np.random.SeedSequence(
        [config['seed'], list(STITCH_OBSERVATION_DIMS).index(args.body), int(split == 'val')]).spawn(3)]
    cap = config['bucket_caps'][split]
    status(output, 'sampling_geometry', split=split, episodes=len(starts))
    segments, inspected = sample_segments(observations[:, :2], starts, ends, yaw, grid, config, cap, rngs[0])
    matches = sample_pairs(observations[:, :2], starts, ends, grid, config['pairs'], cap, rngs[1])
    arrays = [np.arange(record['start'], record['end'] + 1) for group in segments.values() for record in group]
    arrays.extend([match['source'], match['wall'], match['open']] for match in matches)
    triplets = None
    if split == 'train':
        triplets = rngs[2].integers(len(observations), size=(config['triangle_triplets'], 3))
        arrays.append(triplets.ravel())
    scores = {}
    if arrays:
        rows = np.unique(np.concatenate(arrays))
        status(output, 'scoring', split=split, rows=len(rows), counts={k: len(v) for k, v in segments.items()},
               wall_open_matches=len(matches))
        scores = row_metrics(observations, rows, encode, config['checkpoint']['batch_size'])
        score_segments(segments, scores, observations, starts, ends, config['strides'])
    pairs = score_matches(matches, scores, observations, starts, ends)
    details = output / split
    buckets = {**segments, **pairs}
    count = config['audit_samples_per_bucket']
    write(details / 'records.json', dict(buckets=buckets, matches=matches))
    audit = {key: values[:count] for key, values in pairs.items()}
    for key, values in segments.items():
        audit[key] = []
        for record in values[:count]:
            a, b = record['start'], record['end']
            endpoints = None if yaw is None else np.degrees(yaw[[a, b]]).tolist()
            audit[key].append(dict(record, coordinates_xy_m=observations[a:b + 1, :2].tolist(),
                                   yaw_endpoints_deg=endpoints))
    write(details / 'audit_samples.json', audit)
    summary = dict(input={k: info[k] for k in ('path', 'sha256', 'rows', 'episodes', 'observation_checks')},
                   episodes_inspected=inspected, seconds=round(time.monotonic() - begin, 3),
                   cap=cap, counts={key: len(values) for key, values in buckets.items()},
                   pair_matches=len(matches), yaw_source=YAW_SOURCE[args.body],
                   quantiles={key: {metric: distribution(record['metrics'][metric] for record in values)
                                    for metric in ('xy', 'iqe')} for key, values in buckets.items()},
                   aurocs={name: auc_table(segments, name, config['strides']) for name in ('xy', 'iqe')},
                   wall_open_ratios={name: distribution(match['metrics'][name] for match in matches)
                                     for name in ('xy', 'iqe')},
                   match_gap=distribution({'gap_xy_m': match['match_gap_xy_m']} for match in matches))
    if triplets is not None:
        results = {name: triangle_metrics(score, triplets) for name, score in scores.items()}
        summary['triangle'] = {name: result for name, (result, _) in results.items()}
        np.savez_compressed(details / 'triangle_triplets.npz', rows=triplets,
                            **{name: table for name, (_, table) in results.items()})
    write(details / 'summary.json', summary)
    return encode, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--body', choices=STITCH_OBSERVATION_DIMS, required=True)
    parser.add_argument('--datasets', type=Path, default=os.environ.get('OGBENCH_DATASET_DIR'), required=not os.environ.get('OGBENCH_DATASET_DIR'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--aqm-networks', type=Path, required=True)
    args = parser.parse_args(argv)
    config = resolve(args.config)
    if sha(args.aqm_networks) != config['checkpoint']['aqm_network_sha256']:
        raise ValueError('Pinned AQM reference network source digest mismatch')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    output = args.root.resolve() / args.body
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write(output / 'request.json', dict(configuration=config, command=argv, body=args.body,
          source_root=ROOT, maze_source_sha256=sha(MAZE_SOURCE),
          platform='cpu', checkpoint=args.checkpoint, units={'xy': xy.UNIT, 'iqe': iqe.UNIT},
          env={key: os.environ.get(key) for key in ('SLURM_JOB_ID', 'SLURM_PROCID', 'CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS')}))
    try:
        grid = Grid.from_source(MAZE_SOURCE)
        upstream_receipt = read(args.checkpoint.parent.parent / 'request.json')
        name = f'{args.body}maze-giant-stitch-v0'
        results, encode = {}, None
        for split, suffix in (('train', ''), ('val', '-val')):
            archive = args.datasets / f'{name}{suffix}.npz'
            with tempfile.TemporaryDirectory(dir=output, prefix='prepared-') as temporary:
                encode, results[split] = sample_split(args, config, split, archive, Path(temporary) / 'archive',
                                                       upstream_receipt, grid, encode, output)
        status(output, 'complete', elapsed_seconds=round(time.monotonic() - started, 3),
               counts={split: result['counts'] for split, result in results.items()})
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
