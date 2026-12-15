"""Run the full-train Giant-Stitch distance preprocessing audit for one body."""
import argparse
from itertools import chain
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from impls.data import trajectory_logs
from impls.data.episodes import STITCH_OBSERVATION_DIMS
from impls.experiments.metric_test.geometry import quaternion_yaw, yaw_change
from impls.experiments.metric_test.scoring import directional_heads, restore
from impls.graphs.trajectory_audit.geometry import Grid, arc
from impls.metrics import iqe, xy
from impls.runtime.artifacts import read, sha, status, write

from .preprocess_audit import ALL_LOW, BRIDGE, CATEGORIES, EPS, HIGH, Thresholds, partition

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/trajectory_audit/giant_stitch_preprocess_audit.json'
MAZE_SOURCE = ROOT / 'ogbench/locomaze/maze.py'
ARMS = {'xy': xy.UNIT, 'iqe': iqe.UNIT}
BRIDGE_CELLS = ('corner_or_junction', 'straight_corridor', 'other_open', 'wall_or_outside')
YAW_SOURCE = 'qpos[:, 3:7], MuJoCo wxyz free-root quaternion'


def resolve(path):
    config, schema = read(path), read(DEFAULT)
    if config.keys() != schema.keys() or config['schema_version'] != 2:
        raise ValueError('Expected preprocessing-audit configuration schema 2')
    for key in ('split', 'epsilon', 'window_seconds', 'grid_cell_m'):
        if config[key] != schema[key]:
            raise ValueError(f'Unexpected audit constant: {key}')
    if config['epsilon'] != EPS or type(config['min_sub_len_steps']) is not int or config['min_sub_len_steps'] < 1:
        raise ValueError('Invalid epsilon or minimum split length')
    if config['bodies'].keys() != schema['bodies'].keys():
        raise ValueError('Expected Point, Ant and Humanoid')
    for body, settings in config['bodies'].items():
        frozen = schema['bodies'][body]
        if settings.keys() != frozen.keys() or any(settings[k] != frozen[k] for k in ('episodes', 'window_steps')):
            raise ValueError(f'Invalid full-train archive size or window for {body}')
    for values in chain((config['xy'],), (b['iqe'] for b in config['bodies'].values())):
        rules = Thresholds(**values)
        if not (0 < rules.eta_stay <= 1 and 0 < rules.eta_min <= 1 and
                all(np.isfinite(v) and v > 0 for v in (rules.d_stay, rules.tau_norm, rules.d_min))):
            raise ValueError('Invalid distance thresholds')
    checkpoint = config['checkpoint']
    if checkpoint.keys() != schema['checkpoint'].keys() or any(
            checkpoint[key] != schema['checkpoint'][key] for key in checkpoint if key != 'buffer_batches'):
        raise ValueError('Expected the P0 checkpoint and encoder settings')
    if type(checkpoint['buffer_batches']) is not int or checkpoint['buffer_batches'] < 1:
        raise ValueError('Expected a positive number of buffered encoder batches')
    return config


def encode_block(observations, encode, batch_size):
    """Cache each real row once in fixed-size CPU encoder batches."""
    buffer = None
    for first in range(0, len(observations), batch_size):
        chunk = observations[first:first + batch_size]
        if len(chunk) < batch_size:
            chunk = np.pad(chunk, ((0, batch_size - len(chunk)), (0, 0)))
        features, alpha = encode(chunk)
        features = np.asarray(features)
        if buffer is None:
            buffer = np.empty((len(observations), *features.shape[1:]), dtype=features.dtype)
        real = min(batch_size, len(observations) - first)
        buffer[first:first + real] = features[:real]
    alpha = np.asarray(alpha, dtype=np.float64)
    if not np.isfinite(buffer).all() or not np.isfinite(alpha).all():
        raise ValueError('Nonfinite IQE features')
    return buffer, alpha


def directional_distance(features, alpha):
    def distance(source, target):
        return directional_heads(features[source], features[target], alpha).mean(axis=-1)

    return distance


def collect_partitions(observations, starts, ends, encode, config, body, output):
    settings = config['bodies'][body]
    thresholds = {key: Thresholds(**values) for key, values in (('xy', config['xy']), ('iqe', settings['iqe']))}
    batch_size = config['checkpoint']['batch_size']
    block_size = batch_size * config['checkpoint']['buffer_batches']
    block_starts = np.searchsorted(ends, np.arange(0, len(observations), block_size))
    boundaries = np.unique(np.r_[block_starts, len(starts)])
    ledger = {name: [] for name in ARMS}
    timing = dict(encoding_seconds=0., xy_partition_seconds=0., iqe_partition_seconds=0.)
    last_progress = 0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        first_row, last_row = starts[left], ends[right - 1] + 1
        begin = time.monotonic()
        features, alpha = encode_block(observations[first_row:last_row], encode, batch_size)
        timing['encoding_seconds'] += time.monotonic() - begin
        for episode in range(left, right):
            first, last = int(starts[episode]), int(ends[episode]) + 1
            coords = observations[first:last, :2].astype(np.float64)
            distances = {
                'xy': lambda a, b: xy.distance(coords[a], coords[b]),
                'iqe': directional_distance(features[first - first_row:last - first_row], alpha),
            }
            for name, distance in distances.items():
                begin = time.monotonic()
                spans = partition(last - first, distance, settings['window_steps'], config['min_sub_len_steps'],
                                  thresholds[name])
                ledger[name].extend((episode, first + i, first + j, code) for i, j, code in spans)
                timing[f'{name}_partition_seconds'] += time.monotonic() - begin
        if right - last_progress >= 500 or right == len(starts):
            status(output, 'partitioning', episodes_done=int(right), episodes_total=len(starts),
                   rows_encoded=int(last_row), timing=timing)
            last_progress = right
    return {name: np.asarray(records, dtype=np.int32) for name, records in ledger.items()}, timing


def quantiles(values):
    return dict(zip(('p10', 'p50', 'p90'), np.quantile(values, [.1, .5, .9]))) if len(values) else dict(
        p10=None, p50=None, p90=None)


def coverage_mask(frame_count, first, last):
    delta = np.bincount(first, minlength=frame_count + 1) - np.bincount(last + 1, minlength=frame_count + 1)
    return delta[:-1].cumsum() > 0


def bridge_cell_types(grid, points):
    kinds = np.full(grid.cells.shape, 3, dtype=np.int8)
    for cell in grid.open:
        kinds[cell] = 0 if grid.junction(cell) else (1 if len(grid.neighbors(cell)) == 2 else 2)
    cells = grid.cells_of(points)
    inside = ((cells >= 0) & (cells < grid.cells.shape)).all(axis=1)
    result = np.full(len(cells), 3, dtype=np.int8)
    result[inside] = kinds[tuple(cells[inside].T)]
    return result


def posthoc(ledger, observations, starts, ends, grid, yaw, cell_size):
    coords = observations[:, :2].astype(np.float64)
    xy_arc = arc(coords)
    cells = np.floor(coords / cell_size).astype(np.int64)
    cells -= cells.min(axis=0)
    cell_ids = cells[:, 0] * (cells[:, 1].max() + 1) + cells[:, 1]
    full_cells = np.unique(cell_ids).size
    for name, records in ledger.items():
        episode, first, last, code = records.T
        steps = last - first
        counts = np.bincount(code, weights=steps, minlength=len(CATEGORIES)).astype(np.int64)
        frames = counts + np.bincount(code[last == ends[episode]], minlength=len(CATEGORIES))
        if counts.sum() != len(coords) - len(starts) or frames.sum() != len(coords):
            raise ValueError('Incomplete transition or frame partition')
        high, bridge = code == HIGH, code == BRIDGE
        high_episodes, bridge_episodes, low_episodes = (len(np.unique(episode[code == kind]))
                                                        for kind in (HIGH, BRIDGE, ALL_LOW))
        if high_episodes + low_episodes != len(starts):
            raise ValueError('Incomplete episode partition')
        high_start, high_stop = first[high], last[high]
        chord = grid.pair_reasons(coords[high_start], coords[high_stop])
        wall, corner = chord == 'wall', chord == 'corner'
        invalid_endpoint = ((bridge_cell_types(grid, coords[high_start]) == 3) |
                            (bridge_cell_types(grid, coords[high_stop]) == 3))
        xy_length = xy_arc[high_stop] - xy_arc[high_start]
        xy_net = xy.distance(coords[high_start], coords[high_stop])
        bridge_start, bridge_stop = first[bridge], last[bridge]
        bridge_cells = bridge_cell_types(grid, coords[(bridge_start + bridge_stop) // 2])
        angles = yaw_change(yaw[bridge_start], yaw[bridge_stop]) if yaw is not None else None
        used = coverage_mask(len(coords), high_start, high_stop)
        high_cells = np.unique(cell_ids[used]).size
        categories = {category: dict(transitions=int(n), transition_pct=100 * n / counts.sum(),
                                     frames=int(f), frame_pct=100 * f / len(coords))
                      for category, n, f in zip(CATEGORIES, counts, frames)}
        bridge_kinds = {kind: int((bridge_cells == i).sum()) for i, kind in enumerate(BRIDGE_CELLS)}
        summary = dict(
            categories=categories,
            episodes=dict(total=len(starts), with_high_quality=high_episodes, with_bridge=bridge_episodes,
                          all_low_quality=low_episodes),
            high_quality=dict(count=int(high.sum()), frame_length=quantiles(steps[high] + 1),
                              xy_arc_m=quantiles(xy_length), xy_net_m=quantiles(xy_net),
                              wall_chords=int(wall.sum()), wall_chord_pct=100 * wall.mean() if len(wall) else None,
                              corner_only_chords=int(corner.sum()), invalid_endpoint_chords=int(invalid_endpoint.sum())),
            bridges=dict(count=int(bridge.sum()), frame_length=quantiles(steps[bridge] + 1),
                         midpoint_cells=bridge_kinds,
                         midpoint_cell_pct={kind: (100 * n / len(bridge_cells) if len(bridge_cells) else None)
                                            for kind, n in bridge_kinds.items()},
                         net_yaw_deg=quantiles(angles) if angles is not None else None),
            coverage=dict(cell_size_m=cell_size, full_cells=full_cells, high_quality_cells=high_cells,
                          retained_pct=100 * high_cells / full_cells, high_quality_unique_frames=int(used.sum())),
        )
        yield name, summary, dict(records=records, high_chord_wall=wall, high_chord_corner=corner,
                                  high_chord_invalid_endpoint=invalid_endpoint, high_xy_arc_m=xy_length,
                                  high_xy_net_m=xy_net, bridge_midpoint_cell=bridge_cells,
                                  bridge_net_yaw_deg=angles if angles is not None else np.empty(0))


def run(args, config, output):
    begin = time.monotonic()
    status(output, 'preparing_archive')
    archive = args.datasets / f'{args.body}maze-giant-stitch-v0.npz'
    receipt = read(args.checkpoint.parent.parent / 'request.json')
    # Keep open mmap files on node scratch, where unlink does not create NFS placeholders.
    with tempfile.TemporaryDirectory(prefix=f'ogpc-preprocess-{args.body}-') as temporary:
        prepared = Path(temporary) / 'archive'
        info = trajectory_logs.prepare(archive, prepared, args.body, MAZE_SOURCE.parent)
        if (info['sha256'] != receipt['data']['train'] or info['episodes'] != config['bodies'][args.body]['episodes']
                or info['incomplete_tail_rows'] or any(info['nonfinite_values'].values())):
            raise ValueError('Expected the complete finite train archive used to train the checkpoint')
        window_steps = config['bodies'][args.body]['window_steps']
        if not np.isclose(window_steps * info['model']['step_seconds'], config['window_seconds']):
            raise ValueError('Dwell window does not match the physical time in the frozen model')
        observations, starts, ends = (np.load(prepared / f'{name}.npy', mmap_mode='r', allow_pickle=False)
                                      for name in ('observations', 'starts', 'ends'))
        if observations.shape[1] != STITCH_OBSERVATION_DIMS[args.body]:
            raise ValueError('Observation dimension differs from the registered Stitch body')
        write(output / 'input.json', info)
        prep_seconds = time.monotonic() - begin
        status(output, 'restoring_checkpoint', archive_seconds=prep_seconds, episodes=len(starts))
        started = time.monotonic()
        encode, identity = restore(args.checkpoint, args.aqm_networks, config['checkpoint'], observations)
        write(output / 'checkpoint.json', identity)
        restore_seconds = time.monotonic() - started
        ledger, timing = collect_partitions(observations, starts, ends, encode, config, args.body, output)
        status(output, 'posthoc_geometry', timing=timing)
        started = time.monotonic()
        grid = Grid.from_source(MAZE_SOURCE)
        yaw = None
        if args.body != 'point':
            qpos = np.load(prepared / 'qpos.npy', mmap_mode='r', allow_pickle=False)
            yaw = quaternion_yaw(qpos[:, 3:7])
        results = {}
        for name, summary, evidence in posthoc(ledger, observations, starts, ends, grid, yaw, config['grid_cell_m']):
            np.savez_compressed(output / f'{name}_segments.npz', episode_starts=starts, episode_ends=ends, **evidence)
            results[name] = summary
        timing.update(archive_seconds=prep_seconds, restore_seconds=restore_seconds,
                      posthoc_seconds=time.monotonic() - started)
    timing['elapsed_seconds'] = time.monotonic() - begin
    write(output / 'summary.json', dict(body=args.body, split='train', frames=info['rows'], timing=timing,
          transitions=info['effective_transitions'], thresholds={'xy': config['xy'], 'iqe': config['bodies'][args.body]['iqe']},
          arms=results, checkpoint=identity, window_steps=window_steps,
          window_seconds=config['window_seconds'], min_sub_len_steps=config['min_sub_len_steps'], epsilon=EPS,
          yaw_source=YAW_SOURCE if yaw is not None else None,
          definitions=dict(frame_share='outgoing transition, terminal uses incoming, singleton uses all_low_quality_episode',
                           span_frame_length='inclusive endpoints', bridge_cell='earlier observed midpoint frame',
                           chord='OGBench Giant grid traversal: wall status includes invalid endpoints',
                           coverage='floor(global XY / cell size); union of inclusive high-quality frame intervals',
                           iqe='directed source-to-target, mean of the two official AQM heads')))
    status(output, 'complete', timing=timing)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--body', choices=STITCH_OBSERVATION_DIMS, required=True)
    parser.add_argument('--datasets', type=Path, default=os.environ.get('OGBENCH_DATASET_DIR'),
                        required=not os.environ.get('OGBENCH_DATASET_DIR'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--aqm-networks', type=Path, required=True)
    args = parser.parse_args(argv)
    config = resolve(args.config)
    if sha(args.aqm_networks) != config['checkpoint']['aqm_network_sha256']:
        raise ValueError('Pinned AQM network source digest mismatch')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    output = args.root.resolve() / args.body
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'request.json', dict(configuration=config, config_sha256=sha(args.config), command=argv,
          body=args.body, source_root=ROOT, maze_source_sha256=sha(MAZE_SOURCE),
          units=ARMS, category_codes=CATEGORIES, bridge_cell_codes=BRIDGE_CELLS,
          ledger_columns=['episode', 'first_inclusive', 'last_inclusive', 'category_code'],
          scratch_root=tempfile.gettempdir(),
          env={key: os.environ.get(key) for key in ('SLURM_JOB_ID', 'SLURM_PROCID', 'CUDA_VISIBLE_DEVICES', 'JAX_PLATFORMS')},
          cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None))
    try:
        run(args, config, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
