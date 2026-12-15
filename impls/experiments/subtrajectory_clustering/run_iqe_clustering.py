"""Run the formal CPU-only pure-distance IQE experiment for one Giant-Stitch body."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import os
import sys
import tempfile
import time

import numpy as np

from impls.data.episodes import STITCH_OBSERVATION_DIMS
from impls.experiments.metric_test.scoring import restore
from impls.experiments.pre_test.run import inputs
from impls.experiments.trajectory_audit.preprocess_run import MAZE_SOURCE, encode_block
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, status, write

from .native import DistanceIndex, Kernels, fps
from .pure_distance import ARMS, Clustering, Rules, Span
from .rare_edge_audit import audit, official_tasks

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/subtrajectory_clustering/giant_stitch_iqe_clustering.json'


def configuration(path):
    config, schema = read(path), read(DEFAULT)
    if config.keys() != schema.keys() or config['schema_version'] != 2 or tuple(config['arms']) != ARMS:
        raise ValueError('Expected schema version 2 with both IQE clustering arms')
    if config['bodies'].keys() != schema['bodies'].keys():
        raise ValueError('Expected Point, Ant and Humanoid')
    for field in ('seed', 'landmarks', 'min_support', 'max_clusters', 'medoid_candidates'):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f'{field} must be a positive integer')
    if not (16 <= config['landmarks'] <= 32 and config['min_support'] >= 3 and config['medoid_candidates'] <= 32):
        raise ValueError('Invalid landmark, support or medoid candidate count')
    for key in ('member_min_eta', 'soft_coverage_target'):
        if type(config[key]) not in (int, float) or not 0 < config[key] <= 1:
            raise ValueError(f'{key} must be in (0, 1]')
    for key in ('length_ratio_alpha', 'grid_cell_m'):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if config['length_ratio_alpha'] < 1:
        raise ValueError('Length ratio alpha must be at least 1')
    for body, settings in config['bodies'].items():
        if settings.keys() != schema['bodies'][body].keys():
            raise ValueError(f'Unexpected fields for {body}')
        for key in ('lookahead', 'gap_bridge', 'min_center_frames'):
            if type(settings[key]) is not int or settings[key] < (0 if key == 'gap_bridge' else 1):
                raise ValueError(f'Invalid {body} {key}')
        for key in ('eps', 'min_center_net'):
            if type(settings[key]) not in (int, float) or not math.isfinite(settings[key]) or settings[key] <= 0:
                raise ValueError(f'Invalid {body} {key}')
        if settings['min_center_frames'] <= settings['lookahead']:
            raise ValueError(f'Center minimum must exceed lookahead for {body}')
    return config


def pool_mapping(records, offsets, inverse, unique_count):
    first = records[:, 1]
    ledger_rows = np.repeat(first - offsets[:-1], np.diff(offsets)) + np.arange(offsets[-1], dtype=np.int32)
    rows = np.empty(unique_count, dtype=np.int32)
    rows[inverse] = ledger_rows
    lo = inverse[offsets[:-1]].astype(np.int32)
    hi = inverse[offsets[1:] - 1].astype(np.int32)
    if not ((np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all() and
            np.array_equal(hi - lo, records[:, 2] - first) and np.array_equal(rows[lo], first)):
        raise ValueError('P0 segments must be ordered, contiguous train row intervals')
    return rows, lo, hi


def run(args, config, output):
    begin = time.monotonic()
    timing = {}
    status(output, 'verifying_and_reading_p0')
    observations, inverse, offsets, records, identity, checkpoint_cfg = inputs(args)
    rows, first, last = pool_mapping(records, offsets, inverse, len(observations))
    del inverse
    write(output / 'inputs.json', identity)
    timing['input_seconds'] = time.monotonic() - begin
    status(output, 'encoding', hq_rows=len(rows), hq_pool_segments=len(records))
    t0 = time.monotonic()
    encode, encoder = restore(args.checkpoint, args.aqm_networks, checkpoint_cfg, observations)
    features, alpha = encode_block(observations, encode, checkpoint_cfg['batch_size'])
    del observations
    timing['encode_seconds'] = time.monotonic() - t0
    status(output, 'indexing', encoder=encoder, elapsed_seconds=time.monotonic() - begin)
    t0 = time.monotonic()
    pivots = fps(features, config['seed'], alpha, config['landmarks'])
    episodes = np.ascontiguousarray(records[:, 0], dtype=np.int32)
    spans = [Span(k, int(e), int(a), int(b)) for k, (e, a, b) in enumerate(zip(episodes, first, last))]
    fields = config | config['bodies'][args.body]
    rules = Rules(**{key: fields[key] for key in Rules.__dataclass_fields__})
    np.savez_compressed(output / 'pool.npz', train_rows=rows, records=records,
                        packed_segment_start=first, packed_segment_end=last,
                        fps_packed_rows=pivots, fps_train_rows=rows[pivots], alpha=alpha)
    with tempfile.TemporaryDirectory(prefix='ogpc-iqe-clustering-') as scratch, ThreadPoolExecutor(args.workers) as pool:
        kernel = Kernels(scratch)
        metric = DistanceIndex(kernel, pool, features, alpha, pivots, first, last, episodes,
                               task_batches=4 * args.workers)
        timing['index_seconds'] = time.monotonic() - t0
        experiment = Clustering(metric, spans, rules)
        results = {}
        for arm in ARMS:
            t0 = time.monotonic()
            status(output, 'clustering', arm=arm, elapsed_seconds=t0 - begin)

            def progress(trials, clusters, coverage, rejected):
                status(output, 'clustering', arm=arm, trials=trials, clusters=clusters,
                       hq_frame_coverage=coverage, rejected=rejected, elapsed_seconds=time.monotonic() - begin)

            results[arm] = experiment.run(arm, progress)
            timing[f'{arm}_clustering_seconds'] = time.monotonic() - t0
            status(output, 'clustering_arm_complete', arm=arm, stopping_reason=results[arm]['stop'],
                   clusters=len(results[arm]['clusters']), hq_frame_coverage=results[arm]['covered'].mean(),
                   elapsed_seconds=time.monotonic() - begin)
        status(output, 'posthoc_audit', elapsed_seconds=time.monotonic() - begin)
        t0 = time.monotonic()
        with np.load(identity['paths']['archive'], allow_pickle=False) as archive:
            full_xy = archive['observations'][:, :2].copy()
        grid = Grid.from_source(MAZE_SOURCE)
        xy_cells = np.floor(full_xy.astype(np.float64) / config['grid_cell_m']).astype(np.int64)
        xy_cells -= xy_cells.min(axis=0)
        xy_cells = xy_cells[:, 0] * (xy_cells[:, 1].max() + 1) + xy_cells[:, 1]
        coords, row_cells, full_cells = full_xy[rows], xy_cells[rows], np.unique(xy_cells).size
        del full_xy, xy_cells
        task_data = official_tasks(args.body, encode, metric, config['seed'])
        audits = {}
        for arm in ARMS:
            start_audit = time.monotonic()
            audits[arm] = audit(results[arm], metric, rules, coords, row_cells, full_cells, grid, task_data,
                                output / arm)
            timing[f'{arm}_audit_seconds'] = time.monotonic() - start_audit
            write(output / arm / 'summary.json', audits[arm])
        timing['audit_seconds'] = time.monotonic() - t0
    timing['total_seconds'] = time.monotonic() - begin
    write(output / 'summary.json', dict(body=args.body, config=config, encoder=encoder,
                                        pool_segments=len(spans), hq_ledger_frames=offsets[-1], hq_frames=len(rows),
                                        landmark_margin=metric.margin, index_chunks=len(metric.groups),
                                        timing=timing, arms=audits))
    status(output, 'complete', elapsed_seconds=timing['total_seconds'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--body', choices=STITCH_OBSERVATION_DIMS, required=True)
    for name in ('datasets', 'audit', 'checkpoint', 'aqm-networks', 'root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args(argv)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    if not 0 < args.workers <= (len(affinity) if affinity is not None else os.cpu_count()):
        parser.error('Workers must fit the CPU affinity')
    if os.environ.get('SLURM_JOB_GPUS') or os.environ.get('SLURM_STEP_GPUS'):
        parser.error('This run requires a CPU-only allocation')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    config = configuration(args.config)
    output = args.root.resolve() / args.body
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'request.json', dict(
        configuration=config, config_sha256=sha(args.config), argv=argv, source_root=ROOT,
        source_manifest_sha256=sha(ROOT.parent / 'source.sha256') if (ROOT.parent / 'source.sha256').is_file() else None,
        python=sys.version, workers=args.workers, cpu_affinity=affinity,
        env={k: os.environ.get(k) for k in ('SLURM_JOB_ID', 'SLURM_STEP_ID', 'JAX_PLATFORMS', 'CUDA_VISIBLE_DEVICES')}))
    try:
        run(args, config, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
