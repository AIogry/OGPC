"""Build CPU-only pure-distance IQE port graphs from frozen Giant-Stitch fragments."""
import argparse
from collections import Counter
from dataclasses import asdict
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from impls.data.episodes import STITCH_OBSERVATION_DIMS, load_stitch_observations
from impls.experiments.metric_test.scoring import restore
from impls.experiments.subtrajectory_clustering.native import Kernels
from impls.experiments.subtrajectory_clustering.rare_edge_audit import leak_counts, official_tasks
from impls.experiments.trajectory_audit.preprocess_run import DEFAULT as P0_CONFIG, MAZE_SOURCE, encode_block
from impls.graphs.port_graph import Fragment, PortGraph, PortGraphQuery, build_port_graphs
from impls.graphs.port_graph_iqe import IQEPortMetric
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, status, write

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/graph_construction/giant_stitch_iqe_port_graph.json'
MODES = ('strict_mid', 'head_tail', 'fallback')


def configuration(path):
    config = read(path)
    if (set(config) != {'schema_version', 'seed', 'cluster_count', 'bodies'}
            or config['schema_version'] != 1
            or set(config['bodies']) != set(STITCH_OBSERVATION_DIMS)
            or not all(type(config[k]) is int and config[k] > 0 for k in ('seed', 'cluster_count'))):
        raise ValueError('Invalid port graph configuration')
    for settings in config['bodies'].values():
        if set(settings) != {'eps_cluster', 'eps_seams'}:
            raise ValueError('Invalid body settings')
        eps = settings['eps_cluster']
        if (type(eps) not in (int, float) or not np.isfinite(eps) or eps <= 0
                or settings['eps_seams'] != [eps * r for r in (.5, .75, 1.)]):
            raise ValueError('Expected 0.5x, 0.75x and 1x independent seam thresholds')
    return config


def frozen_fragments(folder, cluster_count):
    frozen = read(folder / 'longest_first/clusters.json')
    with np.load(folder / 'pool.npz', allow_pickle=False) as pool:
        train = pool['train_rows']
        pivots, alpha = pool['fps_train_rows'], pool['alpha']
        records = pool['records']
        np.testing.assert_array_equal(train[pool['fps_packed_rows']], pivots)
        np.testing.assert_array_equal(train[pool['packed_segment_start']], records[:, 1])
        np.testing.assert_array_equal(train[pool['packed_segment_end']], records[:, 2])
    centers = [record['center'] for record in frozen['clusters']]
    if len(centers) != cluster_count:
        raise ValueError('Unexpected number of frozen centers')
    fragments = []
    for i, span in enumerate(centers + frozen['rare_uncovered']):
        segment, episode, lo, hi = (span[k] for k in ('segment', 'episode', 'first', 'last'))
        rows = train[lo:hi + 1]
        expected_episode, first, last = records[segment]
        if (len(rows) != hi - lo + 1 or not len(rows) or episode != expected_episode
                or not first <= rows[0] <= rows[-1] <= last or not np.all(np.diff(rows) == 1)):
            raise ValueError(f'Invalid frozen fragment {i}')
        fragments.append(Fragment(i, segment, episode, int(rows[0]), int(rows[-1]), i >= cluster_count))
    for name, subset in (('clusters_only', fragments[:cluster_count]), ('clusters_plus_rare', fragments)):
        with np.load(folder / f'longest_first/{name}.npz', allow_pickle=False) as prior:
            expected = [(f.segment, f.episode, s['first'], s['last'])
                        for f, s in zip(subset, centers + frozen['rare_uncovered'])]
            np.testing.assert_array_equal(expected, prior['fragments'])
    return tuple(fragments), pivots, alpha


def topology(graph, query):
    source, target = query.edges['source'], query.edges['target']
    matrix = csr_matrix((np.ones(len(source), dtype=np.uint8), (source, target)),
                        shape=(len(graph.ports), len(graph.ports)))
    summary = {}
    for key, mode in (('wcc', 'weak'), ('scc', 'strong')):
        count, labels = connected_components(matrix, directed=True, connection=mode)
        summary[key] = dict(count=count, largest_ports=np.bincount(labels).max())
    return summary


def assess(graph, task_records, task_costs, reasons, seam_keep=None):
    query = PortGraphQuery(graph, seam_keep)
    seam_reasons = np.zeros(len(graph.edges), dtype=np.uint8)
    seam_reasons[graph.seam_mask] = reasons
    report = []
    for task, (starts, goals) in zip(task_records, task_costs):
        paths = {}
        for mode in MODES:
            path = query.query(starts[:len(graph.arc)], goals[:len(graph.arc)], mode)
            seam_indices = np.asarray(path.seam_edge_indices, dtype=int)
            route_reasons = seam_reasons[seam_indices]
            paths[mode] = dict(**asdict(path), reachable=path.cost is not None,
                               seam_hops=len(seam_indices),
                               via_wall=bool(np.isin(route_reasons, (1, 3)).any()) if path.cost is not None else None)
        report.append(dict(**task, paths=paths))
    kept_reasons = reasons if seam_keep is None else reasons[seam_keep]
    return dict(**topology(graph, query), seam_leak=leak_counts(kept_reasons), tasks=report,
                reachable={mode: sum(task['paths'][mode]['reachable'] for task in report) for mode in MODES})


def run(args, config, output):
    started = time.monotonic()
    folder = args.clusters / args.body
    checkpoint_cfg = read(P0_CONFIG)['checkpoint']
    archive = args.datasets / f'{args.body}maze-giant-stitch-v0.npz'
    identity = read(folder / 'inputs.json')['sha256']
    paths = dict(archive=archive, checkpoint=args.checkpoint, official_aqm=args.aqm_networks, maze=MAZE_SOURCE)
    status(output, 'verifying_inputs')
    hashes = {name: sha(path) for name, path in paths.items()}
    if hashes != {k: identity[k] for k in paths}:
        raise ValueError('IQE inputs differ from frozen clustering identities')
    settings = config['bodies'][args.body]
    if read(folder / 'summary.json')['config']['bodies'][args.body]['eps'] != settings['eps_cluster']:
        raise ValueError('Frozen cluster epsilon mismatch')
    for rel in ('pool.npz', 'longest_first/clusters.json', 'longest_first/clusters_only.npz',
                'longest_first/clusters_plus_rare.npz'):
        paths[rel] = folder / rel
        hashes[rel] = sha(paths[rel])
    write(output / 'inputs.json', dict(paths=paths, sha256=hashes))
    count = config['cluster_count']
    fragments, pivot_rows, frozen_alpha = frozen_fragments(folder, count)
    frame_rows = np.concatenate([np.arange(f.first, f.last + 1) for f in fragments])
    rows = np.union1d(frame_rows, pivot_rows)
    observations, starts, ends = load_stitch_observations(archive, args.body)
    if any(not starts[f.episode] <= f.first <= f.last <= ends[f.episode] for f in fragments):
        raise ValueError('Frozen fragment crosses a train episode boundary')
    observations = observations[rows]
    timing = dict(input_seconds=time.monotonic() - started)
    t0 = time.monotonic()
    status(output, 'encoding', fragments=len(fragments), unique_rows=len(rows), fragment_frames=len(frame_rows))
    encode, encoder = restore(args.checkpoint, args.aqm_networks, checkpoint_cfg, observations)
    features, alpha = encode_block(observations, encode, checkpoint_cfg['batch_size'])
    np.testing.assert_array_equal(alpha, frozen_alpha)
    packed = np.searchsorted(rows, frame_rows)
    frame_features = features[packed]
    pivots = features[np.searchsorted(rows, pivot_rows)]
    np.save(output / 'iqe_features.npy', features, allow_pickle=False)
    np.savez_compressed(output / 'iqe_feature_index.npz', train_rows=rows, alpha=alpha,
                        pivot_train_rows=pivot_rows)
    del features
    timing['encoding_seconds'] = time.monotonic() - t0
    with tempfile.TemporaryDirectory(prefix='ogpc-iqe-port-') as scratch:
        status(output, 'building', elapsed_seconds=time.monotonic() - started)
        t0 = time.monotonic()
        metric = IQEPortMetric(scratch, alpha, pivots, workers=args.workers)
        graphs = build_port_graphs(fragments, frame_features, metric, settings['eps_seams'],
                                  fragment_counts=(count, len(fragments)))
        timing['building_seconds'] = time.monotonic() - t0
        status(output, 'posthoc_audit', scan=metric.last_scan, elapsed_seconds=time.monotonic() - started)
        t0 = time.monotonic()
        kernel, grid = Kernels(scratch), Grid.from_source(MAZE_SOURCE)

        class IdentityProjection:
            @staticmethod
            def project(value):
                return value

        tasks, query_features, _ = official_tasks(args.body, encode, IdentityProjection(), config['seed'])
        np.save(output / 'task_iqe_features.npy', query_features, allow_pickle=False)
        task_costs = [(metric.query_costs(a, frame_features)[0], metric.query_costs(b, frame_features)[1])
                      for a, b in zip(query_features[::2], query_features[1::2])]
        np.save(output / 'task_directed_costs.npy', np.asarray(task_costs), allow_pickle=False)
        xy = observations[:, :2]
        reports = []
        for variant, fragment_count in (('clusters_only', count), ('clusters_plus_rare', len(fragments))):
            for eps in settings['eps_seams']:
                graph = graphs[(fragment_count, eps)]
                directory = output / variant / f'eps_{eps:g}'
                directory.mkdir(parents=True, exist_ok=False)
                graph.save(directory / 'graph.npz')
                graph = PortGraph.load(directory / 'graph.npz')
                seam = graph.edges[graph.seam_mask]
                port_frames = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
                reasons = kernel.chords(xy[packed[port_frames[seam['source']]]],
                                        xy[packed[port_frames[seam['target']]]], grid)
                symmetric = seam['c_iqe'] <= eps
                np.savez_compressed(directory / 'posthoc_seams.npz', wall_reason=reasons, symmetric_keep=symmetric)
                lengths = np.diff(graph.frame_offsets)
                singleton = np.count_nonzero(lengths == 1)
                heads = tails = len(graph.fragments)
                mids = len(graph.ports) - heads - tails + singleton
                report = dict(variant=variant, eps_seam=eps, fragments=fragment_count,
                              ports=len(graph.ports), heads=heads, tails=tails, head_tail_shared=singleton,
                              mids=mids, mean_ports=len(graph.ports) / fragment_count,
                              internal_edges=len(graph.edges) - len(seam), seams=len(seam),
                              seam_types=Counter(seam['seam_type'].tolist()), all_seams=assess(graph, tasks, task_costs, reasons),
                              filtered_seams=assess(graph, tasks, task_costs, reasons, symmetric),
                              graph_sha256=sha(directory / 'graph.npz'))
                write(directory / 'summary.json', report)
                reports.append(report)
    timing['audit_seconds'] = time.monotonic() - t0
    timing['total_seconds'] = time.monotonic() - started
    write(output / 'summary.json', dict(body=args.body, config=config, encoder=encoder,
                                        scan=metric.last_scan, timing=timing, graphs=reports))
    status(output, 'complete', elapsed_seconds=timing['total_seconds'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--body', choices=STITCH_OBSERVATION_DIMS, required=True)
    for name in ('datasets', 'clusters', 'checkpoint', 'aqm-networks', 'root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    if not 0 < args.workers <= (len(affinity) if affinity is not None else os.cpu_count()):
        parser.error('Workers must fit the CPU affinity')
    if os.environ.get('SLURM_JOB_GPUS') or os.environ.get('SLURM_STEP_GPUS'):
        parser.error('A CPU-only allocation is required')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    config = configuration(args.config)
    output = args.root.resolve() / args.body
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'request.json', dict(argv=argv, config=config, config_sha256=sha(args.config),
                                        source_root=ROOT, cpu_affinity=affinity, workers=args.workers,
                                        slurm_job=os.environ.get('SLURM_JOB_ID'), jax_platforms='cpu'))
    try:
        run(args, config, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
