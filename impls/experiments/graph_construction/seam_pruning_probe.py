"""CPU-only navigation scorecard for persisted Giant-Stitch IQE port graphs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from impls.data.episodes import load_stitch_observations
from impls.experiments.subtrajectory_clustering.rare_edge_audit import leak_counts
from impls.graphs.port_graph import (
    PortGraph, PortGraphQuery, divergence_seam_mask, prune_unused_mid_ports,
)
from impls.graphs.port_graph_iqe import IQEPortMetric
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, status, write

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'configs/graph_construction/giant_stitch_seam_pruning_probe.json'
MAZE = ROOT / 'ogbench/locomaze/maze.py'


def corridor(xy, starts, ends, grid):
    """Open cells and directed crossings on recorded spans with inclusive ends."""
    coordinate = grid.cells_of(xy)
    height, width = grid.cells.shape
    bounded = ((coordinate >= 0) & (coordinate < [height, width])).all(axis=1)
    flat = np.full(len(xy), -1, dtype=np.int32)
    row, col = coordinate[bounded].T
    flat[bounded] = np.where(grid.cells[row, col] == 0, row * width + col, -1)
    included = np.zeros(len(xy), dtype=bool)
    steps = np.zeros(len(xy) - 1, dtype=bool)
    for lo, hi in zip(starts, ends):
        included[lo:hi + 1] = True
        steps[lo:hi] = True
    cells = set(np.unique(flat[included])) - {-1}
    moved = np.flatnonzero(steps & (flat[:-1] >= 0) & (flat[1:] >= 0) & (flat[:-1] != flat[1:]))
    adjacent = (np.abs(coordinate[moved + 1] - coordinate[moved]).sum(axis=1) == 1)
    regular = moved[adjacent]
    direction = set(map(tuple, np.unique(
        np.column_stack((flat[regular], flat[regular + 1])), axis=0)))
    # Diagonal or longer steps retain only map-clear, cardinal crossings.
    for i in moved[~adjacent]:
        intervals, _ = grid.traverse(xy[i], xy[i + 1])
        traversed = [r * width + c for (r, c), _, _ in intervals]
        cells.update(traversed)
        direction.update(zip(traversed, traversed[1:]))
    decode = lambda cell: divmod(int(cell), width)
    return set(map(decode, cells)), {(decode(a), decode(b)) for a, b in direction}


def coverage(graph, xy, starts, ends):
    grid = Grid.from_source(MAZE)
    train = corridor(xy, starts, ends, grid)

    def measure(fragments):
        observed = corridor(xy, [f.first for f in fragments], [f.last for f in fragments], grid)
        return {key: dict(covered=len(a & b), visited=len(b), percent=100 * len(a & b) / len(b),
                          missing=sorted(b - a))
                for key, a, b in zip(('open_cells', 'directed_transitions'), observed, train)}

    result = dict(centers=measure([f for f in graph.fragments if not f.rare]))
    if any(f.rare for f in graph.fragments):
        result['all_fragments'] = measure(graph.fragments)
    return result


def components(query):
    matrix = csr_matrix((np.ones(len(query.edges), dtype=np.uint8),
                         query.edges['target'], query.indptr),
                        shape=(len(query.graph.ports),) * 2)
    summary, labels = {}, {}
    for key, mode in (('wcc', 'weak'), ('scc', 'strong')):
        count, ids = connected_components(matrix, directed=True, connection=mode)
        sizes = np.bincount(ids)
        labels[key] = ids
        summary[key] = dict(count=count, largest_ports=sizes.max(), largest_id=sizes.argmax())
    return summary, labels


def path_result(query, costs, beta, mode='strict_mid'):
    path = query.query(*costs, mode, seam_penalty=beta)
    reachable = path.cost is not None
    hops = len(path.seam_edge_indices) if reachable else None
    return dict(reachable=reachable, pure_iqe=path.cost - beta * hops if reachable else None,
                objective=path.cost, seam_hops=hops, start_frame=path.start_frame,
                goal_frame=path.goal_frame, start_attachments=path.start_attachments,
                goal_attachments=path.goal_attachments)


def task3_diagnosis(query, costs, xy, task, labels):
    graph = query.graph
    result = {}
    for side, distances in zip(('start', 'goal'), costs):
        row = int(distances.argmin())
        fragment_id = query.frame_fragment[row]
        frag = graph.fragments[fragment_id]
        train_row = frag.first + row - graph.frame_offsets[fragment_id]
        entry = side == 'start'
        eligible = np.flatnonzero(distances <= graph.eps_seam)
        port = np.searchsorted(query.packed_ports, row, side='left' if entry else 'right') - int(not entry)
        ports, _, _ = query._arcs(eligible, distances, entry)
        reset_xy = np.asarray(task[f'reset_{side}_xy'])
        result[side] = dict(fragment=frag.fragment_id, local_frame=train_row - frag.first,
                            train_row=train_row, episode=frag.episode, segment=frag.segment,
                            packed_frame=row, iqe_distance=distances[row], xy=xy[train_row],
                            xy_gap_m=np.linalg.norm(xy[train_row] - reset_xy),
                            strictly_attaches=bool(len(eligible)), eligible_frames=len(eligible),
                            nearest_projected_port=int(port), projected_port_frame=graph.ports[port, 1],
                            nearest_components={k: ids[port] for k, ids in labels.items()},
                            strict_components={k: np.unique(ids[ports]) for k, ids in labels.items()})
    result['strict'] = path_result(query, costs, 0.)
    result['fallback'] = path_result(query, costs, 0., 'fallback')
    return result


def long_pairs(xy, count, minimum_m, seed):
    """Uniform ordered pairs by rejection, with distinct accepted pairs."""
    rng = np.random.default_rng(seed)
    selected = {}
    for _ in range(1024):
        pairs = rng.integers(len(xy), size=(1024, 2))
        distances = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        for pair in pairs[distances >= minimum_m]:
            selected[tuple(pair)] = None
            if len(selected) == count:
                return list(selected)
    raise ValueError('Too few cached long-horizon pairs')


def run(args, config, output):
    started = time.monotonic()
    body = args.body
    settings = config['bodies'][body]
    folder = args.graphs / body
    rung = folder / settings['variant'] / f"eps_{settings['eps_seam']:g}"
    archive = args.datasets / f'{body}maze-giant-stitch-v0.npz'
    files = dict(graph=rung / 'graph.npz', posthoc=rung / 'posthoc_seams.npz',
                 prior_summary=rung / 'summary.json', archive=archive, maze=MAZE,
                 **{key: folder / filename for key, filename in (
                     ('features', 'iqe_features.npy'), ('index', 'iqe_feature_index.npz'),
                     ('task_features', 'task_iqe_features.npy'), ('task_costs', 'task_directed_costs.npy'))})
    status(output, 'verifying_inputs')
    hashes = {key: sha(path) for key, path in files.items()}
    identity = read(folder / 'inputs.json')['sha256']
    prior = read(files['prior_summary'])
    for key, expected in (('archive', identity['archive']), ('maze', identity['maze']),
                          ('graph', prior['graph_sha256'])):
        if hashes[key] != expected:
            raise ValueError(f'{key} differs from the persisted graph input')
    write(output / 'inputs.json', dict(paths=files, sha256=hashes))
    graph = PortGraph.load(files['graph'])
    if graph.eps_seam != settings['eps_seam']:
        raise ValueError('Graph threshold disagrees with probe configuration')
    observations, starts, ends = load_stitch_observations(archive, body)
    xy = observations[:, :2].astype(np.float64)
    del observations
    for frag in graph.fragments:
        if not starts[frag.episode] <= frag.first <= frag.last <= ends[frag.episode]:
            raise ValueError('Fragment crosses an episode boundary')
    with np.load(files['index'], allow_pickle=False) as data:
        rows, pivot_rows, alpha = (data[key] for key in ('train_rows', 'pivot_train_rows', 'alpha'))
    features = np.load(files['features'], mmap_mode='r', allow_pickle=False)
    frames = graph.train_rows
    packed = np.searchsorted(rows, frames)
    pivot_ids = np.searchsorted(rows, pivot_rows)
    np.testing.assert_array_equal(rows[packed], frames)
    np.testing.assert_array_equal(rows[pivot_ids], pivot_rows)
    if len(rows) != len(features) or (np.diff(rows) <= 0).any() or not 0 <= rows[0] <= rows[-1] < len(xy):
        raise ValueError('Invalid feature index')
    frame_features = features[packed]
    task_features = np.load(files['task_features'], allow_pickle=False)
    task_costs = np.load(files['task_costs'], mmap_mode='r', allow_pickle=False)
    if len(task_features) != 10 or task_costs.shape[:2] != (5, 2) or task_costs.shape[2] < len(frames):
        raise ValueError('Invalid cached task arrays')
    task_costs = task_costs[:, :, :len(frames)]
    with np.load(files['posthoc'], allow_pickle=False) as data:
        reasons, symmetric = data['wall_reason'], data['symmetric_keep']
    np.testing.assert_array_equal(symmetric, graph.edges[graph.seam_mask]['c_iqe'] <= graph.eps_seam)
    base = symmetric if settings['symmetric'] else np.ones_like(symmetric)
    previous = prior['filtered_seams' if settings['symmetric'] else 'all_seams']
    tasks = [{k: v for k, v in task.items() if k != 'paths'} for task in previous['tasks']]
    if len(tasks) != 5 or any(task['seed'] != config['seed'] for task in tasks):
        raise ValueError('Cached official tasks have a different seed or count')
    status(output, 'auditing_corridors')
    corridors = coverage(graph, xy, starts, ends)
    pairs = long_pairs(xy[rows], config['random_pairs'], config['minimum_xy_m'], config['seed'])
    random_records = [dict(start_train_row=rows[a], goal_train_row=rows[b],
                           xy_distance_m=np.linalg.norm(xy[rows[a]] - xy[rows[b]])) for a, b in pairs]
    with tempfile.TemporaryDirectory(prefix='ogpc-seam-probe-') as scratch:
        metric = IQEPortMetric(scratch, alpha, features[pivot_ids], workers=args.workers)
        for index, (a, b) in enumerate(zip(task_features[::2], task_features[1::2])):
            np.testing.assert_allclose(metric.query_costs(a, frame_features)[0], task_costs[index, 0],
                                       rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(metric.query_costs(b, frame_features)[1], task_costs[index, 1],
                                       rtol=1e-12, atol=1e-12)
        gated = divergence_seam_mask(graph, frame_features, metric, settings['horizon'],
                                     settings['eps_cluster'], base)
        baseline = PortGraphQuery(graph, base)
        pruned = PortGraphQuery(prune_unused_mid_ports(graph, gated))
        conditions = dict(baseline=(baseline, 0., base), penalty_only=(baseline, settings['beta'], base),
                          div_gate_plus_penalty=(pruned, settings['beta'], gated))
        topology = {id(query): components(query) for query in (baseline, pruned)}
        status(output, 'querying', kept_seams=int(gated.sum()), random_pairs=len(pairs))

        def assess_random(pair):
            a, b = pair
            costs = (metric.query_costs(features[a], frame_features)[0],
                     metric.query_costs(features[b], frame_features)[1])
            return {name: path_result(query, costs, beta) for name, (query, beta, _) in conditions.items()}

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for record, paths in zip(random_records, executor.map(assess_random, pairs)):
                record['conditions'] = paths
    results = {}
    for name, (query, beta, keep) in conditions.items():
        ports = len(query.graph.ports)
        seams = int(keep.sum())
        leaks = leak_counts(reasons[keep])
        if leaks['leaks']:
            raise ValueError(f'{body} {name} contains cross-wall seams')
        task_results = [dict(**task, **path_result(query, costs, beta)) for task, costs in zip(tasks, task_costs)]
        if name == 'baseline':
            for task, original in zip(task_results, previous['tasks']):
                expected = original['paths']['strict_mid']
                if task['reachable'] != expected['reachable']:
                    raise ValueError('Baseline task reachability differs from saved result')
                if task['reachable']:
                    np.testing.assert_allclose(task['pure_iqe'], expected['cost'], rtol=1e-12)
        random_paths = [record['conditions'][name] for record in random_records]
        reached = [p for p in random_paths if p['reachable']]
        results[name] = dict(
            beta=beta, compactness=dict(ports=ports, ports_per_fragment=ports / len(graph.fragments),
                                        internal_edges=len(query.edges) - seams, seams=seams,
                                        seam_reduction_percent=100 * (1 - seams / int(base.sum())),
                                        seam_leak=leaks, **topology[id(query)][0]),
            corridor_4m=corridors, tasks=task_results, tasks_reached=sum(t['reachable'] for t in task_results),
            random=dict(count=len(random_paths), reached=len(reached), percent=100 * len(reached) / len(random_paths),
                        pure_iqe_p50=np.median([p['pure_iqe'] for p in reached]) if reached else None,
                        seam_hops_p10_p50_p90=np.percentile([p['seam_hops'] for p in reached], [10, 50, 90])
                        if reached else None))
    diagnosis = {name: task3_diagnosis(query, task_costs[2], xy, tasks[2], topology[id(query)][1])
                 for name, (query, _, _) in conditions.items()} if body == 'point' else None
    write(output / 'random_pairs.json', random_records)
    write(output / 'summary.json', dict(body=body, settings=settings, fragments=len(graph.fragments),
                                        cached_train_frames=len(rows), raw_train_frames=len(xy),
                                        conditions=results, point_task3=diagnosis,
                                        elapsed_seconds=time.monotonic() - started))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    for name in ('graphs', 'datasets', 'root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--body', choices=('point', 'ant', 'humanoid'), required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    affinity = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else range(os.cpu_count())
    if not 0 < args.workers <= len(affinity) or os.environ.get('SLURM_JOB_GPUS') or os.environ.get('SLURM_STEP_GPUS'):
        parser.error('A CPU-only allocation with sufficient cores is required')
    config = read(args.config)
    output = args.root / args.body
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'request.json', dict(argv=argv, config=config, config_sha256=sha(args.config),
                                        source_root=ROOT, affinity=sorted(affinity), workers=args.workers,
                                        slurm_job=os.environ.get('SLURM_JOB_ID')))
    try:
        run(args, config, output)
    except Exception as exc:
        status(output, 'failed', error=str(exc))
        raise
    status(output, 'complete')
