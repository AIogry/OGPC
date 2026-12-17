"""Build and score Phase 1c funnel-tube graphs for one Giant-Stitch body."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gc
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from impls.experiments.graph_construction.seam_pruning_probe import DEFAULT as PROBE_CONFIG
from impls.experiments.navigation.iqe_port_eval import DEFAULT as EVAL_CONFIG
from impls.graphs.port_graph import PortGraph, prune_unused_mid_ports
from impls.graphs.trajectory_audit.geometry import Grid
from impls.runtime.artifacts import read, sha, status, write
from impls.runtime.sources import local_teacher_source

from .bridge_completion import complete
from .extractor import OperatorScores, Thresholds, actor_error, extract, local_targets
from .lyapunov import lookahead
from .metric_index import MetricIndex
from .phase0_probe import (MAZE_SOURCE, METHODS, SEED, batched_mean, checked, load_hq, load_metric,
                           load_policy, quantiles, raw_actor, save_npz)
from .phase1_audit import branch_events, branch_retention, corridor_metrics, graph_counts, navigation, packed_ports, walls


BODIES = {'point': (4., 15., 10., 'p75'), 'ant': (8., 20., 16., 'p50'),
          'humanoid': (12., 45., 18., 'p50')}
ARMS = (*METHODS, 'iqeonly')
NEIGHBORS = 16


def calibration(args, body):
    eps, horizon, radius, percentile = BODIES[body]
    root = args.calibration / body
    completion = read(root / 'completion.json')
    result = {}
    for method in METHODS:
        path = root / f'{method}.json'
        digest = checked(path, completion[path.name])
        settings = read(path)['calibration'][str(horizon)]
        sigma = settings['residual'][percentile]
        minimum = settings['alignment'][percentile]['k_min']['p10']
        thresholds = Thresholds(eps, horizon, radius, settings['gamma'], sigma, minimum)
        result[method] = (thresholds, dict(source=path, sha256=digest, job=10076, upstream_rollout_job=10075,
                                         bandwidth_percentile=percentile, alignment_percentile='p10'))
    gamma = result[METHODS[0]][0].gamma
    if any(value[0].gamma != gamma for value in result.values()):
        raise ValueError('Phase 0b drift calibration must agree across all policies')
    result['iqeonly'] = (Thresholds(eps, horizon, radius, gamma),
                         dict(drift_source=result[METHODS[0]][1], identical_across_policies=True,
                              switching_gamma=0., uniform_kernel=1.))
    return result


def arcs(metric, features, spans):
    arc = np.zeros(len(features))
    for lo, hi in spans:
        arc[lo + 1:hi] = np.cumsum(metric.paired(features[lo:hi - 1], features[lo + 1:hi])[0])
    return arc


def graph_features(output, historical, features, rows, metric_id, graphs):
    """Persist the exact backbone/pivot union in iqe_port_eval's existing cache layout."""
    required = np.unique(np.concatenate([graph.train_rows for graph in graphs]))
    pivots = metric_id['pivot_rows']
    train_rows = np.union1d(required, pivots)
    old_index = historical / 'iqe_feature_index.npz'
    with np.load(old_index, allow_pickle=False) as original:
        old_rows = original['train_rows']
    old_features = np.load(historical / 'iqe_features.npy', mmap_mode='r', allow_pickle=False)
    data = output / 'iqe_features.npy'
    pending = data.with_suffix('.tmp.npy')
    destination = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float32,
                                           shape=(len(train_rows), *features.shape[1:]))
    for lo in range(0, len(train_rows), 4096):
        ix = train_rows[lo:lo + 4096]
        positions = np.minimum(np.searchsorted(rows, ix), len(rows) - 1)
        hq = rows[positions] == ix
        chunk = destination[lo:lo + len(ix)]
        chunk[hq] = features[positions[hq]]
        old = np.searchsorted(old_rows, ix[~hq])
        np.testing.assert_array_equal(old_rows[old], ix[~hq])
        chunk[~hq] = old_features[old]
    destination.flush()
    del destination
    pending.replace(data)
    save_npz(output / 'iqe_feature_index.npz', dict(train_rows=train_rows, alpha=metric_id['alpha'],
                                                  pivot_train_rows=pivots))


def seam_quality(graph, selected_rows, operator):
    port_frames = packed_ports(graph)
    ports = selected_rows[port_frames]
    seams = graph.edges[graph.seam_mask]
    source, entry = (ports[seams[key]] for key in ('source', 'target'))
    packed = np.column_stack((graph.frame_offsets[:-1], graph.frame_offsets[1:]))
    look = local_targets(graph.arc, packed, operator.thresholds.horizon)
    goal = selected_rows[look[port_frames[seams['target']]]]
    symmetric = seams['c_iqe'] <= graph.eps_seam
    progress = np.full(len(seams), np.nan, np.float64)
    alignment = np.full(len(seams), np.nan, np.float64)
    top = np.full(len(seams), np.nan, np.float64)
    support = np.zeros(len(seams), np.int32)
    eligible = np.flatnonzero(symmetric)
    for lo in range(0, len(eligible), 2048):
        ids = eligible[lo:lo + 2048]
        progress[ids], alignment[ids], support[ids], top[ids] = operator.score(
            source[ids], goal[ids], include_top=True)
    return dict(symmetric_keep=symmetric, A_progress=progress, mean_K_pi=alignment, top_K_pi=top,
                neighbor_count=support, source=source, entry=entry, goal=goal)


def graph_summary(output, graph, metrics, graph_path=None):
    graph_path = output / 'graph.npz' if graph_path is None else graph_path
    write(output / 'summary.json', dict(graph_sha256=sha(graph_path), eps_seam=graph.eps_seam,
                                       fragments=len(graph.fragments), **graph_counts(graph), **metrics))


def baseline_record(args, body, xy, grid):
    settings = read(PROBE_CONFIG)['bodies'][body]
    rung = args.graph / body / settings['variant'] / f"eps_{settings['eps_seam']:g}"
    graph = PortGraph.load(rung / 'graph.npz')
    summary = read(rung / 'summary.json')
    probe = read(args.historical_probe / body / 'summary.json')
    centers = args.graph / body / 'clusters_only' / f"eps_{settings['eps_seam']:g}"
    center_graph = graph if centers == rung else PortGraph.load(centers / 'graph.npz')
    pen = probe['conditions']['penalty_only']
    safe = graph.edges[graph.seam_mask]['c_iqe'] <= graph.eps_seam
    symmetric = graph_counts(prune_unused_mid_ports(graph, safe))
    return dict(graph_path=rung / 'graph.npz', raw=graph_counts(graph), raw_wall=summary['all_seams']['seam_leak'],
                symmetric=symmetric,
                geometric_filter=summary['filtered_seams']['seam_leak'],
                operational_seams=pen['compactness']['seams'], operational_wall=pen['compactness']['seam_leak'],
                centers=corridor_metrics(center_graph, xy, grid), graph_geometry=corridor_metrics(graph, xy, grid),
                fragments=len(graph.fragments), centers_count=len(center_graph.fragments),
                long_reached=pen['random']['reached'], long_count=pen['random']['count'],
                median_seam_hops=pen['random']['seam_hops_p10_p50_p90'][1]
                if pen['random']['seam_hops_p10_p50_p90'] else None,
                tasks_reached=pen['tasks_reached'], tasks=pen['tasks'], beta=pen['beta'])


def prepare_audit(args, body, metric_id, xy):
    grid = Grid.from_source(MAZE_SOURCE)
    history = baseline_record(args, body, xy, grid)
    rung = history['graph_path'].parent
    official = [{key: value for key, value in task.items() if key != 'paths'}
                for task in read(rung / 'summary.json')['all_seams']['tasks']]
    random_pairs = [{key: value for key, value in pair.items() if key != 'conditions'}
                    for pair in read(args.historical_probe / body / 'random_pairs.json')]
    if len(random_pairs) != 100 or len(official) != 5 or any(pair['xy_distance_m'] < 20 for pair in random_pairs):
        raise ValueError('Unexpected historical 7997 query bank')
    old_cache = args.graph / body
    with np.load(metric_id['cache_index'], allow_pickle=False) as index:
        old_rows = index['train_rows']
    cached = np.load(metric_id['cache_features'], mmap_mode='r', allow_pickle=False)
    ids = np.array([(p['start_train_row'], p['goal_train_row']) for p in random_pairs])
    test = np.searchsorted(old_rows, ids)
    np.testing.assert_array_equal(old_rows[test], ids)
    tasks = np.load(old_cache / 'task_iqe_features.npy', allow_pickle=False).reshape(5, 2, *cached.shape[1:])
    pairs = np.concatenate((tasks, cached[test]))
    return grid, history, official, random_pairs, pairs


def read_tube_checkpoint(path, source_rows, spans, episodes, features, arc, operator, index):
    """Resume construction from an atomically saved extraction with fresh parity witnesses."""
    with np.load(path, allow_pickle=False) as saved:
        for name, expected in (('source_rows', source_rows), ('spans', spans), ('episodes', episodes)):
            np.testing.assert_array_equal(saved[name], expected)
        np.testing.assert_array_equal(saved['thresholds'], threshold_array(operator.thresholds))
        keys = ('backbones', 'bridge_witness', 'owners', 'projections', 'projection_cost',
                'absorbed_progress', 'selected_pass')
        tubes = {name: saved[name] for name in keys}
    backbones = tubes['backbones']
    owners = tubes['owners']
    projected = tubes['projections']
    rows = np.flatnonzero(projected >= 0)
    owner = owners[rows]
    if (len(owners) != len(features) or (owner < 0).any() or (owner >= len(backbones)).any()
            or (projected[rows] < backbones[owner, 1]).any()
            or (projected[rows] >= backbones[owner, 2]).any()):
        raise ValueError('Invalid saved tube ownership')
    for tube, (segment, lo, hi, _) in enumerate(backbones):
        start, stop = spans[segment]
        if not start <= lo < hi <= stop or not ((owners[lo:hi] == tube) & (projected[lo:hi] == -1)).all():
            raise ValueError('Saved backbone crosses its HQ span or disagrees with ownership')
    parity = []
    rng = np.random.default_rng(SEED)
    for row in rng.choice(rows, size=min(48, len(rows)), replace=False):
        _, lo, hi, _ = backbones[owners[row]]
        aim = lo + lookahead(arc[lo:hi], operator.thresholds.horizon, clamp=True)
        source, goal = np.array([row]), aim[projected[row:row + 1] - lo]
        radius = operator.thresholds.epsilon
        capped = operator.score(source, goal)
        neighbors = index.exact_neighbors(row, radius)
        hits = operator.cache[row]
        np.testing.assert_array_equal(hits[hits >= 0], neighbors[:operator.cache.shape[1]])
        full = operator.score(source, goal, neighbors[None])
        costs = np.maximum(*operator.metric.query_costs(features[row], features[lo:hi]))
        assert projected[row] == lo + int(costs.argmin())
        np.testing.assert_allclose(tubes['projection_cost'][row], costs.min(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(tubes['absorbed_progress'][row], capped[0][0], rtol=1e-6, atol=1e-6)
        assert operator.accepting(capped)[0]
        parity.append(dict(source=int(row), goal=int(goal[0]), full_neighbors=len(neighbors),
                           capped_progress=float(capped[0][0]), full_progress=float(full[0][0]),
                           capped_keep=True, full_keep=bool(operator.accepting(full)[0])))
    stats = dict(covered=int((owners >= 0).sum()), absorbed=len(rows), checkpoint=path,
                 checkpoint_sha256=sha(path), parity_population='final_absorbed')
    return tubes, stats, parity


def threshold_array(thresholds):
    return np.asarray(list(vars(thresholds).values()), dtype=np.float64)


def evaluate_run(args, body, arm, output, matrix, hq, arc, metric, metric_id, index,
                 features, request, neighbor_cache, executor, input_cache):
    method_started = time.monotonic()
    observations, behavior, xy, source_rows, spans, episodes, *_rest = hq
    thresholds, provenance = matrix[arm]
    if arm == 'iqeonly':
        error, policy_identity, policy = None, None, None
    else:
        record = request['actors'][arm]
        source = local_teacher_source(record)
        policy = load_policy(record)
        if policy.source != source:
            raise ValueError('Restored a different frozen actor')
        checkpoint = Path(record['checkpoint'])
        error = actor_error(partial(batched_mean, raw_actor(policy)), observations, behavior)
        policy_identity = dict(source=source, record=record,
                               checkpoint_sha256=checked(checkpoint, record['checkpoint_sha256']))
        policy.env.close()
    operator = OperatorScores(metric, features, thresholds, index, neighbor_cache, error)
    if args.reuse_tubes is None:
        status(output, 'extracting', body=body, arm=arm, hq_spans=len(spans), hq_frames=len(features))
        tubes, extract_stats, parity = extract(metric, features, spans, arc, index, operator)
    else:
        status(output, 'reusing_saved_tubes', checkpoint=args.reuse_tubes)
        tubes, extract_stats, parity = read_tube_checkpoint(args.reuse_tubes, source_rows, spans, episodes,
                                                            features, arc, operator, index)
    if not len(tubes['backbones']):
        raise RuntimeError('No directed IQE-qualified backbone')
    status(output, 'completing_connectivity', initial_tubes=len(tubes['backbones']))
    raw, working, selected, pairs, scan, completion = complete(
        tubes['backbones'], spans, arc, source_rows, episodes, features, index, thresholds.epsilon, thresholds.horizon)
    frame_features = features[selected]
    fragments = raw.fragments
    for bridge in completion['bridges']:
        lo, b = bridge['a'], bridge['b']
        rows = np.arange(lo, b, dtype=np.int32)
        aim = lo + lookahead(arc[lo:b + 1], thresholds.horizon, clamp=True)
        bridge['self_pass'] = int(operator.self_pass(rows, aim[:-1]).sum())
    write(output / 'bridge_completion.json', completion)
    # The original tube ownership and absorption ledger records A/B1. B2 may reuse its rows.
    save_npz(output / 'tubes.npz', dict(**tubes, source_rows=source_rows, spans=spans, episodes=episodes,
                                       thresholds=threshold_array(thresholds), graph_backbones=pairs))
    raw.save(output / 'graph_raw.npz')
    status(output, 'scoring_switches', raw_seams=int(raw.seam_mask.sum()))
    seam = seam_quality(raw, selected, operator)
    keep = seam['symmetric_keep']
    save_npz(output / 'seam_quality.npz', seam)
    working.save(output / 'graph.npz')
    del operator, error, policy
    gc.collect()

    # Geometry is first used here, after both graph views and all decisions are frozen.
    status(output, 'auditing_geometry', raw_seams=int(raw.seam_mask.sum()), kept_seams=int(keep.sum()))
    if not input_cache:
        input_cache.extend(prepare_audit(args, body, metric_id, full_xy(hq)))
        input_cache.append(branch_events(input_cache[0], xy, spans))
    grid, baseline, official, random_pairs, pair_features, events = input_cache
    graph_xy = xy[selected]
    p = packed_ports(raw)
    raw_seams = raw.edges[raw.seam_mask]
    a, b = (graph_xy[p[raw_seams[key]]] for key in ('source', 'target'))
    wall, raw_wall = walls(grid, a, b)
    _, working_wall = walls(grid, a[keep], b[keep])
    absorbed = np.flatnonzero(tubes['projections'] >= 0)
    wrong_absorption, absorbed_wall = walls(grid, xy[absorbed], xy[tubes['projections'][absorbed]])
    corridors = corridor_metrics(raw, full_xy(hq), grid)
    progress = tubes['absorbed_progress'][absorbed]
    pass_count = int(tubes['selected_pass'].sum()) + sum(b['self_pass'] for b in completion['bridges'])
    backbone_transitions = len(selected) - len(fragments)
    quality = dict(self_pass=pass_count, self_frames=backbone_transitions,
                   self_pass_rate=pass_count / backbone_transitions, absorbed=len(absorbed),
                   progress_p50=float(np.median(progress)) if len(progress) else None,
                   progress_p90=float(np.quantile(progress, .9)) if len(progress) else None,
                   cross_wall=absorbed_wall)
    graphs = dict(raw=raw, working=working)
    metrics = navigation(graphs, metric, frame_features, pair_features, official, random_pairs,
                         baseline['beta'], executor)
    outcomes = {}
    frame_projections = index.projection[selected]
    for view, graph, blocked, wall_stats in (('raw', raw, wall, raw_wall),
                                              ('working', working, wall[keep], working_wall)):
        status(output, 'auditing_branches', view=view, events=len(events))
        retained = branch_retention(graph, frame_features, frame_projections, metric, grid, graph_xy,
                                    features, index.projection, events, blocked, executor)
        outcomes[view] = retained
        counts = graph_counts(graph)
        base = baseline['raw']
        metrics[view].update(counts=counts, wall=wall_stats, branch_count=len(events),
                             branch_retained=int(retained.sum()),
                             branch_retention=float(retained.mean()) if len(events) else None,
                             baseline_7365_raw_over_funnel={key: base[key] / counts[key] if counts[key] else None
                                                            for key in ('ports', 'mids', 'seams')},
                             baseline_7365_symmetric_over_funnel={
                                 key: baseline['symmetric'][key] / counts[key] if counts[key] else None
                                 for key in ('ports', 'mids', 'seams')},
                             baseline_operational_over_funnel_seams=baseline['operational_seams'] / counts['seams']
                             if counts['seams'] else None)
    save_npz(output / 'geometry_audit.npz', dict(absorbed_rows=absorbed, absorption_wall=wrong_absorption,
                                                raw_seam_wall=wall, branch_events=events,
                                                branch_raw=outcomes['raw'], branch_working=outcomes['working'],
                                                open_cell_overlap=corridors['cell_overlap']))
    graph_summary(output, working, dict(wall=working_wall))
    identities = read(args.graph / body / 'inputs.json')['sha256']
    write(output / 'inputs.json', dict(body=body, arm=arm, sha256=identities, hq=hq[-1], iqe=metric_id,
                                     calibration=provenance, thresholds=vars(thresholds), policy=policy_identity,
                                     neighbor_budget=NEIGHBORS, map_sha256=sha(MAZE_SOURCE),
                                     historical_7997_queries=args.historical_probe / body / 'random_pairs.json',
                                     historical_7997_queries_sha256=sha(
                                         args.historical_probe / body / 'random_pairs.json'),
                                     phase2_graph_path=output / 'graph.npz'))
    supported = seam['neighbor_count'] > 0
    seam_summary = dict(raw=len(keep), symmetric=int(keep.sum()), supported=int(supported.sum()),
                        A_progress=quantiles(seam['A_progress'][supported]),
                        top_K_pi=quantiles(seam['top_K_pi'][supported]))
    stage_a, stage_b1, stage_b2 = np.bincount(pairs[:, 3], minlength=3)
    write(output / 'evaluation.json', dict(body=body, arm=arm, tubes=len(fragments),
                                          stage_a=int(stage_a), stage_b=int(stage_b1), stage_b1=int(stage_b1),
                                          stage_b2=int(stage_b2), seam_quality=seam_summary,
                                          quality=quality, extraction=extract_stats, scan=scan, corridors=corridors,
                                          thresholds=vars(thresholds), calibration=provenance, cap_parity=parity,
                                          baseline=baseline, views=metrics, seconds=time.monotonic() - method_started))
    return working


def full_xy(hq):
    return hq[-2]


def run(args):
    body = args.body
    started = time.monotonic()
    matrix = calibration(args, body)
    request = read(args.rollouts / body / 'request.json')
    # Phase 0b's exact HIGH ledger, data/source validation, and feature witness parity.
    loaded = load_hq(args, body, request, np.random.default_rng(SEED))
    calibrated_hq = read(args.calibration / body / 'inputs.json')['hq']
    if any(loaded[-1][key] != calibrated_hq[key] for key in ('hq_sha256', 'train_sha256', 'hq_spans', 'hq_frames')):
        raise ValueError('Phase 0b used a different full HQ ledger')
    from impls.data.episodes import load_stitch_observations
    original = load_stitch_observations(loaded[-1]['train_path'], body)[0]
    coordinates = original[:, :2].copy()
    del original
    hq = (*loaded[:-1], coordinates, loaded[-1])
    observations, _, _, rows, spans, *_ = hq
    if not np.all(rows[1:] >= rows[:-1]):
        raise ValueError('HQ packed rows must preserve original order')
    common = args.output / 'cache' / body / '+'.join(args.arms)
    common.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='funnel-phase1-', dir=os.environ.get('SLURM_TMPDIR')) as scratch, \
            ThreadPoolExecutor(max_workers=args.workers) as executor:
        status(common, 'encoding_iqe', hq_spans=len(spans), hq_frames=len(rows))
        metric, features, _, metric_id = load_metric(args, body, scratch, observations, rows, hq[-1])
        arc = arcs(metric, features, spans)
        valid = np.ones(len(rows), bool)
        valid[spans[:, 1] - 1] = False
        status(common, 'indexing', cached=metric_id['cache_rows_reused'],
               encoded=metric_id['rows_encoded'], transition_rows=int(valid.sum()))
        valid_rows = np.flatnonzero(valid)
        neighbor_cache = np.full((len(features), NEIGHBORS), -2, np.int32)
        audit_cache = []
        with MetricIndex(scratch, metric, features, valid_rows, executor, args.workers) as index:
            for arm in args.arms:
                output = args.output / arm / body
                output.mkdir(parents=True, exist_ok=True)
                graph = evaluate_run(args, body, arm, output, matrix, hq, arc, metric, metric_id, index,
                                     features, request, neighbor_cache, executor, audit_cache)
                graph_features(output, args.graph / body, features, rows, metric_id, [graph])
                cache_names = ('iqe_features.npy', 'iqe_feature_index.npz')
                cache_sha = {name: sha(output / name) for name in cache_names}
                inputs = read(output / 'inputs.json')
                inputs['phase1_feature_cache_sha256'] = cache_sha
                write(output / 'inputs.json', inputs)
                checks = ('graph.npz', 'graph_raw.npz', 'seam_quality.npz', 'tubes.npz', 'geometry_audit.npz',
                          'summary.json', 'inputs.json', 'evaluation.json', 'bridge_completion.json')
                write(output / 'completion.json', {name: sha(output / name) for name in checks})
                status(output, 'completed', cache_hashes=cache_sha)
    status(common, 'completed', body=body, seconds=time.monotonic() - started, arms=args.arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('datasets', 'rollouts', 'hq', 'graph', 'aqm-networks', 'calibration', 'historical-probe', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--body', choices=BODIES, required=True)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--reuse-tubes', type=Path, help='verified extraction checkpoint for one matching arm')
    args = parser.parse_args()
    args.calibration_episodes = 160  # Phase 0b ledger helper does not use these masks for extraction.
    args.audit_episodes = 1800
    if args.workers < 1 or len(set(args.arms)) != len(args.arms):
        parser.error('Expected a positive worker count and distinct experiment arms')
    if args.reuse_tubes is not None and len(args.arms) != 1:
        parser.error('A saved tube checkpoint refers to one arm')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    run(args)


if __name__ == '__main__':
    main()

