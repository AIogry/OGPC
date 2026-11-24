"""Training-only Navigate graph and matched supervision for XY-planned locomotion."""

import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from impls.utils.baseline_support import baseline_artifact, read, sha, write
from impls.utils.stitch_routes import StitchGraph
from impls.utils.supervision_decomposition import (
    canonical_paths, episode_layout, map_observations, read_route, recover_path, statistics,
)


RAW_SHA = {
    'point': '1f9ccbee4632cf6c8e346c669de65d8b1e93e7cafdc24056a0d5bee5b0e24895',
    'ant': '387791c414cfba2d77eda64a47f3b6db7950bdf146ae901e4f08c2c2f9e0f3aa',
}
POINT_SHA = {
    'inputs/graph.npz': '61d3c765e8836644d4855161c063ebab1d816e8730f3583f2e94534b479c84c8',
    'inputs/queries.npz': '124ec9d939c0b591737944347d641ab6683996c134fa38a138f3acafa6e6a380',
    'labels/G4/labels.npz': '6c3250c77bc6653d9722a8940ddcb7169f669ceb0709542c1de70b7d5287a187',
}
TRAIN = 500000
VALIDATION = 20000


class RouteGraph:
    """Geometry and all-pairs distances stay in XY. Commands retain full observations."""

    def __init__(self, root, body):
        self._load(Path(root) / 'inputs' / body)

    def _load(self, inputs):
        self.graph = StitchGraph(inputs)
        self.representatives = np.load(inputs / 'data_graph/representatives.npy', mmap_mode='r')
        if not np.array_equal(self.representatives[:, :2], self.graph.nodes):
            raise ValueError('XY and full observation representatives differ')

    def commands(self, states, goals, lookahead=4.):
        states, goals = np.asarray(states), np.asarray(goals)
        if states.ndim != 2 or states.shape != goals.shape or states.shape[1] != self.representatives.shape[1]:
            raise ValueError('Expect equal batches of full state and goal observations')
        graph = self.graph
        sxy, gxy = states[:, :2], goals[:, :2]
        start, ss = graph.attach(sxy)
        end, gs = graph.attach(gxy)
        _, selected, length, fallback = graph.global_labels(sxy, gxy, start, end, lookahead=lookahead)
        intermediate = (~fallback) & (selected != end)
        commands = goals.copy()
        commands[intermediate] = self.representatives[selected[intermediate]]
        return commands, {
            'start_node': start, 'goal_node': end, 'start_status': ss, 'goal_status': gs,
            'no_path': fallback & (start >= 0) & (end >= 0), 'fallback': fallback,
            'landmark_node': selected, 'route_span_m': length,
        }


def _build_edges(states, terminals):
    xy = states[:, :2]
    boxes, inverse, counts = np.unique(np.floor(xy / .5).astype(np.int32), axis=0,
                                       return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n = len(boxes)
    centers = np.stack([np.bincount(inverse, weights=x, minlength=n) / counts for x in xy.T], axis=1)
    error = np.sum((xy - centers[inverse]) ** 2, axis=1)
    order = np.lexsort((np.arange(len(xy)), error, inverse))
    representatives = order[np.r_[True, np.diff(inverse[order]) != 0]]
    nodes = xy[representatives]
    t = np.flatnonzero(~terminals)
    a, b = inverse[t], inverse[t + 1]
    cross = a != b
    packed, support = np.unique(a[cross] * np.int64(n) + b[cross], return_counts=True)
    a, b = np.divmod(packed, n)
    costs = np.maximum(np.linalg.norm(nodes[a] - nodes[b], axis=1), 1e-6)
    return dict(nodes=nodes, node_bins=boxes, node_counts=counts, representative_indices=representatives,
                edge_from=a, edge_to=b, edge_cost=costs, edge_observations=support)


def _verify_edges(graph, states, terminals):
    ids = map_observations(states[:, :2], graph['node_bins'], .5)
    n = len(graph['nodes'])
    adjacent = (~terminals[:-1]) & (ids[:-1] != ids[1:])
    witnesses = np.flatnonzero(adjacent)
    edges, counts = np.unique(ids[witnesses].astype(np.int64) * n + ids[witnesses+1],
                              return_counts=True)
    if (not np.array_equal(edges, graph['edge_from'] * np.int64(n) + graph['edge_to'])
            or not np.array_equal(counts, graph['edge_observations'])):
        raise ValueError('Observed nonterminal transitions do not reproduce edge identities and counts')
    if not np.array_equal(states[graph['representative_indices'], :2], graph['nodes']):
        raise ValueError('Representative rows differ from graph coordinates')


def _sample_pairs(terminals):
    _, ends, episode = episode_layout(terminals)
    starts = np.flatnonzero(~terminals)
    n = len(terminals)

    def draw(count, rng):
        i = rng.choice(starts, count, replace=True)
        r = rng.random(count)
        j = np.rint(r * (i + 1) + (1 - r) * ends[episode[i]]).astype(np.int64)
        return i, j

    train_i, train_j = draw(TRAIN, np.random.default_rng(2026111901))
    train_pairs = np.unique(train_i * np.int64(n) + train_j)
    rng = np.random.default_rng(2026111902)
    valid_i, valid_j = draw(VALIDATION, rng)
    redraws = 0
    while True:
        pairs = valid_i * np.int64(n) + valid_j
        _, first = np.unique(pairs, return_index=True)
        duplicate = np.ones(len(pairs), dtype=bool)
        duplicate[first] = False
        replace = np.flatnonzero(np.isin(pairs, train_pairs) | duplicate)
        if not len(replace):
            break
        redraws += len(replace)
        valid_i[replace], valid_j[replace] = draw(len(replace), rng)
    return np.r_[train_i, valid_i], np.r_[train_j, valid_j], redraws


def _prepare(root, body, inputs):
    raw_dir = Path(os.environ.get('OGBENCH_DATASET_DIR', '/data/qijunrong/06-RL/offline-rl/data/raw_ogbench'))
    raw = raw_dir / f'{body}maze-giant-navigate-v0.npz'
    if sha(raw) != RAW_SHA[body]:
        raise ValueError(f'Unexpected raw data: {raw}')
    with np.load(raw) as z:
        obs, actions, terminals = z['observations'], z['actions'], z['terminals'].astype(bool)
    dims = (2,2) if body == 'point' else (29,8)
    if (obs.shape != (1000500, dims[0]) or actions.shape != (len(obs), dims[1])
            or terminals.shape != (len(obs),) or terminals.sum() != 500 or not terminals[-1]):
        raise ValueError('Unexpected raw observation/action/episode layout')
    folder = inputs / 'data_graph'
    folder.mkdir()
    graph_path = folder / 'graph.npz'
    redraws = None
    provenance = {}
    if body == 'point':
        origin = baseline_artifact('impls/exp/baseline/supervision_decomposition_20261118')
        for name, expected in POINT_SHA.items():
            path = origin / name
            if sha(path) != expected:
                raise ValueError(f'Point archive hash mismatch: {path}')
            provenance[name] = dict(path=str(path),sha256=expected)
        shutil.copyfile(origin/'inputs/graph.npz', graph_path)
        with np.load(graph_path) as z:
            graph = dict(z)
        with np.load(origin/'inputs/queries.npz') as q:
            i, j = q['state_indices'], q['goal_indices']
            offset, scale = q['offset'], q['scale']
            if not np.array_equal(q['states'],obs[i]) or not np.array_equal(q['goals'],obs[j]):
                raise ValueError('Point query rows differ from raw observations')
    else:
        graph = _build_edges(obs, terminals)
        np.savez(graph_path, **graph)
        if (len(graph['nodes']), len(graph['edge_from']), np.sum(graph['edge_observations']==1)) != (4079,22095,4247):
            raise ValueError('Ant graph identity disagrees with registered counts')
        i, j, redraws = _sample_pairs(terminals)
        offset = obs.mean(axis=0)
        scale = np.maximum(obs.std(axis=0),1.)
    _verify_edges(graph, obs, terminals)
    np.save(folder/'representatives.npy', obs[graph['representative_indices']])
    n = len(graph['nodes'])
    distance, hops = canonical_paths(n,graph['edge_from'],graph['edge_to'],graph['edge_cost'],np.arange(n))
    np.save(folder/'distance_by_goal.npy',distance)
    np.save(folder/'next_by_goal.npy',hops)
    del distance,hops
    routes = RouteGraph.__new__(RouteGraph)
    routes._load(inputs)
    states, goals = obs[i], obs[j]
    landmarks, diag = routes.commands(states, goals)
    if len(i) != TRAIN+VALIDATION or np.any(diag['start_status']) or np.any(diag['goal_status']) or np.any(diag['fallback']):
        raise ValueError('Same-episode data queries must attach in their own bins and have a directed route')
    if body == 'point':
        with np.load(origin/'labels/G4/labels.npz') as original:
            if not np.array_equal(landmarks, original['label_state']) or not np.array_equal(diag['landmark_node'], original['label_node_id']):
                raise ValueError('Point G4 labels do not reproduce frozen coordinates and node IDs')
    # A separate scalar path reader checks reachability, first-crossing and full-row lifting.
    for k in np.linspace(0,len(i)-1,512,dtype=int):
        start, end = diag['start_node'][k], diag['goal_node'][k]
        path = recover_path(routes.graph.hop[end], start, end)
        _, node, length, _ = read_route(states[k,:2],goals[k,:2],path,graph['nodes'])
        reference = goals[k] if node == end else obs[graph['representative_indices'][node]]
        if not np.array_equal(reference, landmarks[k]) or abs(length-diag['route_span_m'][k]) > 1e-5:
            raise ValueError('Scalar G4 verification differs from batched lookup')
    task_distance = routes.graph.distance[diag['goal_node'],diag['start_node']]
    goal_xy_distance = np.linalg.norm(goals[:,:2]-states[:,:2],axis=1)
    radius = 1. if body == 'point' else .5
    stats = {}
    for name, sl in [('training',slice(None,TRAIN)),('validation',slice(TRAIN,None))]:
        stats[name] = dict(rows=len(i[sl]), finite_directed_paths=int(np.isfinite(task_distance[sl]).sum()),
                           nearest_attachments=0, fallbacks=0, graph_distance_m=statistics(task_distance[sl]),
                           euclidean_distance_m=statistics(goal_xy_distance[sl]),
                           within_success_radius=float(np.mean(goal_xy_distance[sl]<=radius)),
                           terminal_starts=int(terminals[i[sl]].sum()))
    np.savez(inputs/'bank.npz', states=states, goals=goals, landmarks=landmarks, raw_actions=actions[i],
             state_indices=i, goal_indices=j, offset=offset, scale=scale, **diag)
    files = {str(p.relative_to(inputs)):sha(p) for p in [*sorted(folder.iterdir()),inputs/'bank.npz']}
    summary = dict(body=body,raw_data=str(raw),raw_sha256=RAW_SHA[body],point_archive=provenance,
                   query_seeds=[2026111901,2026111902] if body=='ant' else None,
                   validation_redraws=redraws, normalization='per-dimension raw training-file observations; std lower bound 1',
                   nodes=n, directed_edges=len(graph['edge_from']), singleton_edges=int(np.sum(graph['edge_observations']==1)),
                   independently_witnessed_edges=len(graph['edge_from']), statistics=stats,
                   bank_sha256=files['bank.npz'], files=files,
                   point_exact_label_rows=(len(i) if body=='point' else None), scalar_verifications=512)
    write(inputs/'summary.json',summary)
    return summary


def prepare(root, body):
    """Publish an entire verified bank atomically. A retry verifies completed bytes."""
    if body not in RAW_SHA:
        raise ValueError(f'Unknown body: {body}')
    base = Path(root) / 'inputs'
    base.mkdir(parents=True,exist_ok=True)
    final = base/body
    if final.exists():
        summary = read(final/'summary.json')
        if any(sha(final/k)!=v for k,v in summary['files'].items()):
            raise ValueError(f'Completed {body} inputs have changed')
        return summary
    with tempfile.TemporaryDirectory(prefix=f'.{body}-',dir=base) as temp:
        stage = Path(temp)/body
        stage.mkdir()
        summary = _prepare(root, body, stage)
        stage.rename(final)
    return summary
