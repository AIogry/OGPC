"""Metric-only completion of directed junctions in the symmetric working graph."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from impls.graphs.port_graph import Fragment, build_port_graphs, prune_unused_mid_ports

from .metric_index import FunnelBandMetric


TAU_STRETCH = 2.
MAX_BRIDGES = 300
BATCH_SIZE = 12


def build(backbones, source_rows, episodes, features, index, epsilon, cached_bands, endpoint_bands):
    fragments = tuple(Fragment(i, int(seg), int(episodes[seg]), int(source_rows[lo]),
                               int(source_rows[hi - 1]), bool(stage))
                      for i, (seg, lo, hi, stage) in enumerate(backbones))
    selected = np.concatenate([np.arange(lo, hi, dtype=np.int32) for _, lo, hi, _ in backbones])
    np.testing.assert_array_equal(source_rows[selected], np.concatenate(
        [np.arange(f.first, f.last + 1) for f in fragments]))
    contact_metric = FunnelBandMetric(index, selected, cached_bands=cached_bands, endpoint_bands=endpoint_bands)
    raw = build_port_graphs(fragments, features[selected], contact_metric, (epsilon,))[(len(fragments), epsilon)]
    working = prune_unused_mid_ports(raw, raw.edges[raw.seam_mask]['c_iqe'] <= epsilon)
    return raw, working, selected, contact_metric.last_scan


def frame_distances(graph, anchors, *, prefix=None, port_distances=None):
    """Exact port SSSP with virtual forward arcs from/to arbitrary fragment frames."""
    source, target, u, v = anchors.T
    packed = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
    start, stop = graph.frame_offsets[source] + u, graph.frame_offsets[target] + v
    entry = np.searchsorted(packed, start)
    exit_ = np.searchsorted(packed, stop, side='right') - 1
    n = len(packed) if prefix is None else np.searchsorted(graph.ports[:, 0], prefix)
    edges = graph.edges
    edges = edges[(edges['source'] < n) & (edges['target'] < n)]
    adjacency = csr_matrix((edges['weight'], (edges['source'], edges['target'])), shape=(n, n))
    if port_distances is not None:
        distance = port_distances(adjacency, entry, exit_)
    else:
        unique, inverse = np.unique(entry, return_inverse=True)
        order = np.argsort(inverse, kind='stable')
        sorted_ids = inverse[order]
        distance = np.empty(len(anchors))
        for lo in range(0, len(unique), 96):
            hi = min(lo + 96, len(unique))
            ids = order[np.searchsorted(sorted_ids, lo):np.searchsorted(sorted_ids, hi)]
            result = dijkstra(adjacency, directed=True, indices=unique[lo:hi])
            distance[ids] = result[inverse[ids] - lo, exit_[ids]]
    return distance + (graph.arc[packed[entry]] - graph.arc[start]) + (graph.arc[stop] - graph.arc[packed[exit_]])


def prioritize(distances, costs, epsilon, lengths, pairs):
    needed = np.flatnonzero(distances > TAU_STRETCH * np.maximum(costs, epsilon))
    disconnected = np.isinf(distances[needed])
    # Within an ordered pair, prefer a disconnected witness, then the cheapest recorded transition.
    ranked = needed[np.lexsort((needed, lengths[needed], costs[needed], ~disconnected))]
    _, first = np.unique(pairs[ranked], return_index=True)
    best = ranked[first]
    ratios = distances[best] / np.maximum(costs[best], np.finfo(float).tiny)
    return best[np.lexsort((best, lengths[best], costs[best], -ratios, ~np.isinf(distances[best])))], len(needed)


def complete(backbones, spans, arc, source_rows, episodes, features, index, epsilon, horizon):
    """Freeze A/B1, then repair directed B0 anchor pairs in small disjoint batches."""
    cache, seams, additions = {}, [], []
    raw, working, selected, scan = build(backbones, source_rows, episodes, features, index, epsilon, cache, seams)
    base = len(backbones)
    max_arc = 2.5 * horizon
    candidates = (index.bridge_spans(backbones, spans, arc, epsilon, max_arc)
                  if base > 1 else np.empty((0, 10)))
    ids = candidates[:, :7].astype(np.int32)
    weights = candidates[:, 7:]
    cost = weights.sum(axis=1)
    pairs = ids[:, 3] * base + ids[:, 4]
    remaining = np.ones(len(candidates), bool)
    initial = dict(fragments=base, ports=len(working.ports), seams=int(working.seam_mask.sum()))
    print(f'B2: {len(candidates)} tight HQ-span witnesses for {len(np.unique(pairs))} directed pairs', flush=True)
    batches = 0
    port_distances = index.port_distances if len(working.ports) > 8000 else None
    while True:
        pending = np.flatnonzero(remaining)
        distances = frame_distances(working, ids[pending, 3:7], port_distances=port_distances)
        priority, needed = prioritize(distances, cost[pending], epsilon, weights[pending, 0], pairs[pending])
        if not batches:
            initial.update(needed_witnesses=needed, needed_pairs=len(priority),
                           disconnected_pairs=int(np.isinf(distances[priority]).sum()))
        if not len(priority) or len(additions) >= MAX_BRIDGES:
            break
        occupied, ranges, batch, repaired = set(), [], [], []
        disconnected = np.isinf(distances[priority[0]])
        for rank in priority:
            if np.isinf(distances[rank]) != disconnected:
                break
            candidate = pending[rank]
            segment, a, b, f1, f2, u, v = map(int, ids[candidate])
            if occupied.intersection((f1, f2)) or any(a <= hi and lo <= b for lo, hi in ranges):
                continue
            occupied.update((f1, f2))
            ranges.append((a, b))
            fragment = base + len(additions)
            directed = index.metric.paired(features[[backbones[f1, 1] + u, b]],
                                           features[[a, backbones[f2, 1] + v]])[0]
            length, left, right = map(float, weights[candidate])
            seams.extend(((0, f1, fragment, u, 0, directed[0], left),
                          (0, fragment, f2, b - a, v, directed[1], right)))
            batch.append((segment, a, b + 1, 2))
            repaired.append(candidate)
            additions.append(dict(fragment=fragment, segment=segment, a=a, b=b, f1=f1, f2=f2, u=u, v=v,
                                  arc=length, left=left, right=right, cost=float(cost[candidate]),
                                  prior_distance=None if disconnected else float(distances[rank]), batch=batches))
            if len(batch) == BATCH_SIZE or len(additions) == MAX_BRIDGES:
                break
        backbones = np.concatenate((backbones, np.asarray(batch, dtype=np.int64)))
        raw, working, selected, scan = build(backbones, source_rows, episodes, features, index, epsilon, cache, seams)
        after = frame_distances(working, ids[repaired, 3:7])
        np.testing.assert_array_less(after, cost[repaired] + 1e-8)
        for item, distance in zip(additions[-len(batch):], after, strict=True):
            item['repaired_distance'] = float(distance)
        remaining &= ~np.isin(pairs, pairs[repaired])
        batches += 1
        print(f'B2: batch {batches}, total {len(additions)}, previous needed pairs {len(priority)}', flush=True)
    used = np.flatnonzero(~remaining)
    other_distances = frame_distances(working, ids[used, 3:7], port_distances=port_distances)
    other_priority, other_needed = prioritize(other_distances, cost[used], epsilon, weights[used, 0], pairs[used])
    return raw, working, selected, backbones, scan, dict(
        tau_stretch=TAU_STRETCH, max_arc=max_arc, cap=MAX_BRIDGES, batches=batches, initial=initial,
        candidates=len(candidates), candidate_pairs=len(np.unique(pairs)), remaining_needed_pairs=len(priority),
        remaining_needed_witnesses=needed, used_pairs_with_needed_witnesses=len(other_priority),
        distance_solver='target_sssp' if port_distances is not None else 'scipy_dijkstra',
        used_pairs_needed_witnesses=other_needed, cap_reached=len(additions) == MAX_BRIDGES, bridges=additions)
