"""Read back frozen Ant Stitch questions and audit the source rows and route inventory."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from impls.utils.ant_stitch_questions import crosses_wall, giant_wall_boxes
from impls.utils.baseline_support import read, sha, write


def _rows(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line)


def _distance_sq(a, b):
    difference = a - b
    return difference[..., 0] * difference[..., 0] + difference[..., 1] * difference[..., 1]


def _first_goal(xy, a, b, end, spec):
    for goal in range(b + 1, min(end, b + spec['goal_lookahead_steps']) + 1):
        if (spec['goal_min_distance'] ** 2 <= _distance_sq(xy[b], xy[goal]) <= spec['goal_max_distance'] ** 2
                and _distance_sq(xy[a], xy[goal]) > spec['success_radius'] ** 2):
            return goal
    return None


def _independent_best(xy, starts, ends, a, b, spec):
    source = np.arange(starts[a], ends[a] + 1)
    target = np.arange(starts[b], ends[b] + 1)
    distance = _distance_sq(xy[source, None], xy[target])
    has_goal = np.array([_first_goal(xy, row, row, ends[b], spec) is not None for row in target])
    candidates = sorted((distance[i, j], r, c) for j, c in enumerate(target) if has_goal[j]
                        for i, r in enumerate(source))
    for _, r, c in candidates:
        goal = _first_goal(xy, r, c, ends[b], spec)
        if goal is not None:
            return int(r), int(c), goal
    return None, None, None


def _constructible(xy, starts, ends, nodes, limit, spec):
    """Independently propagate an arrival set forward, checking final goals last."""
    sources = np.arange(starts[nodes[0]], ends[nodes[0]] + 1)
    for hop, episode in enumerate(nodes[1:], 1):
        targets = np.arange(starts[episode], ends[episode] + 1)
        aa, bb = np.where(_distance_sq(xy[sources, None], xy[targets]) <= limit)
        if hop == len(nodes) - 1:
            return any(_first_goal(xy, sources[a], targets[b], ends[episode], spec) is not None
                       for a, b in zip(aa, bb))
        arrivals = np.unique(targets[bb])
        delta = targets - arrivals[:, None]
        within = (delta > 0) & (delta <= spec['segment_max_record_steps'])
        enough = _distance_sq(xy[arrivals, None], xy[targets]) > spec['segment_min_distance'] ** 2
        sources = targets[np.any(within & enough, axis=0)]
    raise ValueError('Route has no seam')


def _expect(condition, message):
    if not condition:
        raise ValueError(message)


def _check_seam(row, xy, episode, ends, walls):
    a, b = row['source_row'], row['target_row']
    ep_a, ep_b = row['source_trajectory'], row['target_trajectory']
    _expect(episode[a] == ep_a and episode[b] == ep_b and ep_a != ep_b, 'Seam trajectory identity differs')
    _expect(row['source_xy'] == xy[a].tolist() and row['target_xy'] == xy[b].tolist(), 'Seam XY differs')
    _expect(row['source_terminal'] == (a == ends[ep_a]) and row['target_terminal'] == (b == ends[ep_b]),
            'Seam terminal flag differs')
    _expect(row['distance_squared'] == _distance_sq(xy[a], xy[b]), 'Seam distance differs')
    _expect(row['crosses_wall'] == crosses_wall(xy[a], xy[b], walls), 'Seam wall flag differs')


def audit_questions(root):
    """Recompute all registered row constraints and independently sample search decisions."""
    root = Path(root)
    geometry = root / 'geometry'
    directory = root / 'questions'
    manifest = read(directory / 'manifest.json')
    for name, digest in manifest['inputs'].items():
        _expect(sha(geometry / name) == digest, f'Geometry hash differs for {name}')
    for name, digest in manifest['files'].items():
        _expect(sha(directory / name) == digest, f'Question ledger hash differs for {name}')
    spec = manifest['protocol']
    levels = {row['level_id']: row['radius_sq'] for row in read(geometry / 'radii.json')['levels']}
    skeleton = read(geometry / 'skeleton.json')['edges']
    by_edge = {row['edge_id']: row for row in skeleton}
    by_nodes = {frozenset((row['episode_a'], row['episode_b'])): row for row in skeleton}
    with np.load(geometry / 'frames.npz', allow_pickle=False) as data:
        xy, episode = data['xy'].astype(np.float64), data['episode']
        starts, ends = data['starts'], data['ends']
    walls = giant_wall_boxes()
    unique, all_edges = set(), []
    edge_counts = defaultdict(Counter)
    for row in _rows(directory / 'edges.jsonl'):
        edge = by_edge[row['edge_id']]
        a, b = row['source_trajectory'], row['target_trajectory']
        _expect(frozenset((a, b)) == frozenset((edge['episode_a'], edge['episode_b'])), 'Unknown edge question')
        identity = (a, b)
        _expect(identity not in unique, 'Duplicate directed edge question')
        unique.add(identity)
        eligible = []
        for lid, radius_sq in levels.items():
            status = 'skeleton_outside_radius' if edge['distance_sq'] > radius_sq else 'no_valid_goal'
            if status != 'skeleton_outside_radius' and row['goal_row'] is not None:
                status = 'eligible' if row['distance_squared'] <= radius_sq else 'outside_radius'
            _expect(status == row['level_status'][str(lid)], 'Edge radius membership differs')
            edge_counts[lid][status] += 1
            if status == 'eligible':
                eligible.append(lid)
                if row['crosses_wall']:
                    edge_counts[lid]['eligible_crosses_wall'] += 1
        _expect(eligible == row['radius_ids'], 'Edge radius list differs')
        if row['goal_row'] is not None:
            _check_seam(row, xy, episode, ends, walls)
            _expect(row['goal_row'] == _first_goal(xy, row['source_row'], row['target_row'], ends[b], spec),
                    'Edge continuation goal differs')
        all_edges.append(row)
    _expect(len(all_edges) == 2 * len(skeleton) == manifest['directed_edge_questions'], 'Missing directed edge questions')
    _expect(dict(edge_counts) == {int(key): Counter(value) for key, value in manifest['edge_counts'].items()},
            'Edge question status counts differ')

    selected = defaultdict(set)
    route_ids = set()
    for row in _rows(directory / 'routes.jsonl'):
        path, hops = tuple(row['trajectory_path']), row['hops']
        _expect(row['question_id'] not in route_ids, 'Duplicate frame-route question ID')
        route_ids.add(row['question_id'])
        _expect(len(hops) + 1 == len(set(path)) == len(path) and len(hops) in spec['route_hops'],
                'Route path shape differs')
        required = max(hop['distance_squared'] for hop in hops)
        _expect(required == row['required_distance_squared'], 'Route minimum assigned radius differs')
        for lid in row['radius_ids']:
            _expect(required <= levels[lid], 'Route seam exceeds assigned radius')
            _expect(path not in selected[lid, len(hops)], 'Duplicate trajectory route in level')
            selected[lid, len(hops)].add(path)
        for i, hop in enumerate(hops):
            _check_seam(hop, xy, episode, ends, walls)
            a, b = hop['source_trajectory'], hop['target_trajectory']
            _expect((a, b) == path[i:i + 2] and by_nodes[frozenset((a, b))]['edge_id'] == hop['edge_id'],
                    'Route seam differs from trajectory and skeleton identity')
            if i:
                start, prior = hop['source_row'], hops[i - 1]['target_row']
                _expect(1 <= start - prior <= spec['segment_max_record_steps']
                        and _distance_sq(xy[start], xy[prior]) > spec['segment_min_distance'] ** 2,
                        'Route violates time compatibility')
        _expect((row['source_row'], row['target_row']) == (hops[0]['source_row'], hops[-1]['target_row']),
                'Route endpoint row differs')
        _expect(row['goal_row'] == _first_goal(xy, hops[-1]['source_row'], hops[-1]['target_row'], ends[path[-1]], spec),
                'Route continuation goal differs')
        _expect(row['rng']['direct'] == row['rng']['continuations'][-1], 'Route continuation stream differs')
    _expect(len(route_ids) == manifest['distinct_selected_frame_routes'], 'Frame-route count differs')

    seen, counts, priorities, samples = defaultdict(set), defaultdict(Counter), defaultdict(list), defaultdict(list)
    previous = dict(zip(levels, (-np.inf, *list(levels.values())[:-1])))
    for row in _rows(directory / 'route_availability.jsonl'):
        lid, length, path = row['level_id'], row['hops'], tuple(row['trajectory_path'])
        cohort = (lid, length)
        _expect(length + 1 == len(set(path)) == len(path) and path not in seen[cohort],
                'Invalid or duplicate trajectory path in search ledger')
        seen[cohort].add(path)
        minimum = max(by_nodes[frozenset(pair)]['distance_sq'] for pair in zip(path, path[1:]))
        _expect(minimum <= levels[lid] and row['uses_new_skeleton_edge'] == (minimum > previous[lid]),
                'Search path edge radius differs')
        status = row['status']
        counts[cohort][status] += 1
        if status == 'constructible':
            import hashlib
            message = ':'.join(str(v) for v in (spec['task_seed'], *path))
            rank = hashlib.blake2b(message.encode(), digest_size=8).digest()
            priorities[cohort].append((row['uses_new_skeleton_edge'], rank, path))
        samples[lid, length, status].append(path)

    for lid, radius in levels.items():
        graph = [set() for _ in starts]
        for edge in skeleton:
            if edge['distance_sq'] <= radius:
                a, b = edge['episode_a'], edge['episode_b']
                graph[a].add(b)
                graph[b].add(a)
        # On a forest, a 2-hop route is a neighbor pair about its center;
        # for a 4-hop route extend each end by one distinct neighbor.
        degrees = list(map(len, graph))
        totals = {2: sum(d * (d - 1) for d in degrees),
                  4: 2 * sum((degrees[a] - 1) * (degrees[b] - 1)
                             for neighbors in graph for a, b in combinations(neighbors, 2))}
        for length in spec['route_hops']:
            cohort = (lid, length)
            _expect(len(seen[cohort]) == totals[length], 'Search ledger misses a directed path')
            top = sorted(priorities[cohort], reverse=True)[:spec['routes_per_length']]
            _expect(selected[cohort] == {path for _, _, path in top}, 'Route selection priority differs')
            expected = dict(counts[cohort], selected=len(top), selected_with_new_edge=sum(x[0] for x in top),
                            unfilled_slots=spec['routes_per_length'] - len(top))
            if priorities[cohort]:
                expected['constructible_with_new_edge'] = sum(x[0] for x in priorities[cohort])
            _expect(expected == manifest['route_counts'][str(lid)][str(length)], 'Route availability counts differ')

    rng = np.random.default_rng(spec['task_seed'])
    edge_samples = 0
    for status in sorted({row['status'] for row in all_edges}):
        cohort = [row for row in all_edges if row['status'] == status]
        for i in rng.choice(len(cohort), size=min(12, len(cohort)), replace=False):
            row = cohort[i]
            _expect(_independent_best(xy, starts, ends, row['source_trajectory'], row['target_trajectory'], spec)
                    == (row['source_row'], row['target_row'], row['goal_row']), 'Directed edge minimum differs')
            edge_samples += 1
    route_samples = 0
    for (lid, _, status), cohort in samples.items():
        for i in rng.choice(len(cohort), size=min(6, len(cohort)), replace=False):
            _expect(_constructible(xy, starts, ends, cohort[i], levels[lid], spec) == (status == 'constructible'),
                    'Independent route constructibility differs')
            route_samples += 1
    result = dict(passed=True, manifest_sha256=sha(directory / 'manifest.json'),
                  directed_edges_checked=len(all_edges), selected_routes_checked=len(route_ids),
                  search_paths_checked=sum(map(len, seen.values())), independent_edge_minima_checked=edge_samples,
                  independently_recomputed_route_feasibility=route_samples)
    write(directory / 'audit.json', result)
    return result
