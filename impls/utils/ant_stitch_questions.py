"""Freeze the Ant Stitch directed seams and time-compatible route questions."""

import ast
from collections import Counter
from dataclasses import dataclass
import fcntl
import hashlib
import heapq
import json
from pathlib import Path

import numpy as np

from impls.utils.baseline_support import read, sha, write
from impls.utils.ogpc_sources import local_teacher_source, ogpc_root


def giant_wall_boxes():
    """Read the fixed wall layout from the verified native Giant maze source."""
    folder = local_teacher_source(ogpc_root() / 'vendor/teachers/navigation')
    path = folder / 'ogbench/locomaze/maze.py'
    source = ast.parse(path.read_text())
    native = next(node for node in ast.walk(source)
                  if isinstance(node, ast.ClassDef) and node.name == 'MazeEnv')
    init = next(node for node in native.body
                if isinstance(node, ast.FunctionDef) and node.name == '__init__')
    unit = ast.literal_eval(dict(zip((a.arg for a in init.args.args[-len(init.args.defaults):]),
                                     init.args.defaults))['maze_unit'])
    offsets = {target.attr: ast.literal_eval(stmt.value)
               for stmt in init.body if isinstance(stmt, ast.Assign)
               for target in stmt.targets if isinstance(target, ast.Attribute)
               and target.attr in {'_offset_x', '_offset_y'}}
    giant = next(node for node in ast.walk(init) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "self._maze_type == 'giant'")
    assignment = next(stmt for stmt in giant.body if isinstance(stmt, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'maze_map'
                              for target in stmt.targets))
    layout = np.asarray(ast.literal_eval(assignment.value))
    centers = np.argwhere(layout == 1)[:, ::-1] * unit - [offsets['_offset_x'], offsets['_offset_y']]
    return np.stack((centers - unit / 2, centers + unit / 2), axis=1)


def crosses_wall(source_xy, target_xy, wall_boxes):
    """Test whether the closed XY segment enters any open wall-box interior."""
    source = np.asarray(source_xy, dtype=np.float64)
    direction = np.asarray(target_xy, dtype=np.float64) - source
    low, high = wall_boxes[:, 0], wall_boxes[:, 1]
    moving = direction != 0
    viable = ((low[:, ~moving] < source[~moving]) & (source[~moving] < high[:, ~moving])).all(1)
    entry = (low[:, moving] - source[moving]) / direction[moving]
    exit_ = (high[:, moving] - source[moving]) / direction[moving]
    edge_in = np.maximum(0., np.minimum(entry, exit_).max(axis=1, initial=-np.inf))
    edge_out = np.minimum(1., np.maximum(entry, exit_).min(axis=1, initial=np.inf))
    return bool(np.any(viable & (edge_in < edge_out)))


def _distances_sq(x, y):
    delta = x - y
    return delta[..., 0] ** 2 + delta[..., 1] ** 2


def _episode_windows(xy, starts, ends, lookahead, distance_min, distance_max=None):
    """For each row and future step, mark admissible subsequent raw rows."""
    shifts = np.arange(1, lookahead + 1)
    windows = np.full((len(xy), lookahead), -1, dtype=np.int32)
    for start, end in zip(starts, ends):
        rows = np.arange(start, end + 1)
        future = rows[:, None] + shifts
        delta = _distances_sq(xy[rows, None], xy[np.minimum(future, end)])
        if distance_max is None:
            within = delta > distance_min ** 2
        else:
            within = (delta >= distance_min ** 2) & (delta <= distance_max ** 2)
        within &= future <= end
        windows[rows] = np.where(within, future, -1)
    return windows


def _goals_for_pairs(xy, goals, sources, targets, success_sq):
    """Earliest admissible continuation goal for each ordered frame pair."""
    result = np.full(len(sources), -1, dtype=np.int32)
    for offset in range(0, len(sources), 4096):
        idx = slice(offset, offset + 4096)
        candidates = goals[targets[idx]]
        further = _distances_sq(xy[sources[idx], None], xy[candidates]) > success_sq
        admissible = (candidates >= 0) & further
        first = candidates[np.arange(len(candidates)), admissible.argmax(axis=1)]
        result[idx] = np.where(admissible.any(axis=1), first, -1)
    return result


def _shortest_qualified(distances, source_start, target_start, has_goal, xy, goals, success_sq):
    eligible_distances = np.where(has_goal, distances, np.inf)
    first = np.unravel_index(eligible_distances.argmin(), distances.shape)
    if not np.isfinite(eligible_distances[first]):
        return None

    source, target = first[0] + source_start, first[1] + target_start
    goal = int(_goals_for_pairs(xy, goals, np.array([source]), np.array([target]), success_sq)[0])
    if goal >= 0:
        return int(source), int(target), goal, float(distances[first])

    # Normally the nearest pair is well inside the separation implied by the
    # continuation distance. When it is not, check all pairs in the exact order.
    ordered = np.argsort(eligible_distances.ravel(), kind='stable')
    ordered = ordered[np.isfinite(eligible_distances.ravel()[ordered])]
    for offset in range(0, len(ordered), 4096):
        local_a, local_b = np.unravel_index(ordered[offset:offset + 4096], distances.shape)
        sources, targets = local_a + source_start, local_b + target_start
        selected = _goals_for_pairs(xy, goals, sources, targets, success_sq)
        good = np.flatnonzero(selected >= 0)
        if len(good):
            i = good[0]
            return int(sources[i]), int(targets[i]), int(selected[i]), float(distances[local_a[i], local_b[i]])
    return None


@dataclass
class Seam:
    edge_id: int
    source_episode: int
    target_episode: int
    source: np.ndarray
    target: np.ndarray
    distance_sq: np.ndarray
    goal: np.ndarray


def _seam(edge_id, episode_a, episode_b, start_a, start_b, distances, limit, xy, goals, success_sq):
    local_a, local_b = np.where(distances <= limit)
    sq = distances[local_a, local_b]
    order = np.lexsort((local_b, local_a, sq))
    source, target = local_a[order] + start_a, local_b[order] + start_b
    goal = _goals_for_pairs(xy, goals, source, target, success_sq)
    return Seam(edge_id, episode_a, episode_b, source, target, sq[order], goal)


def _streams(seed, identity, count):
    return [int(key) for key in np.random.SeedSequence([seed, *identity]).generate_state(count)]


def _pair_meta(xy, ends, walls, a, b, source, target, distance_sq):
    return dict(source_trajectory=int(a), target_trajectory=int(b),
                source_row=int(source), target_row=int(target),
                source_xy=xy[source].tolist(), target_xy=xy[target].tolist(),
                source_terminal=bool(source == ends[a]), target_terminal=bool(target == ends[b]),
                distance_squared=float(distance_sq), distance=float(np.sqrt(distance_sq)),
                crosses_wall=crosses_wall(xy[source], xy[target], walls))


def _goal_meta(xy, source, target, goal):
    return dict(goal_row=int(goal), goal_xy=xy[goal].tolist(), goal_steps=int(goal - target),
                goal_distance=float(np.sqrt(_distances_sq(xy[goal], xy[target]))),
                start_to_goal_distance=float(np.sqrt(_distances_sq(xy[goal], xy[source]))))


def _edge_records(skeleton, levels, xy, starts, ends, walls, goals, protocol):
    neighbors = [[] for _ in starts]
    seams = {}
    stats = {str(level['level_id']): Counter() for level in levels}
    rows = []
    max_radius_sq = levels[-1]['radius_sq']
    success_sq = protocol['success_radius'] ** 2
    has_goal = (goals >= 0).any(axis=1)
    for edge in skeleton:
        edge_id = edge['edge_id']
        ep_a, ep_b = edge['episode_a'], edge['episode_b']
        distances = _distances_sq(xy[starts[ep_a]:ends[ep_a] + 1, None],
                                  xy[None, starts[ep_b]:ends[ep_b] + 1])
        if float(distances.min()) != edge['distance_sq']:
            raise ValueError(f'Unexpected geometry edge distance for {edge_id}')
        for direction, (a, b, sq) in enumerate(((ep_a, ep_b, distances), (ep_b, ep_a, distances.T))):
            best = _shortest_qualified(sq, starts[a], starts[b], has_goal[starts[b]:ends[b] + 1],
                                       xy, goals, success_sq)
            seams[a, b] = _seam(edge_id, a, b, starts[a], starts[b], sq, max_radius_sq, xy, goals, success_sq)
            neighbors[a].append(b)
            per_level = {}
            for level in levels:
                lid, limit = level['level_id'], level['radius_sq']
                if edge['distance_sq'] > limit:
                    status = 'skeleton_outside_radius'
                elif best is None:
                    status = 'no_valid_goal'
                elif best[3] > limit:
                    status = 'outside_radius'
                else:
                    status = 'eligible'
                per_level[str(lid)] = status
                stats[str(lid)][status] += 1
            radius_ids = [level['level_id'] for level in levels if per_level[str(level['level_id'])] == 'eligible']
            reset, approach, continuation = _streams(protocol['task_seed'], (0, edge_id, direction), 3)
            row = dict(question_id=f'edge-{edge_id:04d}-{direction}', edge_id=edge_id,
                       source_trajectory=a, target_trajectory=b, radius_ids=radius_ids,
                       first_level_id=radius_ids[0] if radius_ids else None,
                       status='eligible' if radius_ids else per_level[str(levels[-1]['level_id'])],
                       level_status=per_level, skeleton_distance_squared=edge['distance_sq'],
                       skeleton_crosses_wall=edge['crosses_wall'],
                       rng=dict(reset=reset, approach=approach, continuation=continuation))
            if best is not None:
                source, target, goal, distance_sq = best
                row.update(_pair_meta(xy, ends, walls, a, b, source, target, distance_sq))
                row.update(_goal_meta(xy, source, target, goal))
                if row['crosses_wall']:
                    for lid in radius_ids:
                        stats[str(lid)]['eligible_crosses_wall'] += 1
            else:
                row.update(source_row=None, target_row=None, goal_row=None)
            rows.append(row)
    return rows, {key: dict(counts) for key, counts in stats.items()}, neighbors, seams


@dataclass
class Tail:
    seam: Seam
    choice: np.ndarray
    next_source: np.ndarray | None
    next_tail: 'Tail | None'

    def witness(self, starts):
        """Follow the shortest legal first seam and its saved continuation choices."""
        tail, index = self, int(self.choice.min())
        witness = []
        while tail.next_tail is not None:
            witness.append((tail.seam, index))
            source = tail.next_source[index]
            tail = tail.next_tail
            index = int(tail.choice[source - starts[tail.seam.source_episode]])
        witness.append((tail.seam, index))
        return witness


def _prepend(seam, limit, starts, ends, windows, next_tail=None):
    stop = np.searchsorted(seam.distance_sq, limit, side='right')
    source = seam.source[:stop]
    if next_tail is None:
        valid = seam.goal[:stop] >= 0
        next_source = None
    else:
        # The target row is always on the source trajectory of the next seam.
        target, back = np.unique(seam.target[:stop], return_inverse=True)
        future = windows[target]
        local = np.maximum(future - starts[seam.target_episode], 0)
        valid_future = (future >= 0) & (next_tail.choice[local] < len(next_tail.seam.source))
        earliest = future[np.arange(len(future)), valid_future.argmax(axis=1)]
        next_source = np.where(valid_future.any(axis=1), earliest, -1)[back]
        valid = next_source >= 0
    if not np.any(valid):
        return None
    a = seam.source_episode
    choice = np.full(ends[a] - starts[a] + 1, len(seam.source), dtype=np.int32)
    np.minimum.at(choice, source[valid] - starts[a], np.flatnonzero(valid))
    return Tail(seam, choice, next_source, next_tail)


def _route_priority(seed, path):
    key = ':'.join(map(str, (seed, *path)))
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), 'big')


def _route_search(neighbors, seams, levels, skeleton, starts, ends, windows, protocol, log):
    hop_counts = sorted(protocol['route_hops'])
    smallest, largest = hop_counts[0], hop_counts[-1]
    edge_distance = {edge['edge_id']: edge['distance_sq'] for edge in skeleton}
    picked, summaries = [], {}
    previous = -np.inf
    for level in levels:
        lid, limit = level['level_id'], level['radius_sq']
        counts = {length: Counter() for length in hop_counts}
        selections = {length: [] for length in hop_counts}
        active = [[b for b in adjacent if edge_distance[seams[a, b].edge_id] <= limit]
                  for a, adjacent in enumerate(neighbors)]

        def visit(path, tail, added, failure):
            length = len(path) - 1
            if length >= smallest and length in counts:
                status = 'constructible' if tail is not None else failure
                counts[length][status] += 1
                record = dict(level_id=lid, hops=length, trajectory_path=path,
                              uses_new_skeleton_edge=added, status=status)
                log.write(json.dumps(record, separators=(',', ':')) + '\n')
                if tail is not None:
                    counts[length]['constructible_with_new_edge'] += int(added)
                    rank = (int(added), _route_priority(protocol['task_seed'], path), path)
                    selected = selections[length]
                    if len(selected) < protocol['routes_per_length']:
                        heapq.heappush(selected, (*rank, tail.witness(starts)))
                    elif rank > selected[0][:3]:
                        heapq.heapreplace(selected, (*rank, tail.witness(starts)))
            if length == largest:
                return
            for source in active[path[0]]:
                if source in path:
                    continue
                seam = seams[source, path[0]]
                extension = None if tail is None else _prepend(seam, limit, starts, ends, windows, tail)
                why = failure if tail is None else 'no_time_compatible_witness'
                new_edge = edge_distance[seam.edge_id] > previous
                visit((source, *path), extension, added or new_edge, why)

        for source, adjacent in enumerate(active):
            for target in adjacent:
                seam = seams[source, target]
                tail = _prepend(seam, limit, starts, ends, windows)
                visit((source, target), tail, edge_distance[seam.edge_id] > previous,
                      'no_valid_final_goal')
        for length, selected in selections.items():
            picks = sorted(selected, reverse=True)
            for priority, _, path, witness in picks:
                picked.append((lid, path, witness, bool(priority)))
            counts[length]['selected'] = len(picks)
            counts[length]['selected_with_new_edge'] = sum(priority for priority, *_ in picks)
            counts[length]['unfilled_slots'] = protocol['routes_per_length'] - len(picks)
        summaries[str(lid)] = {str(length): dict(values) for length, values in counts.items()}
        previous = limit
    return picked, summaries


def _route_records(picked, levels, xy, ends, walls, seed):
    routes = {}
    for lid, path, witness, new_edge in picked:
        pairs = [(int(seam.source[i]), int(seam.target[i])) for seam, i in witness]
        final, at = witness[-1]
        goal = int(final.goal[at])
        identity = tuple(row for pair in pairs for row in pair) + (goal,)
        if identity not in routes:
            hop_rows = []
            for j, ((source, target), (seam, i)) in enumerate(zip(pairs, witness)):
                hop = dict(edge_id=seam.edge_id, **_pair_meta(xy, ends, walls, path[j], path[j + 1],
                                                             source, target, seam.distance_sq[i]))
                if j:
                    prior = pairs[j - 1][1]
                    hop.update(prior_target_row=prior, steps_from_prior_target=source - prior,
                               distance_from_prior_target=float(np.sqrt(_distances_sq(xy[source], xy[prior]))))
                hop_rows.append(hop)
            token = hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()[:20]
            reset, *keys = _streams(seed, (1, len(witness), *identity), 1 + 2 * len(witness))
            approaches, continuations = keys[::2], keys[1::2]
            required = max(hop['distance_squared'] for hop in hop_rows)
            routes[identity] = dict(question_id=f'route-{len(witness)}-{token}', trajectory_path=path,
                                    hops=hop_rows, source_row=pairs[0][0], target_row=pairs[-1][1],
                                    radius_ids=[], level_has_new_edge={},
                                    required_distance_squared=required,
                                    required_distance=float(np.sqrt(required)),
                                    geometry_radius_ids=[level['level_id'] for level in levels
                                                         if required <= level['radius_sq']],
                                    rng=dict(reset=reset, approaches=approaches, continuations=continuations,
                                             direct=continuations[-1]),
                                    **_goal_meta(xy, *pairs[-1], goal))
        row = routes[identity]
        row['radius_ids'].append(lid)
        row['level_has_new_edge'][str(lid)] = new_edge
    result = list(routes.values())
    for row in result:
        row['first_level_id'] = row['radius_ids'][0]
    return result


def _write_jsonl(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as out:
        for row in rows:
            out.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(path)


def build_questions(root, protocol):
    """Generate or validate the frozen bank without loading any policy or scores."""
    root = Path(root)
    geometry = root / 'geometry'
    directory = root / 'questions'
    directory.mkdir(exist_ok=True)
    inputs = {name: sha(geometry / name) for name in ('radii.json', 'skeleton.json', 'frames.npz')}
    used = {k: protocol[k] for k in ('task_seed', 'goal_lookahead_steps', 'goal_min_distance',
             'goal_max_distance', 'success_radius', 'segment_max_record_steps', 'segment_min_distance',
             'route_hops', 'routes_per_length')}
    if not 0 < used['success_radius'] < used['goal_min_distance'] <= used['goal_max_distance']:
        raise ValueError('Expected the entire continuation distance band outside the success circle')
    manifest_path = directory / 'manifest.json'
    with (directory / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest_path.exists():
            result = read(manifest_path)
            if result['inputs'] != inputs or result['protocol'] != used:
                raise ValueError('Frozen question bank geometry or protocol changed')
            if any(sha(directory / name) != digest for name, digest in result['files'].items()):
                raise ValueError('Frozen question ledger changed')
            return result

        levels = read(geometry / 'radii.json')['levels']
        skeleton = read(geometry / 'skeleton.json')['edges']
        with np.load(geometry / 'frames.npz', allow_pickle=False) as frames:
            xy = frames['xy'].astype(np.float64)
            starts, ends = frames['starts'], frames['ends']
        walls = giant_wall_boxes()
        goals = _episode_windows(xy, starts, ends, used['goal_lookahead_steps'],
                                 used['goal_min_distance'], used['goal_max_distance'])
        edges, edge_counts, neighbors, seams = _edge_records(skeleton, levels, xy, starts, ends, walls,
                                                              goals, used)
        del goals
        windows = _episode_windows(xy, starts, ends, used['segment_max_record_steps'],
                                   used['segment_min_distance'])
        availability = directory / 'route_availability.jsonl'
        temporary = availability.with_suffix('.tmp')
        with temporary.open('w') as log:
            selected, route_counts = _route_search(neighbors, seams, levels, skeleton,
                                                    starts, ends, windows, used, log)
        temporary.replace(availability)
        routes = _route_records(selected, levels, xy, ends, walls, used['task_seed'])
        _write_jsonl(directory / 'edges.jsonl', edges)
        _write_jsonl(directory / 'routes.jsonl', routes)

        result = dict(inputs=inputs, protocol=used, levels=levels, edge_counts=edge_counts,
                      route_counts=route_counts, directed_edge_questions=len(edges),
                      distinct_selected_frame_routes=len(routes),
                      route_count_unit='distinct directed trajectory sequence with at least one feasible frame witness',
                      route_selection='new-edge paths first, then highest seeded BLAKE2b rank; one witness per path',
                      wall_definition='native Giant boxes, segment intersection with open XY interiors',
                      files={name: sha(directory / name) for name in
                             ('edges.jsonl', 'routes.jsonl', 'route_availability.jsonl')})
        write(manifest_path, result)
        return result
