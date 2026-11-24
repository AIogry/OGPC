"""Exact intra-dataset trajectory connectivity with original-frame witnesses."""

from collections import Counter
from itertools import chain, groupby
import math
from operator import itemgetter
import os
from pathlib import Path
import tempfile

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from impls.utils.baseline_support import read, sha, write
from impls.utils.supervision_decomposition import episode_layout


def _load_frames(path, expected_episodes, expected_rows):
    with np.load(path, allow_pickle=False) as archive:
        terminal = archive['terminals']
        qpos = archive['qpos']
    if terminal.dtype != np.bool_ or terminal.ndim != 1:
        raise ValueError('Expected a one-dimensional raw boolean terminal array')
    starts, ends, episode = episode_layout(terminal)
    if qpos.shape != (len(terminal), 15) or qpos.dtype != np.float32:
        raise ValueError('Expected the raw Ant qpos field, with 15 float32 values per frame')
    xy = qpos[:, :2].copy()
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite raw physical XY')
    if len(terminal) != expected_rows or len(starts) != expected_episodes:
        raise ValueError(f'Unexpected dataset size {len(terminal)} frames, {len(starts)} episodes')
    return dict(row=np.arange(len(terminal), dtype=np.int32), episode=episode,
                terminal=terminal, xy=xy, starts=starts, ends=ends)


def _dyadic_coordinates(xy):
    """Represent each float32 coordinate as an integer times a common power of two."""
    nonzero = xy[xy != 0]
    exponent = int(np.frexp(nonzero)[1].min()) - 24 if len(nonzero) else -24
    scaled = np.ldexp(xy.astype(np.float64), -exponent)
    if np.max(np.abs(scaled)) >= 2.0**52:
        raise ValueError('Raw XY dynamic range exceeds the exact int64 grid representation')
    ticks = scaled.astype(np.int64)
    if not np.array_equal(scaled, ticks):
        raise ValueError('The integer grid did not preserve all raw XY values')
    return ticks, exponent


def _grid_pairs(ticks, shift, batch_size=262144):
    """Enumerate unordered frame pairs in the same or neighboring square cells."""
    cells = ticks >> shift
    cells -= cells.min(axis=0)
    max_x, max_y = map(int, cells.max(axis=0))
    stride = max_y + 3
    if (max_x + 2) * stride >= 2**63:
        raise ValueError('Cell span exceeds the exact int64 grid index')
    # The one-cell pad on both y bounds prevents a neighbor offset from wrapping.
    keys = cells[:, 0] * stride + cells[:, 1] + 1
    rows = np.argsort(keys, kind='stable')
    keys, starts, sizes = np.unique(keys[rows], return_index=True, return_counts=True)
    for dx, dy in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
        query = keys + dx * stride + dy
        neighbor = np.searchsorted(keys, query)
        source = np.flatnonzero(neighbor < len(keys))
        source = source[keys[neighbor[source]] == query[source]]
        target = neighbor[source]
        if dx == dy == 0:
            nontrivial = sizes[source] > 1
            source, target = source[nontrivial], target[nontrivial]
        ends = np.cumsum(sizes[source] * sizes[target])
        if not len(ends):
            continue
        offsets = ends - sizes[source] * sizes[target]
        for first in range(0, int(ends[-1]), batch_size):
            indices = np.arange(first, min(first + batch_size, ends[-1]))
            group = np.searchsorted(ends, indices, side='right')
            local = indices - offsets[group]
            x, y = source[group], target[group]
            a = rows[starts[x] + local // sizes[y]]
            b = rows[starts[y] + local % sizes[y]]
            if dx == dy == 0:
                forward = a < b
                a, b = a[forward], b[forward]
            yield a, b


def _minimum_edges(batches, ticks, episode, cap_sq):
    """Reduce to exact shortest raw witnesses for each distinct episode pair."""
    minima = {}
    frame_pair_count = 0
    for a, b in batches:
        a, b = np.minimum(a, b), np.maximum(a, b)
        different = episode[a] != episode[b]
        a, b = a[different], b[different]
        dx, dy = (ticks[a] - ticks[b]).T
        pairs = zip(a.tolist(), b.tolist(), episode[a].tolist(), episode[b].tolist(),
                    dx.tolist(), dy.tolist())
        for row_a, row_b, episode_a, episode_b, x, y in pairs:
            squared = x*x + y*y
            if squared > cap_sq:
                continue
            frame_pair_count += 1
            key = (episode_a, episode_b)
            witness = (squared, row_a, row_b)
            if key not in minima or witness < minima[key]:
                minima[key] = witness
    return minima, frame_pair_count


class _Components:
    def __init__(self, count):
        self.parent = list(range(count))
        self.size = [1] * count
        self.least = list(range(count))
        self.largest = 0
        self.count = count

    def find(self, node):
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def members(self, node):
        node = self.find(node)
        return [i for i in range(len(self.parent)) if self.find(i) == node]

    def merge(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return None
        if (self.size[b], -self.least[b]) > (self.size[a], -self.least[a]):
            a, b = b, a
        joined = (self.least[a], self.least[b], self.size[a], self.size[b])
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.least[a] = min(self.least[a], self.least[b])
        self.count -= 1
        largest = self.find(self.largest)
        self.largest = max((largest, a), key=lambda node: (self.size[node], -self.least[node]))
        return joined


def _distance(square, exponent):
    square_float = math.ldexp(square, 2 * exponent)
    return dict(distance=math.sqrt(square_float), distance_sq=square_float,
                distance_sq_integer=str(square))


def _forest(minima, frame, exponent, percent):
    episode = frame['episode']
    terminal = frame['terminal']
    count = len(frame['starts'])
    components = _Components(count)
    targets = [(p, (count*p + 99)//100) for p in percent]
    skeleton, curve, thresholds = [], [], []
    sorted_edges = sorted(minima.values())
    groups = groupby(sorted_edges, key=itemgetter(0))
    if not sorted_edges or sorted_edges[0][0] > 0:
        groups = chain([(0, ())], groups)
    for square, candidates in groups:
        strict_size = components.size[components.largest]
        first = len(skeleton)
        additions = []
        for _, row_a, row_b in candidates:
            a, b = int(episode[row_a]), int(episode[row_b])
            joined = components.merge(a, b)
            if joined is None:
                continue
            edge = dict(edge_id=len(skeleton), row_a=row_a, row_b=row_b, episode_a=a, episode_b=b,
                        terminal_a=bool(terminal[row_a]), terminal_b=bool(terminal[row_b]),
                        **_distance(square, exponent))
            skeleton.append(edge)
            additions.append(dict(edge_id=edge['edge_id'], component_min_ids=joined[:2],
                                  component_sizes=joined[2:], merged_size=sum(joined[2:])))
        inclusive_size = components.size[components.largest]
        if additions or square == 0:
            curve.append(dict(**_distance(square, exponent), largest=inclusive_size,
                              coverage=inclusive_size/count, component_count=components.count,
                              first_edge_id=first, next_edge_id=len(skeleton)))
        met = [target for target in targets if inclusive_size >= target[1]]
        if met:
            # Replay this boundary's saved prefix to recover exact memberships on
            # the strict side, including components that grew in the equal-distance batch.
            strict = _Components(count)
            for edge in skeleton[:first]:
                strict.merge(edge['episode_a'], edge['episode_b'])
            strict_largest = strict.members(strict.largest)
            inclusive_largest = components.members(components.largest)
            for merged in additions:
                a, b = merged['component_min_ids']
                merged['joined_component_episode_ids'] = strict.members(b)
                strict.merge(a, b)
            distance = _distance(square, exponent)
            for p, target in met:
                thresholds.append(dict(coverage=p/100, target_episodes=target,
                                       radius=distance['distance'], radius_sq=distance['distance_sq'],
                                       radius_sq_integer=distance['distance_sq_integer'],
                                       strict_largest=strict_size, inclusive_largest=inclusive_size,
                                       strict_largest_episode_ids=strict_largest,
                                       inclusive_largest_episode_ids=inclusive_largest,
                                       merge_witnesses=additions))
            targets = [target for target in targets if target not in met]
        if components.count == 1:
            break
    levels = []
    for integer, matching in groupby(thresholds, key=lambda value: value['radius_sq_integer']):
        matching = list(matching)
        levels.append(dict(level_id=len(levels), coverages=[value['coverage'] for value in matching],
                           radius=matching[0]['radius'], radius_sq=matching[0]['radius_sq'],
                           radius_sq_integer=integer))
    return skeleton, curve, thresholds, levels, components.count


def _partition(count, a, b):
    graph = csr_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count))
    total, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=total)
    largest = np.flatnonzero(labels == np.argmax(sizes)).tolist()
    return total, labels, largest


def _audit_prefixes(folder, frame, exact_minima, exponent):
    """Rebuild coverage from saved frame witnesses, independent of the merging code."""
    with np.load(folder/'frames.npz', allow_pickle=False) as saved:
        if set(saved.files) != set(frame) or any(not np.array_equal(saved[k], v) for k, v in frame.items()):
            raise ValueError('Frozen frame ledger differs from raw frame data')
    skeleton = read(folder/'skeleton.json')['edges']
    radii = read(folder/'radii.json')
    curve = read(folder/'coverage.json')['points']
    ticks, unit = _dyadic_coordinates(frame['xy'])
    if exponent != unit or radii['distance_sq_exponent'] != 2 * exponent:
        raise ValueError('Frozen squared-distance exponent disagrees with raw coordinates')
    episode = frame['episode']
    count = len(frame['starts'])
    a, b, squares = [], [], []
    for edge_id, edge in enumerate(skeleton):
        pa, pb = edge['row_a'], edge['row_b']
        ea, eb = int(episode[pa]), int(episode[pb])
        dx, dy = map(int, ticks[pa] - ticks[pb])
        square = dx*dx + dy*dy
        if (ea, eb, edge_id) != (edge['episode_a'], edge['episode_b'], edge['edge_id']):
            raise ValueError(f'Skeleton witness has wrong row identity: {edge_id}')
        if ((square, pa, pb) != exact_minima[ea, eb]
                or any(edge[k] != v for k, v in _distance(square, exponent).items())
                or edge['terminal_a'] != frame['terminal'][pa]
                or edge['terminal_b'] != frame['terminal'][pb]):
            raise ValueError(f'Skeleton witness has wrong distance, tie order, or terminal: {edge_id}')
        a.append(ea)
        b.append(eb)
        squares.append(square)
    if len(a) != count-1 or squares != sorted(squares):
        raise ValueError('Frozen skeleton is not a sorted spanning tree')
    a, b, squares = np.asarray(a), np.asarray(b), np.asarray(squares, dtype=object)
    for point in curve:
        radius_sq = int(point['distance_sq_integer'])
        stop = np.searchsorted(squares, radius_sq, side='right')
        total, _, largest = _partition(count, a[:stop], b[:stop])
        if (total, len(largest), stop) != (point['component_count'], point['largest'], point['next_edge_id']):
            raise ValueError(f'Frozen curve does not replay at {radius_sq}')
    full_graph = [(ea, eb, v[0]) for (ea, eb), v in exact_minima.items()]
    boundary_checks = []
    for threshold in radii['thresholds']:
        radius_sq = int(threshold['radius_sq_integer'])
        result = {'coverage': threshold['coverage']}
        for name, inclusive in (('strict', False), ('inclusive', True)):
            stop = np.searchsorted(squares, radius_sq, side='right' if inclusive else 'left')
            total, labels, largest = _partition(count, a[:stop], b[:stop])
            full_a, full_b = [], []
            for ea, eb, weight in full_graph:
                if weight < radius_sq or (inclusive and weight == radius_sq):
                    full_a.append(ea)
                    full_b.append(eb)
            _, full_labels, full_largest = _partition(count, full_a, full_b)
            if not np.array_equal(full_labels, labels) or full_largest != largest:
                raise ValueError(f'Frozen skeleton fails full graph partition at {radius_sq} ({name})')
            if largest != threshold[f'{name}_largest_episode_ids']:
                raise ValueError(f'Frozen maximum component membership fails replay at {radius_sq} ({name})')
            if len(largest) != threshold[f'{name}_largest']:
                raise ValueError(f'Frozen maximum component size fails replay at {radius_sq} ({name})')
            result[name] = dict(components=total, largest=len(largest), full_episode_edges=len(full_a))
        target = threshold['target_episodes']
        if not (result['strict']['largest'] < target <= result['inclusive']['largest']):
            if radius_sq != 0 or target > result['inclusive']['largest']:
                raise ValueError(f'Frozen radius is not a minimum for coverage {threshold["coverage"]}')
        boundary_checks.append(result)
    return boundary_checks


def _small_exhaustive_checks(frame):
    rng = np.random.default_rng(20261123)
    # Every case compares exact inter-episode minima, including the selected raw
    # row pair at exact ties. Collinearity and coincident points need no perturbation.
    samples = [
        (np.array([[0, 0], [0, 0], [1, 0], [2, 0], [2, 0]], np.float32), [0, 0, 1, 2, 3], 0),
        (np.array([[-1, -1], [0, 0], [1, 1], [2, 0], [0, 0]], np.float32), [0, 1, 2, 3, 4], 1),
        (np.zeros((4, 2), dtype=np.float32), [0, 1, 2, 3], -6),
    ]
    rows = np.sort(rng.choice(frame['row'], size=128, replace=False))
    samples.append((frame['xy'][rows], frame['episode'][rows], 6))
    anchor = frame['xy'][frame['starts'][0]]
    near = np.flatnonzero(np.max(np.abs(frame['xy'] - anchor), axis=1) < 0.04)
    rows = np.sort(rng.choice(near, size=min(128, len(near)), replace=False))
    samples.append((frame['xy'][rows], frame['episode'][rows], -6))
    summary = []
    for xy, episode, grid_exponent in samples:
        episode = np.asarray(episode)
        ticks, exponent = _dyadic_coordinates(xy)
        shift = grid_exponent - exponent
        cap_sq = 1 << (2 * shift)
        i, j = np.triu_indices(len(xy), 1)
        expected = {}
        pair_count = 0
        for a, b in zip(i.tolist(), j.tolist()):
            ea, eb = int(episode[a]), int(episode[b])
            ds = sum((int(ticks[a, dim]) - int(ticks[b, dim]))**2 for dim in (0, 1))
            if ea == eb or ds > cap_sq:
                continue
            pair_count += 1
            expected[ea, eb] = min(expected.get((ea, eb), (ds, a, b)), (ds, a, b))
        measured, measured_count = _minimum_edges(_grid_pairs(ticks, shift), ticks, episode, cap_sq)
        if measured != expected or measured_count != pair_count:
            raise ValueError('Exact grid and raw frame-pair brute force disagree')
        summary.append(dict(rows=len(xy), frame_pairs=pair_count, episode_pairs=len(expected)))
    return summary


def prepare_geometry(root, dataset_path, *, expected_sha256=None, coverages=(90, 95, 100),
                     expected_episodes=5000, expected_rows=1005000, initial_grid_exponent=-6):
    root = Path(root)
    dataset_path = Path(dataset_path).resolve()
    dest = root/'geometry'
    if dest.is_dir():
        manifest = read(dest/'manifest.json')
        if (manifest['dataset']['path'] != str(dataset_path)
                or (expected_sha256 and manifest['dataset']['sha256'] != expected_sha256)):
            raise ValueError('Geometry was frozen against a different archive identity')
        for name, digest in manifest['files'].items():
            if sha(dest/name) != digest:
                raise ValueError(f'Frozen geometry file changed: {name}')
        return read(dest/'radii.json')
    if (tuple(coverages) != tuple(sorted(set(coverages)))
            or not all(type(p) is int and 0 < p <= 100 for p in coverages)):
        raise ValueError('Coverages must be increasing integer percentages')
    raw_sha = sha(dataset_path)
    if expected_sha256 and raw_sha != expected_sha256:
        raise ValueError(f'Raw archive SHA-256 mismatch: {dataset_path}')
    frame = _load_frames(dataset_path, expected_episodes, expected_rows)
    episode = frame['episode']
    ticks, exponent = _dyadic_coordinates(frame['xy'])
    probes = []
    grid_exponent = max(initial_grid_exponent, exponent)
    while True:
        shift = grid_exponent - exponent
        cap_sq = 1 << (2 * shift)
        exact, frame_pair_count = _minimum_edges(_grid_pairs(ticks, shift), ticks, episode, cap_sq)
        _, _, _, _, remaining = _forest(exact, frame, exponent, ())
        probes.append(dict(grid_exponent=grid_exponent, components=remaining,
                           frame_pairs=frame_pair_count, episode_pairs=len(exact)))
        if remaining == 1:
            break
        grid_exponent += 1
    # The grid accounts for all pairs at distance <= one cell width. Expand an
    # independent KD-tree query to twice that width, then apply the same integer
    # filter. Its strict numerical margin keeps threshold ties away from the
    # floating-point query boundary.
    tree = cKDTree(frame['xy'])
    candidates = tree.query_pairs(math.ldexp(1., grid_exponent+1), output_type='ndarray')
    audit_batches = ((block[:, 0], block[:, 1]) for block in np.array_split(candidates, len(candidates)//262144+1))
    audited, audit_count = _minimum_edges(audit_batches, ticks, episode, cap_sq)
    if exact != audited or audit_count != frame_pair_count:
        raise ValueError('Exact grid and expanded KD-tree disagree on whole-archive pairs')
    from impls.utils.ant_stitch_questions import crosses_wall, giant_wall_boxes

    walls = giant_wall_boxes()
    skeleton, curve, thresholds, levels, _ = _forest(exact, frame, exponent, coverages)
    for edge in skeleton:
        edge['crosses_wall'] = crosses_wall(frame['xy'][edge['row_a']], frame['xy'][edge['row_b']], walls)
    radii = dict(episodes=expected_episodes, frames=expected_rows, distance_sq_exponent=2 * exponent,
                 thresholds=thresholds, levels=levels)
    with tempfile.TemporaryDirectory(prefix='.geometry-', dir=root) as temp:
        folder = Path(temp)/'frozen'
        folder.mkdir()
        np.savez_compressed(folder/'frames.npz', **frame)
        write(folder/'radii.json', radii)
        write(folder/'skeleton.json', dict(distance_sq_exponent=2 * exponent, edges=skeleton))
        write(folder/'coverage.json', dict(episodes=expected_episodes, distance_sq_exponent=2 * exponent, points=curve))
        case_results = _small_exhaustive_checks(frame)
        replay = _audit_prefixes(folder, frame, audited, exponent)
        audit = dict(status='passed', exact_grid_probes=probes, independent_kdtree_candidate_pairs=len(candidates),
                     independent_kdtree_eligible_cross_episode_frame_pairs=audit_count,
                     independent_kdtree_shortest_episode_pairs=len(audited),
                     curve_points_replayed=len(curve), small_exhaustive=case_results, boundary_replay=replay,
                     terminal_witnesses=sum(edge['terminal_a'] or edge['terminal_b'] for edge in skeleton),
                     wall_witnesses=sum(edge['crosses_wall'] for edge in skeleton),
                     zero_witnesses=sum(edge['distance_sq_integer'] == '0' for edge in skeleton))
        write(folder/'audit.json', audit)
        lengths = Counter(map(int, frame['ends'] - frame['starts'] + 1))
        manifest = dict(dataset=dict(path=str(dataset_path), sha256=raw_sha,
                                     rows=expected_rows, episodes=expected_episodes,
                                     terminal_frames=int(frame['terminal'].sum()), rows_per_episode=lengths,
                                     coordinate_field='qpos[:, :2]', coordinate_dtype=str(frame['xy'].dtype)),
                        source_sha256=sha(__file__), versions=dict(numpy=np.__version__, scipy=scipy.__version__),
                        files={path.name: sha(path) for path in sorted(folder.iterdir())})
        write(folder/'manifest.json', manifest)
        os.rename(folder, dest)
    return radii
