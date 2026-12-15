"""Recorded directed fragment graphs with independent frame-level query attachments."""
from dataclasses import dataclass, replace
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


PORT_KINDS = ('head', 'mid', 'tail', 'head/tail')
EDGE_DTYPE = np.dtype([('source', '<i4'), ('target', '<i4'), ('weight', '<f8'),
                       ('d_iqe', '<f8'), ('c_iqe', '<f8'), ('step_delta', '<i4'),
                       ('seam_type', 'U20')])


@dataclass(frozen=True)
class Fragment:
    """Inclusive source rows and immutable fragment identity."""

    fragment_id: int
    segment: int
    episode: int
    first: int
    last: int
    rare: bool = False

    @property
    def frames(self):
        return self.last - self.first + 1


@dataclass(frozen=True)
class PortGraph:
    fragments: tuple[Fragment, ...]
    eps_seam: float
    arc: np.ndarray
    frame_offsets: np.ndarray
    # Each port is (fragment index, local frame index); fragment_id lives in fragments.
    ports: np.ndarray
    edges: np.ndarray

    @property
    def seam_mask(self):
        return self.edges['step_delta'] == 0

    @property
    def train_rows(self):
        return np.concatenate([np.arange(f.first, f.last + 1) for f in self.fragments])

    def save(self, path):
        path = Path(path)
        table = [(f.fragment_id, f.segment, f.episode, f.first, f.last, f.rare) for f in self.fragments]
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            np.savez_compressed(pending, version=1, fragments=np.array(table, dtype=np.int64),
                                eps_seam=self.eps_seam, arc=self.arc, frame_offsets=self.frame_offsets,
                                ports=self.ports, edges=self.edges)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data['version'].item() != 1 or data['edges'].dtype != EDGE_DTYPE:
                raise ValueError('Unsupported port graph format')
            fragments = tuple(Fragment(*map(int, row[:5]), rare=bool(row[5])) for row in data['fragments'])
            return cls(fragments, data['eps_seam'].item(), data['arc'], data['frame_offsets'],
                       data['ports'], data['edges'])


def port_kind(frame, length):
    if length == 1:
        return PORT_KINDS[3]
    if frame == 0:
        return PORT_KINDS[0]
    return PORT_KINDS[2] if frame == length - 1 else PORT_KINDS[1]


def divergence_seam_mask(graph, features, metric, horizon, eps_cluster, seam_keep=None):
    """Gate existing seams using packed frame features and max bidirectional IQE."""
    seams = graph.edges[graph.seam_mask]
    keep = np.ones(len(seams), dtype=bool) if seam_keep is None else np.asarray(seam_keep, dtype=bool).copy()
    if (keep.shape != seams.shape or len(features) != len(graph.arc) or horizon < 0
            or not np.isfinite(eps_cluster) or eps_cluster < 0):
        raise ValueError('Invalid divergence inputs')
    ids = np.flatnonzero(keep)
    left, right = (graph.ports[seams[key][ids]] for key in ('source', 'target'))
    lengths = np.diff(graph.frame_offsets)
    interior = ((left[:, 1] + horizon < lengths[left[:, 0]])
                & (right[:, 1] + horizon < lengths[right[:, 0]]))
    ids, left, right = ids[interior], left[interior], right[interior]
    a = graph.frame_offsets[left[:, 0]] + left[:, 1] + horizon
    b = graph.frame_offsets[right[:, 0]] + right[:, 1] + horizon
    for lo in range(0, len(ids), 8192):
        span = slice(lo, lo + 8192)
        forward, reverse = metric.paired(features[a[span]], features[b[span]])
        keep[ids[span]] = np.maximum(forward, reverse) > eps_cluster
    return keep


def prune_unused_mid_ports(graph, seam_keep):
    """Keep seam endpoints and fragment boundaries, with exact forward arc weights."""
    is_seam = graph.seam_mask
    seam_keep = np.asarray(seam_keep, dtype=bool)
    if seam_keep.shape != (int(is_seam.sum()),):
        raise ValueError('Expected one filter value per seam')
    seams = graph.edges[is_seam][seam_keep]
    fragments, frames = graph.ports.T
    lengths = np.diff(graph.frame_offsets)
    active = (frames == 0) | (frames == lengths[fragments] - 1)
    active[seams['source']] = active[seams['target']] = True
    old_ids = np.flatnonzero(active)
    remap = np.cumsum(active) - 1
    ports = graph.ports[old_ids]
    packed = graph.frame_offsets[ports[:, 0]] + ports[:, 1]
    a = np.flatnonzero(ports[:-1, 0] == ports[1:, 0])
    b = a + 1
    internal = np.empty(len(a), dtype=EDGE_DTYPE)
    internal['source'], internal['target'] = a, b
    internal['weight'] = graph.arc[packed[b]] - graph.arc[packed[a]]
    internal['step_delta'] = packed[b] - packed[a]
    internal['c_iqe'], internal['seam_type'] = np.nan, ''
    # A new chord has no saved direct distance. Its recorded arc is exact.
    internal['d_iqe'] = np.nan
    unchanged = old_ids[b] == old_ids[a] + 1
    original = graph.edges[~is_seam]
    indices = np.searchsorted(original['source'], old_ids[a[unchanged]])
    internal['d_iqe'][unchanged] = original['d_iqe'][indices]
    for key in ('source', 'target'):
        seams[key] = remap[seams[key]]
    edges = np.concatenate((internal, seams))
    edges.sort(order=('source', 'target'))
    return replace(graph, ports=ports, edges=edges)


def build_port_graphs(fragments, features, metric, eps_seams, *, fragment_counts=None):
    """Build each threshold and fragment prefix from a shared exact band scan.

    The metric implements pair_bands(features, offsets, thresholds), yielding
    (rung, source_fragment, target_fragment, source_frame, target_frame, d, c),
    and paired(left, right), returning both directed distances for aligned rows.
    Features are in full fragment order and include repeated source rows.
    """
    fragments = tuple(fragments)
    eps_seams = tuple(map(float, eps_seams))
    if (not fragments or len({f.fragment_id for f in fragments}) != len(fragments)
            or any(f.frames < 1 for f in fragments)):
        raise ValueError('Expected unique, nonempty fragments')
    if (not eps_seams or eps_seams != tuple(sorted(set(eps_seams)))
            or any(not np.isfinite(eps) or eps < 0 for eps in eps_seams)):
        raise ValueError('Expected increasing finite seam thresholds')
    counts = (len(fragments),) if fragment_counts is None else tuple(fragment_counts)
    if not counts or any(not 0 < count <= len(fragments) for count in counts):
        raise ValueError('Invalid fragment prefix')
    lengths = np.array([f.frames for f in fragments], dtype=np.int32)
    offsets = np.r_[0, lengths.cumsum()].astype(np.int32)
    if len(features) != offsets[-1]:
        raise ValueError('Features must match complete fragment lengths')
    arc = np.zeros(len(features), dtype=np.float64)
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        increments, _ = metric.paired(features[lo:hi - 1], features[lo + 1:hi])
        np.cumsum(increments, out=arc[lo + 1:hi])
    seams = [[] for _ in eps_seams]
    for rung, source, target, entry, exit_, directed, symmetric in metric.pair_bands(features, offsets, eps_seams):
        seams[rung].append((source, target, entry, exit_, directed, symmetric))
    return {(count, eps): _assemble(fragments[:count], features, metric, eps, lengths[:count],
                                    offsets[:count + 1], arc[:offsets[count]], bands)
            for count in counts for eps, bands in zip(eps_seams, seams)}


def _assemble(fragments, features, metric, eps, lengths, offsets, arc, bands):
    active = [{0, int(length - 1)} for length in lengths]
    seams = []
    for source, target, entry, exit_, directed, symmetric in bands:
        if max(source, target) >= len(fragments):
            continue
        active[source].add(entry)
        active[target].add(exit_)
        seam_type = f'{port_kind(entry, lengths[source])}->{port_kind(exit_, lengths[target])}'
        seams.append(((source, entry), (target, exit_), directed, directed, symmetric, 0, seam_type))
    ports = np.array([(i, frame) for i, frames in enumerate(active) for frame in sorted(frames)], dtype=np.int32)
    nodes = {tuple(port): i for i, port in enumerate(ports)}
    adjacent = np.flatnonzero(ports[:-1, 0] == ports[1:, 0])
    packed = offsets[ports[:, 0]] + ports[:, 1]
    start, end = packed[adjacent], packed[adjacent + 1]
    direct = np.empty(len(start))
    for lo in range(0, len(start), 8192):
        hi = lo + 8192
        direct[lo:hi], _ = metric.paired(features[start[lo:hi]], features[end[lo:hi]])
    edges = np.empty(len(adjacent) + len(seams), dtype=EDGE_DTYPE)
    n = len(adjacent)
    edges[:n]['source'] = adjacent
    edges[:n]['target'] = adjacent + 1
    edges[:n]['weight'] = arc[end] - arc[start]
    edges[:n]['d_iqe'] = direct
    edges[:n]['c_iqe'] = np.nan
    edges[:n]['step_delta'] = end - start
    edges[:n]['seam_type'] = ''
    edges[n:] = [(nodes[source], nodes[target], *attributes) for source, target, *attributes in seams]
    edges.sort(order=('source', 'target'))
    return PortGraph(fragments, eps, arc.copy(), offsets.copy(), ports, edges)


@dataclass(frozen=True)
class PortPath:
    cost: float | None
    start_frame: tuple[int, int] | None
    goal_frame: tuple[int, int] | None
    port_ids: tuple[int, ...]
    edge_indices: tuple[int, ...]
    seam_edge_indices: tuple[int, ...]
    start_attachments: int
    goal_attachments: int
    start_used_fallback: bool
    goal_used_fallback: bool


class PortGraphQuery:
    """Dijkstra over ports plus query-local arcs, with reusable seam filtering."""

    def __init__(self, graph, seam_keep=None):
        self.graph = graph
        edges = graph.edges
        if seam_keep is None:
            self.edge_indices = np.arange(len(edges))
        else:
            seam_keep = np.asarray(seam_keep, dtype=bool)
            if seam_keep.shape != (int(graph.seam_mask.sum()),):
                raise ValueError('Expected one filter value per seam')
            keep = np.ones(len(edges), dtype=bool)
            keep[graph.seam_mask] = seam_keep
            self.edge_indices = np.flatnonzero(keep)
        self.edges = edges[self.edge_indices]
        self.seams = self.edges['step_delta'] == 0
        n = len(graph.ports)
        self.indptr = np.r_[0, np.bincount(self.edges['source'], minlength=n).cumsum()]
        self.packed_ports = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
        self.frame_fragment = np.repeat(np.arange(len(graph.fragments)), np.diff(graph.frame_offsets))

    def _eligible(self, costs, mode, start):
        graph = self.graph
        if mode == 'head_tail':
            frames = graph.frame_offsets[:-1] if start else graph.frame_offsets[1:] - 1
            return frames[costs[frames] <= graph.eps_seam], False
        frames = np.flatnonzero(costs <= graph.eps_seam)
        if mode == 'fallback' and not len(frames) and np.isfinite(costs).any():
            return np.array([costs.argmin()]), True
        return frames, False

    def _arcs(self, frames, costs, start):
        graph = self.graph
        ports = np.searchsorted(self.packed_ports, frames, side='left' if start else 'right')
        ports -= int(not start)
        arc = graph.arc[self.packed_ports[ports]] - graph.arc[frames]
        weights = costs[frames] + (arc if start else -arc)
        order = np.lexsort((frames, weights, ports))
        _, first = np.unique(ports[order], return_index=True)
        chosen = order[first]
        return ports[chosen], weights[chosen], frames[chosen]

    def _direct(self, start_frames, goal_frames, starts, goals):
        """Best forward-only travel within one fragment, including a zero-step stay."""
        arc = self.graph.arc
        i = 0
        best = (np.inf, -1, -1)
        entry = (np.inf, -1)
        previous = -1
        for end in goal_frames:
            fragment = self.frame_fragment[end]
            if fragment != previous:
                entry = (np.inf, -1)
                previous = fragment
            while i < len(start_frames) and start_frames[i] <= end:
                begin = start_frames[i]
                if self.frame_fragment[begin] == fragment:
                    entry = min(entry, (starts[begin] - arc[begin], begin))
                i += 1
            if entry[1] >= 0:
                begin = entry[1]
                best = min(best, (starts[begin] + (arc[end] - arc[begin]) + goals[end], begin, end))
        return best

    def query(self, start_costs, goal_costs, mode='strict_mid', seam_penalty: float = 0.0):
        """Costs are d(start, frame) and d(frame, goal) in full fragment order.

        'head_tail' attaches to heads on entry and tails on exit. 'fallback'
        uses strict mid attachments and replaces each empty side independently
        with its nearest frame. Infinity represents an unavailable attachment.
        The returned cost includes the nonnegative penalty per traversed seam.
        """
        starts, goals = np.asarray(start_costs), np.asarray(goal_costs)
        if (mode not in ('strict_mid', 'head_tail', 'fallback')
                or not np.isfinite(seam_penalty) or seam_penalty < 0
                or any(a.shape != self.graph.arc.shape or np.isnan(a).any() or (a < 0).any()
                       for a in (starts, goals))):
            raise ValueError('Invalid attachment mode or distances')
        a, fall_a = self._eligible(starts, mode, True)
        b, fall_b = self._eligible(goals, mode, False)
        counts = (len(a), len(b), fall_a, fall_b)
        if not len(a) or not len(b):
            return PortPath(None, None, None, (), (), (), *counts)
        source, start_weight, start_frame = self._arcs(a, starts, True)
        target, goal_weight, goal_frame = self._arcs(b, goals, False)
        direct, begin, end = self._direct(a, b, starts, goals)
        n = len(self.graph.ports)
        # Insert one virtual-goal arc into each qualifying CSR row. Append the
        # virtual start row, including the best same-fragment path if present.
        inserted = self.indptr[target + 1] + np.arange(len(target))
        keep = np.ones(len(self.edges) + len(target), dtype=bool)
        keep[inserted] = False
        columns, weights = np.empty(len(keep), np.int32), np.empty(len(keep), np.float64)
        columns[keep] = self.edges['target']
        weights[keep] = self.edges['weight'] + seam_penalty * self.seams
        columns[inserted], weights[inserted] = n + 1, goal_weight
        shift = np.searchsorted(target, np.arange(n + 1))
        if np.isfinite(direct):
            source = np.r_[source, n + 1]
            start_weight = np.r_[start_weight, direct]
        adjacency = csr_matrix((np.r_[weights, start_weight], np.r_[columns, source],
                                np.r_[self.indptr + shift, [len(weights) + len(source)] * 2]),
                               shape=(n + 2, n + 2))
        distance, predecessors = dijkstra(adjacency, directed=True, indices=n, return_predecessors=True)
        if not np.isfinite(distance[n + 1]):
            return PortPath(None, None, None, (), (), (), *counts)
        port_ids, edge_indices = [], []
        last = int(predecessors[n + 1])
        if last != n:
            current = last
            end = goal_frame[np.searchsorted(target, current)]
            while current != n:
                port_ids.append(current)
                previous = int(predecessors[current])
                if previous != n:
                    lo, hi = self.indptr[previous:previous + 2]
                    edge = lo + np.searchsorted(self.edges['target'][lo:hi], current)
                    edge_indices.append(int(self.edge_indices[edge]))
                current = previous
            begin = start_frame[np.searchsorted(source, port_ids[-1])]

        def location(row):
            fragment = self.frame_fragment[row]
            return self.graph.fragments[fragment].fragment_id, int(row - self.graph.frame_offsets[fragment])

        edge_indices.reverse()
        seam_edges = tuple(i for i in edge_indices if self.graph.edges['step_delta'][i] == 0)
        return PortPath(float(distance[n + 1]), location(begin), location(end), tuple(reversed(port_ids)),
                        tuple(edge_indices), seam_edges, *counts)
