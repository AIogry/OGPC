"""Build-time flux completion and recurrent closure using recorded IQE trajectories."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from impls.graphs.port_graph import port_kind, prune_unused_mid_ports

from .atlas import certify_seams, seam_keep, working_graph
from .bridge_completion import build
from .extractor import continue_axis, failure_blocks, local_targets


ASYM_RATIO = 1.5
K_VIABLE = .10
STRETCH = 2.5
DETOUR_BUDGET = 40
BATCH_SIZE = 8
CLOSURE_SYMMETRIC_SLACK = .75


@dataclass(frozen=True)
class Components:
    labels: np.ndarray
    sizes: np.ndarray
    giant: int
    reach: np.ndarray
    singleton_sinks: int

    @classmethod
    def inspect(cls, graph):
        a, b = graph.edges['source'], graph.edges['target']
        n = len(graph.ports)
        adjacency = csr_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n))
        count, labels = connected_components(adjacency, directed=True, connection='strong')
        sizes = np.bincount(labels, minlength=count)
        source, target = labels[a], labels[b]
        cross = source != target
        dag = csr_matrix((np.ones(cross.sum(), bool), (source[cross], target[cross])), shape=(count, count))
        reach = np.zeros((count, count), bool)
        for component in range(count):
            reach[component, breadth_first_order(dag, component, return_predecessors=False)] = True
        return cls(labels, sizes, int(sizes.argmax()), reach,
                   int(((sizes == 1) & (np.diff(dag.indptr) == 0)).sum()))

    @property
    def mask(self):
        return self.labels == self.giant

    def summary(self):
        return dict(components=len(self.sizes), ports=int(self.sizes[self.giant]),
                    coverage=float(self.mask.mean()), dead_end_singletons=self.singleton_sinks)


def prune_to_core(graph, kappa, core):
    """Trim non-recurrent chart ends and retain the induced SCC with exact graph IDs."""
    active = np.flatnonzero(core.mask)
    keep_edge = core.mask[graph.edges['source']] & core.mask[graph.edges['target']]
    keep_seam = keep_edge[graph.seam_mask]
    edges = graph.edges[keep_edge].copy()
    remap = np.cumsum(core.mask, dtype=np.int32) - 1
    edges['source'] = remap[edges['source']]
    edges['target'] = remap[edges['target']]
    ports = graph.ports[active].copy()
    chart_ids, starts, lengths = np.unique(ports[:, 0], return_index=True, return_counts=True)
    ends = starts + lengths - 1
    first, last = ports[starts, 1], ports[ends, 1]
    fragments, selected = [], []
    for new, (old, lo, hi) in enumerate(zip(chart_ids, first, last, strict=True)):
        fragment = graph.fragments[old]
        fragments.append(replace(fragment, first=fragment.first + int(lo), last=fragment.first + int(hi)))
        selected.append(np.arange(graph.frame_offsets[old] + lo, graph.frame_offsets[old] + hi + 1))
        index = slice(starts[new], ends[new] + 1)
        ports[index, 0] = new
        ports[index, 1] -= lo
    offsets = np.r_[0, (last - first + 1).cumsum()].astype(np.int32)
    for e in edges[edges['step_delta'] != 0]:
        if ports[e['target'], 1] - ports[e['source'], 1] != e['step_delta']:
            raise RuntimeError('Non-contiguous recurrent chart interval')
    seams = edges['step_delta'] == 0
    for i in np.flatnonzero(seams):
        fa, a = ports[edges['source'][i]]
        fb, b = ports[edges['target'][i]]
        edges['seam_type'][i] = f'{port_kind(a, offsets[fa+1]-offsets[fa])}->{port_kind(b, offsets[fb+1]-offsets[fb])}'
    frame_ids = np.concatenate(selected)
    arc = graph.arc[frame_ids] - np.repeat(graph.arc[frame_ids[offsets[:-1]]], np.diff(offsets))
    result = replace(graph, fragments=tuple(fragments), arc=arc, frame_offsets=offsets, ports=ports, edges=edges)
    return result, np.asarray(kappa)[keep_seam], frame_ids, chart_ids


def springboard(graph, candidates):
    """Source previous port can reach u, while v can reach its next port."""
    f, g, u, v = candidates[:, 3:7].astype(np.int32).T
    packed = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
    a = np.searchsorted(packed, graph.frame_offsets[f] + u, side='right') - 1
    b = np.searchsorted(packed, graph.frame_offsets[g] + v)
    return a, b


def priorities(graph, core, candidates, *, detour):
    if not len(candidates):
        return np.empty(0, np.int64), np.empty(0)
    cost = candidates[:, 7:10].sum(axis=1)
    quality = candidates[:, 10]
    if detour:
        distance = candidates[:, 11]
        pool = np.flatnonzero(distance > STRETCH * np.maximum(cost, graph.eps_seam))
        distance = distance[pool]
        order = np.lexsort((pool, cost[pool], -quality[pool], -(distance - cost[pool])))
        return pool[order], distance[order]
    a, b = springboard(graph, candidates)
    source, target = core.labels[a], core.labels[b]
    pool = np.flatnonzero(~core.reach[source, target])
    pairs, reverse = np.unique(np.column_stack((source[pool], target[pool])), axis=0, return_inverse=True)
    gain = np.zeros((len(pairs), 3), np.int64)
    for i, (src, dst) in enumerate(pairs):
        if core.reach[dst, src]:
            merging = core.reach[dst] & core.reach[:, src]
            lengths = core.sizes[merging]
            gain[i] = (int(merging[core.giant]), lengths.sum() - lengths.max(), lengths.max())
        else:
            # A new one-way cut can enable a later return witness.
            gain[i, 2] = min(core.sizes[src], core.sizes[dst])
    giant, merged, larger = gain[reverse].T
    order = np.lexsort((pool, cost[pool], -quality[pool], -larger, -merged, -giant))
    return pool[order], np.full(len(order), np.inf)


def continuation(backbones, graph, core, spans, arc, cuts, horizon):
    """Advance stems that cannot reach the core and extend heads it cannot reach."""
    result = backbones.copy()
    labels = core.labels
    _, first, counts = np.unique(graph.ports[:, 0], return_index=True, return_counts=True)
    for chart, (segment, lo, hi, _) in enumerate(backbones):
        head = labels[first[chart]]
        tail = labels[first[chart] + counts[chart] - 1]
        if not core.reach[core.giant, head] or not core.reach[tail, core.giant]:
            left, right = continue_axis(lo, hi, spans[segment], cuts[segment], arc, 2 * horizon)
            if not core.reach[core.giant, head]:
                result[chart, 1] = left
            if not core.reach[tail, core.giant]:
                result[chart, 2] = right
    return result


def seam_identity(graph):
    fragment, local = graph.ports.T
    ids = np.asarray([f.fragment_id for f in graph.fragments])[fragment]
    rows = np.asarray([f.first for f in graph.fragments])[fragment] + local
    seams = graph.edges[graph.seam_mask]
    a, b = seams['source'], seams['target']
    return zip(ids[a], rows[a], ids[b], rows[b], strict=True)


def closure_contacts(initial, graph):
    """Require reciprocal endpoint evidence for near-threshold new symmetric contacts."""
    inherited = set(seam_identity(initial))
    established = np.fromiter((key in inherited for key in seam_identity(graph)), bool)
    seams = graph.edges[graph.seam_mask]
    a, b = seams['source'].astype(np.int64), seams['target'].astype(np.int64)
    n = len(graph.ports)
    reciprocal = np.isin(a * n + b, b * n + a)
    # Asymmetric candidates have already passed the separate directional viability test.
    return (established | reciprocal | (seams['c_iqe'] > graph.eps_seam)
            | (seams['c_iqe'] <= CLOSURE_SYMMETRIC_SLACK * graph.eps_seam))


class ErgodicAtlas:
    def __init__(self, spans, arc, rows, episodes, features, index, operator, extension):
        self.spans, self.arc, self.rows, self.episodes = spans, arc, rows, episodes
        self.features, self.index, self.operator = features, index, operator
        self.epsilon = operator.thresholds.epsilon
        self.horizon = operator.thresholds.horizon
        self.extension = extension * self.horizon
        self.contacts, self.projections = {}, {}
        self.pinned = []
        self.passed = np.zeros(len(arc), bool)
        goals = local_targets(arc, spans, self.horizon)
        for lo in range(0, len(index.rows), 4096):
            ix = index.rows[lo:lo + 4096]
            self.passed[ix] = operator.self_pass(ix, goals[ix])
        self.cuts = []
        for lo, hi in spans:
            blocks = failure_blocks(self.passed[lo:hi - 1], arc[lo:hi], self.horizon)
            cuts = np.unique(lo + blocks.ravel() + 1)
            self.cuts.append(cuts[cuts < hi])

    def rebuild(self, backbones):
        self.backbones = backbones
        endpoint_bands = [(0, f, g, a - backbones[f, 1], b - backbones[g, 1], d, c)
                          for f, g, a, b, d, c in self.pinned]
        raw, _, self.selected, self.scan = build(
            backbones, self.rows, self.episodes, self.features, self.index,
            self.epsilon, self.contacts, endpoint_bands)
        certificate = certify_seams(raw, self.selected, self.operator, max_ratio=ASYM_RATIO)
        keep = seam_keep(raw, certificate, ASYM_RATIO, K_VIABLE)
        self.graph = working_graph(raw, keep, certificate)
        self.kappa = certificate['kappa_pi'][keep]
        self.core = Components.inspect(self.graph)

    def fill(self, *, detour, log):
        admitted, summaries = [], []
        while not detour or len(admitted) < DETOUR_BUDGET:
            candidates = self.index.flux_spans(self.backbones, self.spans, self.arc, self.epsilon,
                                               STRETCH * self.horizon, self.passed, self.graph,
                                               self.projections, self.core, detour)
            ranks, distances = priorities(self.graph, self.core, candidates, detour=detour)
            occupied, batch = set(), []
            chart_windows = {tuple(row[:3]) for row in self.backbones}
            for rank, distance in zip(ranks, distances, strict=True):
                segment, a, b, f, g, u, v = map(int, candidates[rank, :7])
                if f in occupied or g in occupied:
                    continue
                lo, hi = continue_axis(a, b + 1, self.spans[segment], self.cuts[segment],
                                       self.arc, self.extension)
                if ((segment, lo, hi) in chart_windows or hi - lo < 3
                        or any(s == segment and lo < h and l < hi for s, l, h, _ in batch)):
                    continue
                occupied.update((f, g))
                chart = len(self.backbones) + len(batch)
                left = int(self.backbones[f, 1]) + u
                right = int(self.backbones[g, 1]) + v
                direct, reverse = self.index.metric.paired(self.features[[left, b]], self.features[[a, right]])
                self.pinned.extend([(f, chart, left, a, float(direct[0]), float(max(direct[0], reverse[0]))),
                                    (chart, g, b, right, float(direct[1]), float(max(direct[1], reverse[1])))])
                batch.append((segment, lo, hi, 3 if detour else 2))
                admitted.append(dict(chart=chart, seed=[a, b], span=segment, interval=[lo, hi],
                                     anchors=[f, g, u, v], quality=candidates[rank, 10],
                                     cost=candidates[rank, 7:10].sum(),
                                     prior_distance=float(distance) if np.isfinite(distance) else None))
                if len(batch) == BATCH_SIZE or (detour and len(admitted) == DETOUR_BUDGET):
                    break
            summaries.append(dict(witnesses=len(candidates), candidates=len(ranks), admitted=len(batch),
                                  **self.core.summary()))
            log(f'{"detour" if detour else "flux"}: {summaries[-1]}', flush=True)
            if not batch:
                break
            self.rebuild(np.concatenate((self.backbones, np.asarray(batch, np.int64))))
            for witness in admitted[-len(batch):]:
                witness['after'] = self.core.summary()
        return admitted, summaries

    def extend(self):
        extended = continuation(self.backbones, self.graph, self.core, self.spans,
                                self.arc, self.cuts, self.horizon)
        changed = np.flatnonzero((extended != self.backbones).any(axis=1))
        if not len(changed):
            return []
        changes = [dict(chart=int(i), before=self.backbones[i, 1:3], after=extended[i, 1:3]) for i in changed]
        # Keep previous band witnesses available even when the extended scan chooses a different representative.
        seams = self.graph.edges[self.graph.seam_mask]
        ports = self.graph.ports
        for seam in seams:
            f, a = ports[seam['source']]
            g, b = ports[seam['target']]
            self.pinned.append((f, g, self.backbones[f, 1] + a, self.backbones[g, 1] + b,
                                seam['d_iqe'], seam['c_iqe']))
        dirty = set(changed)
        self.contacts = {pair: bands for pair, bands in self.contacts.items() if dirty.isdisjoint(pair)}
        self.rebuild(extended)
        return changes

    def close(self):
        graph, kappa, frame_ids, charts = prune_to_core(self.graph, self.kappa, self.core)
        final = Components.inspect(graph)
        if not final.mask.all() or final.singleton_sinks:
            raise RuntimeError('Frozen graph failed sink-free recurrent closure')
        return graph, kappa, self.selected[frame_ids], charts, final.summary()

    def certify_closure(self, initial):
        keep = closure_contacts(initial, self.graph)
        rejected = int((~keep).sum())
        if rejected:
            self.graph = prune_unused_mid_ports(self.graph, keep)
            self.kappa = self.kappa[keep]
            self.core = Components.inspect(self.graph)
        return rejected


def action_weights(graph, kappa, weight):
    edges = graph.edges.copy()
    seams = graph.seam_mask
    alignment = np.nan_to_num(kappa, nan=0.)
    edges['weight'][seams] = edges['d_iqe'][seams] - weight * np.log(np.maximum(alignment, 1e-3))
    return replace(graph, edges=edges)
