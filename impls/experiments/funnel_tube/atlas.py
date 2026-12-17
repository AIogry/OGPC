"""Directed contact-band viability, action costs, and recurrent-core attachment."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from impls.graphs.port_graph import PortGraphQuery, prune_unused_mid_ports

from .extractor import local_targets


def certify_seams(graph, selected, operator, *, max_ratio):
    """Score each supported candidate once for the entire asymmetry sweep."""
    seams = graph.edges[graph.seam_mask]
    packed = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
    source = selected[packed[seams['source']]]
    entry = selected[packed[seams['target']]]
    spans = np.column_stack((graph.frame_offsets[:-1], graph.frame_offsets[1:]))
    look = local_targets(graph.arc, spans, operator.thresholds.horizon)
    goal = selected[look[packed[seams['target']]]]
    progress = np.full(len(seams), np.nan)
    kappa = np.zeros(len(seams))
    count = np.zeros(len(seams), np.int32)
    eligible = np.flatnonzero((seams['d_iqe'] <= graph.eps_seam)
                              & (seams['c_iqe'] <= max_ratio * graph.eps_seam))
    for lo in range(0, len(eligible), 2048):
        ids = eligible[lo:lo + 2048]
        progress[ids], _, count[ids], kappa[ids] = operator.score(
            source[ids], goal[ids], positive_top=True)
    return dict(source=source, entry=entry, goal=goal, A_progress=progress,
                kappa_pi=kappa, neighbor_count=count)


def seam_keep(graph, certificate, asym_ratio, k_viable):
    seams = graph.edges[graph.seam_mask]
    eps = graph.eps_seam
    symmetric = seams['c_iqe'] <= eps
    asymmetric = ((seams['c_iqe'] <= asym_ratio * eps)
                  & (certificate['kappa_pi'] >= k_viable)
                  & (certificate['A_progress'] > 0.))
    return (seams['d_iqe'] <= eps) & (symmetric | asymmetric)


def working_graph(raw, keep, certificate, lambda_act=0.):
    if not np.isfinite(lambda_act) or lambda_act < 0.:
        raise ValueError('lambda_act must be finite and nonnegative')
    graph = prune_unused_mid_ports(raw, keep)
    if not lambda_act:
        return graph
    # Pruning preserves lexicographic seam order under the monotone port remap.
    seams = graph.seam_mask
    edges = graph.edges.copy()
    penalty = -np.log(np.maximum(certificate['kappa_pi'][keep], 1e-3))
    edges['weight'][seams] = edges['d_iqe'][seams] + lambda_act * penalty
    return replace(graph, edges=edges)


@dataclass(frozen=True)
class RecurrentCore:
    giant_scc_mask: np.ndarray
    giant_fragment_mask: np.ndarray
    start_mask: np.ndarray
    goal_mask: np.ndarray
    components: int
    singleton_sccs: int
    dead_end_singletons: int

    @classmethod
    def from_query(cls, query):
        graph = query.graph
        edges = query.edges
        n = len(graph.ports)
        adjacency = csr_matrix((np.ones(len(edges), np.uint8),
                                (edges['source'], edges['target'])), shape=(n, n))
        count, labels = connected_components(adjacency, directed=True, connection='strong')
        sizes = np.bincount(labels)
        giant = labels == sizes.argmax()
        root = int(np.flatnonzero(giant)[0])

        def closure(matrix):
            mask = np.zeros(n, bool)
            mask[breadth_first_order(matrix, root, directed=True, return_predecessors=False)] = True
            return mask

        positions = np.arange(len(graph.arc))
        next_port = np.searchsorted(query.packed_ports, positions)
        previous_port = np.searchsorted(query.packed_ports, positions, side='right') - 1
        has_exit = np.zeros(n, bool)
        cross = labels[edges['source']] != labels[edges['target']]
        has_exit[edges['source'][cross]] = True
        fragments = np.zeros(len(graph.fragments), bool)
        fragments[graph.ports[giant, 0]] = True
        return cls(giant, fragments, closure(adjacency.T.tocsr())[next_port],
                   closure(adjacency)[previous_port], count, int((sizes == 1).sum()),
                   int(((sizes[labels] == 1) & ~has_exit).sum()))

    def prefer(self, frames, start):
        mask = self.start_mask if start else self.goal_mask
        guarded = frames[mask[frames]]
        return guarded if len(guarded) else frames


class AtlasQuery(PortGraphQuery):
    def __init__(self, graph, seam_mask=None, *, scc_guard=False):
        super().__init__(graph, seam_mask)
        self.core = RecurrentCore.from_query(self)
        self.scc_guard = scc_guard

    def _eligible(self, costs, mode, start):
        frames, fallback = super()._eligible(costs, mode, start)
        if self.scc_guard:
            frames = self.core.prefer(frames, start)
        return frames, fallback
