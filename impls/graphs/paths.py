"""Deterministic directed paths and first-crossing landmark readout."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

def map_observations(states, node_bins, width):
    bins = np.floor(np.asarray(states) / width).astype(np.int64)
    dictionary = np.asarray(node_bins, np.int64)
    lower = dictionary.min(0); span = dictionary.max(0) - lower + 1
    keys = (dictionary[:, 0] - lower[0]) * span[1] + dictionary[:, 1] - lower[1]
    if np.any(np.diff(keys) <= 0):
        raise ValueError('Node dictionary is not sorted and unique')
    query = (bins[:, 0] - lower[0]) * span[1] + bins[:, 1] - lower[1]
    ids = np.searchsorted(keys, query)
    in_bounds = np.all((bins >= lower) & (bins < lower + span), axis=1) & (ids < len(keys))
    good = np.flatnonzero(in_bounds)
    in_bounds[good] &= np.all(dictionary[ids[good]] == bins[good], axis=1)
    if not in_bounds.all():
        raise ValueError(f'{np.sum(~in_bounds)} observations have no recorded bin')
    return ids.astype(np.int32)


def read_route(state, goal, path, representatives, lookahead=4.):
    """Common endpoint handling and first-crossing readout for all node arms."""
    path = np.asarray(path, np.int32)
    if not len(path):
        raise ValueError('No route; fallback must be explicit at the caller')
    if path[0] == path[-1]:
        return np.asarray(goal).copy(), int(path[-1]), 0., 0
    current = np.asarray(state, np.float64); length = 0.
    for i, node in enumerate(path[1:], 1):
        vertex = representatives[node]
        length += float(np.linalg.norm(vertex - current)); current = vertex
        if node == path[-1]:
            return np.asarray(goal).copy(), int(node), length, i
        if length >= lookahead:
            return np.asarray(vertex).copy(), int(node), length, i
    raise ValueError('Route did not end at its goal')


def canonical_paths(n, edge_from, edge_to, edge_cost, goal_nodes, atol=1e-10, rtol=1e-12):
    """Frozen SciPy Dijkstra predecessor rule on sorted CSR, shared S4/G4.

    Reuse the original Round4 tie behavior so G4/GLEGACY do not additionally
    change how equal-cost routes are selected. Episode-local node IDs preserve
    the sorted order of global IDs. Tolerances are used by external parity checks.
    """
    reverse = csr_matrix((np.asarray(edge_cost, np.float64), (edge_to, edge_from)), shape=(n, n))
    reverse.sort_indices()
    distances, predecessors = dijkstra(reverse, directed=True, indices=goal_nodes, return_predecessors=True)
    distances = np.atleast_2d(distances)
    next_hop = np.where(np.atleast_2d(predecessors) >= 0, np.atleast_2d(predecessors), -1).astype(np.int32)
    for i, goal in enumerate(goal_nodes):
        next_hop[i,int(goal)] = int(goal)
    return distances, next_hop


def recover_path(next_hop, start, goal):
    current = int(start); goal = int(goal); result = [current]
    for _ in range(len(next_hop)):
        if current == goal:
            return np.asarray(result, np.int32)
        current = int(next_hop[current])
        if current < 0:
            return np.empty(0, np.int32)
        result.append(current)
    raise ValueError('Positive-cost route contains a cycle')
