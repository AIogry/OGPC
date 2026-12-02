from impls.utils.numeric import statistics
from impls.data.episodes import episode_layout
from impls.graphs.paths import canonical_paths, recover_path, read_route, map_observations
"""Data identities and deterministic route primitives for supervision decomposition.

No simulator, learned model, validation observation or evaluation outcome is used
to construct the empirical graph or supervised route labels.
"""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra






def compress_walk(node_sequence, first_index=0):
    sequence = np.asarray(node_sequence, np.int32)
    if not len(sequence):
        raise ValueError('Empty walk')
    at = np.r_[0, np.flatnonzero(np.diff(sequence)) + 1]
    # Each transition into a new bin has a concrete preceding raw action.
    return sequence[at], (first_index + at).astype(np.int64), (first_index + at[1:] - 1).astype(np.int64)


def erase_loops(nodes, occurrence_indices, edge_indices):
    """Chronological stack erasure, retaining actual incoming edge witnesses.

    A repeated node retains its old incoming edge, but updates its occurrence
    time; the next outgoing edge is witnessed at the later occurrence. Events
    store old/new raw indices and removed node count for physical-state audits.
    """
    stack = []; times = []; edges = []; positions = {}; events = []
    for i, node in enumerate(map(int, nodes)):
        when = int(occurrence_indices[i])
        if node in positions:
            at = positions[node]
            events.append((times[at], when, len(stack) - at - 1))
            for removed in stack[at+1:]:
                del positions[removed]
            del stack[at+1:]; del times[at+1:]; del edges[at:]
            times[at] = when
        else:
            if stack:
                edges.append(int(edge_indices[i-1]))
            positions[node] = len(stack); stack.append(node); times.append(when)
    return (np.asarray(stack, np.int32), np.asarray(times, np.int64),
            np.asarray(edges, np.int64), np.asarray(events, np.int64).reshape(-1, 3))




def original_arc_prefix(observations, terminals):
    increments = np.linalg.norm(np.diff(np.asarray(observations, np.float64), axis=0), axis=1)
    increments[np.asarray(terminals[:-1], bool)] = 0.
    return np.r_[0., np.cumsum(increments)]


def arc_target_indices(prefix, starts, goals, distance=4.):
    # Prefix is globally nondecreasing; clamp before any cross-episode target.
    out = np.searchsorted(prefix, prefix[starts] + distance, side='left')
    return np.minimum(out, goals).astype(np.int64)






def minimum_episode_switches(support_bits):
    """Exact interval DP in greedy form for fixed edge order.

    A segment is feasible iff its edge-source intersection is nonempty. Extending
    the first segment as far as possible cannot increase the optimum number of
    remaining segments (every suffix of a feasible segment remains feasible).
    The chosen segments and smallest supporting episode provide a witness.
    """
    if not support_bits:
        return 0, [], 0
    common = int(support_bits[0]); all_common = common; start = 0; segments = []
    if not common:
        raise ValueError('An edge lacks an episode witness')
    for i, bits in enumerate(support_bits[1:], 1):
        bits = int(bits)
        if not bits:
            raise ValueError('An edge lacks an episode witness')
        all_common &= bits
        shared = common & bits
        if shared:
            common = shared
        else:
            segments.append((start, i, (common & -common).bit_length() - 1))
            start = i; common = bits
    segments.append((start, len(support_bits), (common & -common).bit_length() - 1))
    return len(segments) - 1, segments, all_common.bit_count()




def label_statistics(states, goals, labels):
    delta = labels - states; norm = np.linalg.norm(delta, axis=1)
    return {'displacement_m': statistics(norm), 'distance_to_final_goal_m': statistics(np.linalg.norm(labels-goals, axis=1)),
            'euclidean_goal_progress_m': statistics(np.linalg.norm(states-goals, axis=1)-np.linalg.norm(labels-goals, axis=1)),
            'within_1m_of_current': int(np.sum(norm <= 1.)),
            'within_1m_of_final': int(np.sum(np.linalg.norm(labels-goals, axis=1) <= 1.))}


def grouped_consistency(states, goals, labels, width, minimum_size=3):
    key = np.floor(np.concatenate((states, goals), axis=1)/width).astype(np.int32)
    _, groups, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    eligible = count >= minimum_size; mask = eligible[groups]; n = len(count)
    sums = np.stack([np.bincount(groups, weights=labels[:, j], minlength=n) for j in range(2)], axis=1)
    sq = np.bincount(groups, weights=np.sum(labels.astype(np.float64)**2, axis=1), minlength=n)
    variance = np.maximum(0., sq/count-np.sum((sums/count[:, None])**2, axis=1))
    delta = labels-states; norms = np.linalg.norm(delta, axis=1); moving = norms > 1.
    direction = delta[moving]/norms[moving, None]; gid = groups[moving]
    moving_count = np.bincount(gid, minlength=n)
    vectors = np.stack([np.bincount(gid, weights=direction[:, j], minlength=n) for j in range(2)], axis=1)
    valid = eligible & (moving_count >= minimum_size)
    pair_cos = (np.sum(vectors[valid]**2, axis=1)-moving_count[valid])/(moving_count[valid]*(moving_count[valid]-1))
    return {'width_m': width, 'minimum_group_size': minimum_size, 'groups': n,
            'eligible_groups': int(eligible.sum()), 'covered_queries': int(mask.sum()), 'coverage': float(mask.mean()),
            'group_sizes': statistics(count[eligible]), 'position_variance_m2_by_group': statistics(variance[eligible]),
            'position_variance_m2_query_weighted_mean': float(np.sum(variance[eligible]*count[eligible])/count[eligible].sum()) if eligible.any() else None,
            'direction_groups': int(valid.sum()), 'direction_queries': int(moving_count[valid].sum()),
            'mean_pair_direction_cosine_by_group': statistics(pair_cos),
            'scope': 'Joint quantized start/goal groups; direction uses displacement>1m. Coarse within-group variance is not exact conditional entropy.'}
