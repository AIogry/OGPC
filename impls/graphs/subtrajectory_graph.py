"""Build a two-port graph from clusters of recorded subtrajectories."""
from dataclasses import asdict
import math

import numpy as np
from scipy.spatial import cKDTree

from impls.metrics import xy


def build_graph(observations, episodes, maximal_clusters, join_radius_m):
    """Keep one directed edge per cluster and propose tail-to-head joins.

    Episode rows and interval endpoints are inclusive indices into the original
    observation array. Candidate joins carry a distance and must be validated
    separately before a controller can use them.
    """
    observations = np.asarray(observations)
    if observations.ndim != 2 or observations.shape[1] < 2:
        raise ValueError('Expected an observation matrix with XY in its first two columns')
    if not math.isfinite(join_radius_m) or join_radius_m <= 0:
        raise ValueError('Expected a positive finite join radius in metres')

    bounds = {}
    for episode, rows in sorted(episodes.items()):
        rows = np.asarray(rows)
        if (rows.ndim != 1 or len(rows) < 2 or not np.issubdtype(rows.dtype, np.integer)
                or rows[0] < 0 or rows[-1] >= len(observations) or np.any(np.diff(rows) != 1)):
            raise ValueError(f'Episode {episode} must contain consecutive original rows')
        bounds[episode] = (int(rows[0]), int(rows[-1]))
    intervals = sorted(bounds.values())
    if any(left[1] >= right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError('Episode rows overlap')

    positions = np.asarray(observations[:, :2], dtype=np.float64)
    clusters, nodes, edges = [], [], []
    for cluster_id, (members, center) in enumerate(sorted(maximal_clusters.items())):
        if center not in members or len({member.episode for member in members}) != len(members):
            raise ValueError('A cluster needs its center and one interval per supporting episode')
        for member in members:
            if member.episode not in bounds:
                raise ValueError(f'Unknown episode in cluster: {member.episode}')
            first, last = bounds[member.episode]
            if not first <= member.first < member.last <= last:
                raise ValueError(f'Cluster interval leaves its recorded episode: {member}')

        head_id = len(nodes)
        tail_id = head_id + 1
        path = positions[center.first:center.last + 1]
        length_m = float(xy.distance(path[1:], path[:-1]).sum())
        if not math.isfinite(length_m) or length_m <= 0:
            raise ValueError(f'Nonpositive or nonfinite arc length for {center}')
        clusters.append(dict(id=cluster_id, center=asdict(center), members=[asdict(member) for member in members]))
        for node_id, role, row in ((head_id, 'head', center.first), (tail_id, 'tail', center.last)):
            state = observations[row]
            if not np.isfinite(state).all():
                raise ValueError(f'Nonfinite port observation at row {row}')
            nodes.append(dict(id=node_id, cluster_id=cluster_id, role=role, episode=center.episode,
                              row=row, xy=positions[row].tolist(), observation=state.tolist()))
        edges.append(dict(source=head_id, target=tail_id, kind='recorded_subtrajectory', weight_m=length_m,
                          interval=asdict(center), control_steps=center.last - center.first))

    if nodes:
        heads, tails = nodes[::2], nodes[1::2]
        nearby = cKDTree([node['xy'] for node in heads]).query_ball_point(
            [node['xy'] for node in tails], join_radius_m, return_sorted=True)
        for tail, head_indices in zip(tails, nearby):
            for head_index in head_indices:
                head = heads[head_index]
                if tail['cluster_id'] != head['cluster_id']:
                    distance_m = float(xy.distance(positions[tail['row']], positions[head['row']]))
                    edges.append(dict(source=tail['id'], target=head['id'], kind='candidate_join',
                                      weight_m=distance_m))

    return dict(schema_version=2, join_radius_m=join_radius_m, clusters=clusters, nodes=nodes, edges=edges)
