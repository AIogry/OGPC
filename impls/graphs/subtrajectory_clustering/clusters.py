"""Shared discrete Fréchet and cluster rules for both point-cost functions."""
from dataclasses import dataclass

import numpy as np

from impls.metrics import xy


@dataclass(frozen=True, order=True)
class Interval:
    episode: int
    first: int
    last: int


def longest_match(cost, threshold, arc):
    """Longest target interval matching all center frames, in path length.

    At each cell only the earliest reachable start is needed because target
    arclength is nondecreasing and future moves depend only on the cell.
    """
    rows, columns = cost.shape
    previous = [columns] * columns
    for row in range(rows):
        current = [columns] * columns
        for column in np.flatnonzero(cost[row] <= threshold):
            start = column if row == 0 else previous[column]
            if column:
                start = min(start, previous[column - 1], current[column - 1])
            current[column] = start
        previous = current
    matches = ((arc[end] - arc[start], end - start, -start, end)
               for end, start in enumerate(previous) if start < columns)
    best = max(matches, default=None)
    if best is None:
        return None
    return -best[2], best[3]


def maximal(clusters):
    """Canonicalize identical support and remove covered sets of intervals."""
    result = {}
    for members, center in sorted(clusters.items(), key=lambda item: (-len(item[0]), item[0])):
        own = {member.episode: member for member in members}
        covered = False
        for other in clusters:
            if other == members or len(other) < len(members):
                continue
            matches = sum(member.episode in own and member.first <= own[member.episode].first
                          and member.last >= own[member.episode].last for member in other)
            if matches == len(members):
                covered = True
                break
        if not covered:
            result[members] = center
    return result


def candidates(episodes, arclength, lengths, anchor_every, limit):
    result = []
    for episode, rows in episodes.items():
        arc = arclength[episode]
        for first in range(0, len(rows) - 1, anchor_every):
            for length in lengths:
                last = int(arc.searchsorted(arc[first] + length))
                if last < len(rows):
                    result.append((episode, first, last))
    if len(result) > limit:
        indices = np.linspace(0, len(result) - 1, limit, dtype=np.int64)
        result = [result[i] for i in indices]
    return result


def cluster(observations, episodes, cluster_config, score, thresholds):
    """Sweep registered rungs; member identities refer to original input rows."""
    arcs = {episode: np.r_[0., np.cumsum(xy.distance(observations[rows[1:]], observations[rows[:-1]]))]
            for episode, rows in episodes.items()}
    centers = candidates(episodes, arcs, cluster_config['lengths_m'], cluster_config['anchor_every'],
                         cluster_config['max_centers'])
    rungs = [{} for _ in thresholds]
    for episode, first, last in centers:
        rows = episodes[episode]
        center = Interval(episode, int(rows[first]), int(rows[last]))
        members = [[center] for _ in thresholds]
        for target, target_rows in episodes.items():
            if target == episode:
                continue
            cost = score(rows[first:last + 1], target_rows)
            if not np.isfinite(cost).all():
                raise ValueError('Nonfinite pair costs')
            # Even at the largest threshold each center frame needs a target match.
            if np.any(cost.min(axis=1) > thresholds[-1]):
                continue
            for index, epsilon in enumerate(thresholds):
                match = longest_match(cost, epsilon, arcs[target])
                if match is None:
                    continue
                start, end = match
                if arcs[target][end] - arcs[target][start] >= cluster_config['min_member_m']:
                    members[index].append(Interval(target, int(target_rows[start]), int(target_rows[end])))
        for rung, support in zip(rungs, members):
            if len(support) >= cluster_config['min_support']:
                rung.setdefault(tuple(sorted(support)), center)
    return centers, [maximal(rung) for rung in rungs]


def stable_clusters(rungs, thresholds):
    """Find unchanged runs on the threshold grid with a factor of at least two."""
    stable = []
    active = {}
    for index, rung in enumerate([*rungs, {}]):
        for members in active.keys() - rung.keys():
            start, center = active.pop(members)
            lower, upper = thresholds[start], thresholds[index - 1]
            if upper >= 2 * lower:
                stable.append((members, center, lower, upper))
        for members, center in rung.items():
            active.setdefault(members, (index, center))
    return sorted(stable)


def coverage(clusters, episodes):
    """Union length in original within-episode transitions, with its denominator."""
    covered = {episode: np.zeros(rows[-1] - rows[0], dtype=bool) for episode, rows in episodes.items()}
    for cluster_members in clusters:
        for member in cluster_members:
            first = episodes[member.episode][0]
            covered[member.episode][member.first - first:member.last - first] = True
    return sum(int(mask.sum()) for mask in covered.values()), sum(mask.size for mask in covered.values())
