import unittest

import numpy as np

from impls.graphs.subtrajectory_clustering.clusters import (
    Interval, cluster, coverage, longest_match, maximal, stable_clusters,
)
from impls.metrics import iqe, xy


def brute(cost, epsilon, arc):
    """Evaluate every possible fixed-endpoint target window independently."""
    matches = []
    for first in range(cost.shape[1]):
        for last in range(first, cost.shape[1]):
            window = cost[:, first:last + 1]
            reachable = np.zeros((cost.shape[0] + 1, window.shape[1] + 1), dtype=bool)
            reachable[0, 0] = True
            for i, j in np.ndindex(window.shape):
                reachable[i + 1, j + 1] = window[i, j] <= epsilon and (
                    reachable[i, j] or reachable[i, j + 1] or reachable[i + 1, j])
            if reachable[-1, -1]:
                matches.append((arc[last] - arc[first], last - first, -first, last))
    if matches:
        _, _, first, last = max(matches)
        return -first, last
    return None


class SubtrajectoryClusteringTest(unittest.TestCase):
    def test_symmetric_iqe_averages_heads_before_maximizing(self):
        features = np.array([[[3., 1.], [-2., 0.]], [[0., 0.], [0., 0.]]])
        alpha = np.array([.5, .5])
        cost = iqe.row_cost(np.arange(2), np.array([1, 0]), lambda rows: (features[rows], alpha))
        np.testing.assert_array_equal(cost([0, 1], [0, 1]), [[0., 1.25], [1.25, 0.]])

    def test_open_ends_match_exhaustive_reference(self):
        random = np.random.default_rng(12)
        for _ in range(150):
            cost = random.integers(0, 5, size=(5, 9))
            arc = np.r_[0, random.integers(0, 3, size=8).cumsum()]
            for epsilon in (0, 1, 2, 3, 4):
                self.assertEqual(longest_match(cost, epsilon, arc), brute(cost, epsilon, arc))

    def test_offset_supported_and_reverse_rejected(self):
        center = np.arange(3)
        target = np.arange(-1, 4)
        arc = np.arange(len(target))
        self.assertEqual(longest_match(np.abs(center[:, None] - target), 0, arc), (1, 3))
        self.assertIsNone(longest_match(np.abs(center[:, None] - target[::-1]), 0, arc))

    def test_containment_and_discontinuous_lifetime(self):
        short = (Interval(0, 2, 4), Interval(1, 11, 14))
        long = (Interval(0, 1, 4), Interval(1, 10, 19), Interval(2, 20, 23))
        self.assertEqual(maximal({short: short[0], long: long[0]}), {long: long[0]})
        self.assertEqual(stable_clusters([{short: short[0]}, {}, {short: short[0]}], [1, 2, 4]), [])
        self.assertEqual(stable_clusters([{short: short[0]}, {short: short[0]}, {long: long[0]}], [1, 2, 4]),
                         [(short, short[0], 1, 2)])

    def test_cost_provider_changes_clusters_with_same_candidates(self):
        states = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                           [-1, 0, 1], [0, 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1]])
        episodes = {0: np.arange(3), 1: np.arange(3, 8)}
        config = dict(lengths_m=[2], anchor_every=1, max_centers=10, min_member_m=.5, min_support=2)

        def score(dimensions):
            return lambda a, b: np.linalg.norm(states[a, None, :dimensions] - states[b, :dimensions], axis=-1)

        xy_centers, xy_rungs = cluster(states, episodes, config, xy.row_cost(states), [.1, .2])
        other_centers, other = cluster(states, episodes, config, score(3), [.1, .2])
        self.assertEqual(xy_centers, other_centers)
        stable = stable_clusters(xy_rungs, [.1, .2])
        self.assertEqual(stable[0][0], (Interval(0, 0, 2), Interval(1, 4, 6)))
        self.assertEqual(coverage([stable[0][0]], episodes), (4, 6))
        self.assertEqual(stable_clusters(other, [.1, .2]), [])
