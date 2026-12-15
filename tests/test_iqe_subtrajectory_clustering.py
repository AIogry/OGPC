from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from impls.experiments import subtrajectory_clustering as legacy
from impls.experiments.subtrajectory_clustering.native import DistanceIndex, Kernels
from impls.experiments.subtrajectory_clustering.pure_distance import (
    Clustering, Rules, Span, choose_medoid, cotravel_intervals, episode_support,
)
from impls.experiments.subtrajectory_clustering.run_iqe_clustering import DEFAULT, configuration, pool_mapping
from impls.metrics.iqe import symmetric_cost


def rules(**changes):
    return Rules(**(dict(eps=.01, lookahead=1, min_center_frames=2, min_center_net=.5, gap_bridge=1,
                         min_support=3, length_ratio_alpha=1.35, member_min_eta=.7,
                         soft_coverage_target=.95, max_clusters=600, medoid_candidates=32) | changes))


def brute_trimmed(cells):
    latest = np.full(cells.shape[1], -1, dtype=int)
    for end in range(cells.shape[1]):
        for start in range(end + 1):
            window = cells[:, start:end + 1]
            path = np.zeros((window.shape[0] + 1, window.shape[1] + 1), dtype=bool)
            path[0, 0] = True
            for r, c in np.ndindex(window.shape):
                path[r + 1, c + 1] = window[r, c] and (path[r, c] or path[r + 1, c] or path[r, c + 1])
            if path[-1, -1]:
                latest[end] = start
    return [(start, end) for end, start in enumerate(latest)
            if start >= 0 and (end == 0 or latest[end - 1] < 0)]


class ClusteringTest(unittest.TestCase):
    def test_legacy_exports_and_formal_config(self):
        for name in ('resolve', 'sweep', 'execute', 'main'):
            self.assertTrue(callable(getattr(legacy, name)))
        legacy.resolve(legacy.DEFAULT)
        self.assertTrue(all((legacy.ROOT / name).is_file() for name in legacy.SOURCES))
        config = configuration(DEFAULT)
        self.assertEqual(config['arms'], ['area_max', 'longest_first'])
        self.assertEqual([b['eps'] for b in config['bodies'].values()], [4., 8., 16.])

    def test_pool_members_share_the_same_physical_boundary_row(self):
        records = np.array([[0, 2, 4], [0, 4, 5], [2, 9, 10]], dtype=np.int32)
        rows, lo, hi = pool_mapping(records, np.array([0, 3, 5, 7]),
                                    np.array([0, 1, 2, 2, 3, 4, 5]), 6)
        np.testing.assert_array_equal(rows, [2, 3, 4, 5, 9, 10])
        np.testing.assert_array_equal(lo, [0, 2, 4])
        np.testing.assert_array_equal(hi, [2, 3, 5])

    def test_bridge_and_episode_support_do_not_stitch_distinct_target_segments(self):
        membership = np.array([[1, 0, 1, 0, 0], [0, 0, 0, 1, 1], [0, 1, 1, 1, 1]])
        intervals = cotravel_intervals(membership, 1)
        support = episode_support(intervals, np.array([0, 0, 1]), 5)
        self.assertEqual(support[1, 2], 2)
        self.assertEqual(support[1, 4], 1)
        self.assertEqual(support[0, 4], 0)

    def test_medoid_checks_even_members_outside_shortlist(self):
        spans = [Span(k, k, k, k) for k in range(4)]

        class Metric:
            def frechet(self, a, b, eps):
                return {(1, 2): .1, (1, 3): np.inf, (2, 3): .2}[tuple(sorted((a.episode, b.episode)))]

        with ThreadPoolExecutor(2) as executor:
            metric = Metric()
            metric.executor = executor
            first = choose_medoid(metric, spans[0], spans, [0., .3, .4, .5], rules(eps=1., medoid_candidates=1))
            self.assertEqual(first['center'], spans[0])
            second = choose_medoid(metric, spans[0], spans, [0., .3, .4, .5], rules(eps=1., medoid_candidates=2))
            self.assertEqual(second['center'], spans[2])
            self.assertEqual(second['members'], spans)
            self.assertAlmostEqual(second['center_radius'], .4)

    def test_soft_coverage_rescues_rare_span_and_reuses_covered_member(self):
        lengths = (8, 7, 6, 5, 4)
        offsets = np.r_[0, np.cumsum(lengths)]
        spans = [Span(k, k, int(a), int(b) - 1) for k, (a, b) in enumerate(zip(offsets, offsets[1:]))]

        class Metric:
            features = np.empty(offsets[-1])

            def net(self, a, b):
                return b - a

            def frechet(self, a, b, eps):
                return .5

        class Experiment(Clustering):
            def proposal(self, eligible, covered, arm):
                return eligible, 5, 0

            def members(self, center):
                groups = {0: (0,), 1: (1, 0, 4), 2: (2, 0, 3)}
                ids = groups[center.segment]
                return [spans[k] for k in ids], [0.] + [.5] * (len(ids) - 1), 0

        with ThreadPoolExecutor(2) as executor:
            metric = Metric()
            metric.executor = executor
            result = Experiment(metric, spans, rules(eps=1.)).run('area_max', lambda *args: None)
        self.assertEqual(result['stop'], 'soft_coverage_target')
        self.assertEqual(len(result['rejected']), 1)
        self.assertEqual(result['rare_spans'], [])
        self.assertTrue(result['covered'].all())
        self.assertTrue(all(spans[0] in group['members'] for group in result['clusters']))


@unittest.skipIf(os.name == 'nt', 'Linux native IQE kernel')
class NativeClusteringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.kernel = Kernels(Path(cls.scratch.name))

    def test_p4_latest_start_and_earliest_end_against_brute_force(self):
        rng = np.random.default_rng(84)
        for _ in range(80):
            cells = rng.integers(0, 2, size=(4, 8), dtype=np.uint8)
            result = self.kernel.trimmed(cells).tolist()
            self.assertEqual(result, [list(pair) for pair in brute_trimmed(cells)])

    def test_native_cotravel_p4_frechet_and_port_pruning(self):
        rows = np.array([3, 2, 1, 0, 3, 3, 2, 1, 0, 0, 0, 1, 2, 3], dtype=np.float32)
        features = np.repeat(rows[:, None, None], 2, axis=1)
        starts, stops, episodes = (np.array(x, dtype=np.int32) for x in ([0, 4, 10], [3, 9, 13], [0, 1, 2]))
        query = Span(0, 0, 0, 3)
        with ThreadPoolExecutor(2) as pool:
            index = DistanceIndex(self.kernel, pool, features, np.array([.5, .5]),
                                  [0, 1, 2, 3], starts, stops, episodes, chunk_frames=5)
            membership, _ = index.cotravel(query, 3, .01, 1)
            np.testing.assert_array_equal(membership, [[0, 0, 0], [1, 1, 1], [0, 0, 0]])
            matches, _ = index.trimmed_matches(query, rules(), 1e-6)
            self.assertEqual(matches, [(1, 5, 8)])
            value, path = index.frechet(query, Span(1, 1, 5, 8), .01, trace=True)
            self.assertEqual(value, 0.)
            np.testing.assert_array_equal(path, [[0, 5], [1, 6], [2, 7], [3, 8]])
            self.assertGreater(index.frechet(query, Span(2, 2, 10, 13), .01), .01)
            exact = symmetric_cost(features, features, index.alpha)
            pruned = index.port_costs(features, index.projection, features, index.projection, .01)
            np.testing.assert_array_equal(exact <= .01, pruned <= .01)
            cost = index.port_costs(features, index.projection, features, index.projection, np.inf)
            np.testing.assert_allclose(exact, cost)

    def test_arms_have_distinct_optimization_objectives(self):
        values = np.arange(8, -1, -1, dtype=np.float32)
        features = np.repeat(values[:, None, None], 2, axis=1)
        with ThreadPoolExecutor(2) as pool:
            index = DistanceIndex(self.kernel, pool, features, np.array([.5, .5]),
                                  [0, 3, 8], np.array([0], np.int32), np.array([8], np.int32),
                                  np.array([0], np.int32))
            support = np.zeros((9, 9), np.int32)
            support[0, 4], support[0, 8] = 9, 2
            uncovered = np.arange(10, dtype=np.int32)
            self.assertEqual(index.choose(0, support, uncovered, 0, 8, rules(), 'area_max'), (0, 4, 10))
            self.assertEqual(index.choose(0, support, uncovered, 0, 8, rules(), 'longest_first'), (0, 8, 3))
