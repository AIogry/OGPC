import shutil
import sys
import tempfile
import unittest

import numpy as np

from impls.experiments.pre_test.evaluation import cell_labels, select_queries
from impls.experiments.pre_test.pileup import Kernels, auroc, intervals, profiles, score_chunk
from impls.experiments.pre_test.run import DEFAULT, configuration
from impls.graphs.trajectory_audit.geometry import Grid
from impls.metrics.iqe import symmetric_cost


class PileupTest(unittest.TestCase):
    def test_jaccard_windows_empty_union_and_edges(self):
        member = np.array([[0, 4], [4, 4], [0, 1], [4, 4], [4, 1], [4, 4]])
        support, score, empty = profiles(member, 1)
        np.testing.assert_array_equal(support[1], [1, 0, 2, 0, 1, 0])
        np.testing.assert_allclose(score[1], [np.nan, .5, 1., .5, 1., np.nan], equal_nan=True)
        np.testing.assert_array_equal(empty[1], [False, False, True, False, True, False])
        self.assertEqual(auroc([0., .5], [.5, 1.]), .875)
        self.assertEqual(auroc([1.], [1.]), .5)
        self.assertIsNone(auroc([], [1.]))

    def test_interval_gaps_and_segment_identity(self):
        member = np.full((9, 2), 4)
        member[[0, 2, 4, 7], 0] = 0
        member[[1, 3], 1] = 1
        by_level = list(intervals(member, 1))
        np.testing.assert_array_equal(by_level[0], [[0, 0, 4], [0, 7, 7]])
        np.testing.assert_array_equal(by_level[1], [[0, 0, 4], [0, 7, 7], [1, 1, 3]])

    def test_topology_and_reproducible_selection(self):
        grid = Grid([[1, 1, 0, 1, 1], [0, 0, 0, 0, 1], [1, 1, 1, 0, 0]])
        leads = [(1, 2), (1, 3), (1, 1), (0, 2), (0, 0), (9, 9)]
        labels, three = cell_labels(grid, [grid.center(c) for c in leads])
        np.testing.assert_array_equal(labels, [0, 1, 2, 3, 4, 4])
        np.testing.assert_array_equal(three, [1, 0, 0, 0, 0, 0])
        offsets = np.array([0, 2, 5, 9, 11])
        three = np.array([0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1], dtype=bool)
        picked, count = select_queries(offsets, three, 3, 2, 20261214)
        self.assertEqual(count, 2)
        self.assertEqual(set(picked), {1, 2})
        np.testing.assert_array_equal(picked, select_queries(offsets, three, 3, 2, 20261214)[0])
        self.assertEqual(configuration(DEFAULT)['queries'], 30)


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('g++'), 'Linux g++ kernel test')
class NativePileupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.kernel = Kernels(tmp.name)

    def test_full_reference_cost_and_two_forward_witnesses(self):
        rng = np.random.default_rng(7)
        features = rng.integers(-5, 5, size=(31, 2, 12)).astype(np.float32)
        alpha = np.array([.25, .875])
        eps = np.array([1., 2., 3., 4.])
        offsets = np.array([0, 1, 7, 12, 20, 31], dtype=np.int32)
        landmarks = features[[2, 5, 8, 9, 15, 19, 20, 21]]
        projection = np.empty((len(features), 16))
        self.kernel.project(features, landmarks, alpha, projection)
        chunk = score_chunk(features, projection, offsets, 3)
        query = features[7:12]
        bins, hits, evaluated = self.kernel.score(query, projection[7:12], chunk, 2, alpha, eps, 1e-10)
        expected = np.searchsorted(eps, symmetric_cost(query.astype(float), features, alpha))
        expected[:, 7:12] = 4
        np.testing.assert_array_equal(bins, expected)
        self.assertLess(evaluated, bins.size - query.shape[0] ** 2)
        actual = self.kernel.cotravel(bins, hits, offsets, 2)
        expected_members = np.full_like(actual, 4)
        for t in range(len(actual)):
            for y, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
                for a in range(lo, hi):
                    for nxt in range(a + 1, min(hi, a + 5)):
                        expected_members[t, y] = min(expected_members[t, y], max(bins[t, a], bins[t + 2, nxt]))
        np.testing.assert_array_equal(actual, expected_members)

    def test_cotravel_boundaries_and_equal_threshold(self):
        features = np.repeat(np.arange(7, dtype=np.float32)[:, None, None], 2, axis=1)
        alpha, eps = np.ones(2), np.array([1., 2., 3., 4.])
        projection = np.empty((7, 16))
        self.kernel.project(features, features[[0, 1, 2, 3, 4, 5, 6, 1]], alpha, projection)
        offsets = np.array([0, 3, 7], dtype=np.int32)
        chunk = score_chunk(features, projection, offsets, 3)
        bins, _, _ = self.kernel.score(features[:2], projection[:2], chunk, -1, alpha, eps, 1e-10)
        np.testing.assert_array_equal(bins[0], [0, 0, 1, 2, 3, 4, 4])
        bins = np.full((2, 12), 4, dtype=np.uint8)
        bins[0, [0, 3, 6, 9]] = 0
        bins[1, [2, 3, 6, 11]] = [1, 0, 0, 2]
        offsets = np.array([0, 3, 6, 9, 12], dtype=np.int32)
        hits = np.ones((2, 4), dtype=np.uint8)
        np.testing.assert_array_equal(self.kernel.cotravel(bins, hits, offsets, 1), [[1, 4, 4, 2]])

    def test_chords_against_official_grid_traversal(self):
        grid = Grid([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]], unit=4.)
        rng = np.random.default_rng(2)
        centers = np.array([grid.center(c) for c in np.ndindex(grid.cells.shape)], dtype=np.float32)
        target = np.concatenate((centers, centers + rng.uniform(-2, 2, size=centers.shape))).astype(np.float32)
        query = target[::2].copy()
        bins = rng.integers(0, 5, size=(len(query), len(target)), dtype=np.uint8)
        actual = self.kernel.chord_counts(bins, query, target,
                                          grid.cells_of(target).astype(np.int32, order='C'), grid)
        expected = np.zeros((4, 4), dtype=np.int64)
        for i, p in enumerate(query):
            for j, q in enumerate(target):
                if bins[i, j] < 4:
                    reason = grid.traverse(p, q)[1]
                    valid = grid.valid(grid.cell(p)) and grid.valid(grid.cell(q))
                    code = {None: 0, 'wall': 1, 'corner': 2}[reason] if valid else 3
                    expected[bins[i, j], code] += 1
        np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
