"""Exact directed contact bands and frame-level queries for frozen fragments."""
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from impls.graphs.port_graph import (
    EDGE_DTYPE, Fragment, PortGraph, PortGraphQuery, build_port_graphs,
    divergence_seam_mask, prune_unused_mid_ports,
)
from impls.graphs.port_graph_iqe import IQEPortMetric


def brute_bands(features, offsets, eps, alpha):
    for ai, (a, ae) in enumerate(zip(offsets[:-1], offsets[1:])):
        for bi, (b, be) in enumerate(zip(offsets[:-1], offsets[1:])):
            if ai == bi:
                continue
            delta = features[a:ae, None].astype(float) - features[None, b:be]
            pos, neg = np.maximum(delta, 0), np.maximum(-delta, 0)
            directed = (alpha * pos.max(-1) + (1 - alpha) * pos.mean(-1)).mean(-1)
            reverse = (alpha * neg.max(-1) + (1 - alpha) * neg.mean(-1)).mean(-1)
            symmetric = np.maximum(directed, reverse)
            for rung, radius in enumerate(eps):
                labels, count = label(directed <= radius, structure=np.ones((3, 3)))
                for band in range(1, count + 1):
                    d, c, r, col = min((directed[r, col], symmetric[r, col], r, col)
                                       for r, col in zip(*np.where(labels == band)))
                    yield (rung, ai, bi, r, col, d, c)


class SeamProbeTests(unittest.TestCase):
    def setUp(self):
        self.graph = PortGraph(
            (Fragment(10, 0, 0, 7, 10), Fragment(20, 1, 1, 11, 14)), 0.,
            np.array([0., 1., 4., 9., 0., 2., 3., 9.]), np.array([0, 4, 8]),
            np.array([(f, i) for f in range(2) for i in range(4)], dtype=np.int32),
            np.array([(a, b, w, w, np.nan if step else w, step, '' if step else 'mid->mid')
                      for a, b, w, step in (
                          (0, 1, 1, 1), (0, 4, 4, 0), (1, 2, 3, 1), (1, 5, 0, 0),
                          (2, 3, 5, 1), (2, 7, 0, 0), (3, 5, 0, 0), (4, 5, 2, 1),
                          (5, 6, 1, 1), (6, 7, 6, 1))], dtype=EDGE_DTYPE),
        )

    def test_penalty_changes_route_and_charges_only_seams(self):
        query = PortGraphQuery(self.graph)
        start, goal = np.full((2, 8), np.inf)
        start[0] = goal[7] = 0.
        free = query.query(start, goal)
        penalized = query.query(start, goal, seam_penalty=15.)
        self.assertEqual((free.cost, len(free.seam_edge_indices)), (4., 1))
        self.assertEqual(penalized.cost, free.cost + 15.)
        goal[3] = 0.
        self.assertEqual(query.query(start, goal, seam_penalty=15.).cost, 9.)
        self.assertEqual(query.query(start, goal, seam_penalty=15.).seam_edge_indices, ())
        with self.assertRaises(ValueError):
            query.query(start, goal, seam_penalty=-1.)

    def test_gate_tail_cutoff_bidirectionality_and_equality(self):
        class Metric:
            @staticmethod
            def paired(a, b):
                return np.maximum(a - b, 0), np.maximum(b - a, 0)

        # With H=1, 0->4 lands at 1 and 5 (equal to eps), and 1->5
        # at 2 and 6 (only the reverse distance exceeds eps).
        features = np.array([0., 1., 0., 0., 0., 5., 6., 0.])
        keep = divergence_seam_mask(self.graph, features, Metric(), 1, 4.)
        np.testing.assert_array_equal(keep, [False, True, True, True])
        before = np.array([True, True, True, False])
        keep = divergence_seam_mask(self.graph, features, Metric(), 1, 4., before)
        np.testing.assert_array_equal(keep, [False, True, True, False])
        np.testing.assert_array_equal(before, [True, True, True, False])

    def test_prune_rechains_exact_arcs_and_preserves_filtered_queries(self):
        keep = [False, True, False, False]
        pruned = prune_unused_mid_ports(self.graph, keep)
        np.testing.assert_array_equal(pruned.ports, [[0, 0], [0, 1], [0, 3], [1, 0], [1, 1], [1, 3]])
        np.testing.assert_array_equal(pruned.edges[~pruned.seam_mask]['weight'], [1., 8., 2., 7.])
        np.testing.assert_array_equal(pruned.edges[~pruned.seam_mask]['step_delta'], [1, 2, 1, 2])
        np.testing.assert_array_equal(pruned.edges[pruned.seam_mask]['target'], [4])
        before, after = PortGraphQuery(self.graph, keep), PortGraphQuery(pruned)
        for a in range(8):
            for b in range(8):
                start, goal = np.full((2, 8), np.inf)
                start[a] = goal[b] = 0.
                self.assertEqual(before.query(start, goal, seam_penalty=2.).cost,
                                 after.query(start, goal, seam_penalty=2.).cost)


@unittest.skipUnless(shutil.which('g++'), 'native IQE compiler is required')
class PortGraphTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.alpha = np.array([.5, .75])
        self.fragments = (Fragment(30, 2, 0, 7, 28), Fragment(11, 3, 1, 8, 27),
                          Fragment(19, 1, 0, 8, 8, True))
        self.offsets = np.array([0, 22, 42, 43])
        rng = np.random.default_rng(20261214)
        self.features = rng.integers(-12, 13, (43, 2, 4)).astype(np.float32)
        self.features[22] = self.features[1]
        self.thresholds = (1., 2., 4.)
        self.metric = IQEPortMetric(self.scratch.name, self.alpha, self.features[::5], workers=2)

    def test_native_equals_unpruned_ordered_oracle(self):
        expected = sorted(brute_bands(self.features, self.offsets, self.thresholds, self.alpha))
        actual = sorted(self.metric.pair_bands(self.features, self.offsets, self.thresholds))
        self.assertEqual(actual, expected)
        full_pairs = 22 * 20 + 22 + 20
        self.assertLess(self.metric.last_scan['exact_pairs'], full_pairs)
        self.assertEqual(self.metric.last_scan['unordered_fragment_pairs'], 3)

    def test_thresholds_split_merge_and_directional_tie_breaks(self):
        values = np.repeat(np.array([0, 6, 0, 4, -4, 0], np.float32)[:, None, None], 8, axis=1)
        features = values.reshape(6, 2, 4)
        offsets = np.array([0, 3, 6])
        eps = (0., 2., 6.)
        expected = sorted(brute_bands(features, offsets, eps, self.alpha))
        actual = sorted(self.metric.pair_bands(features, offsets, eps))
        self.assertEqual(actual, expected)
        self.assertNotEqual(sum(r == 0 for r, *_ in actual), sum(r == 2 for r, *_ in actual))

    def test_round_trip_preserves_identity_and_arcs(self):
        graphs = build_port_graphs(self.fragments, self.features, self.metric, self.thresholds,
                                   fragment_counts=(2, 3))
        for (count, eps), graph in graphs.items():
            path = Path(self.scratch.name) / 'graph.npz'
            graph.save(path)
            loaded = PortGraph.load(path)
            self.assertEqual(loaded.fragments, self.fragments[:count])
            self.assertEqual(loaded.eps_seam, eps)
            np.testing.assert_array_equal(loaded.ports, graph.ports)
            self.assertEqual(loaded.edges.tobytes(), graph.edges.tobytes())
            np.testing.assert_array_equal(loaded.arc, graph.arc)
            self.assertEqual(len(set(map(tuple, loaded.ports))), len(loaded.ports))
            seams = loaded.edges[loaded.seam_mask]
            self.assertTrue(np.all(loaded.ports[seams['source'], 0] != loaded.ports[seams['target'], 0]))
            self.assertTrue(np.all(seams['d_iqe'] <= eps))
            direct, _ = self.metric.paired(self.features[:-1], self.features[1:])
            for edge in loaded.edges[~loaded.seam_mask]:
                f, a = loaded.ports[edge['source']]
                _, b = loaded.ports[edge['target']]
                lo = self.offsets[f]
                self.assertEqual(edge['step_delta'], b - a)
                self.assertAlmostEqual(edge['weight'], sum(direct[lo+a:lo+b]))

    def test_queries_match_expanded_frame_graph(self):
        graph = build_port_graphs(self.fragments, self.features, self.metric, (2.,))[(3, 2.)]
        rng = np.random.default_rng(4)
        packed = graph.frame_offsets[graph.ports[:, 0]] + graph.ports[:, 1]
        rows = np.delete(np.arange(42), graph.frame_offsets[1:-1] - 1)
        frame_weights, _ = self.metric.paired(self.features[rows], self.features[rows+1])
        for filtered in (False, True):
            seam = graph.edges[graph.seam_mask]
            keep = seam['c_iqe'] <= graph.eps_seam if filtered else np.ones(len(seam), bool)
            seam = seam[keep]
            query = PortGraphQuery(graph, keep)
            for starts, goals in rng.integers(0, 8, (10, 2, 43)).astype(float):
                for mode in ('strict_mid', 'head_tail', 'fallback'):
                    start = np.flatnonzero(starts <= 2)
                    goal = np.flatnonzero(goals <= 2)
                    if mode == 'head_tail':
                        start = np.intersect1d(start, self.offsets[:-1])
                        goal = np.intersect1d(goal, self.offsets[1:] - 1)
                    if mode == 'fallback':
                        start = start if len(start) else [starts.argmin()]
                        goal = goal if len(goal) else [goals.argmin()]
                    adjacency = csr_matrix(
                        (np.r_[frame_weights, seam['weight'], starts[start], goals[goal]],
                         (np.r_[rows, packed[seam['source']], np.full(len(start), 43), goal],
                          np.r_[rows + 1, packed[seam['target']], start, np.full(len(goal), 44)])),
                        shape=(45, 45))
                    want = dijkstra(adjacency, indices=43)[44]
                    got = query.query(starts, goals, mode)
                    if np.isinf(want):
                        self.assertIsNone(got.cost)
                    else:
                        self.assertAlmostEqual(got.cost, want)
                        self.assertIn(got.start_frame[0], (30, 11, 19))
                        self.assertTrue(set(got.seam_edge_indices) <= set(got.edge_indices))

    def test_inactive_mid_direct_reverse_and_nearest(self):
        graph = build_port_graphs(self.fragments[:1], self.features[:22], self.metric, (2.,))[(1, 2.)]
        query = PortGraphQuery(graph)
        starts = np.full(22, 10.)
        goals = np.full(22, 10.)
        starts[5] = goals[7] = 1.
        path = query.query(starts, goals)
        self.assertAlmostEqual(path.cost, 2 + graph.arc[7] - graph.arc[5])
        self.assertEqual((path.start_frame, path.goal_frame, path.port_ids), ((30, 5), (30, 7), ()))
        self.assertIsNone(query.query(goals, starts).cost)
        self.assertIsNone(query.query(starts, goals, 'head_tail').cost)
        starts[5] = 3.
        fallback = query.query(starts, goals, 'fallback')
        self.assertAlmostEqual(fallback.cost, path.cost + 2)
        self.assertTrue(fallback.start_used_fallback)
        self.assertFalse(fallback.goal_used_fallback)
        np.testing.assert_allclose(self.metric.query_costs(self.features[5], self.features[:22]),
                                   self.metric.paired(np.repeat(self.features[5:6], 22, axis=0), self.features[:22]))


if __name__ == '__main__':
    unittest.main()
