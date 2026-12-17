"""Unit and native parity checks for Phase 1 funnel tubes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import shutil
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from impls.experiments.funnel_tube.bridge_completion import complete, frame_distances, prioritize
from impls.experiments.funnel_tube.extractor import (OperatorScores, Residuals, Thresholds,
                                                   failure_blocks, prep_rollback)
from impls.experiments.funnel_tube.metric_index import FunnelBandMetric, MetricIndex
from impls.experiments.funnel_tube.phase1_run import BODIES, seam_quality
from impls.graphs.port_graph import Fragment, PortGraph, build_port_graphs, prune_unused_mid_ports
from impls.graphs.port_graph_iqe import IQEPortMetric


class LineMetric:
    def paired(self, left, right):
        distance = np.abs(left - right).sum(axis=1)
        return distance, distance

    def pair_bands(self, _features, _offsets, _thresholds):
        yield 0, 0, 1, 1, 1, .1, .2
        yield 0, 1, 0, 2, 1, .1, 1.1


class LineIndex:
    def __init__(self, features):
        self.features = features[:, 0]

    @contextmanager
    def row_index(self, rows):
        yield rows

    def neighbors(self, rows, radius, budget, tube):
        assert budget == 1
        near = np.abs(self.features[rows, None] - self.features[tube]) <= radius
        return np.where(near.any(axis=1), tube[near.argmax(axis=1)], -1)[:, None]


class FunnelTubeTests(unittest.TestCase):
    def test_arc_breaks_ignore_five_frame_jitter_and_split_sustained_failure(self):
        passed = np.array([True, False, False, False, False, False, True, False, False, True])
        arc = np.array([0., 10., 11., 12., 13., 14., 15., 25., 29., 33., 43.])
        np.testing.assert_array_equal(failure_blocks(passed, arc, 8.), [[7, 9]])
        queue = Residuals(np.array([[0, len(arc)]]), arc, np.r_[passed, False],
                          np.zeros(len(arc), bool), LineMetric(), arc[:, None], Thresholds(2., 8., 4., .3))
        self.assertEqual(queue.pop(), (0, 0, 8))

    def test_long_backbones_then_only_short_bridges_outside_skeleton_radius(self):
        # The short residual [6, 8] is entirely inside the inclusive radius of the long backbone.
        features = np.array([0., 2., 4., 6., 6., 8., 14., 16., 17., 19., 21., 22.])[:, None]
        arc = np.array([0., 2., 4., 6., 0., 2., 0., 2., 3., 0., 2., 3.])
        spans = np.array([[0, 4], [4, 6], [6, 9], [9, 12]])
        covered = np.zeros(len(arc), bool)
        skeleton = covered.copy()
        queue = Residuals(spans, arc, np.ones(len(arc), bool), covered, LineMetric(), features,
                          Thresholds(2., 6., 2., .3))
        self.assertEqual(queue.pop(), (0, 0, 4))
        self.assertIsNone(queue.pop())
        covered[:4] = skeleton[:4] = True
        queue.start_bridges()
        self.assertEqual(queue.pop_bridge(LineIndex(features), skeleton), ((2, 6, 9), 6))
        covered[6:9] = skeleton[6:9] = True
        self.assertEqual(queue.pop_bridge(LineIndex(features), skeleton), ((3, 9, 12), 10))
        self.assertEqual(queue.pop_bridge(LineIndex(features), skeleton), (None, -1))

    def test_phase1c_body_parameters(self):
        self.assertEqual({body: values[:3] for body, values in BODIES.items()},
                         {'point': (4., 15., 10.), 'ant': (8., 20., 16.), 'humanoid': (12., 45., 18.)})

    def test_bridge_prioritizes_disconnection_and_strict_floored_stretch(self):
        picked, needed = prioritize(np.array([5., 4., 8., np.inf, 6.]), np.array([1., 1., 2., 3., 2.]),
                                    2., np.ones(5), np.array([0, 1, 2, 2, 4]))
        np.testing.assert_array_equal(picked, [3, 0, 4])
        self.assertEqual(needed, 4)

    @unittest.skipUnless(os.name == 'posix' and shutil.which(os.environ.get('CXX', 'g++')),
                         'native IQE compiler is available on LabServer')
    def test_b2_repairs_disconnected_t_junction_with_one_tight_bridge(self):
        # Two recorded arms, a turn, a longer record of the same turn, and a parallel corridor.
        points = np.array([(0, 0), (1, 0), (2, 0), (3, 1), (3, 2), (3, 3),
                           (2, 0), (3, 0), (3, 1),
                           (0, 0), (1, 0), (2, 0), (3, 0), (3, 1),
                           (0, .25), (1, .25), (2, .25)], np.float32)
        x, y = points.T
        features = np.repeat(4 * np.stack((x, -x, y, -y), axis=1)[:, None], 2, axis=1)
        spans = np.array([[0, 3], [3, 6], [6, 9], [9, 14], [14, 17]])
        base = np.c_[np.arange(2), spans[:2], np.zeros(2, int)]
        arc = np.concatenate([np.r_[0., np.abs(np.diff(points[a:b], axis=0)).sum(axis=1).cumsum()]
                              for a, b in spans])
        rows = np.arange(len(arc), dtype=np.int32)
        with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(max_workers=2) as executor:
            metric = IQEPortMetric(scratch, np.zeros(2), features[[0, 4, 7]])
            with MetricIndex(scratch, metric, features, np.setdiff1d(rows, spans[:, 1] - 1), executor, 2) as index:
                _, working, _, backbones, _, ledger = complete(
                    base, spans, arc, rows, np.arange(len(spans)), features, index, .75, 2.)
                anchors = np.array([[0, 1, 0, 2], [1, 0, 0, 2]])
                np.testing.assert_array_equal(frame_distances(working, anchors, port_distances=index.port_distances),
                                              frame_distances(working, anchors))
        np.testing.assert_array_equal(backbones, [[0, 0, 3, 0], [1, 3, 6, 0], [2, 6, 9, 2]])
        self.assertEqual(ledger['initial']['disconnected_pairs'], 1)
        self.assertEqual(ledger['remaining_needed_pairs'], 0)
        self.assertEqual(ledger['bridges'][0]['arc'], 2.)
        np.testing.assert_array_equal(frame_distances(working, np.array([[0, 1, 0, 2], [1, 0, 0, 2]])),
                                      [6., np.inf])

    def test_metric_prefilter_rejects_reverse_even_when_neighborhood_passes(self):
        features = np.array([[0.], [1.], [1.], [0.], [4.]])
        cache = np.array([[0], [0], [0], [0], [0]])
        observed = []

        def actor(source, goals):
            observed.extend(source.tolist())
            return np.zeros(len(source))

        operator = OperatorScores(LineMetric(), features, Thresholds(2., 3., 4., .3, 1., .1),
                                  None, cache, actor)
        picked, progress, flow, possible = operator.subsume(np.array([0, 2]), np.array([4, 4]))
        np.testing.assert_array_equal(picked, [0])
        np.testing.assert_allclose(progress, [1.])
        np.testing.assert_array_equal(flow, [1., -1.])
        self.assertEqual(possible, 1)
        self.assertEqual(observed, [0])

    def test_t_junction_rolls_back_turn_preparation_and_preserves_earliest_safe_entry(self):
        # Rows 0-3 approach the junction, 4-5 turn into the lateral arm.
        features = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.], [3., 1.], [3., 2.]])
        arc = np.r_[0., np.abs(np.diff(features, axis=0)).sum(axis=1).cumsum()]
        covered = np.array([True, True, True, True, False, False])
        members = covered.copy()
        safe = lambda rows: np.isin(rows, [1, 2])
        released, unsafe, events = prep_rollback(arc, covered, members, np.array([4]),
                                                np.zeros(6, np.int32), 3., safe)
        np.testing.assert_array_equal(released, [1, 2, 3])
        np.testing.assert_array_equal(covered, [True, False, False, False, False, False])
        self.assertEqual((unsafe, events), (1, 1))

    def test_graph_and_pruned_round_trip(self):
        fragments = (Fragment(0, 0, 0, 0, 2), Fragment(1, 1, 1, 3, 6))
        features = np.arange(7, dtype=float)[:, None]
        graph = build_port_graphs(fragments, features, LineMetric(), (1.,))[(2, 1.)]
        # The only symmetric seam has positive progress but fails the old mean-kernel gate.
        cache = np.array([[0, 2]] * len(features))
        operator = OperatorScores(LineMetric(), features, Thresholds(1., 3., 4., .3, 1., .9), None,
                                  cache, lambda source, _: np.where(source == 0, 0., np.log(4.)))
        seam = seam_quality(graph, np.arange(len(features)), operator)
        np.testing.assert_array_equal(seam['symmetric_keep'], [True, False])
        np.testing.assert_allclose(seam['A_progress'], [1., np.nan])
        np.testing.assert_allclose(seam['mean_K_pi'], [.625, np.nan])
        np.testing.assert_allclose(seam['top_K_pi'], [1., np.nan])
        pruned = prune_unused_mid_ports(graph, seam['symmetric_keep'])
        self.assertEqual((len(graph.ports), len(pruned.ports)), (7, 6))
        self.assertEqual(int(pruned.seam_mask.sum()), 1)
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            for name, original in (('graph.npz', graph), ('graph_pruned.npz', pruned)):
                path = Path(directory) / name
                original.save(path)
                result = PortGraph.load(path)
                self.assertEqual(result.fragments, original.fragments)
                for key in ('arc', 'frame_offsets', 'ports', 'train_rows'):
                    np.testing.assert_array_equal(getattr(result, key), getattr(original, key))
                for key in result.edges.dtype.names:
                    np.testing.assert_array_equal(result.edges[key], original.edges[key])

    @unittest.skipUnless(os.name == 'posix' and shutil.which(os.environ.get('CXX', 'g++')),
                         'native IQE compiler is available on LabServer')
    def test_native_projection_and_capped_neighbors_match_exhaustive_iqe(self):
        rng = np.random.default_rng(1234)
        features = rng.normal(size=(120, 2, 24)).astype(np.float32)
        features[51] = features[50]
        rows = np.arange(len(features) - 1, dtype=np.int32)
        covered = np.zeros(len(features), bool)
        covered[35:70:2] = True
        with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(max_workers=2) as executor:
            metric = IQEPortMetric(scratch, np.array([.2, .8]), features[::20], workers=2)
            with MetricIndex(scratch, metric, features, rows, executor, 2) as index:
                adjacency = csr_matrix((rng.random(480),
                                        (np.repeat(rows[:96], 5), rng.integers(96, size=480))), shape=(120, 120))
                entry, exit_ = rng.integers(120, size=(2, 800))
                np.testing.assert_array_equal(index.port_distances(adjacency, entry, exit_),
                                              dijkstra(adjacency)[entry, exit_])
                goal = rows[::-1]
                expected_drift = (metric.paired(features[rows], features[goal])[0]
                                  - metric.paired(features[rows + 1], features[goal])[0])
                np.testing.assert_array_equal(index.progress(rows, goal), expected_drift)
                offsets = np.array([0, 12, 18, 45, 69, 85, 109, 120], np.int32)
                original = list(metric.pair_bands(features, offsets, (0.5, 1.4)))
                accelerated = FunnelBandMetric(index, np.arange(len(features)))
                self.assertEqual(list(accelerated.pair_bands(features, offsets, (0.5, 1.4))), original)
                with index.tube(35, 70) as tube:
                    sources, projections, distances = index.project_uncovered(tube, covered, 2.)
                expected, projected, costs = [], [], []
                for row in rows[~covered[rows]]:
                    cost = np.maximum(*metric.query_costs(features[row], features[35:70]))
                    winner = int(cost.argmin())
                    if cost[winner] <= 2.:
                        expected.append(row)
                        projected.append(winner + 35)
                        costs.append(cost[winner])
                np.testing.assert_array_equal(sources, expected)
                np.testing.assert_array_equal(projections, projected)
                np.testing.assert_allclose(distances, costs)
                actual = index.neighbors(rows[::7], 2., 4)
                for row, neighbors in zip(rows[::7], actual, strict=True):
                    cost = np.maximum(*metric.query_costs(features[row], features[rows]))
                    keep = rows[cost <= 2.]
                    wanted = keep[np.lexsort((keep, cost[keep]))][:4]
                    np.testing.assert_array_equal(neighbors[neighbors >= 0], wanted)


if __name__ == '__main__':
    unittest.main()

