"""Focused tests for P0 eligibility and directed metric calculations."""
from pathlib import Path
import unittest

import numpy as np

from impls.experiments.metric_test.geometry import label, quaternion_yaw, sample_segments, yaw_change
from impls.experiments.metric_test.pairs import sample_pairs
from impls.experiments.metric_test.scoring import directional_heads
from impls.experiments.metric_test.statistics import auroc, distribution, ratio, segment_metrics, triangle_metrics
from impls.graphs.trajectory_audit.geometry import Grid, arc
from impls.metrics.xy import distance
from impls.runtime.artifacts import read


CONFIG = read(Path(__file__).resolve().parents[1] / 'configs/metric_test/giant_stitch_metric_test.json')


class MetricTest(unittest.TestCase):
    def test_yaw_wrap_sign_and_stationary_labels(self):
        yaw = np.deg2rad([179., -179., -100.]) / 2
        qs = np.column_stack((np.cos(yaw), np.zeros((3, 2)), np.sin(yaw)))
        angles = quaternion_yaw(qs * [[1], [-2], [1]])
        np.testing.assert_allclose(yaw_change(angles[0], angles[1:]), [2., 81.])
        jitter = np.tile([0.1, 0.], (21, 1))
        jitter[1::2, 0] = -.1
        rule = CONFIG['geometry']
        self.assertIsNotNone(label('dwell_jitter', jitter, arc(jitter), 2., None, [], rule))
        self.assertIsNone(label('dwell_jitter', jitter, arc(jitter), 81., None, [], rule))
        self.assertIsNotNone(label('in_place_reorient', jitter, arc(jitter), 81., None, [], rule))
        jitter[1, 1] = .25  # Two-axis diameter exceeds the threshold.
        self.assertIsNone(label('in_place_reorient', jitter, arc(jitter), 81., None, [], rule))

    def test_turn_requires_a_wall_and_non_revisiting_route(self):
        grid = Grid([[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1]])
        a, corner, b = np.array([0., 0.]), np.array([0., 4.]), np.array([4., 4.])
        path = np.r_[np.linspace(a, corner, 11)[:-1], np.linspace(corner, b, 11)]
        cells = [(1, 1), (2, 1), (2, 2)]
        crossing = grid.traverse(a + [0, -.1], b)[1]
        self.assertEqual(crossing, 'wall')
        path[0, 1] -= .1
        rule = CONFIG['geometry']
        self.assertIsNotNone(label('obstacle_turn', path, arc(path), None, crossing, cells, rule))
        self.assertIsNone(label('obstacle_turn', path, arc(path), None, None, cells, rule))
        self.assertIsNone(label('obstacle_turn', path, arc(path), None, crossing, cells + [cells[0]], rule))
        caps = dict(CONFIG, segment_spans_steps=[20])
        buckets, _ = sample_segments(path, np.array([0]), np.array([20]), None, grid, caps, 1,
                                     np.random.default_rng(1))
        self.assertEqual(len(buckets['obstacle_turn']), 1)

    def test_straight_and_backtrack_slack(self):
        path = np.column_stack(([0., 1., 2., 1., 0.], np.zeros(5)))
        rule = CONFIG['geometry']
        self.assertIsNotNone(label('straight', path[:3], arc(path[:3]), None, None, [], rule))
        evidence = label('backtrack', path, arc(path), None, None, [], rule)
        self.assertEqual(evidence['far_offset'], 2)
        result = segment_metrics(lambda a, b: distance(path[a], path[b]), 0, 4, [1, 2, 3, 5], 2)
        self.assertEqual(result['length_k3'], 2.)  # Stride 3 still includes the endpoint.
        self.assertEqual(result['length_k5'], 0.)
        self.assertEqual(result['max_slack'], 4.)
        self.assertEqual(result['max_slack_row'], 2)
        self.assertEqual(result['frame_error'], 0)

    def test_matched_pairs_require_open_endpoints_and_wall_interior(self):
        grid = Grid([[1, 1, 1, 1], [1, 0, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1]])
        xy = np.array([[1.7, 1.6], [2.5, 2.3], [1.7, 1.6 + np.hypot(.8, .7)], [2.4, 1.6]])
        matches = sample_pairs(xy, np.array([0]), np.array([3]), grid, CONFIG['pairs'], 1,
                               np.random.default_rng(4))
        self.assertEqual(len(matches), 1)
        m = matches[0]
        self.assertEqual(grid.traverse(xy[m['source']], xy[m['wall']])[1], 'wall')
        self.assertTrue(grid.clear(xy[m['source']], xy[m['open']]))
        self.assertLess(m['match_gap_xy_m'], .01)

    def test_ties_missing_and_directed_triangle(self):
        self.assertEqual(auroc([1, 2], [1, 1]), .75)
        self.assertIsNone(auroc([], [1]))
        self.assertIsNone(ratio(2., 0.))
        dist = distribution({'x': x} for x in [0., None, 10.])
        self.assertEqual(dist['x'], {'n': 2, 'quantiles': [1., 5., 9.]})
        matrix = np.array([[0., 1., 5.], [2., 0., 1.], [3., 2., 0.]])
        result, raw = triangle_metrics(lambda a, b: matrix[a, b], np.array([[0, 1, 2], [2, 1, 0]]))
        np.testing.assert_equal(raw[:, -1], [3., 0.])
        self.assertEqual(result['nonzero'], 1)
        self.assertEqual(result['quantiles'][0], 1.5)

    def test_iqe_scores_each_head_then_averages_without_symmetrizing(self):
        a = np.array([[3., 0.], [2., 1.]])
        b = np.array([[0., 1.], [0., 0.]])
        alpha = np.array([.5, .75])
        np.testing.assert_allclose(directional_heads(a, b, alpha), [2.25, 1.875])
        np.testing.assert_allclose(directional_heads(b, a, alpha), [.75, 0.])
