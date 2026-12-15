import unittest

import numpy as np

from impls.experiments.metric_test.scoring import row_metrics
from impls.experiments.trajectory_audit.preprocess_audit import (
    ALL_LOW, BRIDGE, HEAD, HIGH, TAIL, Thresholds, active_spans, high_quality_spans, partition,
)
from impls.experiments.trajectory_audit.preprocess_run import (
    DEFAULT, bridge_cell_types, directional_distance, encode_block, posthoc, resolve,
)
from impls.graphs.trajectory_audit.geometry import Grid
from impls.metrics.xy import distance as xy_distance


RULES = Thresholds(d_stay=1.5, eta_stay=.5, tau_norm=.25, d_min=1.5, eta_min=.8)


def metric(points):
    points = np.asarray(points, dtype=float)

    def distance(source, target):
        return np.abs(points[source] - points[target])

    return distance


class PreprocessAuditTest(unittest.TestCase):
    def test_passing_windows_override_overlap_and_partition_every_step(self):
        points = [0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3, 4, 5, 6, 6, 6]
        distance = metric(points)
        arc = np.r_[0., np.cumsum(np.abs(np.diff(points)))]
        self.assertEqual(list(active_spans(len(points), distance, arc, 2, RULES)), [(3, 6), (11, 14)])
        self.assertEqual(partition(len(points), distance, 2, 1, RULES),
                         [(0, 3, HEAD), (3, 6, HIGH), (6, 11, BRIDGE), (11, 14, HIGH), (14, 16, TAIL)])

    def test_slack_split_keeps_shared_endpoint_and_low_stop_rule(self):
        points = np.array([[0., 0.], [1., 0.], [2., 0.], [2., 1.], [2., 2.]])
        distance = lambda a, b: xy_distance(points[a], points[b])
        rules = Thresholds(.2, .2, .25, .5, .6)
        self.assertEqual(partition(5, distance, 2, 1, rules), [(0, 2, HIGH), (2, 4, HIGH)])
        self.assertEqual(partition(5, distance, 2, 3, rules), [(0, 4, ALL_LOW)])

    def test_earliest_peak_can_make_a_child_shorter_than_the_split_gate(self):
        distance = metric([0, -3, 6, 1, 3])
        arc = np.array([0., 3., 12., 17., 19.])
        self.assertEqual(list(high_quality_spans([(0, 4)], distance, arc, 2, RULES)), [(0, 1)])

    def test_no_passing_window_or_no_qualified_span(self):
        for points in ([0], [0, 2], [0, 2, 0, 2, 0]):
            self.assertEqual(partition(len(points), metric(points), 2, 1, RULES),
                             [(0, len(points) - 1, ALL_LOW)])
        strict = Thresholds(1., .5, .25, 10., .8)
        self.assertEqual(partition(4, metric([0, 1, 2, 3]), 2, 1, strict), [(0, 3, ALL_LOW)])

    def test_scoring_matches_p0_directional_reduction_and_batch_shape(self):
        observations = np.arange(15, dtype=np.float32).reshape(5, 3)
        batches = []

        def encode(rows):
            batches.append(rows.copy())
            return np.stack((rows, rows * -2), axis=1), np.array([.2, .8])

        features, alpha = encode_block(observations, encode, 4)
        np.testing.assert_array_equal(np.concatenate(batches)[:5], observations)
        self.assertEqual([len(batch) for batch in batches], [4, 4])
        actual = directional_distance(features, alpha)
        expected = row_metrics(observations, np.arange(5), encode, 4)['iqe']
        for a, b in ((0, 4), (4, 0), (np.arange(4), 4), (0, np.arange(4))):
            np.testing.assert_allclose(actual(a, b), expected(a, b))
        self.assertNotEqual(actual(0, 4), actual(4, 0))

    def test_posthoc_midpoint_wall_frame_ownership_and_coverage(self):
        grid = Grid([[0, 0, 0], [0, 1, 1], [0, 1, 1]], unit=1., offset=(0., 0.))
        centers = np.array([grid.center(cell) for cell in [(0, 0), (0, 1), (0, 2), (1, 1), (8, 8)]])
        np.testing.assert_array_equal(bridge_cell_types(grid, centers), [0, 1, 2, 3, 3])
        coords = np.array([[2, 0], [1, 0], [0, 0], [0, 2], [0, 1], [1, 0], [0, .25], [0, .25]])
        spans = np.array([(0, 0, 1, HIGH), (0, 1, 3, BRIDGE), (0, 3, 5, HIGH), (1, 6, 7, ALL_LOW)])
        [(name, values, evidence)] = list(posthoc({'xy': spans}, coords, np.array([0, 6]), np.array([5, 7]),
                                                grid, np.deg2rad([0, 170, 0, -170, 0, 0, 0, 0]), .5))
        self.assertEqual(name, 'xy')
        self.assertEqual(values['categories']['high_quality']['transitions'], 3)
        self.assertEqual(values['categories']['high_quality']['frames'], 4)
        self.assertEqual(values['bridges']['midpoint_cells']['corner_or_junction'], 1)
        self.assertAlmostEqual(values['bridges']['net_yaw_deg']['p50'], 20.)
        self.assertEqual(values['high_quality']['wall_chords'], 1)
        self.assertEqual(values['coverage']['high_quality_unique_frames'], 5)
        self.assertEqual(values['coverage']['high_quality_cells'], 4)
        self.assertEqual(values['coverage']['full_cells'], 5)
        np.testing.assert_array_equal(evidence['high_chord_wall'], [False, True])

    def test_default_config_covers_all_train_episodes(self):
        config = resolve(DEFAULT)
        self.assertEqual(config['split'], 'train')
        self.assertEqual([body['episodes'] for body in config['bodies'].values()], [5000, 5000, 10000])
        self.assertEqual([body['window_steps'] for body in config['bodies'].values()], [20, 20, 80])


if __name__ == '__main__':
    unittest.main()
