import unittest

import numpy as np

from impls.experiments.funnel_tube.lyapunov import (PivotRadius, action_residual, auroc, decision,
                                                  empirical, lookahead, project, strict_wall_recall,
                                                  subsumption)
from impls.experiments.funnel_tube.humanoid_rollout_1024 import arrival_record
from impls.experiments.funnel_tube.phase0_probe import (EPS_SAFE, FUSE_FACTORS, audit_stats, episode_sample,
                                                      signed_rank_summary)
from impls.experiments.funnel_tube.topology import BUCKETS, GeometryLabels
from impls.graphs.trajectory_audit.geometry import Grid


class AsymmetricMetric:
    width = 1
    pivots = np.array([0., 4.])

    def query_costs(self, state, frames):
        delta = np.asarray(frames) - state
        return np.maximum(delta, -2 * delta), np.maximum(-delta, 2 * delta)


class LyapunovTest(unittest.TestCase):
    def test_lookahead_uses_directed_arc_and_censors_tail(self):
        arc = [0, 0, 1, 2.5, 2.5, 6]
        np.testing.assert_array_equal(lookahead(arc, 2), [3, 3, 5, 5, 5, -1])
        np.testing.assert_array_equal(lookahead(arc, 2, clamp=True), [3, 3, 5, 5, 5, 5])
        with self.assertRaises(ValueError):
            lookahead([0, 2, 1], 1)

    def test_action_residual_normalized_and_empirical_drift_sign(self):
        residual = action_residual([[2, 0], [4, 2]], [[0, 0], [0, 2]])
        np.testing.assert_array_equal(residual, [2., 8.])
        result = empirical(np.array([.5, -1.]), residual, 2.)
        weights = np.exp(-residual / 2)
        self.assertAlmostEqual(result.mean_K_pi, weights.mean())
        self.assertAlmostEqual(result.top_K_pi, weights.max())
        self.assertAlmostEqual(result.progress, weights @ [.5, -1.] / (weights.sum() + 1e-8))

    def test_duplicate_neighbors_leave_mean_alignment_invariant(self):
        progress, residual = np.array([.2, .5]), np.array([.1, .8])
        single = empirical(progress, residual, .8)
        duplicated = empirical(np.tile(progress, 4), np.tile(residual, 4), .8)
        self.assertAlmostEqual(duplicated.mean_K_pi, single.mean_K_pi)
        self.assertEqual(duplicated.top_K_pi, single.top_K_pi)
        self.assertEqual(duplicated.neighbors, 4 * single.neighbors)

    def test_empty_support_has_no_drift_or_acceptance(self):
        self.assertTrue(np.isnan(empirical([], [], 1).progress))
        score, accepted = decision([np.nan, .2, .3, .3, .3], [0, .5, .4, .5, .5],
                                   [0, 1, 1, 1, 0], .2, .5)
        np.testing.assert_array_equal(accepted, [False, False, False, True, False])
        self.assertEqual(score[0], -np.inf)
        self.assertEqual(score[3], 0.)
        self.assertEqual(score[4], -np.inf)

    def test_self_flow_rejects_reverse_and_boundary_without_changing_switch(self):
        target = 8.
        current = np.array([2., 2., 2.])
        following = np.array([3., 1., 2.25])
        self_prog = abs(target - current) - abs(target - following)
        switch = np.full(3, .8)
        switch_keep = np.ones(3, bool)
        score, keep = subsumption(switch, switch_keep, self_prog, .25)
        np.testing.assert_array_equal(keep, [True, False, False])
        np.testing.assert_array_equal(switch_keep, [True, True, True])
        self.assertGreater(score[0], score[1])
        self.assertEqual(score[2], 0.)

    def test_humanoid_epsilon_and_both_inclusive_fuses(self):
        self.assertEqual(EPS_SAFE, {'point': 4., 'ant': 8., 'humanoid': 12.})
        self.assertEqual(tuple(factor * EPS_SAFE['humanoid'] for factor in FUSE_FACTORS), (24., 30.))
        rows = [(BUCKETS[0], 0, 0, 0, 0, 24.), (BUCKETS[1], 0, 0, 0, 0, 30.)]
        result = audit_stats(rows, np.array([.8, .7]), np.ones(2, bool), EPS_SAFE['humanoid'])
        self.assertEqual(result[2.]['wall_false_accepted'], 0)
        self.assertEqual(result[2.]['parallel_accepted'], 1)
        self.assertEqual(result[2.5]['wall_false_accepted'], 1)

    def test_humanoid_rollout_parity_through_256_and_extension_through_1024(self):
        query = {'query': 1, 'anchor': 0, 'target': 5}
        errors = np.ones(1025)
        errors[256], errors[1024] = .5, .2
        trace = dict(query=1, errors=errors, stop='budget')
        old = dict(query, hits={'0.5': 256, '0.2': None})
        row = arrival_record(query, trace, old)
        for key in ('0.2', '0.5'):
            self.assertTrue(row[f'parity_{key}m_outcome'])
            self.assertTrue(row[f'parity_{key}m_first_step'])
        self.assertTrue(row['reached_0.5m_at_256'])
        self.assertFalse(row['reached_0.2m_at_256'])
        self.assertTrue(row['reached_0.2m_at_1024'])
        self.assertEqual(row['steps_0.2m'], 1024)
        old['hits'] = {'0.5': 255, '0.2': 256}
        row = arrival_record(query, trace, old)
        self.assertTrue(row['parity_0.5m_outcome'])
        self.assertFalse(row['parity_0.5m_first_step'])
        self.assertFalse(row['parity_0.2m_outcome'])

    def test_pivot_filter_matches_exact_inclusive_radius(self):
        metric = AsymmetricMetric()
        features = np.linspace(-9., 13., 89)
        rows = np.arange(len(features))[::2]
        pivot = np.array([np.column_stack(metric.query_costs(q, metric.pivots)).ravel()
                          for q in features[rows]])
        index = PivotRadius(metric, features, rows, pivot)
        for q in features[::7]:
            expected = rows[np.maximum(*metric.query_costs(q, features[rows])) <= 4.]
            actual, candidates = index.query(q, 4.)
            np.testing.assert_array_equal(actual, expected)
            self.assertGreaterEqual(candidates, len(expected))
        self.assertEqual(project(metric, 1., np.array([-1., 1.5, 3.])), (1, 1.))

    def test_zero_wall_threshold_uses_strict_inequality_and_fuse(self):
        p = np.array([True, True, True, False, False])
        w = ~p
        score = np.array([.9, .7, .8, .7, .95])
        fuse = np.array([True, True, False, True, False])
        self.assertEqual(strict_wall_recall(p, w, score, fuse), (1, 3, .7))
        self.assertEqual(strict_wall_recall(p, w, score, p), (3, 3, -np.inf))

    def test_auroc_ties_and_missing_labels(self):
        self.assertEqual(auroc([True, False, True, False], [1., 0., 0., 0.]), .75)
        self.assertIsNone(auroc([True, True], [1., 0.]))

    def test_signed_discrimination_uses_whole_regions(self):
        x = signed_rank_summary([1, 1, 1, 0], np.array([0, 0, 1, 1]))
        self.assertEqual((x['wins'], x['ties'], x['regions']), (3, 1, 2))
        self.assertEqual(x['region_p'], .25)

    def test_episode_partition_never_shares_episode(self):
        records = np.array([[0, 0, 45, 0], [0, 46, 50, 0], [1, 51, 95, 0],
                            [2, 96, 145, 0], [3, 146, 190, 0], [4, 191, 200, 0]])
        cal, audit, ref, eligible = episode_sample(records, np.random.default_rng(1), 1, 2)
        self.assertEqual(eligible, 4)
        self.assertTrue(np.all(cal.astype(int) + audit + ref == 1))
        self.assertTrue(any(np.array_equal(x[:1], x[1:2]) for x in (cal, audit, ref)))
        self.assertTrue(ref[-1])
        for x in (cal, audit, ref):
            self.assertEqual(x[0], x[1])

    def test_topology_classifier_uses_wall_and_exit_witnesses(self):
        grid = Grid([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 1, 0, 1, 1],
                     [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]])
        xy = np.array([[3, 0], [4, 0], [4, 1], [4, 2.3],
                       [4, 0], [5, 0], [6.2, 0],
                       [1.8, 0.7], [1.8, 1.8], [1.8, .5],
                       [1.8, 6.2], [1., 7.]])
        geometry = GeometryLabels(grid, xy, [(0, 4), (4, 7), (7, 10), (10, 12)])
        self.assertEqual(geometry.classify(1, 4, 3, 6), BUCKETS[3])
        self.assertIsNone(geometry.classify(1, 4, 2, 6))
        self.assertEqual(geometry.classify(8, 10, 9, 11), BUCKETS[1])

    def test_bulk_topology_proposals_keep_geometry_labels(self):
        grid = Grid([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 1, 0, 1, 1],
                     [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]])
        xy = np.array([[3, 0], [4, 0], [4, 1], [4, 2.3],
                       [4, 0], [5, 0], [6.2, 0],
                       [1.8, 0.7], [1.8, 1.8], [1.8, .5],
                       [1.8, 6.2], [1., 7.]])
        geometry = GeometryLabels(grid, xy, [(0, 4), (4, 7), (7, 10), (10, 12)])
        targets = {3.: np.array([3] * 4 + [6] * 3 + [9] * 3 + [11] * 2)}
        candidates = np.arange(len(xy))
        for q in candidates:
            expected = [geometry.classify(q, p, targets[3.][q], targets[3.][p]) for p in candidates]
            bulk = geometry.propose(q, candidates, targets, {3.: {0, 1, 2, 3}})[3.]
            self.assertEqual([BUCKETS[i] if i >= 0 else None for i in bulk], expected)


    def test_topology_statistics_keep_full_bucket_denominator(self):
        rows = [(BUCKETS[0], 0, 0, 0, 0, 3.), (BUCKETS[0], 0, 0, 0, 0, 99.),
                (BUCKETS[1], 0, 0, 0, 0, 1.), (BUCKETS[2], 0, 0, 0, 0, 1.),
                (BUCKETS[3], 0, 0, 0, 0, 1.)]
        results = audit_stats(rows, np.array([.9, .9, .8, .3, .4]), np.ones(5, bool), 4.)
        self.assertEqual(results[2.5]['parallel_recalled_zero_wall'], 1)
        self.assertEqual(results[2.5]['parallel_total'], 2)
        self.assertEqual(results[2.5]['wall_false_accepted'], 1)


if __name__ == '__main__':
    unittest.main()

