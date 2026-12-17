import unittest

import numpy as np

from impls.experiments.funnel_tube.atlas import AtlasQuery, seam_keep, working_graph
from impls.experiments.funnel_tube.extractor import OperatorScores, Thresholds, continue_axis
from impls.experiments.funnel_tube.funnel_controller import FunnelController, tangent_filter
from impls.graphs.port_graph import EDGE_DTYPE, Fragment, PortGraph, PortGraphQuery


def singletons(n, edges, epsilon=2.):
    fragments = tuple(Fragment(i, i, i, i, i) for i in range(n))
    ports = np.column_stack((np.arange(n), np.zeros(n, np.int32))).astype(np.int32)
    rows = [(a, b, d, d, c, 0, 'head/tail->head/tail') for a, b, d, c in sorted(edges)]
    return PortGraph(fragments, epsilon, np.zeros(n), np.arange(n + 1), ports,
                     np.array(rows, dtype=EDGE_DTYPE))


class Metric:
    def query_costs(self, state, frames):
        distance = np.abs(frames[:, 0, 0] - state[0, 0])
        return distance, distance


class Phase3Tests(unittest.TestCase):
    def test_continuation_overlaps_without_bridges_and_stops_at_cuts(self):
        arc = np.arange(16.)
        cuts = np.array([3, 13])
        a = continue_axis(4, 7, (0, 16), cuts, arc, 3.)
        b = continue_axis(8, 12, (0, 16), cuts, arc, 3.)
        self.assertEqual(a, (3, 10))
        self.assertEqual(b, (5, 13))
        self.assertTrue(set(range(*a)).intersection(range(*b)))
        self.assertEqual(continue_axis(4, 7, (0, 16), cuts, arc, 0.), (4, 7))
        self.assertEqual(continue_axis(1, 3, (0, 16), cuts, arc, 1.5), (0, 3))

    def test_asymmetric_viability_and_positive_mode(self):
        graph = singletons(5, [(0, 1, 1., 2.), (0, 2, 1., 3.), (0, 3, 1., 5.),
                               (1, 2, 1., 3.), (1, 4, 1., 3.)])
        scores = dict(kappa_pi=np.array([0., .3, .9, .09, .9]),
                      A_progress=np.array([np.nan, .1, .3, .3, 0.]))
        np.testing.assert_array_equal(seam_keep(graph, scores, 2., .1),
                                      [True, True, False, False, False])
        np.testing.assert_array_equal(seam_keep(graph, scores, 1., 0.),
                                      [True, False, False, False, False])
        operator = OperatorScores(None, np.empty(5), Thresholds(2., 4., 3., 0., 1.),
                                  None, None, lambda source, goal: np.array([0., np.log(2.)]))
        operator.progress = lambda source, goal: np.array([-1., 3.])
        progress, _, _, kappa = operator.score(np.array([0]), np.array([4]),
                                                np.array([[0, 1]]), positive_top=True)
        self.assertGreater(progress[0], 0.)
        self.assertAlmostEqual(kappa[0], .5)

    def test_action_cost_changes_route_without_changing_arc(self):
        raw = singletons(4, [(0, 1, .5, 1.), (0, 2, .9, 1.), (1, 3, .5, 1.), (2, 3, .9, 1.)])
        keep = np.ones(4, bool)
        cert = dict(kappa_pi=np.array([.1, .9, .1, .9]))
        starts, goals = [0., np.inf, np.inf, np.inf], [np.inf, np.inf, np.inf, 0.]
        a = PortGraphQuery(working_graph(raw, keep, cert, 0.))
        b = PortGraphQuery(working_graph(raw, keep, cert, 2.))
        self.assertEqual(a.query(starts, goals).port_ids, (0, 1, 3))
        self.assertEqual(b.query(starts, goals).port_ids, (0, 2, 3))
        np.testing.assert_array_equal(b.graph.edges['d_iqe'], a.graph.edges['d_iqe'])

    def test_scc_guard_avoids_a_closer_singleton_sink(self):
        graph = singletons(3, [(0, 1, 1., 1.), (1, 0, 1., 1.)])
        query = AtlasQuery(graph, scc_guard=True)
        starts, goals = [1., np.inf, 0.], [1., np.inf, 0.]
        self.assertEqual(PortGraphQuery(graph).query(starts, goals).start_frame, (2, 0))
        self.assertEqual(query.query(starts, goals).start_frame, (0, 0))
        self.assertEqual(query.core.dead_end_singletons, 1)
        np.testing.assert_array_equal(query.core.giant_scc_mask, [True, True, False])
        self.assertEqual(query.query([np.inf, np.inf, 0.], [np.inf, np.inf, 0.]).start_frame, (2, 0))

    def test_tangent_guard_filters_reversal_at_actual_replan(self):
        features = np.array([[[0.]], [[8.]]])
        graph = singletons(2, [(0, 1, 1., 1.), (1, 0, 1., 1.)])
        previous, current = np.array([[0.]]), np.array([[3.]])
        np.testing.assert_array_equal(tangent_filter(Metric(), previous, current, features, 2.),
                                      [False, True])
        np.testing.assert_array_equal(tangent_filter(Metric(), previous, previous, features, 2.),
                                      [True, True])
        controller = FunnelController(graph, Metric(), None, features[:, 0], features,
                                      beta=0., lookahead_iqe=1., replan_interval=1,
                                      r_attach=6., offpath_mult=1.5)
        goal = features[1]
        for step, position in enumerate((0., 1., 2., 3.)):
            controller._command(np.array([[position]]), goal[0], 0, step, goal if step == 0 else None)
        self.assertEqual(controller.episodes[0].rows[0], 1)
        self.assertEqual(controller.diagnostics(0)['reverse_attachments'], 1)


if __name__ == '__main__':
    unittest.main()
