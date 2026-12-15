"""Directed recorded-path execution and replanning without geometric inputs."""
import unittest

import numpy as np

from impls.controllers.port_graph import PortGraphController, unfold_path
from impls.graphs.port_graph import EDGE_DTYPE, Fragment, PortGraph, PortPath


def observations(values):
    values = np.asarray(values)
    return np.column_stack((100 - values, values * 10, values, values + 1000)).astype(np.float32)


def embed(rows):
    value = rows[:, 2]
    return np.broadcast_to(np.stack((value, -value), axis=1)[:, None, :], (len(rows), 2, 2))


class Metric:
    width = 2
    pivots = embed(observations([0, 6, 12, 18]))

    @staticmethod
    def query_costs(state, frames):
        delta = state - frames
        return np.maximum(delta, 0).max(axis=-1).mean(axis=-1), np.maximum(-delta, 0).max(axis=-1).mean(axis=-1)


class PortGraphControllerTests(unittest.TestCase):
    def setUp(self):
        self.frames = observations([0, 3, 6, 9, 12, 15])
        self.graph = PortGraph((Fragment(41, 0, 0, 100, 105),), .75, np.arange(6) * 3.,
                               np.array([0, 6]), np.array([[0, 0], [0, 5]]),
                               np.array([(0, 1, 15., 15., np.nan, 5, '')], dtype=EDGE_DTYPE))
        self.calls = []

    def encode(self, batch):
        self.calls.append(batch.copy())
        return embed(batch), (1., 1.)

    def controller(self, frames=None, **settings):
        frames = self.frames if frames is None else frames
        settings = dict(beta=2., lookahead_iqe=4., replan_interval=25) | settings
        return PortGraphController(self.graph, Metric(), self.encode, frames, embed(frames), **settings)

    def command(self, controller, state, step, goal=15):
        return controller(observations([state]), observations([goal]), np.array([0]), np.array([step]))[0]

    def test_unfolds_partial_fragments_and_seam_then_appends_goal_arc(self):
        graph = PortGraph(
            (Fragment(41, 0, 0, 100, 104), Fragment(95, 1, 1, 200, 204)), 2.,
            np.array([0., 1., 2., 4., 8., 0., 3., 7., 12., 18.]),
            np.array([0, 5, 10]), np.array([[0, 2], [0, 4], [1, 1], [1, 3]]),
            np.array([(0, 1, 6, 2, np.nan, 2, ''), (1, 2, 1.5, 1.5, 2, 0, 'tail->mid'),
                      (2, 3, 9, 8, np.nan, 2, '')], dtype=EDGE_DTYPE))
        path = PortPath(100., (41, 1), (95, 4), (0, 1, 2, 3), (0, 1, 2), (1,), 1, 1, False, False)
        goals = np.zeros(10)
        goals[9] = 2.5
        rows, arc = unfold_path(graph, path, goals)
        np.testing.assert_array_equal(rows, [1, 2, 3, 4, 6, 7, 8, 9])
        np.testing.assert_allclose(arc, [0, 1, 3, 7, 8.5, 12.5, 17.5, 23.5, 26])
        direct = PortPath(4., (41, 2), (41, 3), (), (), (), 1, 1, False, False)
        rows, arc = unfold_path(graph, direct, goals)
        np.testing.assert_array_equal(rows, [2, 3])
        np.testing.assert_array_equal(arc, [0, 2, 2])

    def test_progress_is_monotonic_and_uses_arc_to_select_full_frame(self):
        controller = self.controller()
        np.testing.assert_array_equal(self.command(controller, 0, 0), self.frames[2])
        np.testing.assert_array_equal(self.command(controller, 3, 1), self.frames[3])
        np.testing.assert_array_equal(self.command(controller, 6, 2), self.frames[4])
        np.testing.assert_array_equal(self.command(controller, 6, 3), self.frames[4])

    def test_final_goal_handoff_for_remaining_arc_and_direct_distance(self):
        controller = self.controller(lookahead_iqe=6.)
        self.command(controller, 0, 0)
        self.command(controller, 6, 1)
        # Regression for duplicate final arc when the last recorded frame equals the goal embedding.
        goal = observations([15])
        goal[0, 3] = -999
        actual = controller(observations([8.5]), goal, np.array([0]), np.array([2]))
        np.testing.assert_array_equal(actual, goal)

        frames = observations([0, 10, 3])
        graph = PortGraph((Fragment(8, 0, 0, 1, 3),), .75, np.array([0., 10., 17.]),
                          np.array([0, 3]), np.array([[0, 0], [0, 2]]),
                          np.array([(0, 1, 17., 3., np.nan, 2, '')], dtype=EDGE_DTYPE))
        controller = PortGraphController(graph, Metric(), self.encode, frames, embed(frames),
                                         beta=2., lookahead_iqe=4., replan_interval=25)
        # Direct IQE is within reach while the recorded path makes a long detour.
        np.testing.assert_array_equal(self.command(controller, 0, 0, goal=3), observations([3])[0])

    def test_off_path_immediately_replans_with_nearest_fallback_and_tracks_periodic(self):
        controller = self.controller(replan_interval=3, attachment_pivots=4)
        self.command(controller, 0, 0)
        self.command(controller, 30, 1)
        self.command(controller, 15, 2)
        self.command(controller, 15, 3)
        diagnostics = controller.diagnostics(0)
        self.assertEqual(diagnostics, dict(replans=2, strict_plans=2, fallback_plans=1, failed_plans=0,
                                           off_path_replans=1, used_fallback=True, mean_subgoal_iqe=5.25))

    def test_distance_only_and_one_live_state_batch(self):
        goals = observations([15, 15])
        states = observations([0, 3])
        ids, steps = np.array([95, 21]), np.array([0, 0])
        first = self.controller()
        expected = first(states, goals, ids, steps)
        self.assertEqual(len(self.calls), 2)
        np.testing.assert_array_equal(self.calls[0], states)
        self.calls.clear()
        frames = self.frames.copy()
        for array in (states, goals, frames):
            array[:, :2] = -5e4 * array[:, :2]
        second = self.controller(frames)
        observed = second(states, goals, ids, steps)
        np.testing.assert_array_equal(observed[:, 2:], expected[:, 2:])
        np.testing.assert_array_equal(observed[:, :2], -5e4 * expected[:, :2])
        self.calls.clear()
        second(states[1:], goals[1:], ids[1:], np.array([1]))
        self.assertEqual(len(self.calls), 1)
        np.testing.assert_array_equal(self.calls[0], states[1:])

    def test_attachment_bounds_preserve_directional_strict_and_nearest_queries(self):
        class AsymmetricMetric(Metric):
            @staticmethod
            def query_costs(state, frames):
                values = frames[:, 0, 0] - state[0, 0]
                return np.maximum(values, 0) + 3 * np.maximum(-values, 0), +                    3 * np.maximum(values, 0) + np.maximum(-values, 0)

        controller = PortGraphController(self.graph, AsymmetricMetric(), self.encode,
                                         self.frames, embed(self.frames), beta=2., lookahead_iqe=4.,
                                         replan_interval=25, attachment_pivots=4)
        for value in (-10, 0, .75, 14.5, 21):
            feature = embed(observations([value]))[0]
            for direction, full in enumerate(controller.metric.query_costs(feature, controller.features)):
                reduced = controller._attachment_costs(feature, reverse=bool(direction))
                strict = full <= self.graph.eps_seam
                np.testing.assert_array_equal(strict, reduced <= self.graph.eps_seam)
                np.testing.assert_array_equal(full[strict], reduced[strict])
                if not strict.any():
                    self.assertEqual(full.argmin(), reduced.argmin())
                    self.assertEqual(full.min(), reduced.min())


if __name__ == '__main__':
    unittest.main()
