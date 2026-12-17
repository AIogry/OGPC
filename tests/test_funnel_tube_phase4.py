import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from impls.experiments.funnel_tube.ergodic_atlas import Components, ErgodicAtlas, closure_contacts
from impls.experiments.funnel_tube.extractor import Thresholds
from impls.experiments.funnel_tube.metric_index import MetricIndex
from impls.experiments.funnel_tube.phase3_forensics import funnel_replay
from impls.experiments.funnel_tube.phase4_cache import check_witnesses
from impls.graphs.port_graph import EDGE_DTYPE, Fragment, PortGraph, PortGraphQuery, PortPath, build_port_graphs
from impls.graphs.port_graph_iqe import IQEPortMetric


class ScalarMetric:
    def paired(self, a, b):
        d = np.abs(a[:, 0] - b[:, 0])
        return d, d

    def pair_bands(self, features, offsets, thresholds):
        for i, start in enumerate(offsets[:-1]):
            for j, stop in enumerate(offsets[1:]):
                if i == j:
                    continue
                a, b = features[start:offsets[i+1], 0], features[offsets[j]:stop, 0]
                dist = np.abs(a[:, None] - b[None, :])
                for x, y in np.argwhere(dist <= thresholds[0]):
                    yield 0, i, j, x, y, dist[x, y], dist[x, y]


class ScriptedIndex:
    metric = ScalarMetric()

    def __init__(self, rows, witnesses):
        self.rows = rows
        self.witnesses = np.array(witnesses).reshape(-1, 11)

    def flux_spans(self, *args):
        return self.witnesses


class Operator:
    thresholds = Thresholds(.1, 5., 5., 0.)

    def self_pass(self, rows, goals):
        return np.ones(len(rows), bool)

    def score(self, start, goal, **kw):
        return (np.ones(len(start)),) * 4


def make_graph(charts, rows, episodes, features, index, epsilon, cached_bands, endpoint_bands):
    fragments = [Fragment(i, s, s, lo, hi - 1) for i, (s, lo, hi, _) in enumerate(charts)]
    selected = np.concatenate([np.arange(lo, hi) for _, lo, hi, _ in charts])
    graph = build_port_graphs(fragments, features[selected], index.metric,
                              (epsilon,))[(len(charts), epsilon)]
    return graph, graph, selected, {}


def atlas_for(values, spans, candidates=()):
    observations = np.array(values, np.float64)[:, None]
    spans = np.array(spans)
    arc = np.zeros(len(values))
    valid = np.ones(len(values), bool)
    for a, b in spans:
        arc[a+1:b] = np.abs(np.diff(observations[a:b, 0])).cumsum()
        valid[b - 1] = False
    return ErgodicAtlas(spans, arc, np.arange(len(values)), np.arange(len(spans)), observations,
                        ScriptedIndex(np.flatnonzero(valid), candidates), Operator(), 1.)


@patch('impls.experiments.funnel_tube.ergodic_atlas.build', make_graph)
class ErgodicAtlasTests(unittest.TestCase):
    def test_flux_charts_merge_disconnected_components_with_full_continuations(self):
        atlas = atlas_for([0, 10, 0, 0, 2, 5, 8, 10, 10, 10, 10, 8, 5, 2, 0, 0],
                          [(0, 1), (1, 2), (2, 9), (9, 16)],
                          [(2, 3, 7, 0, 1, 0, 0, 10., 0., 0., 1.),
                           (3, 10, 14, 1, 0, 0, 0, 10., 0., 0., 1.)])
        atlas.rebuild(np.array([[0, 0, 1, 0], [1, 1, 2, 0]]))
        self.assertEqual(len(atlas.core.sizes), 2)
        self.assertFalse(atlas.core.reach[0, 1])
        self.assertFalse(atlas.core.reach[1, 0])
        additions, _ = atlas.fill(detour=False, log=lambda *args, **kwargs: None)
        self.assertEqual(len(additions), 2)
        self.assertEqual(len(atlas.core.sizes), 1)
        self.assertEqual(atlas.core.singleton_sinks, 0)
        for witness in additions:
            lo, hi = witness['interval']
            a, b = witness['seed']
            self.assertLess(lo, a)
            self.assertGreater(hi, b + 1)

    def test_sink_continuation_welds_tail_into_giant_component(self):
        atlas = atlas_for([0, 0, 0, 2, 3, 0], [(0, 1), (1, 2), (2, 6)])
        atlas.rebuild(np.array([[0, 0, 1, 0], [1, 1, 2, 0], [2, 2, 4, 0]]))
        self.assertEqual(atlas.core.singleton_sinks, 1)
        self.assertFalse(atlas.core.mask[-1])
        changed = atlas.extend()
        self.assertEqual([row['chart'] for row in changed], [2])
        np.testing.assert_array_equal(changed[0]['after'], [2, 6])
        self.assertTrue(atlas.core.mask.all())

    def test_pruning_remaps_partial_chart_and_roundtrips_port_graph(self):
        atlas = atlas_for([0, 0, 99, 99, 5, 0, 2], [(0, 1), (1, 2), (2, 4), (4, 7)])
        atlas.rebuild(np.array([[0, 0, 1, 0], [1, 1, 2, 0], [2, 2, 4, 0], [3, 4, 7, 0]]))
        self.assertGreater(atlas.core.singleton_sinks, 0)
        graph, kappa, frames, charts, stats = atlas.close()
        np.testing.assert_array_equal(charts, [0, 1, 3])
        np.testing.assert_array_equal(frames, [0, 1, 5])
        np.testing.assert_array_equal(graph.train_rows, frames)
        self.assertEqual(len(kappa), graph.seam_mask.sum())
        self.assertEqual(stats['coverage'], 1.)
        self.assertEqual(stats['dead_end_singletons'], 0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'graph.npz'
            graph.save(output)
            restored = PortGraph.load(output)
            np.testing.assert_array_equal(restored.edges, graph.edges)
            self.assertTrue(Components.inspect(restored).mask.all())
            plan = PortGraphQuery(restored).query([0., np.inf, np.inf], [np.inf, np.inf, 0.])
            self.assertIsNotNone(plan.cost)


class FluxIndexTests(unittest.TestCase):
    def test_final_charts_keep_inherited_reciprocal_and_directionally_certified_contacts(self):
        fragments = tuple(Fragment(i, i, i, i, i) for i in range(4))
        ports = np.column_stack((np.arange(4), np.zeros(4, np.int32)))
        edges = np.array([(a, b, .05, .05, cost, 0, 'head/tail->head/tail') for a, b, cost in
                          [(0, 1, .09), (0, 2, .09), (0, 3, .07),
                           (1, 2, .09), (1, 3, .12), (2, 1, .09)]],
                         dtype=EDGE_DTYPE)
        expanded = PortGraph(fragments, .1, np.zeros(4), np.arange(5), ports, edges)
        initial = replace(expanded, fragments=fragments[:2], arc=np.zeros(2), frame_offsets=np.arange(3),
                          ports=ports[:2], edges=edges[:1])
        np.testing.assert_array_equal(closure_contacts(initial, expanded), [True, False, True, True, True, True])

    def test_native_scan_filters_existing_routes_and_scores_only_large_finite_detours(self):
        features = np.repeat(np.array([10, 0, 10, 5, 0], np.float32)[:, None, None], 2, axis=1)
        spans = np.array([[0, 1], [1, 2], [2, 5]])
        backbones = np.array([[0, 0, 1, 0], [1, 1, 2, 0]])
        fragments = (Fragment(0, 0, 0, 0, 0), Fragment(1, 1, 1, 1, 1))
        empty = PortGraph(fragments, .1, np.zeros(2), np.arange(3), np.array([[0, 0], [1, 0]]),
                          np.empty(0, EDGE_DTYPE))
        slow = replace(empty, edges=np.array([(0, 1, 40., 40., 40., 0, 'head/tail->head/tail')],
                                             dtype=EDGE_DTYPE))
        arc = np.array([0., 0., 0., 5., 10.])
        passed = np.array([False, False, True, True, False])
        with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(max_workers=2) as executor:
            metric = IQEPortMetric(scratch, np.array([.5, .5]), features[:2])
            with MetricIndex(scratch, metric, features, np.array([2, 3]), executor, 2) as index:
                cache = {}

                def scan(graph, detour=False):
                    return index.flux_spans(backbones, spans, arc, .1, 12.5, passed, graph, cache,
                                            Components.inspect(graph), detour)

                disconnected = scan(empty)
                self.assertEqual(len(disconnected), 1)
                np.testing.assert_array_equal(disconnected[0, :7], [2, 2, 4, 0, 1, 0, 0])
                self.assertEqual(len(scan(empty, detour=True)), 0)
                self.assertEqual(len(scan(slow)), 0)
                np.testing.assert_array_equal(scan(slow, detour=True)[0, 7:], [10., 0., 0., 1., 40.])


class RolloutCacheTests(unittest.TestCase):
    def test_witness_repair_only_flags_excess_roundoff_and_never_changes_a_pivot(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / 'iqe_features.npy'
            np.save(path, np.zeros((3, 2, 2), dtype=np.float32))
            actual = np.zeros((2, 2, 2), dtype=np.float32)
            actual[0, 1, 1] = .00011
            actual[1, 0, 0] = .00009
            original, rows, values, detail = check_witnesses(path, np.array([1, 2]), np.array([0]), actual)
            np.testing.assert_array_equal(rows, [1])
            np.testing.assert_array_equal(values, actual[:1])
            np.testing.assert_array_equal(original, 0.)
            self.assertEqual(detail['roundoff_elements'], 1)
            with self.assertRaisesRegex(ValueError, 'locked training pivot'):
                check_witnesses(path, np.array([1, 2]), np.array([1]), actual)


class ReplayTests(unittest.TestCase):
    def test_funnel_attachment_annotation_uses_stable_fragment_ids(self):
        class Replay:
            def prepare(self):
                self.local = SimpleNamespace(attempts=[])

            def logged_query(self, starts, goals, **kwargs):
                route = PortPath(1., (9, 0), (3, 0), (), (), (), 1, 1, False, False)
                self.local.attempts.append((starts, goals, route))
                return route

        instrumented = funnel_replay(Replay)
        controller = instrumented.__new__(instrumented)
        graph = SimpleNamespace(fragments=(Fragment(3, 0, 0, 0, 0), Fragment(9, 1, 1, 1, 1)),
                                frame_offsets=np.arange(3))
        controller.query = SimpleNamespace(graph=graph)
        controller.epsilon = .5
        controller.prepare()
        route = controller.logged_query(np.array([.6, .1]), np.array([.6, .1]))
        self.assertFalse(route.start_used_fallback)
        self.assertTrue(route.goal_used_fallback)
        self.assertEqual(controller.local.attempts[-1][2], route)


if __name__ == '__main__':
    unittest.main()
