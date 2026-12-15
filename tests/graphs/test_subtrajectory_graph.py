import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from impls.experiments.graph_construction import DEFAULT, resolve
from impls.graphs.subtrajectory_clustering.clusters import Interval
from impls.graphs.subtrajectory_graph import build_graph
from impls.runtime.artifacts import sha


ROOT = Path(__file__).resolve().parents[2]


class SubtrajectoryGraphTest(unittest.TestCase):
    def setUp(self):
        self.states = np.array([
            [0, 0, -1], [.5, .5, -2], [1, 0, -3],
            [0, 0, -4], [.5, .5, -5], [1, 0, -6],
            [1, 0, 1], [1.5, 0, 2], [2, 0, 3],
            [1, 0, 4], [1.5, 0, 5], [2, 0, 6],
        ], dtype=np.float32)
        self.episodes = {episode: np.arange(episode * 3, episode * 3 + 3) for episode in range(4)}
        self.a = (Interval(0, 0, 2), Interval(1, 3, 5))
        self.b = (Interval(2, 6, 8), Interval(3, 9, 11))
        self.maximal_clusters = {self.a: self.a[0], self.b: self.b[0]}

    def test_recorded_arc_and_directed_join_preserve_distinct_full_observations(self):
        graph = build_graph(self.states, self.episodes, self.maximal_clusters, .5)
        head_a, tail_a, head_b, tail_b = graph['nodes']
        self.assertEqual([node['row'] for node in graph['nodes']], [0, 2, 6, 8])
        self.assertEqual(tail_a['xy'], head_b['xy'])
        self.assertNotEqual(tail_a['observation'], head_b['observation'])
        self.assertNotEqual(tail_a['id'], head_b['id'])
        edge_a, edge_b, join = graph['edges']
        self.assertEqual((edge_a['source'], edge_a['target']), (head_a['id'], tail_a['id']))
        self.assertEqual((edge_b['source'], edge_b['target']), (head_b['id'], tail_b['id']))
        self.assertEqual(edge_a['interval'], {'episode': 0, 'first': 0, 'last': 2})
        self.assertEqual(edge_a['control_steps'], 2)
        self.assertAlmostEqual(edge_a['weight_m'], np.sqrt(2))
        self.assertEqual(join, dict(source=tail_a['id'], target=head_b['id'], kind='candidate_join', weight_m=0.))

    def test_join_includes_radius_boundary(self):
        self.states[6:, 0] += .5
        inside = build_graph(self.states, self.episodes, self.maximal_clusters, .5)
        outside = build_graph(self.states, self.episodes, self.maximal_clusters, .49)
        self.assertEqual(inside['edges'][-1]['weight_m'], .5)
        self.assertEqual(len(outside['edges']), 2)

    def test_interval_cannot_cross_an_episode_or_skip_original_frames(self):
        crossing = (Interval(0, 0, 3), self.a[1])
        with self.assertRaisesRegex(ValueError, 'leaves its recorded episode'):
            build_graph(self.states, self.episodes, {crossing: crossing[0]}, .5)
        with self.assertRaisesRegex(ValueError, 'consecutive original rows'):
            build_graph(self.states, {0: np.array([0, 2])}, {}, .5)

    def test_entry_builds_from_single_threshold_training_clusters(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            dataset = data / 'pointmaze-giant-stitch-v0.npz'
            terminals = np.tile([0, 0, 1], 4)
            np.savez(dataset, observations=self.states[:, :2], terminals=terminals)
            config = data / 'config.json'
            config.write_text(json.dumps(dict(resolve(DEFAULT), episodes=4, min_support=2, anchor_every=1,
                                               lengths_m=[1.0], xy_threshold_m=.05)), encoding='utf-8')
            output = data / 'output'
            command = [sys.executable, '-B', str(ROOT / 'scripts/ogpc.py'), 'graph-construction', 'run',
                       '--config', str(config), '--datasets', str(data), '--body', 'point', '--root', str(output)]
            result = subprocess.run(command, cwd=data, check=True, capture_output=True, text=True)
            summary = json.loads(result.stdout)
            self.assertEqual((summary['sampled_frames'], summary['recorded_edges'], summary['candidate_joins']),
                             (12, 2, 1))
            body = output / 'point'
            graph = json.loads((body / 'graph.json').read_text())
            request = json.loads((body / 'request.json').read_text())
            self.assertEqual(request['dataset']['sha256'], sha(dataset))
            self.assertEqual(graph['schema_version'], 2)
            self.assertEqual(graph['xy_threshold_m'], .05)
            self.assertEqual(graph['summary']['maximal_clusters'], 2)
            self.assertEqual([len(cluster['members']) for cluster in graph['clusters']], [2, 2])
            self.assertEqual(graph['summary']['ports'], 4)
            for name, digest in request['source']['files'].items():
                self.assertEqual(sha(body / 'source' / name), digest)
            graph_digest = sha(body / 'graph.json')
            repeated = subprocess.run(command, cwd=data, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(sha(body / 'graph.json'), graph_digest)
