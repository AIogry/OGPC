import tempfile
import unittest
from pathlib import Path

import numpy as np

from impls.utils.point_ant_routes import RouteGraph
from impls.utils.supervision_decomposition import canonical_paths


class NavigateRouteTests(unittest.TestCase):
    def test_xy_routing_lifts_pose_and_preserves_full_goal_and_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'inputs/ant/data_graph'
            folder.mkdir(parents=True)
            xy = np.column_stack([np.arange(7, dtype=np.float32), np.zeros(7, np.float32)])
            body = np.repeat(np.arange(7, dtype=np.float32)[:, None], 27, axis=1)
            full = np.concatenate([xy, body], axis=1)
            source = np.arange(6)
            costs = np.ones(6, dtype=np.float32)
            np.savez(folder / 'graph.npz', nodes=xy, node_bins=np.floor(xy/.5).astype(int), edge_cost=costs)
            np.save(folder / 'representatives.npy', full)
            distances, hops = canonical_paths(7, source, source+1, costs, np.arange(7))
            np.save(folder / 'distance_by_goal.npy', distances)
            np.save(folder / 'next_by_goal.npy', hops)
            graph = RouteGraph(root, 'ant')
            start, goal = full[[0,0,6,2,0]].copy(), full[[6,4,0,2,6]].copy()
            goal[:,2:] = 150.0  # Distinguish official endpoint from the box representative.
            start[4,1] = 20.0
            command4, diag4 = graph.commands(start, goal)
            command2, diag2 = graph.commands(start, goal, lookahead=2.)
            np.testing.assert_array_equal(command4[0], full[4])
            np.testing.assert_array_equal(command2[0], full[2])
            np.testing.assert_array_equal(command4[1:], goal[1:])
            np.testing.assert_array_equal(diag4['no_path'], [False,False,True,False,False])
            np.testing.assert_array_equal(diag4['start_status'], [0,0,0,0,2])
            np.testing.assert_array_equal(diag2['fallback'], [False,False,True,False,True])
            # An empty box within the allowed metre attaches to a real representative.
            start[0,1] = -.25
            command, diag = graph.commands(start[:1], goal[:1])
            self.assertEqual(diag['start_status'][0], 1)
            self.assertFalse(diag['fallback'][0])
            np.testing.assert_array_equal(command[0], full[4])


if __name__ == '__main__':
    unittest.main()
