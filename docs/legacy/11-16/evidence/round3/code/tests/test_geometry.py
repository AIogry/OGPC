import unittest
import numpy as np
from types import SimpleNamespace
from diagnostics.geometry import MazeGraph


class GeometryTests(unittest.TestCase):
    def setUp(self):
        maze=np.array([[1,1,1,1,1],[1,0,1,0,1],[1,0,1,0,1],[1,0,0,0,1],[1,1,1,1,1]])
        self.graph=MazeGraph(SimpleNamespace(unwrapped=SimpleNamespace(maze_map=maze,_maze_unit=4.,_offset_x=4.,_offset_y=4.)))

    def test_barrier_requires_detour(self):
        g=self.graph;a=g.center((1,1));b=g.center((1,3))
        self.assertEqual(g.distance(a,b),6)
        path=g.path(a,b)
        self.assertEqual(len(path),7)
        self.assertTrue(all(g.free(x) for x in path))
        self.assertTrue(all(sum(abs(x-y) for x,y in zip(p,q))==1 for p,q in zip(path,path[1:])))

    def test_cell_centers_roundtrip(self):
        for cell in self.graph.cells:self.assertEqual(self.graph.cell(self.graph.center(cell)),cell)

    def test_no_path_through_wall(self):
        g=self.graph
        self.assertEqual(g.path(g.center((1,2)),g.center((1,3))),[])

    def test_return_counts_are_descriptive(self):
        g=self.graph;a=g.center((1,1));b=g.center((2,1))
        audit=g.audit(np.stack([a,a,b,b,a]),g.center((1,3)))
        self.assertEqual(audit['cell_transitions'],2)
        self.assertEqual(audit['immediate_returns'],1)
        self.assertFalse(audit['never_left_start_cell'])

    def test_lookahead_follows_turning_polyline(self):
        from diagnostics.rollouts import route_targets
        g=self.graph;policy=SimpleNamespace(m=1)
        target=route_targets(policy,g,g.center((1,1)),g.center((1,3)),lookahead=6.)
        np.testing.assert_array_equal(target[-1],np.array([0.,6.]))
        self.assertTrue(g.free(g.cell(target[-1])))

    def test_chain_is_far_to_near(self):
        from diagnostics.rollouts import route_targets
        g=self.graph;policy=SimpleNamespace(m=3)
        targets=route_targets(policy,g,g.center((1,1)),g.center((1,3)),lookahead=2.)
        np.testing.assert_array_equal(targets,np.array([[0.,6.],[0.,4.],[0.,2.]]))


if __name__=='__main__':unittest.main()
