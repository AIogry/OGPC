import unittest
import numpy as np
from impls.graphs.trajectory_audit.geometry import Grid,events,complete_link_groups,frechet


class TrajectoryGeometry(unittest.TestCase):
    def test_axis_window_clips_a_multicell_raw_transition(self):
        from impls.graphs.trajectory_audit.features import axis_window
        grid=Grid(np.zeros((2,5)),unit=1,offset=(0,0))
        xy=np.array([[0.,0.],[3.,0.]])
        event=dict(section=grid.section_index[(0,1),(0,2)],xy=[1.5,0.],row0=0)
        result=axis_window(xy,event,0,grid)
        self.assertTrue(all(grid.cell(p) in ((0,1),(0,2)) for p in result['xy']))
        self.assertTrue(np.all(result['xy'][:,0]>=.5))
        self.assertTrue(np.all(result['xy'][:,0]<2.5))

    def test_interpolated_coverage_keeps_exact_window_length(self):
        from impls.graphs.trajectory_audit.features import axis_window
        grid=Grid(np.zeros((2,2)),unit=4,offset=(0,0))
        xy=np.c_[1.1+np.arange(8)*.3,np.zeros(8)]
        event=dict(section=grid.section_index[(0,0),(0,1)],xy=[2.,0.],row0=3)
        result=axis_window(xy,event,0,grid)
        left=np.flatnonzero(result['ticks']==-10)[0];right=np.flatnonzero(result['ticks']==10)[0]
        self.assertAlmostEqual(result['arc'][right]-result['arc'][left],1.,places=12)

    def test_vectorized_cell_filter_matches_scalar_traversal(self):
        grid=Grid([[0,1,0],[0,0,0],[0,0,1]],unit=1,offset=(0,0))
        rng=np.random.default_rng(7)
        a=rng.uniform(-1,3,(500,2));b=rng.uniform(-1,3,(500,2))
        self.assertEqual(grid.pair_reasons(a,b).tolist(),[grid.traverse(p,q)[1] for p,q in zip(a,b)])

    def test_touch_cross_and_same_step_multiple_sections(self):
        grid=Grid(np.zeros((3,4)),unit=1.,offset=(0.,0.))
        self.assertEqual(len(events([[0,0],[.5,0],[0,0]],0,grid)[0]),0)
        rows,bad=events([[0,0],[.6,0]],10,grid)
        self.assertEqual(len(rows),1);self.assertFalse(bad)
        self.assertEqual(rows[0]['step'],11)
        rows,_=events([[0,0],[2.2,0]],0,grid)
        self.assertEqual(len(rows),2)
        self.assertEqual([r['step'] for r in rows],[1,1])

    def test_wall_and_corner_and_episode_independence(self):
        grid=Grid([[0,1,0],[0,0,0]],unit=1,offset=(0,0))
        self.assertEqual(grid.traverse([0,0],[2,0])[1],'wall')
        grid=Grid(np.zeros((3,3)),unit=1,offset=(0,0))
        self.assertEqual(grid.traverse([0,0],[1,1])[1],'corner')
        a=events([[0,0],[.1,0],[.2,0]],0,grid)[0]
        b=events([[2,0],[2.1,0]],3,grid)[0]
        self.assertEqual(len(a)+len(b),0)

    def test_complete_link_and_monotone_alignment(self):
        self.assertEqual(complete_link_groups([0,1,2],{(0,1),(1,2)}),[[0,1],[2]])
        grid=Grid(np.zeros((3,3)),unit=1,offset=(0,0))
        self.assertAlmostEqual(frechet(np.array([[0.,0],[1,0]]),np.array([[0.,.1],[1,.1]]),grid),.1)


if __name__=='__main__':unittest.main()
