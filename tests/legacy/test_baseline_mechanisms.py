"""Tests for scientific intervention contracts, independent of expensive models."""
import unittest
import numpy as np
from impls.legacy.utils.baseline_training import augment_goal_descriptions,configured,relabel_goal_region
from impls.legacy.networks.baseline_planner import vector_route_targets


class MechanismContracts(unittest.TestCase):
    def test_goal_augmentation_preserves_state_actions_xy_and_targets(self):
        rng=np.random.default_rng(7)
        obs=rng.normal(size=(30,8)).astype(np.float32)
        batch={k:rng.normal(size=(6,8)).astype(np.float32) for k in
               ('observations','next_observations','actor_goals','value_goals','high_actor_goals','low_actor_goals','high_actor_targets')}
        batch['actions']=rng.normal(size=(6,3));batch['rewards']=np.arange(6);batch['masks']=np.ones(6)
        before={k:v.copy() for k,v in batch.items()}
        out,keys=augment_goal_descriptions(batch,obs,rng)
        self.assertEqual(set(keys),{'actor_goals','value_goals','high_actor_goals'})
        for k in batch:np.testing.assert_array_equal(batch[k],before[k])
        for k in batch:
            if k not in keys:np.testing.assert_array_equal(out[k],before[k])
            else:
                np.testing.assert_array_equal(out[k][:,:2],before[k][:,:2])
                for row in out[k][:,2:]:self.assertTrue(np.any(np.all(obs[:,2:]==row,axis=1)))

    def test_point_has_no_fake_nuisance_augmentation(self):
        b={'actor_goals':np.ones((8,2))}
        out,keys=augment_goal_descriptions(b,np.zeros((20,2)),np.random.default_rng(1))
        self.assertEqual(keys,[]);np.testing.assert_array_equal(out['actor_goals'],b['actor_goals'])

    def test_sampler_change_is_single_factor(self):
        original={'actor_geom_sample':False,'value_geom_sample':True,'discount':.995,'alpha':3}
        self.assertEqual(configured(original,'continuation'),original)
        self.assertEqual(configured(original,'actor_short'),{**original,'actor_geom_sample':True})
        self.assertEqual(configured(original,'value_uniform'),{**original,'value_geom_sample':False})
        self.assertFalse(original['actor_geom_sample'])

    def test_goal_region_reward_preserves_time_index_and_ignores_body_pose(self):
        b={'observations':np.array([[0.,0.,99.],[2.,0.,0.]]),
           'next_observations':np.array([[2.,0.,0.],[0.,0.,0.]]),
           'value_goals':np.zeros((2,3)), 'rewards':np.array([-1.,-1.]),'masks':np.ones(2),
           'high_value_option_observations':np.array([[.5,0,8.],[.6,0,9.]]),
           'high_value_goals':np.zeros((2,3)),'high_value_rewards':np.array([-1.,-1.]),'high_value_masks':np.ones(2)}
        out,changed=relabel_goal_region(b,.5)
        np.testing.assert_array_equal(out['rewards'],[0.,-1.])
        np.testing.assert_array_equal(out['masks'],[0.,1.])
        np.testing.assert_array_equal(out['high_value_rewards'],[0.,-1.])
        np.testing.assert_array_equal(b['rewards'],[-1.,-1.])
        self.assertEqual(changed,.5)

    def test_graph_route_follows_edges_around_obstacle(self):
        from scipy.spatial import cKDTree
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        nodes=np.array([[0,0],[0,1],[0,2],[1,2],[2,2],[2,1],[2,0]],float)
        a=np.arange(6);b=a+1
        mat=csr_matrix((np.ones(12),(np.r_[a,b],np.r_[b,a])),shape=(7,7))
        _,pred=dijkstra(mat,indices=np.arange(7),return_predecessors=True)
        labels,reachable=vector_route_targets(nodes[[0]],nodes[[6]],nodes,pred,cKDTree(nodes),4.)
        self.assertEqual(int(labels[0]),4)
        self.assertTrue(reachable[0])
        labels,_=vector_route_targets(nodes[[5]],nodes[[6]],nodes,pred,cKDTree(nodes),4.)
        self.assertEqual(int(labels[0]),6)


if __name__=='__main__':unittest.main()
