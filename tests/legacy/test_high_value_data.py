"""Real-donor transitions, relabeling and noninterference contracts."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'impls'))
from impls.legacy.utils.high_value_data import attach_high_value_fields


class HighValueDataTests(unittest.TestCase):
    def setUp(self):
        self.obs=np.arange(28,dtype=np.float32).reshape(7,4)
        self.valids=np.array([1,1,0,1,1,1,0])
        self.batch=dict(indices=np.array([0,3]),high_actor_goal_idxs=np.array([1,5]),
                        observations=self.obs[[0,3]],next_observations=self.obs[[1,4]],
                        high_actor_goals=self.obs[[1,5]],rewards=np.array([0.,0.]),masks=np.array([0.,0.]))
        self.cfg=dict(high_value_enabled=True,high_value_actor_source='high',gc_negative=True)

    def test_original_query_and_own_reward_not_value_reward(self):
        out=attach_high_value_fields(self.batch,self.obs,self.cfg,valids=self.valids)
        np.testing.assert_array_equal(out['high_value_next_observations'],self.obs[[1,4]])
        np.testing.assert_array_equal(out['high_value_rewards'],[-1.,-1.])
        np.testing.assert_array_equal(out['high_value_masks'],[1.,1.])
        self.assertEqual(out['high_value_actor_gate'].shape,());self.assertEqual(float(out['high_value_actor_gate']),1.)
        for k,v in self.batch.items():self.assertIs(out[k],v)

    def test_donor_next_state_and_self_goal_boundary(self):
        b=dict(self.batch,high_only_observations=self.obs[[4,5]],high_only_goals=self.obs[[5,5]])
        out=attach_high_value_fields(b,self.obs,self.cfg,high_indices=np.array([4,5]),high_goal_indices=np.array([5,5]),valids=self.valids)
        np.testing.assert_array_equal(out['high_value_next_observations'],self.obs[[5,6]])
        np.testing.assert_array_equal(out['high_value_rewards'],[-1.,0.])
        np.testing.assert_array_equal(out['high_value_masks'],[1.,0.])
        np.testing.assert_array_equal(out['next_observations'],self.obs[[1,4]])
        with self.assertRaisesRegex(ValueError,'real selected indices'):
            attach_high_value_fields(b,self.obs,self.cfg)

    def test_invalid_donor_or_boundary_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'reconstruct'):
            attach_high_value_fields(self.batch,self.obs,self.cfg,high_indices=np.array([1,3]),high_goal_indices=np.array([1,5]))
        b=dict(self.batch,observations=self.obs[[2,3]])
        with self.assertRaisesRegex(ValueError,'raw terminal'):
            attach_high_value_fields(b,self.obs,self.cfg,high_indices=np.array([2,3]),high_goal_indices=np.array([1,5]),valids=self.valids)

    def test_disabled_legacy_identity_and_gate_control(self):
        self.assertIs(attach_high_value_fields(self.batch,None,dict(high_value_enabled=False)),self.batch)
        a=attach_high_value_fields(self.batch,self.obs,self.cfg)
        b=attach_high_value_fields(self.batch,self.obs,{**self.cfg,'high_value_actor_source':'low'})
        for k in a:
            if k!='high_value_actor_gate':np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(float(b['high_value_actor_gate']),0.)

    def test_positive_reward_convention(self):
        b=dict(self.batch,indices=np.array([0,3]),high_actor_goal_idxs=np.array([0,5]),high_actor_goals=self.obs[[0,5]])
        out=attach_high_value_fields(b,self.obs,{**self.cfg,'gc_negative':False})
        np.testing.assert_array_equal(out['high_value_rewards'],[1.,0.])

if __name__=='__main__':unittest.main()
