"""Periodic option interruption, XY termination and signed-score properties."""
import unittest
import numpy as np
from tests.legacy.test_goal_planning_evaluation import MockPolicy,MockEnv,task,state
from impls.legacy.evaluation.goal_planning import rollout_batch,candidate_admissibility


class PeriodicTests(unittest.TestCase):
    def run_case(self,policy,query=None,**kwargs):
        return rollout_batch(policy,[query or task()],{'mode':'planning','k':1,'scorer':1},
                             np.full(7,100.),.1,env_factory=MockEnv,**kwargs)

    def test_period_interrupts_unfinished_goal_and_uses_actual_state(self):
        policy=MockPolicy(distance=20.)
        rows,traces=self.run_case(policy,global_budget=7,local_budget=100,replan_interval=3,success_mode='xy')
        self.assertEqual([d['env_step'] for d in rows[0]['decisions']],[0,3,6])
        self.assertEqual(rows[0]['scheduled_replans'],2)
        self.assertEqual(rows[0]['local_timeouts'],0)
        self.assertEqual(policy.generated[1][0][0,0],.75)
        np.testing.assert_array_equal(policy.commands[0],policy.commands[2])
        self.assertNotEqual(policy.commands[2][0,0],policy.commands[3][0,0])

    def test_xy_global_hit_stops_even_when_velocity_mismatches(self):
        query=task(goal_x=1.);query['goal'][21]=5.
        rows,_=self.run_case(MockPolicy(),query,global_budget=5,replan_interval=3,success_mode='xy')
        self.assertTrue(rows[0]['success']);self.assertEqual(rows[0]['steps'],2)
        self.assertEqual(rows[0]['reason'],'xy_goal_success');self.assertIsNone(rows[0]['first_full_step'])

    def test_xy_reached_candidate_cannot_create_zero_step_replanning(self):
        rows,_=self.run_case(MockPolicy(distance=.2),global_budget=5,replan_interval=3,success_mode='xy')
        self.assertEqual(rows[0]['steps'],0);self.assertEqual(rows[0]['reason'],'no_valid_candidate')
        self.assertEqual(rows[0]['decision_count'],1)

    def test_invalid_period_rejected(self):
        with self.assertRaises(ValueError):self.run_case(MockPolicy(),replan_interval=0)

    def test_signed_form_is_monotone_in_rho_for_both_progress_signs(self):
        s=state()[None];u=np.repeat(state(2.)[None,None],3,axis=1)
        rho=np.array([[.2,.5,.8]]);low=(rho-1)/.01
        for delta in (-.2,.2):
            result=candidate_admissibility(s,u,np.ones((1,3),bool),low,
                np.full((1,3),1-delta),np.ones(1),np.full(7,100.),.1,
                eta=1.,g2_form='signed_power')
            self.assertTrue(np.all(np.diff(result['scores'][0,2])>0))

    def test_additive_log_equals_G1_up_to_state_constant(self):
        s=state()[None];u=np.repeat(state(2.)[None,None],3,axis=1)
        rho=np.array([[.2,.5,.8]]);remaining=np.array([[.5,.2,.6]]);base=np.array([.9])
        info=candidate_admissibility(s,u,np.ones((1,3),bool),(rho-1)/.01,remaining,base,np.full(7,100.),.1)
        additive=base[:,None]-remaining+np.log(.995)/np.log(.99)*np.log(rho)
        np.testing.assert_allclose(additive,info['scores'][:,1]+base[:,None])


if __name__=='__main__':unittest.main()
