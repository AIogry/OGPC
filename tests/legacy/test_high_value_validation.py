"""Reference-outcome semantics and ranking-label independence."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'impls'))
from impls.legacy.evaluation.value_validation import MapReference,rollout_reference,pair_ranking,auc
from tests.legacy.test_goal_planning_evaluation import MockPolicy,MockEnv,state,task


class DirectReference:
    def command(self,s,g):return np.asarray(g)


class ValidationTests(unittest.TestCase):
    def test_same_start_partial_option_then_fixed_continuation(self):
        p=MockPolicy(action=.25);t=task(goal_x=4.)
        rows,trace=rollout_reference(p,[t],DirectReference(),np.asarray([state(20.)]),
            first_budget=3,total_budget=30,env_factory=MockEnv)
        self.assertEqual(rows[0]['first_steps'],3)
        self.assertEqual(rows[0]['first_endpoint'][0],.75)
        self.assertFalse(rows[0]['first_xy_hit'])
        self.assertTrue(rows[0]['success']);self.assertEqual(rows[0]['steps'],14)
        self.assertEqual(p.commands[2][0,0],20.)
        self.assertEqual(p.commands[3][0,0],4.)
        self.assertEqual(trace['xy_offsets'].tolist(),[0,15])

    def test_first_local_hit_switches_before_budget(self):
        rows,_=rollout_reference(MockPolicy(action=.25),[task(goal_x=4.)],DirectReference(),
            np.asarray([state(1.)]),first_budget=25,total_budget=30,env_factory=MockEnv)
        self.assertEqual(rows[0]['first_steps'],2);self.assertTrue(rows[0]['first_xy_hit'])

    def test_global_hit_has_priority_at_final_budget_step(self):
        rows,_=rollout_reference(MockPolicy(action=.25),[task(goal_x=1.)],DirectReference(),
            np.asarray([state(10.)]),first_budget=25,total_budget=2,env_factory=MockEnv)
        self.assertTrue(rows[0]['success']);self.assertEqual(rows[0]['steps'],2)
        self.assertEqual(rows[0]['first_steps'],2)

    def test_all_failed_equal_cost_pairs_are_uninformative(self):
        r=pair_ranking([[10,2,1]],[[2000,2000,2000]],successes=[[False,False,False]])
        self.assertEqual(r['informative_queries'],0);self.assertIsNone(r['pair_accuracy'])
        self.assertEqual(r['top1_success'],0.)

    def test_success_at_budget_beats_failure_with_same_restricted_cost(self):
        r=pair_ranking([[2,1]],[[2000,2000]],successes=[[True,False]])
        self.assertEqual(r['pair_accuracy'],1.);self.assertEqual(r['top1_success'],1.)

    def test_rank_direction_mask_and_ties(self):
        r=pair_ranking([[3,2,1],[3,2,1]],[[5,20,80],[80,20,5]],min_gap=5)
        self.assertEqual(r['pair_accuracy'],.5)
        r=pair_ranking([[1,1]],[[10,30]])
        self.assertEqual(r['pair_accuracy'],.5)
        r=pair_ranking([[3,2]],[[10,20]],valid=[[False,False]])
        self.assertIsNone(r['rows'][0]['selected'])
        self.assertEqual(auc([.9,.1],[True,False]),1.)

    def test_reference_map_detour_uses_real_command(self):
        maze=np.ones((4,5),int);maze[1,1]=maze[2,1]=maze[2,2]=maze[2,3]=maze[1,3]=0
        keys=[];commands=[]
        for y,x in np.argwhere(maze==0):
            for dy,dx in [(-1,0),(0,-1),(0,1),(1,0)]:
                ny,nx=y+dy,x+dx
                if 0<=ny<4 and 0<=nx<5 and maze[ny,nx]==0:
                    keys.append([y,x,ny,nx]);s=state(nx*4-4);s[1]=ny*4-4;commands.append(s)
        ref=MapReference(maze,keys,commands);s=state(0.);g=state(8.)
        self.assertEqual(ref.distance(s,g),4)
        self.assertEqual(ref.command(s,g)[1],4.)
        self.assertTrue(np.isinf(ref.distance(state(4.),g)))


if __name__=='__main__':unittest.main()
