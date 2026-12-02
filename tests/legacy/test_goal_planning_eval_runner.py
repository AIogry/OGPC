"""Local-probe runner preserves full-state outcomes and invalid-slot accounting."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'impls'),str(ROOT/'scripts')]
from impls.legacy.experiments.evaluate import local_rollouts


class Transform:
    def encode(self,x):return np.asarray(x)
    def decode(self,x):return x,np.ones(len(x),bool),np.ones(len(x))


class Policy:
    transform=Transform()
    def actions(self,s,u):return np.tile([1.,0,0,0,0,0,0,0],(len(s),1))
    def values(self,s,u,g):return np.full(u.shape[:2],-10.),np.ones(u.shape[:2]),np.ones(len(s))
    def proposals(self,s,g,keys,temperature,k=8):
        candidates=np.repeat(g[:,None],k,axis=1)
        return candidates,np.zeros(candidates.shape[:2],bool),{}


class Environment:
    def step(self,a):
        self.state[0]+=a[0]
        return self.state.copy(),0.,False,False,{}


def initial():
    s=np.zeros(29,np.float32);s[2]=.55;s[3]=1
    return s


class RunnerTests(unittest.TestCase):
    def probe(self,goal):
        return {'initial':initial(),'teacher_goal':goal,'final_goal':goal,'source_episode':2,
                'reset_seed':5,'proposal_seed':10,'candidate_id':0,'raw_witness_steps':10}

    def restore(self,env,s,seed,goal):env.state=s.copy();return s.copy()

    def test_teacher_full_hit_and_xy_only_miss(self):
        g=initial();g[0]=2
        v=g.copy();v[21]=5
        with patch('impls.legacy.evaluation.goal_planning.restore_env',side_effect=self.restore):
            records=local_rollouts(Policy(),[self.probe(g),self.probe(v)],'teacher',0.,
                                   np.full(7,1000.),[Environment(),Environment()],0)
        self.assertTrue(records[0]['success']);self.assertEqual(records[0]['steps'],2)
        self.assertFalse(records[1]['success']);self.assertTrue(records[1]['xy_success'])
        self.assertEqual(records[1]['steps'],100)

    def test_invalid_generated_slot_never_rolls_or_replaces(self):
        g=initial();g[0]=2
        with patch('impls.legacy.evaluation.goal_planning.restore_env',side_effect=AssertionError('Must not execute invalid goal')):
            records=local_rollouts(Policy(),[self.probe(g)],'generated',.1,np.full(7,1000.),[Environment()],0)
        self.assertEqual(len(records),1);self.assertFalse(records[0]['legal'])
        self.assertEqual(records[0]['steps'],0);self.assertEqual(records[0]['reason'],'invalid')


if __name__=='__main__':unittest.main()
