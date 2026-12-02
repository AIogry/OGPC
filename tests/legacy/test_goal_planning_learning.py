"""Semantic and numerical contracts for the independent full-state pilot."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'impls'))
import jax
import jax.numpy as jnp
import numpy as np
from impls.legacy.utils.goal_spec import GoalSpec,canonical,errors,reached,StateTransform
from impls.legacy.utils.trajectory_data import RawData,Samplers,reverse_distances
from impls.legacy.networks.goal_planning import mrn
from impls.legacy.agents.goal_planning import create_models,update_low,update_mqe,update_proposal,mqe_terms,candidate_outputs,scores


def states(n=8):
    s=np.zeros((n,29),np.float32);s[:,2]=.55;s[:,3]=1
    s[:,0]=np.arange(n)*.3
    return s


class GoalTests(unittest.TestCase):
    def test_full_success_and_quaternion_double_cover(self):
        s=states(1)[0];q=s.copy();q[3:7]*=-1
        self.assertTrue(reached(s,q))
        for index,value in [(0,.6),(2,.11),(7,.21),(15,.51),(18,1.01),(21,2.01)]:
            g=s.copy();g[index]+=value
            self.assertFalse(reached(s,g))
        g=s.copy();g[3:7]=[np.cos(.2),np.sin(.2),0,0]
        self.assertFalse(reached(s,g))
        g=s.copy();g[3:7]=0
        self.assertFalse(reached(s,g))

    def test_numpy_jax_and_transform_roundtrip(self):
        s=states();g=s[::-1].copy()
        np.testing.assert_array_equal(reached(s,g),np.asarray(reached(s,g,xp=jnp)))
        t=StateTransform.fit(s)
        recovered=t.encode(s)*t.scale+t.mean
        np.testing.assert_allclose(recovered,canonical(s),atol=1e-6)

    def test_full_hit_does_not_truncate_at_xy(self):
        d=object.__new__(RawData);d.obs=states(3);d.obs[:,0]=0;d.obs[0,21]=4;d.obs[1,21]=3
        d.frame_episode=np.zeros(3,int)
        self.assertEqual(d.first_hit(0,2),2)

    def test_real_later_departure_not_old_state(self):
        d=object.__new__(RawData);d.obs=states(4)
        d.obs[:,:2]=[[0,0],[4,0],[0,0],[0,4]]
        d.cells=np.array([6,7,6,11]);d.core=np.ones(4,bool);d.ncols=5;d.frame_episode=np.zeros(4,int)
        d.distances={6:{6:0,7:1,11:1},7:{6:1,7:0,11:2},11:{11:0}}
        labels=d.extract(0,3)
        self.assertTrue(any(row[0]==2 and row[1]==3 for row in labels))
        self.assertFalse(any(row[0]==0 and row[1]==1 for row in labels))
        for source,witness,goal,target,kind,band in labels:
            self.assertTrue(reached(d.obs[witness],d.obs[target]))


class MQETests(unittest.TestCase):
    def test_distance_against_independent_component_formula(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(3,32)).astype(np.float32);y=rng.normal(size=(3,32)).astype(np.float32)
        expected=[]
        for xx,yy in zip(x,y):
            values=[]
            for a,b in zip(np.split(xx,4),np.split(yy,4)):
                delta=a-b
                values.append(max(0,float(delta[:4].max()))+np.linalg.norm(np.r_[np.zeros(4),delta[4:]]+1e-8))
            expected.append(np.mean(values)/np.sqrt(32))
        np.testing.assert_allclose(mrn(jnp.asarray(x),jnp.asarray(y),4),expected,rtol=2e-6,atol=1e-7)

    def test_backup_gradient_and_stopped_target(self):
        a=jnp.array([[[1.,8.],[.2,.5]]]);b=jnp.array([[[.4,.1],[.3,.1]]]);k=jnp.array([1.,7.]);inv=jnp.zeros((1,2))
        ga,gb=jax.grad(lambda aa,bb:mqe_terms(aa,bb,k,inv)[0],argnums=(0,1))(a,b)
        delta=np.asarray(a-b);factor=np.full((1,2,2),.5/4)
        factor[:,np.arange(2),np.arange(2)]+=.5/2
        expected=factor*np.where(delta>5,1,.995**np.asarray(k)[None,:,None]*np.exp(np.minimum(delta,5))-1)
        np.testing.assert_allclose(ga,expected,rtol=2e-6,atol=2e-7)
        np.testing.assert_array_equal(gb,0)


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config=dict(hidden_dims=(8,8),feature_dim=8,mixer_width=8,h_cycles=2,l_cycles=1,mqe_latent=16,mqe_components=2)
        cls.models=create_models(config,11)
        rng=np.random.default_rng(5)
        s=rng.normal(size=(3,29)).astype(np.float32);u=rng.normal(size=(3,29)).astype(np.float32)
        cls.low=dict(s=s,next_s=s+.03,g=u,r=-np.ones(3,np.float32),m=np.ones(3,np.float32),
                     actor_s=s,actor_next=s+.03,u=u,action=np.zeros((3,8),np.float32))
        cls.prop=dict(s=s,g=u,u=u,raw_u=u)
        cls.mqe=dict(s=s,g=u,next_s=s+.1,action=np.zeros((3,8),np.float32),offset=np.array([1,2,7],np.float32))

    def test_three_independent_finite_updates_and_preupdate_ema(self):
        old=self.models['low'];new,metrics=update_low(old,self.low)
        for value in metrics.values():self.assertTrue(np.isfinite(np.asarray(value)).all())
        for actual,before,target in zip(jax.tree_util.tree_leaves(new.params['target_value']),
                jax.tree_util.tree_leaves(old.params['online_value']),jax.tree_util.tree_leaves(old.params['target_value'])):
            np.testing.assert_allclose(actual,.005*np.asarray(before)+.995*np.asarray(target),rtol=1e-6,atol=1e-7)
        for name,fn,batch in [('proposal',update_proposal,self.prop),('mqe',update_mqe,self.mqe)]:
            updated,info=fn(self.models[name],batch)
            self.assertEqual(int(updated.step),int(self.models[name].step)+1)
            for value in info.values():self.assertTrue(np.isfinite(np.asarray(value)).all())
        self.assertEqual(int(self.models['low'].step),1)

    def test_nested_candidates_and_single_candidate_no_retry(self):
        mean=jnp.ones(29);key=jax.random.PRNGKey(37)
        np.testing.assert_array_equal(candidate_outputs(mean,key,4),candidate_outputs(mean,key,8)[:4])
        v,allowed=scores(jnp.array([-10.]),jnp.array([2.]),jnp.array(3.),jnp.array([True]))
        np.testing.assert_array_equal(jnp.argmax(v,axis=1),[0,0,0])
        v,allowed=scores(jnp.array([-100.]),jnp.array([2.]),jnp.array(3.),jnp.array([True]))
        self.assertFalse(bool(allowed.any()));self.assertTrue(np.isneginf(v).all())


if __name__=='__main__':unittest.main()
