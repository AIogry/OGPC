"""Frozen flat-policy decoding interventions without map access or simulator search."""
import itertools
import numpy as np
from .common import write, status
from .rollouts import run as rollout


class Decoder:
    def __init__(self,policy,kind):
        if not policy.record['env'].startswith('pointmaze'):raise ValueError('Point-only action-space intervention.')
        self.policy,self.kind=policy,kind
        self.original=policy.actions;self.ticks=0;self.held=None;self.calls=0
        self.squared_change=0.;self.changed=0;self.clipped=0;self.count=0
        jax,jnp=policy.jax,policy.jnp
        grid=jnp.asarray(list(itertools.product((-1.,-.5,0.,.5,1.),repeat=2)),jnp.float32)
        local=jnp.asarray(list(itertools.product((-1.,0.,1.),repeat=2)),jnp.float32)*.25
        def select_one(agent,s,g,mu,key):
            if kind=='q_grid':candidates=jnp.concatenate([mu[None],grid],axis=0)
            else:candidates=jnp.clip(mu[None]+local,-1,1)
            if kind=='random_local':
                index=jax.random.randint(jax.random.fold_in(key,173326),(),0,candidates.shape[0])
            else:
                scores=jax.vmap(lambda a:agent.network.select('critic')(s,g,a).min())(candidates)
                index=jnp.argmax(scores)
            return candidates[index]
        self.select=jax.jit(lambda a,s,g,mu,k:jax.lax.map(lambda x:select_one(a,*x),(s,g,mu,k)))
        self.noise=jax.jit(lambda keys:jax.vmap(lambda k:jax.random.normal(jax.random.fold_in(k,173325),(2,)))(keys)*.25)

    def reset(self,jobs):
        self.ticks=0;self.held=None

    def actions(self,states,goals,keys,targets=None):
        if targets is not None:raise ValueError('No route scaffold in flat decoder experiment.')
        native=self.original(states,goals,keys)
        if self.kind in ('noise_iid','noise_hold10'):
            if self.kind=='noise_iid' or self.ticks%10==0:self.held=np.asarray(self.noise(keys))
            before=native+self.held;action=np.clip(before,-1,1)
            self.clipped+=int(np.sum(np.abs(before)>1))
        else:action=np.asarray(self.select(self.policy.agent,states,goals,native,keys))
        self.ticks+=1;self.calls+=1
        self.squared_change+=float(np.sum((action-native)**2));self.changed+=int(np.sum(np.any(action!=native,axis=-1)))
        self.count+=len(native)
        return action


def run(policy,output,config,kind,episodes=None,episode_start=0):
    if kind is None:raise ValueError('A decoder must be explicitly specified.')
    if kind.startswith('q_') and policy.method not in ('crl','gciql'):raise ValueError('No Q exists for this model.')
    if kind.startswith('retrieval_'):
        from .flat_retrieval import Retrieval
        decoder=Retrieval(policy,kind)
    else:decoder=Decoder(policy,kind)
    policy.actions=decoder.actions;policy.reset_diagnostic=decoder.reset
    protocol={'decoder':kind,'noise_std':.25,'hold_steps':10 if kind=='noise_hold10' else 1,
      'local_candidates':'clipped actor mean plus Cartesian {-0.25,0,0.25}^2; includes actor action',
      'global_candidates':'actor action plus Cartesian {-1,-0.5,0,0.5,1}^2',
      'score':'minimum of both frozen critic heads; CRL uses logits, GCIQL uses Q',
      'episode_start':episode_start,'episodes_per_task':episodes or config['episodes_per_task'],
      'scope':'Action selection uses no map, simulated future transitions, new training, value clipping, or final-goal changes. Map-derived metrics are computed after physical execution. Fixed actor std is not learned multimodal uncertainty.',
      'control_limit':'IID/held noise share pre-clip marginal std, not realized action energy or displacement. random_local and q_local use exactly the same local candidate construction.'}
    if kind.startswith('retrieval_'):protocol={**decoder.metadata,'episode_start':episode_start,'episodes_per_task':episodes or config['episodes_per_task']}
    write(output/'protocol.json',protocol)
    summary=rollout(policy,output,config,'flat_decode',episodes,episode_start=episode_start)
    summary.update(decoder=kind,episode_start=episode_start)
    summary['oracle_scope']='Not applicable: the flat decoder never uses a map or simulated future transition to select actions.'
    if kind.startswith('retrieval_'):
        summary['retrieval']=decoder.metadata
    else:summary['proposed_action_statistics']={'count_including_inactive_batch_padding':decoder.count,
        'mean_squared_change':decoder.squared_change/max(1,decoder.count),
        'changed_fraction':decoder.changed/max(1,decoder.count),
        'note':'Includes inactive padded batch entries; physical rollout metrics are in records/trajectories.'}
    write(output/'summary.json',summary);status(output,'completed',stage='flat_decode',job=policy.record['id'])
