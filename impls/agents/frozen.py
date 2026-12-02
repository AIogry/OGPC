"""Restore historical checkpoints through the unified baseline implementations."""
import copy
import importlib.metadata
import os
from pathlib import Path
import pickle
import sys

import numpy as np

from impls.runtime.sources import local_teacher_source
from impls.runtime.artifacts import read, sha as sha256
from impls.runtime.provenance import verify_baseline_migration


class Policy:
    def __init__(self, record, platform='gpu'):
        self.record=record;self.artifacts=Path(record['artifacts']);self.source=local_teacher_source(record)
        for name, module in tuple(sys.modules.items()):
            if name.split('.')[0] == 'ogbench':
                origin = getattr(module, '__file__', None)
                if origin is None or not Path(origin).resolve().is_relative_to(self.source):
                    raise RuntimeError(f'{name} is already loaded from {origin}; use a fresh teacher worker')
        verify_baseline_migration()
        sys.path.insert(0, str(self.source))
        import jax
        import jax.numpy as jnp
        import flax.serialization
        import ogbench
        from impls.agents import agents
        from impls.runtime.checkpoints import validate_metadata, plain_config
        self.jax=jax;self.jnp=jnp;self.ogbench=ogbench
        self.flags=read(self.artifacts/'flags.json');self.metadata=read(self.artifacts/'checkpoint_metadata.json')
        self.reproducibility=read(self.artifacts/'reproducibility.json')
        self.method=record['method'];self.config=copy.deepcopy(self.flags['agent'])
        for package,version in self.reproducibility['package_versions'].items():
            if importlib.metadata.version(package)!=version:
                raise ValueError(f'Runtime drift: {package}')
        if not Path(ogbench.__file__).resolve().is_relative_to(self.source):
            raise ValueError('Imported the wrong frozen environment.')
        if jax.default_backend()!=platform:raise RuntimeError(f'Expected {platform}, got {jax.devices()}')
        self.env=self.make_env()
        s,_=self.env.reset(seed=0,options={'task_id':1})
        ex_s=np.asarray(s,dtype=np.float32)[None];ex_a=np.zeros((1,*self.env.action_space.shape),np.float32)
        template=agents[self.method].create(record['seed'],ex_s,ex_a,self.config)
        path=Path(record['checkpoint'])
        self.checkpoint_step=int(record.get('updates',1000000))
        sidecar=read(path.with_name(f'checkpoint_{self.checkpoint_step}.json'))
        if sha256(path)!=sidecar['sha256']:raise ValueError('Checkpoint checksum mismatch.')
        with path.open('rb') as stream:payload=pickle.load(stream)
        if payload['step']!=self.checkpoint_step:raise ValueError('Unexpected checkpoint update count.')
        validate_metadata(payload['metadata'],self.metadata,required=True)
        if self.metadata['code_signature']!=record['source_signature']:
            raise ValueError('Checkpoint source signature mismatch.')
        if plain_config(template.config)!=self.metadata['config']:
            raise ValueError('Reconstructed model configuration differs.')
        self.agent=jax.device_put(flax.serialization.from_state_dict(template,payload['agent']))
        if any(not np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(self.agent.network.params)):
            raise ValueError('Nonfinite parameters.')
        # lax.map preserves each original scalar policy's GEMM shapes. vmap
        # changes GPU matmul arithmetic and can diverge in long closed loops.
        native=jax.jit(lambda a,s,g,k:jax.lax.map(
            lambda x:a.sample_actions(x[0],x[1],seed=x[2],temperature=0.),(s,g,k)))
        self.native=lambda s,g,k:native(self.agent,s,g,k)
        self.value=jax.jit(self._value)
        low=jax.jit(lambda a,s,g,u,k:jax.lax.map(lambda x:self._low(a,*x),(s,g,u,k)))
        self.low=lambda s,g,u,k:low(self.agent,s,g,u,k)
        self.high=jax.jit(jax.vmap(self._high)) if self.method in ('hiql','ota','coghp') else None
        self.goal_rep=jax.jit(lambda s,u:self.agent.network.select('goal_rep')(jnp.concatenate([s,u],axis=-1))) if self.high else None

    def make_env(self):
        env=self.ogbench.make_env_and_datasets(self.record['env'],env_only=True)
        # Frozen MazeEnv renders once in __init__ to initialize its camera.
        # Release that unused viewer; retain exactly the same simulator/model.
        env.unwrapped.mujoco_renderer.close()
        return env

    def _value(self,s,g):
        a=self.agent;jnp=self.jnp
        if self.method=='crl':
            action=jnp.clip(a.network.select('actor')(s,g,temperature=0.).mode(),-1,1)
            return a.network.select('critic')(s,g,action).min(0)
        if self.method=='gciql':return a.network.select('value')(s,g)
        if self.method=='mqe':
            return -a.distance(a.network.select('psi')(s),a.network.select('psi')(g)).mean(0)
        if self.method=='qrl':return -a.network.select('value')(s,g)
        name='high_value' if self.method=='ota' else 'value'
        return a.network.select(name)(s,g).mean(0)

    def _high(self,s,g,k):
        a=self.agent;jnp=self.jnp
        if self.method=='coghp':
            distributions,_,_=a.network.select('actor_mixer')(s[None],g[None],k,temperature=0.)
            return jnp.stack([d.mode()[0] for d in distributions])
        rep=a.network.select('high_actor')(s,g,temperature=0.).mode()
        return (rep/jnp.linalg.norm(rep)*jnp.sqrt(rep.shape[-1]))[None]

    def _low(self,a,s,g,targets,k):
        jnp=self.jnp
        if self.method in ('hiql','ota'):
            action=a.network.select('low_actor')(s,targets[-1],goal_encoded=False,temperature=0.).mode()
        elif self.method=='coghp':
            states=jnp.broadcast_to(s,targets.shape)
            reps=a.network.select('goal_rep')(jnp.concatenate([states,targets],axis=-1))
            _,distribution,_=a.network.select('actor_mixer')(s[None],g[None],k,subgoal_reps=reps[None],temperature=0.)
            action=distribution.mode()[0]
        else:
            action=a.sample_actions(s,targets[-1],seed=k,temperature=0.)
        return jnp.clip(action,-1,1)

    def actions(self,states,goals,keys,targets=None):
        inputs=[np.asarray(x,np.float32) for x in (states,goals)]
        if targets is None:return np.asarray(self.native(*inputs,np.asarray(keys,np.uint32)))
        return np.asarray(self.low(*inputs,np.asarray(targets,np.float32),np.asarray(keys,np.uint32)))

    @property
    def m(self):
        return int(self.config.get('num_subgoals',1)) if self.method=='coghp' else 1

    def load_validation(self):
        path=Path(self.flags['dataset_dir'])/(self.record['env']+'-val.npz')
        with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        ends=np.flatnonzero(data['terminals']);starts=np.r_[0,ends[:-1]+1]
        if ends[-1]!=len(data['observations'])-1:raise ValueError('Incomplete validation episodes.')
        data['episode']=np.repeat(np.arange(len(ends)),ends-starts+1)
        data['ends']=ends;data['starts']=starts;data['path']=str(path)
        return data
