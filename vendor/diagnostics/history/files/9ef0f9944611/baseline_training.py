"""Matched continuation and targeted training interventions on frozen ancestors."""
import copy
import time
from pathlib import Path
import numpy as np

from impls.utils.baseline_support import read,write,status,policy_for,save_training,sha


def sampler_class(name):
    if name=='GCDataset':
        from utils.datasets import GCDataset
        return GCDataset
    if name=='HGCDataset':
        from utils.datasets import HGCDataset
        return HGCDataset
    if name=='MultiHGCDataset':
        from utils.coghp_datasets import MultiHGCDataset
        return MultiHGCDataset
    if name=='OTAHGCDataset':
        from utils.ota_datasets import OTAHGCDataset
        return OTAHGCDataset
    if name=='MQEGCDataset':
        from utils.mqe_datasets import MQEGCDataset
        return MQEGCDataset
    raise ValueError(name)


def configured(original,arm):
    c=copy.deepcopy(original)
    if arm=='actor_short': c['actor_geom_sample']=True
    elif arm=='value_uniform': c['value_geom_sample']=False
    elif arm not in ('continuation','goal_invariance','bounded_targets','scratch_control','scratch_bounded'):
        raise ValueError(arm)
    return c


def augment_goal_descriptions(batch,observations,rng):
    """Change task-equivalent goal nuisance only; preserve XY, data/actions/targets."""
    result=dict(batch)
    changed=[]
    for key in ('actor_goals','high_actor_goals','value_goals','high_value_goals','intermediate_value_goals'):
        if key in batch and batch[key].shape[-1]>2:
            arr=np.array(batch[key],copy=True)
            donors=rng.integers(len(observations),size=len(arr))
            arr[:,2:]=observations[donors,2:]
            result[key]=arr;changed.append(key)
    return result,changed


def bounded_gcivl_update():
    """Clip Bellman targets to realizable reward scale; leave AWR and optimizer intact."""
    import jax
    import jax.numpy as jnp
    @jax.jit
    def update(agent,batch):
        new_rng,key=jax.random.split(agent.rng)
        lower=-1./(1.-agent.config['discount'])
        def loss_fn(params):
            n1,n2=agent.network.select('target_value')(batch['next_observations'],batch['value_goals'])
            r,m=batch['rewards'],batch['masks']
            q1=jnp.clip(r+agent.config['discount']*m*n1,lower,0.)
            q2=jnp.clip(r+agent.config['discount']*m*n2,lower,0.)
            q=jnp.minimum(q1,q2)
            t1,t2=agent.network.select('target_value')(batch['observations'],batch['value_goals'])
            adv=q-(t1+t2)/2
            v1,v2=agent.network.select('value')(batch['observations'],batch['value_goals'],params=params)
            vl=agent.expectile_loss(adv,q1-v1,agent.config['expectile']).mean()+agent.expectile_loss(adv,q2-v2,agent.config['expectile']).mean()
            al,ai=agent.actor_loss(batch,params,rng=key)
            value=(v1+v2)/2
            return vl+al,{'value/value_loss':vl,'value/v_mean':value.mean(),'value/v_min':value.min(),
                         'value/v_max':value.max(),**{'actor/'+k:v for k,v in ai.items()}}
        network,info=agent.network.apply_loss_fn(loss_fn=loss_fn)
        agent.target_update(network,'value')
        return agent.replace(network=network,rng=new_rng),info
    return update


def train(root,job,arm,output,steps=None):
    root,output=Path(root),Path(output)
    cfg=read(root/'config.json');p=policy_for(root,job,platform='gpu')
    from flax.core import FrozenDict
    from utils.datasets import Dataset
    from utils.env_utils import make_env_and_datasets
    from agents import agents
    scratch=arm.startswith('scratch_')
    steps=steps or (cfg['scratch_stability_steps'] if scratch else cfg['fine_tune_steps'])
    c=configured(p.config,arm)
    if arm in ('bounded_targets','scratch_bounded') and p.method!='gcivl': raise ValueError('GCIVL-only intervention')
    if arm=='goal_invariance' and p.record['env'].startswith('point'): raise ValueError('No goal nuisance dimensions in Point')
    p.agent=p.agent.replace(config=FrozenDict(c))
    if scratch:
        s,_=p.env.reset(seed=0,options={'task_id':1})
        p.agent=agents[p.method].create(p.record['seed'],np.asarray(s,np.float32)[None],
                    np.zeros((1,*p.env.action_space.shape),np.float32),c)
    env,data,val=make_env_and_datasets(p.record['env'],frame_stack=c['frame_stack'],
          seed=p.reproducibility['environment_seed'],dataset_dir=p.flags['dataset_dir'])
    env.close()
    ds=sampler_class(c['dataset_class'])(Dataset.create(seed=0,**data),c,rng=np.random.default_rng(0))
    vds=sampler_class(p.config['dataset_class'])(Dataset.create(seed=0,**val),p.config,rng=np.random.default_rng(0))
    del data,val
    seed=int(cfg['sampling_seed'])+p.record['seed']*100003
    index_rng=np.random.default_rng(seed);goal_rng=np.random.default_rng(seed+1);aug_rng=np.random.default_rng(seed+2)
    # Independent state indices preserve exact paired starts even if a goal sampler consumes a different RNG count.
    vb=vds.sample(c['batch_size'],rng=np.random.default_rng(seed+3),evaluation=True)
    validation=p.jax.jit(lambda a,b:a.total_loss(b,a.network.params,rng=p.jax.random.PRNGKey(123))[1])
    update=bounded_gcivl_update() if arm in ('bounded_targets','scratch_bounded') else lambda a,b:a.update(b)
    milestones=cfg['scratch_stability_milestones'] if scratch else cfg['training_milestones']
    milestones=sorted(set([int(x) for x in milestones if int(x)<=steps]+[int(steps)]))
    write(output/'protocol.json',{'job':job,'arm':arm,'steps':steps,'milestones':milestones,
        'from_scratch':scratch,'agent_config':c,'original_config':p.config,'checkpoint_sha256':p.record['checkpoint_sha256'],
        'devices':[str(x) for x in p.jax.devices()], 'visible_devices':__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
        'train_file_sha256':sha(Path(p.flags['dataset_dir'])/(p.record['env']+'.npz')),
        'sampler':'Common independent state-index stream; separate goals and nuisance streams. All arms have identical marginal native distribution in the continuation control; RNG is newly controlled, not exact continuation.',
        'goal_invariance':'Only final/value goal non-XY components resampled from train observations. Actual state, next_state, action, low_actor_goals and high_actor_targets remain intact.',
        'bounded_targets':'GCIVL twin Bellman targets clipped to [-1/(1-gamma),0]; outputs are not hard-clamped. Actor formula and target update otherwise unchanged.'})
    history=[];start=time.monotonic();index_hash=__import__('hashlib').sha256();changed=[]
    for step in range(1,steps+1):
        idx=ds.dataset.get_random_idxs(c['batch_size'],rng=index_rng)
        index_hash.update(idx.astype(np.int64).tobytes())
        batch=ds.sample(c['batch_size'],idxs=idx,rng=goal_rng)
        if arm=='goal_invariance':batch,changed=augment_goal_descriptions(batch,ds.dataset['observations'],aug_rng)
        p.agent,info=update(p.agent,batch)
        if step==1 or step%cfg['log_interval']==0 or step in milestones:
            metrics={k:float(np.asarray(v)) for k,v in info.items()}
            if not all(np.isfinite(x) for x in metrics.values()): raise FloatingPointError(f'Nonfinite training metric at {step}')
            vi={k:float(np.asarray(v)) for k,v in validation(p.agent,vb).items()}
            row={'step':step,'elapsed_seconds':time.monotonic()-start,'training':metrics,'native_validation':vi}
            history.append(row);write(output/'history.json',history)
            status(output,'running',stage='training',step=step,total=steps,elapsed_seconds=row['elapsed_seconds'])
        if step in milestones:
            save_training(p,output,step,arm,c,{'indices':index_rng.bit_generator.state,
                'goals':goal_rng.bit_generator.state,'augmentation':aug_rng.bit_generator.state},history[-1],scratch)
    write(output/'summary.json',{'job':job,'arm':arm,'updates':steps,'from_scratch':scratch,
        'seconds':time.monotonic()-start,'common_state_indices_sha256':index_hash.hexdigest(),
        'augmented_keys':changed,'checkpoints':milestones,'final_training':history[-1]['training'],
        'final_native_validation':history[-1]['native_validation']})
    p.env.close();status(output,'completed',stage='training',step=steps)
