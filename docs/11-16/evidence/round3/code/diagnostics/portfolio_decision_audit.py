"""Independently reconstruct portfolio selections and sampled executed actions."""
import argparse
import os
from pathlib import Path
import numpy as np
from .common import read,write,sha256,stamp
from .flat_decode_audit import _sample_executed


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    root=p.parse_args().campaign.resolve();out=root/'analysis/portfolio_decisions.json'
    if out.exists():raise FileExistsError(out)
    os.environ['JAX_PLATFORMS']='cpu'
    from .adapter import Policy
    records=read(root/'inventory.json')['selected'];config=read(root/'config.json')
    selected=[x for x in read(root/'promotion_decisions.json')['decisions'] if x['promoted'] and x['kind']!='graph_policy']
    results=[];total=0
    for decision in selected:
        method=decision['method'];policies=[Policy(next(x for x in records if x['method']==method and x['seed']==seed),platform='cpu') for seed in (0,1,2)]
        jax=policies[0].jax
        @jax.jit
        def stream(seed):
            def one(key,_):
                a,b=jax.random.split(key);return a,b
            return jax.lax.scan(one,jax.random.PRNGKey(seed),None,length=1000)[1]
        phases=['confirm_'+method+'_'+x+'_cpu' for x in (decision['kind'],'fixed1','fixed2')]+['control_fast_periodic_cpu','control_action_mean_cpu']
        try:
            for phase in phases:
                job=method+'__pointmaze-giant-navigate-v0__s0';folder=root/phase/job;rows=read(folder/'records.json');kind=read(folder/'summary.json')['diagnostic']
                with np.load(folder/'trajectories.npz') as z:
                    states=z['observations'];actions=z['actions'];oo=z['observation_offsets'];ao=z['action_offsets']
                sample=_sample_executed(oo,ao,rows,len(states),len(actions),96,173343)
                x=states[sample['observation_index']];g=np.asarray([rows[i]['goal'] for i in sample['episode_record_index']],np.float32)
                keys={i:np.asarray(stream(np.uint32(rows[i]['actor_seed']))) for i in np.unique(sample['episode_record_index'])}
                key=np.stack([keys[i][t] for i,t in zip(sample['episode_record_index'],sample['episode_timestep'])]);choice=[];switch_checks=0
                for i in np.unique(sample['episode_record_index']):
                    length=int(ao[i+1]-ao[i]);trace=states[oo[i]:oo[i+1]]
                    if kind=='stalled':
                        switches=[];last=0
                        for t in range(config['portfolio_stall_window'],length):
                            if t-last>=config['portfolio_cooldown'] and np.linalg.norm(trace[t,:2]-trace[t-config['portfolio_stall_window'],:2])<config['portfolio_stall_displacement']:
                                switches.append(t);last=t
                    elif kind=='periodic':switches=list(range(config['portfolio_period'],length,config['portfolio_period']))
                    elif kind=='fast_periodic':switches=list(range(1,length))
                    else:switches=[]
                    if switches!=rows[i]['diagnostic']['switch_steps']:raise ValueError('Switch schedule does not reproduce from recorded states.')
                    switch_checks+=1
                for i,t in zip(sample['episode_record_index'],sample['episode_timestep']):
                    if kind.startswith('fixed'):which=int(kind[-1])
                    elif kind=='action_mean':which=-1
                    elif kind=='fast_periodic':which=int(t%3)
                    elif kind=='periodic':which=int(t//config['portfolio_period']%3)
                    else:which=int(np.searchsorted(rows[i]['diagnostic']['switch_steps'],t,side='right')%3)
                    choice.append(which)
                candidates=np.stack([np.asarray(policy.native(np.asarray(x,np.float32),g,key)) for policy in policies])
                prediction=candidates.mean(0) if kind=='action_mean' else candidates[np.asarray(choice),np.arange(len(choice))]
                error=np.max(np.abs(prediction-actions[sample['action_index']]),axis=1)
                if np.any(error>1e-6):raise ValueError(f'Portfolio action mismatch: {method}/{phase}: {error.max()}')
                results.append({'method':method,'phase':phase,'kind':kind,'sampled_actions':len(choice),
                   'episodes_with_schedule_recomputed':switch_checks,'max_action_error':float(error.max()),
                   'trajectory_sha256':sha256(folder/'trajectories.npz'),'records_sha256':sha256(folder/'records.json')})
                total+=len(choice);print('AUDITED',method,kind,len(choice),flush=True)
        finally:
            for policy in policies:policy.env.close()
    write(out,{'verified_at':stamp(),'passed':True,'sampled_actions':total,'conditions':results,
      'scope':'CPU reconstruction from saved pre-action observations, true final goals, original PRNG streams and independently derived selection rules; tolerance1e-6. No environment stepping or parameter updates.'})


if __name__=='__main__':main()
