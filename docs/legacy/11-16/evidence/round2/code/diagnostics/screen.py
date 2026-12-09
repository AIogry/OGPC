"""Discriminative static probes with separately labelled truths and proxies."""
import numpy as np

from .common import write, sha256, status
from .geometry import MazeGraph, summarize


def screen(policy, output, config):
    status(output,'running',stage='load_validation',job=policy.record['id'])
    data=policy.load_validation();obs=data['observations'];rng=np.random.default_rng(config['probe_seed'])
    graph=MazeGraph(policy.env);n=int(config['screen_queries'])
    valid=np.flatnonzero(~data['terminals'])
    ids=rng.choice(valid,n,replace=False);gids=rng.choice(valid,n,replace=False);zids=rng.choice(valid,n,replace=False)
    s,g,z=obs[ids],obs[gids],obs[zids]
    values=np.asarray(policy.value(s,g));self_values=np.asarray(policy.value(s,s))
    result={'job':policy.record['id'],'method':policy.method,'env':policy.record['env'],
      'checkpoint_sha256':policy.record['checkpoint_sha256'],'validation_sha256':sha256(data['path']),
      'queries':n,'value_convention':'larger is better; quasimetric values are negated distances',
      'value_self':summarize(self_values),'value_random':summarize(values),
      'self_not_preferred_fraction':float(np.mean(values>self_values+1e-4)),
      'self_note':'V(s,s)=0 is a learned terminal desideratum for IVL, not an architectural identity; for distances tiny diagonal epsilon is allowed.'}
    status(output,'running',stage='value_and_actions',job=policy.record['id'])
    if policy.method in ('qrl','mqe'):
        dsg=-values;dsz=-np.asarray(policy.value(s,z));dzg=-np.asarray(policy.value(z,g))
        excess=dsg-dsz-dzg;tol=1e-4+1e-5*(np.abs(dsg)+np.abs(dsz)+np.abs(dzg))
        result['quasimetric_hard_invariants']={'negative_distance_count':int(np.sum(dsg < -1e-5)),
            'self_abs_max':float(np.max(np.abs(self_values))),
            'triangle_violations':int(np.sum(excess>tol)),'trials':n,'triangle_excess':summarize(excess),
            'interpretation':'Architectural geometry, not certification of true environment reachability or optimality.'}
    horizons={}
    for h in (1,5,25,50,100,500):
        target=np.minimum(ids+h,data['ends'][data['episode'][ids]])
        dv=np.asarray(policy.value(s,obs[target]));progress=np.asarray(policy.value(obs[np.minimum(ids+1,target)],obs[target]))-dv
        horizons[str(h)]={'value':summarize(dv),'one_step_value_progress':summarize(progress),
                          'negative_progress_fraction':float(np.mean(progress < -1e-4))}
    result['observed_future']=horizons
    keys=np.stack([np.asarray(policy.jax.random.PRNGKey(int(i))) for i in range(n)])
    actions=policy.actions(s,g,keys)
    singles=np.stack([np.asarray(policy.agent.sample_actions(s[i],g[i],seed=keys[i],temperature=0.)) for i in range(min(8,n))])
    result['action_validity']={'finite':bool(np.isfinite(actions).all()),'max_absolute':float(np.max(np.abs(actions))),
                              'clipped_fraction':float(np.mean(np.abs(actions)>=.999)),
                              'batched_vs_single_max_error':float(np.max(np.abs(actions[:len(singles)]-singles)))}
    if not np.array_equal(actions[:len(singles)],singles):
        raise ValueError('Mapped native actions differ from original scalar implementation; resolve before rollouts.')
    altered=g.copy();altered[:,2:]=obs[zids,2:]
    other=policy.actions(s,altered,keys)
    other_value=np.asarray(policy.value(s,altered))
    result['goal_nuisance']={'observation_dim':obs.shape[1],
        'same_xy_exact':bool(np.array_equal(g[:,:2],altered[:,:2])),
        'action_l2_difference':summarize(np.linalg.norm(actions-other,axis=-1)),
        'value_abs_difference':summarize(np.abs(values-other_value)),
        'scope':'Exact equivalence for environment XY success predicate; body goal components from real validation states. Policy sensitivity is not by itself a failure claim.'}
    # Candidate states are real observations, so geometry is not confounded by invented wall states.
    da=np.array([graph.distance(x,goal) for x,goal in zip(s,g)])
    db=np.array([graph.distance(x,goal) for x,goal in zip(z,g)])
    vz=np.asarray(policy.value(z,g));mask=np.isfinite(da)&np.isfinite(db)&(np.abs(da-db)>=4)
    signs=(values-vz)*(db-da)
    result['geometric_ranking']={'eligible_pairs':int(mask.sum()),
        'correct_fraction':float(np.mean(signs[mask]>0)) if mask.any() else None,
        'tie_fraction':float(np.mean(np.abs(values[mask]-vz[mask])<1e-5)) if mask.any() else None,
        'label':'BFS cell-distance proxy, >=4-cell separation; different body states; NOT a true return ordering guarantee.'}
    if policy.high is not None:
        reps=np.asarray(policy.high(s,g,keys))
        teacher_index=np.minimum(ids+int(policy.config.get('subgoal_steps',25)),data['ends'][data['episode'][ids]])
        teacher=np.asarray(policy.goal_rep(s,obs[teacher_index]))
        result['proposal']={'norm':summarize(np.linalg.norm(reps,axis=-1)),
             'nearest_teacher_rep_squared_error':summarize(np.mean((reps[:,-1]-teacher)**2,axis=-1)),
             'scope':'Error to one recorded near-future target, not proof that all alternate plans are incorrect.'}
    # Reconstruct real physics rather than treating the observation as qpos/qvel (Humanoid is 69D).
    replay=[];restore=[];e=policy.env
    for i in ids[:int(config['replay_queries'])]:
        if i==0 or data['terminals'][i-1] or data['terminals'][i+1]:continue
        row={'index':int(i),'offsets':{}}
        for offset in (-1,0,1):
            e.reset(seed=int(i),options={'task_id':1})
            e.unwrapped.set_state(data['qpos'][i].astype(float),data['qvel'][i].astype(float))
            restored=np.asarray(e.unwrapped.get_ob());restore.append(np.max(np.abs(restored-obs[i])))
            nxt,*_=e.step(data['actions'][i+offset].copy())
            row['offsets'][str(offset)]={'xy_error':float(np.linalg.norm(nxt[:2]-obs[i+1,:2])),
                'observation_rmse':float(np.sqrt(np.mean((nxt-obs[i+1])**2)))}
        replay.append(row)
    result['replay']={'restored_observation_max_error':summarize(restore),
        'by_action_offset':{str(o):{metric:summarize([row['offsets'][str(o)][metric] for row in replay])
                                  for metric in ('xy_error','observation_rmse')} for o in (-1,0,1)},
        'scope':'Float32 stored qpos/qvel restoration plus current simulator; offsets distinguish indexing error from reconstruction/runtime drift.'}
    np.savez_compressed(output/'screen_arrays.npz',indices=ids,goal_indices=gids,third_indices=zids,
         values=values,self_values=self_values,actions=actions,altered_goal_actions=other,
         altered_goal_values=other_value,grid_a=da,grid_b=db,values_b=vz)
    write(output/'replay_records.json',replay)
    write(output/'summary.json',result)
    status(output,'completed',stage='screen',job=policy.record['id'])
    return result
