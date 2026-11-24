"""Replay saved native-policy traces through their checkpoint and simulator."""
import copy
import pickle
from pathlib import Path
import numpy as np
from impls.utils.baseline_support import read,write,sha,status,policy_for,stamp


def audit_model(root, model, selections, output):
    import flax.serialization
    from flax.core import FrozenDict
    root,output=Path(root),Path(output);p=policy_for(root,model,platform='cpu')
    original_agent=p.agent;original_config=copy.deepcopy(p.config);rows=[]
    env=p.make_env();budget=int(env.spec.max_episode_steps)
    @p.jax.jit
    def keys(seed):
        def step(key,_):
            next_key,action_key=p.jax.random.split(key)
            return next_key,action_key
        return p.jax.lax.scan(step,p.jax.random.PRNGKey(seed),None,length=budget)[1]
    for item in selections:
        job=item['job'];out=root/'jobs'/job['id']
        if sha(out/'records.json')!=item['records_sha256']:
            raise ValueError('Recorded replay selection changed after registration')
        p.agent=original_agent;p.config=copy.deepcopy(original_config)
        checkpoint=Path(p.record['checkpoint'])
        if job.get('trained_job'):
            checkpoint=root/'jobs'/job['trained_job']/f"checkpoint_{job['checkpoint_step']}.pkl"
            side=read(checkpoint.with_suffix('.json'))
            if sha(checkpoint)!=side['sha256'] or side['original_checkpoint_sha256']!=p.record['checkpoint_sha256']:
                raise ValueError('Replay checkpoint lineage mismatch')
            with checkpoint.open('rb') as f:payload=pickle.load(f)
            template=original_agent.replace(config=FrozenDict(payload['agent_config']))
            p.agent=p.jax.device_put(flax.serialization.from_state_dict(template,payload['agent']))
            p.config=copy.deepcopy(payload['agent_config'])
        records=read(out/'records.json')
        with np.load(out/'trajectories.npz') as z:
            for index in item['case_indices']:
                record=records[index]
                obs=z['observations'][z['observation_offsets'][index]:z['observation_offsets'][index+1]].copy()
                acts=z['actions'][z['action_offsets'][index]:z['action_offsets'][index+1]].copy()
                action_keys=np.asarray(keys(np.uint32(record['actor_seed'])))[:len(acts)]
                expected=[]
                for at in range(0,len(acts),16):
                    s=obs[at:min(at+16,len(acts))];k=action_keys[at:at+len(s)];n=len(s)
                    if n<16:
                        s=np.concatenate([s,np.repeat(s[-1:],16-n,axis=0)])
                        k=np.concatenate([k,np.repeat(k[-1:],16-n,axis=0)])
                    goals=np.repeat(np.asarray(record['policy_goal'])[None],16,axis=0)
                    expected.append(p.actions(s,goals,k)[:n])
                predicted=np.concatenate(expected)
                action_error=float(np.max(np.abs(predicted-acts)))
                if action_error>1e-6:raise AssertionError(f'Checkpoint did not produce recorded actions: {job["id"]}: {action_error}')
                state,info=env.reset(seed=record['env_seed'],options={'task_id':record['task']})
                if not np.array_equal(np.asarray(info['goal']),np.asarray(record['goal'])):
                    raise AssertionError('Replayed environment goal differs')
                state_error=float(np.max(np.abs(np.asarray(state,np.float32)-obs[0])))
                if state_error!=0.:raise AssertionError('Replayed initial state differs')
                ended=False
                for t,action in enumerate(acts):
                    state,_,terminated,truncated,info=env.step(action)
                    state_error=max(state_error,float(np.max(np.abs(np.asarray(state,np.float32)-obs[t+1]))))
                    if state_error!=0.:raise AssertionError(f'Simulator trace differs: {job["id"]}, step{t+1}, error{state_error}')
                    ended=bool(terminated or truncated)
                    if ended and t+1!=len(acts):raise AssertionError('Replayed episode ended earlier')
                if not ended or bool(info['success'])!=record['success']:
                    raise AssertionError('Replayed terminal outcome differs')
                rows.append({'job':job['id'],'task':record['task'],'episode':record['episode'],
                    'success':record['success'],'steps':len(acts),'action_max_abs_error':action_error,
                    'actions_bitwise_equal':bool(np.array_equal(predicted,acts)),
                    'simulator_observations_bitwise_equal':True,'checkpoint_sha256':sha(checkpoint),
                    'records_sha256':sha(out/'records.json')})
        status(output,'running',stage='replay_audit',completed_conditions=len({r['job'] for r in rows}),cases=len(rows))
    env.close();p.env.close()
    result={'passed':True,'verified_at':stamp(),'model':model,'rows':rows,
        'max_action_error':max(r['action_max_abs_error'] for r in rows),
        'steps_replayed':sum(r['steps'] for r in rows),
        'scope':'Outcome-stratified integrity sample, not a performance estimate. All selected recorded actions recomputed from their exact checkpoint; all selected states reproduced by simulator reset/step. No training updates.'}
    write(output/'summary.json',result);status(output,'completed',cases=len(rows),steps=result['steps_replayed'])
