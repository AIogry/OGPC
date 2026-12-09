"""Separate actor extraction, learned dynamics and local value errors in PointMaze.

This is an adaptive diagnostic, not a new trained method. It compares identical
failure states under a short intervention, then returns to the original policy.
"""
import argparse
from pathlib import Path
import time
import numpy as np

from .common import read, write, status, sha256
from .adapter import Policy
from .geometry import MazeGraph, summarize

CONDITIONS=('native','model_q','true_transition_value','bfs_prefix','gain2_prefix',
            'random_nudge_0','random_nudge_1','random_nudge_2')


def action_pool(native):
    angles=np.arange(16)*2*np.pi/16
    circle=np.stack([np.cos(angles),np.sin(angles)],axis=-1)
    corners=np.array([(x,y) for x in (-1.,0.,1.) for y in (-1.,0.,1.) if x or y])
    return np.concatenate([np.asarray(native)[None],np.zeros((1,2)),circle,corners]).astype(np.float32)


class Scores:
    def __init__(self,policy):
        jax=policy.jax;jnp=policy.jnp
        self.policy=policy
        def one_q(agent,s,g,a):
            if policy.method=='qrl':
                _,srep,grep=agent.network.select('value')(s,g,info=True)
                predicted=srep+agent.network.select('dynamics')(jnp.concatenate([srep,a],axis=-1))
                return -agent.network.select('value')(predicted,grep,is_phi=True)
            phi=agent.network.select('phi')(s,a)
            goal=agent.network.select('psi')(g)
            return -agent.distance(phi,goal).max(0)
        self.q=jax.jit(lambda agent,s,g,actions:jax.lax.map(lambda a:one_q(agent,s,g,a),actions))
        def one_v(agent,s,g):
            if policy.method=='qrl':return -agent.network.select('value')(s,g)
            return -agent.distance(agent.network.select('psi')(s),agent.network.select('psi')(g)).max(0)
        self.v=jax.jit(lambda agent,states,g:jax.lax.map(lambda s:one_v(agent,s,g),states))

    def model(self,s,g,actions):
        return np.asarray(self.q(self.policy.agent,np.asarray(s,np.float32),np.asarray(g,np.float32),actions))

    def next_values(self,states,g):
        return np.asarray(self.v(self.policy.agent,np.asarray(states,np.float32),np.asarray(g,np.float32)))


def snapshot(env):
    import mujoco
    e=env.unwrapped;kind=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(e.model,kind),float)
    mujoco.mj_getState(e.model,e.data,state,kind)
    elapsed=[];wrapped=env
    while True:
        if '_elapsed_steps' in vars(wrapped):elapsed.append((wrapped,int(wrapped._elapsed_steps)))
        if not hasattr(wrapped,'env'):break
        wrapped=wrapped.env
    return state,elapsed


def restore(env,state,elapsed):
    import mujoco
    mujoco.mj_setState(env.unwrapped.model,env.unwrapped.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    for wrapper,ticks in elapsed:wrapper._elapsed_steps=ticks


def inspect_actions(policy,env,state,goal,key,scorer,graph):
    native=np.asarray(policy.agent.sample_actions(np.asarray(state,np.float32),np.asarray(goal,np.float32),seed=key,temperature=0.))
    pool=action_pool(native);saved,elapsed=snapshot(env)
    next_states=[];hits=[];native_physical_error=None
    for action in pool:
        restore(env,saved,elapsed)
        nxt,_,_,_,info=env.step(action)
        next_states.append(nxt.copy());hits.append(bool(info['success']))
        if native_physical_error is None:
            next_integration,_=snapshot(env)
            # The first integration-state coordinate is simulation time.
            native_physical_error=float(np.max(np.abs(next_integration[1:]-saved[1:])))
    # Repeat the native action from the exact same full simulator state.
    restore(env,saved,elapsed)
    repeated,*_=env.step(pool[0])
    repeat_error=float(np.max(np.abs(repeated-next_states[0])))
    if repeat_error>1e-10:raise ValueError(f'Counterfactual simulator reset not exact: {repeat_error}')
    restore(env,saved,elapsed)
    model=scorer.model(state,goal,pool);actual=scorer.next_values(next_states,goal)
    # Immediate successful transitions dominate in the physical lookahead arm.
    actual=np.where(hits,0.,actual)
    differences=model[:,None]-model[None,:];true_diff=actual[:,None]-actual[None,:]
    valid=np.triu(np.ones(differences.shape,bool),1)&(np.abs(true_diff)>1e-3)
    correct=(differences*true_diff)>0
    model_index=int(np.argmax(model));actual_index=int(np.argmax(actual))
    return pool,model_index,actual_index,{
      'observation':state,'goal':goal,'actions':pool,'model_q':model,'true_next_state_value':actual,
      'native_model_rank':int(np.sum(model>model[0]+1e-4)+1),
      'native_true_next_value_rank':int(np.sum(actual>actual[0]+1e-4)+1),
      'model_best_gain_over_native':float(model[model_index]-model[0]),
      'true_next_value_best_gain_over_native':float(actual[actual_index]-actual[0]),
      'model_selected_true_next_value_gain':float(actual[model_index]-actual[0]),
      'model_vs_true_next_value_ordering':float(np.mean(correct[valid])) if valid.any() else None,
      'model_choice':model_index,'true_transition_value_choice':actual_index,
      'native_action_xy_displacement':float(np.linalg.norm(next_states[0][:2]-state[:2])),
      'native_full_state_change_excluding_time':native_physical_error,
      'native_non_goal_fixed_point_exact':bool(native_physical_error==0 and not hits[0]),
      'max_candidate_xy_displacement':float(np.max(np.linalg.norm(np.asarray(next_states)[:,:2]-state[:2],axis=-1))),
      'repeat_error':repeat_error,
      'scope':'Model-Q versus value of exact simulator one-step successors; the value remains learned, so this is not a true-return oracle.'}


def select_cases(records,observations,offsets):
    selected=[]
    for task in range(1,6):
        for success,limit in ((False,2),(True,1)):
            rows=[(i,row) for i,row in enumerate(records) if row['task']==task and row['success']==success][:limit]
            for i,row in rows:
                obs=observations[offsets[i]:offsets[i+1]]
                ticks=min(100,max(0,len(obs)-102))
                if not success:
                    for t in range(25,min(500,len(obs)-75),25):
                        if np.max(np.linalg.norm(obs[t:t+50,:2]-obs[t,:2],axis=-1))<.15:
                            ticks=t;break
                selected.append({'record_index':i,'task':task,'episode':row['episode'],
                                  'native_success':success,'intervention_step':ticks})
    return selected


def run(policy,campaign,output,prefix=25,case_limit=None,continuation_limit=None,native_phase='native_cpu'):
    native=campaign/native_phase/policy.record['id']
    records=read(native/'records.json')
    with np.load(native/'trajectories.npz') as data:
        obs=data['observations'];actions=data['actions'];oo=data['observation_offsets'];ao=data['action_offsets']
    cases=select_cases(records,obs,oo)
    if case_limit:cases=cases[:case_limit]
    output.mkdir(parents=True,exist_ok=False)
    status(output,'running',stage='point_counterfactual',job=policy.record['id'])
    write(output/'protocol.json',{'created_from':str(native),'native_records_sha256':sha256(native/'records.json'),
        'checkpoint_sha256':policy.record['checkpoint_sha256'],'prefix_steps':prefix,'cases':cases,
        'selection':'First two failures and first success per task in original episode order; earliest 50-step stall before500 else step100.',
        'conditions':list(CONDITIONS),
        'scope':'Selected-case diagnosis, not full-population success. Original policy after the intervention. True transition and BFS arms use privileged simulator/map.',
        'continuation_limit':continuation_limit})
    scorer=Scores(policy);graph=MazeGraph(policy.env);rows=[];action_audits=[];started=time.monotonic()
    for case_no,case in enumerate(cases):
        i=case['record_index'];base=records[i];ticks=case['intervention_step']
        original_actions=actions[ao[i]:ao[i+1]];original_observations=obs[oo[i]:oo[i+1]]
        for condition in CONDITIONS:
            env=policy.make_env();state,info=env.reset(seed=base['env_seed'],options={'task_id':base['task']})
            goal=np.asarray(info['goal']);key=policy.jax.random.PRNGKey(base['actor_seed'])
            for t in range(ticks):
                key,_=policy.jax.random.split(key)
                state,*_=env.step(original_actions[t])
            reconstruction_error=float(np.max(np.abs(np.asarray(state)-original_observations[ticks])))
            if reconstruction_error>1e-5:raise ValueError(f'Native replay reconstruction changed: {reconstruction_error}')
            trajectory=[state.copy()];done=False;steps=0
            noise=np.random.default_rng(np.random.SeedSequence([173323,base['task'],base['episode'],
                         policy.record['seed'],int(condition[-1]) if condition.startswith('random_nudge_') else 0]))
            if condition=='native':
                _,_,_,audit=inspect_actions(policy,env,state,goal,key,scorer,graph)
                action_audits.append({**case,**audit})
            while not done:
                key,action_key=policy.jax.random.split(key)
                native_action=np.asarray(policy.agent.sample_actions(np.asarray(state,np.float32),np.asarray(goal,np.float32),seed=action_key,temperature=0.))
                action=native_action
                if steps<prefix:
                    if condition in ('model_q','true_transition_value'):
                        pool,mi,ti,_=inspect_actions(policy,env,state,goal,action_key,scorer,graph)
                        action=pool[mi if condition=='model_q' else ti]
                    elif condition=='bfs_prefix':
                        path=graph.path(state,goal)
                        target=goal[:2] if len(path)<=1 else graph.center(path[1])
                        action=np.clip((target-state[:2])/.2,-1,1).astype(np.float32)
                    elif condition=='gain2_prefix':
                        action=np.clip(2*native_action,-1,1)
                    elif condition.startswith('random_nudge_'):
                        action=noise.uniform(-1,1,2).astype(np.float32)
                state,_,terminated,truncated,info=env.step(action)
                trajectory.append(state.copy());steps+=1;done=terminated or truncated
                if continuation_limit and steps>=prefix+continuation_limit:break
            row={**case,'condition':condition,'success':bool(info['success']),
                 'terminated':bool(terminated),'truncated':bool(truncated),
                 'reconstruction_error':reconstruction_error,'total_steps':ticks+steps,
                 **graph.audit(np.asarray(trajectory),goal)}
            if condition=='native' and not continuation_limit:
                row['matches_recorded_outcome']=(row['success']==base['success'] and row['total_steps']==base['steps'])
                if not row['matches_recorded_outcome']:raise ValueError('Native counterfactual continuation does not reproduce original.')
            np.savez_compressed(output/f'case_{case_no:03d}_{condition}.npz',observations=np.asarray(trajectory),goal=goal)
            rows.append(row);env.close()
        status(output,'running',stage='point_counterfactual',done=case_no+1,total=len(cases))
    write(output/'action_audits.json',action_audits);write(output/'records.json',rows)
    summary={'job':policy.record['id'],'cases':len(cases),'by_condition':{c:{
      'successes':sum(r['success'] for r in rows if r['condition']==c),
      'selected_failure_successes':sum(r['success'] for r in rows if r['condition']==c and not r['native_success']),
      'selected_failures':sum(not r['native_success'] for r in rows if r['condition']==c),
      'mean_final_grid_distance':float(np.mean([r['final_grid_distance'] for r in rows if r['condition']==c]))}
      for c in CONDITIONS},
      'native_reproduction_all':None if continuation_limit else all(r['matches_recorded_outcome'] for r in rows if r['condition']=='native'),
      'model_q_ordering':summarize([x['model_vs_true_next_value_ordering'] for x in action_audits]),
      'seconds':time.monotonic()-started,'scope':'Shortened implementation preflight only.' if continuation_limit else 'Selected cases; compare paired actual outcomes, do not extrapolate a population success rate.'}
    write(output/'summary.json',summary);status(output,'completed',stage='point_counterfactual',job=policy.record['id'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--job',required=True)
    p.add_argument('--output',type=Path);p.add_argument('--platform',default='gpu');p.add_argument('--case-limit',type=int)
    p.add_argument('--prefix',type=int,default=25);p.add_argument('--continuation-limit',type=int)
    p.add_argument('--native-phase',default='native_cpu')
    args=p.parse_args();record=next(r for r in read(args.campaign/'inventory.json')['selected'] if r['id']==args.job)
    if not record['env'].startswith('pointmaze') or record['method'] not in ('qrl','mqe'):
        raise ValueError('This diagnostic is defined only for QRL/MQE PointMaze.')
    output=args.output or args.campaign/'point_counterfactual'/record['id']
    if output.exists():raise FileExistsError(output)
    policy=Policy(record,args.platform)
    try:run(policy,args.campaign,output,args.prefix,args.case_limit,args.continuation_limit,args.native_phase)
    except BaseException as error:
        if output.exists():status(output,'failed',job=record['id'],error=repr(error))
        raise
    finally:policy.env.close()


if __name__=='__main__':main()
