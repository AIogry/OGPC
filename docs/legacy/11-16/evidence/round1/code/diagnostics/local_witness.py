"""Local controllability tests with current-simulator action-sequence witnesses.

The target is the actual endpoint of replayed heldout actions, not an assumed
state reached by the dataset in a different runtime. Replay must confirm it.
"""
import numpy as np
from .common import write, status


def initialize(env,data,index,seed,goal=None):
    env.reset(seed=seed,options={'task_id':1})
    env.unwrapped.set_state(data['qpos'][index].astype(float),data['qvel'][index].astype(float))
    if goal is not None:env.unwrapped.set_goal(goal_xy=goal[:2])
    return np.asarray(env.unwrapped.get_ob()).copy()


def run(policy,output,config):
    data=policy.load_validation();rng=np.random.default_rng(173324);env=policy.env;cases=[];rows=[]
    for horizon in (25,50):
        episode_ids=rng.permutation(len(data['ends']));accepted=0
        for episode in episode_ids:
            lo,hi=int(data['starts'][episode]),int(data['ends'][episode])
            if hi-lo<=horizon:continue
            for attempt in range(8):
                index=int(rng.integers(lo,hi-horizon));seed=173324+index
                initial=initialize(env,data,index,seed)
                witness_actions=np.asarray(data['actions'][index:index+horizon],np.float32)
                for action in witness_actions:
                    target,*_=env.step(np.clip(action,-1,1))
                target=np.asarray(target).copy()
                if np.linalg.norm(initial[:2]-target[:2])>1.5*env.unwrapped._goal_tol:break
            else:continue
            case={'case':len(cases),'episode':int(episode),'index':index,'horizon':horizon,'seed':seed,
                  'initial':initial,'goal':target,'xy_displacement':float(np.linalg.norm(initial[:2]-target[:2]))}
            # A physical witness must succeed under the same reset, goal and runtime.
            restored=initialize(env,data,index,seed,target)
            if not np.array_equal(initial,restored):raise ValueError('Local witness reset is not exact.')
            reference_hit=None
            for t,action in enumerate(witness_actions,1):
                _,_,_,_,info=env.step(np.clip(action,-1,1))
                if info['success']:reference_hit=t;break
            if reference_hit is None:raise ValueError('Action sequence failed to witness its own endpoint.')
            case['witness_first_hit']=reference_hit;cases.append(case);accepted+=1
            variants=('native','teacher') if policy.high is not None else ('native',)
            for variant in variants:
                state=initialize(env,data,index,seed,target);key=policy.jax.random.PRNGKey(seed)
                hit=None;trace=[state.copy()]
                for t in range(1,4*horizon+1):
                    key,action_key=policy.jax.random.split(key)
                    targets=np.repeat(target[None],policy.m,axis=0)[None] if variant=='teacher' else None
                    action=policy.actions(state[None],target[None],np.asarray(action_key)[None],targets)[0]
                    state,_,terminated,truncated,info=env.step(action);trace.append(state.copy())
                    if info['success']:hit=t;break
                    if terminated or truncated:break
                rows.append({'case':case['case'],'variant':variant,'horizon':horizon,'first_hit':hit,
                    'success_within_H':hit is not None and hit<=horizon,
                    'success_within_2H':hit is not None and hit<=2*horizon,
                    'success_within_4H':hit is not None,
                    'final_xy_error':float(np.linalg.norm(state[:2]-target[:2]))})
                np.savez_compressed(output/f'case_{case["case"]:03d}_{variant}.npz',observations=np.asarray(trace),goal=target)
            if accepted>=24:break
        status(output,'running',stage='local_witness',horizon=horizon,cases=accepted)
    write(output/'cases.json',cases);write(output/'records.json',rows)
    summary={'job':policy.record['id'],'witnesses':len(cases),'witnesses_all_verified':True,
      'by_variant_horizon':{variant:{str(h):{name:sum(r[name] for r in rows if r['variant']==variant and r['horizon']==h)
         for name in ('success_within_H','success_within_2H','success_within_4H')}
         for h in (25,50)} for variant in sorted({r['variant'] for r in rows})},
      'count_by_horizon':{str(h):sum(c['horizon']==h for c in cases) for h in (25,50)},
      'scope':'Heldout starts; reachable targets constructed by 25/50 actual actions in frozen simulator and independently replay-verified. Native policy versus same low controller supplied the true target. Budget4H; no training; not official task success.',
      'teacher_interface':'HIQL/OTA low actor receives real target; CoGHP teacher chain repeats terminal target, consistent with near-goal truncated chains. Flat methods have no separate low actor.'}
    write(output/'summary.json',summary);status(output,'completed',stage='local_witness',job=policy.record['id'])
