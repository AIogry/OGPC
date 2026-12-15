"""Paired rollouts: native reference, equivalent-goal nuisance, privileged route scaffold."""
import time
import csv
import numpy as np

from impls.runtime.artifacts import write, status
from impls.evaluation.geometry import MazeGraph, summarize


def episode_seeds(policy,task,episode):
    from impls.evaluation.episodes import derive_seed
    base=policy.reproducibility['eval_seed']
    task_seed=derive_seed(base,task)
    return derive_seed(task_seed,episode,0),derive_seed(task_seed,episode,1)


def make_tasks(policy,count,episode_start=0):
    rows=[]
    for task in range(1,policy.env.unwrapped.num_tasks+1):
        for episode in range(episode_start,episode_start+count):
            env_seed,actor_seed=episode_seeds(policy,task,episode)
            rows.append({'task':task,'episode':episode,'env_seed':env_seed,'actor_seed':actor_seed})
    return rows


def goal_variants(policy):
    env=policy.make_env();goals={}
    for task in range(1,env.unwrapped.num_tasks+1):
        _,info=env.reset(seed=910001+task,options={'task_id':task})
        goals[task]=np.asarray(info['goal']).copy()
    env.close()
    return goals


def route_targets(policy,graph,state,goal,lookahead=None):
    """Environment BFS gives positions; final goal supplies a consistent valid body prototype.

    This privileged diagnostic deliberately replaces high-level routing. A
    negative result may reflect the command interface/body prototype, so it is
    not an upper bound on what the low controller could do.
    """
    path=graph.path(state,goal)
    targets=[]
    for j in range(policy.m,0,-1):
        target=np.asarray(goal).copy()
        if lookahead is not None and path:
            remaining=float(lookahead)*j;point=np.asarray(state[:2]).copy()
            vertices=[graph.center(cell) for cell in path[1:-1]]+[np.asarray(goal[:2])]
            for vertex in vertices:
                delta=vertex-point;distance=float(np.linalg.norm(delta))
                if distance>remaining:
                    point=point+delta*(remaining/distance);break
                remaining-=distance;point=vertex
            target[:2]=point
        elif len(path)>j:target[:2]=graph.center(path[j])
        targets.append(target)
    return np.stack(targets)


def run(policy,output,config,variant='native',episode_count=None,oracle_lookahead=None,episode_start=0,initializer=None,
        *,task_rows=None,reset_options=None,step_limit=None,save_physical_xy=False,goal_provider=None,
        audit_native_reproduction=True):
    if goal_provider is not None and variant != 'generalization':
        raise ValueError('A per-step policy goal requires the generalization rollout')
    jax=policy.jax;count=episode_count or config['episodes_per_task']
    tasks=make_tasks(policy,count,episode_start) if task_rows is None else task_rows
    batch_size=int(config['rollout_batch_size'])
    envs=[policy.make_env() for _ in range(batch_size)];graph=MazeGraph(envs[0])
    aliases=goal_variants(policy) if variant=='goal_alias' or task_rows is None else {}
    physical_xy=[]
    records=[];all_obs=[];all_actions=[];offsets=[0];action_offsets=[0]
    started=time.monotonic()
    def split(keys):
        pairs=jax.vmap(jax.random.split)(keys)
        return pairs[:,0],pairs[:,1]
    split=jax.jit(split)
    try:
        for start in range(0,len(tasks),batch_size):
            jobs=tasks[start:start+batch_size];n=len(jobs)
            states=[];goals=[];keys=[];history=[];action_history=[];contexts=[];active=np.arange(batch_size)<n
            elapsed=np.zeros(batch_size,int);success=np.zeros(batch_size,bool);peak_height=np.full(batch_size,np.nan)
            env_term=np.zeros(batch_size,bool);env_trunc=np.zeros(batch_size,bool)
            for i in range(batch_size):
                job=jobs[min(i,n-1)]
                options=reset_options(job) if reset_options else {'task_id':job['task']}
                s,info=envs[i].reset(seed=job['env_seed'],options=options)
                context={}
                if initializer is not None:s,info,context=initializer(envs[i],s,info,job)
                contexts.append(context)
                states.append(s);goals.append(np.asarray(info['goal']).copy());keys.append(jax.random.PRNGKey(job['actor_seed']))
                history.append([np.asarray(s).copy()]);action_history.append([])
            states=np.asarray(states);goals=np.asarray(goals);keys=np.asarray(keys)
            if hasattr(policy,'reset_diagnostic'):policy.reset_diagnostic(jobs)
            policy_goals=goals.copy()
            if variant=='goal_alias':
                for i,job in enumerate(jobs):policy_goals[i,2:]=aliases[job['task']][2:]
                assert np.array_equal(policy_goals[:,:2],goals[:,:2])
            if variant not in ('native','goal_alias','oracle_route','action_gain2','flat_decode','generalization'):
                raise ValueError(variant)
            while active.any():
                keys,action_keys=split(keys)
                targets=np.stack([route_targets(policy,graph,s,g,oracle_lookahead) for s,g in zip(states,goals)]) if variant=='oracle_route' else None
                command_goals=policy_goals
                live=np.flatnonzero(active)
                if goal_provider is not None:
                    command_goals=policy_goals.copy()
                    command_goals[live]=goal_provider(states[live],goals[live],start+live,elapsed[live])
                actions=policy.actions(states,command_goals,action_keys,targets)
                if variant=='action_gain2':actions=np.clip(2*actions,-1,1)
                if not np.isfinite(actions).all():raise FloatingPointError('Nonfinite policy action.')
                for i in live:
                    nxt,_,terminated,truncated,info=envs[i].step(actions[i])
                    action_history[i].append(actions[i].copy());history[i].append(np.asarray(nxt).copy());states[i]=nxt
                    elapsed[i]+=1
                    if terminated or truncated or (step_limit is not None and elapsed[i]>=step_limit):
                        success[i]=bool(info['success']);active[i]=False
                        env_term[i]=terminated;env_trunc[i]=truncated
            for i,job in enumerate(jobs):
                obs=np.asarray(history[i],np.float32);acts=np.asarray(action_history[i],np.float32)
                row={**job,'variant':variant,'success':bool(success[i]),'goal':goals[i],
                     'policy_goal':policy_goals[i], 'initial_state':obs[0],
                     **graph.audit(obs,goals[i]),
                     'action_clip_fraction':float(np.mean(np.abs(acts)>=.999))}
                row.update(contexts[i])
                if save_physical_xy:
                    physical_xy.append(np.asarray(history[i],dtype=np.float64)[:,:2].copy())
                    row.update(environment_terminated=bool(env_term[i]),environment_truncated=bool(env_trunc[i]))
                if hasattr(policy,'episode_metadata'):row['diagnostic']=policy.episode_metadata(i,int(elapsed[i]))
                if policy.record['env'].startswith('antmaze'):
                    row['low_body_height_fraction']=float(np.mean(obs[:,2]<.2))
                elif policy.record['env'].startswith('humanoidmaze'):
                    row['low_body_height_fraction']=float(np.mean(obs[:,23]<.6))
                records.append(row);all_obs.append(obs);all_actions.append(acts)
                offsets.append(offsets[-1]+len(obs));action_offsets.append(action_offsets[-1]+len(acts))
            status(output,'running',stage=variant,done=len(records),total=len(tasks),
                   success=sum(r['success'] for r in records),elapsed_seconds=time.monotonic()-started)
    finally:
        for env in envs:env.close()
    extra={'physical_xy':np.concatenate(physical_xy)} if save_physical_xy else {}
    np.savez_compressed(output/'trajectories.npz',observations=np.concatenate(all_obs),actions=np.concatenate(all_actions),
                        observation_offsets=offsets,action_offsets=action_offsets,**extra)
    write(output/'records.json',records)
    summary={'job':policy.record['id'],'variant':variant,'episodes':len(records),
        'oracle_lookahead_m':oracle_lookahead,
        'successes':sum(r['success'] for r in records),'success_rate':np.mean([r['success'] for r in records]),
        'by_task':{str(t):{'count':sum(r['task']==t for r in records),'success_rate':np.mean([r['success'] for r in records if r['task']==t])}
                   for t in (range(1,6) if task_rows is None else sorted({r['task'] for r in records}))},
        'metrics':{name:summarize([r[name] for r in records]) for name in ('steps','final_grid_distance','best_grid_distance','cell_transitions','immediate_returns','path_length','tail_100_displacement','action_clip_fraction')},
        'never_left_start_cell_fraction':np.mean([r['never_left_start_cell'] for r in records]),
        'seconds':time.monotonic()-started,
        'scope':'Original environment, success and episode budget. Native uses original policy at temperature0 with original seed streams; batching is separately checked. Other variants are labelled diagnostics, not official scores.',
        'oracle_scope':'Privileged BFS cell-center commands; hierarchical methods bypass high actor, flat methods receive local goals. No training updates; body-goal prototype may limit performance.'}
    if variant=='native' and audit_native_reproduction and count==50:
        differences={str(t):summary['by_task'][str(t)]['success_rate']-
                     policy.record['task_final'][f'evaluation/task{t}_success'] for t in range(1,6)}
        summary['official_reproduction']={'task_success_differences':differences,
             'all_tasks_exact':all(abs(x)<1e-12 for x in differences.values()),
             'recorded_final_success':policy.record['final_success']}
    if variant=='native' and audit_native_reproduction:
        with (policy.artifacts/'eval_episodes.csv').open() as stream:
            expected={(int(r['task_id']),int(r['episode'])):r for r in csv.DictReader(stream)
                      if int(r['step'])==1000000}
        mismatches=[]
        for row in records:
            old=expected[(row['task'],row['episode'])]
            if (row['success']!=bool(float(old['success'])) or row['steps']!=int(old['length'])
                    or row['env_seed']!=int(old['environment_seed'])):
                mismatches.append({'task':row['task'],'episode':row['episode'],
                   'expected_success':bool(float(old['success'])),'actual_success':row['success'],
                   'expected_steps':int(old['length']),'actual_steps':row['steps']})
        summary['episode_reproduction']={'checked':len(records),'mismatches':mismatches,
            'all_success_and_lengths_exact':not mismatches,
            'recorded_eval_on_cpu':bool(policy.flags['eval_on_cpu']),
            'actual_policy_devices':[str(x) for x in policy.jax.devices()]}
    write(output/'summary.json',summary);status(output,'completed',stage=variant,job=policy.record['id'],summary=summary)
    return summary
