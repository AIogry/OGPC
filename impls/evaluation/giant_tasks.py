"""Prospectively paired directed tasks and native full-policy control on Giant maps."""
import fcntl
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from impls.evaluation.point_ant_episodes import historical_usage
from impls.evaluation.stitch_action import reset_identity
from impls.utils.baseline_support import read, sha, stamp, use_local_diagnostics, write
from impls.utils.ogpc_sources import local_teacher_source, ogpc_root

BODIES = ('pointmaze','antmaze','humanoidmaze')
LIMIT = {'pointmaze':1000,'antmaze':1000,'humanoidmaze':4000}
RADIUS = {'pointmaze':1.,'antmaze':.5,'humanoidmaze':.5}
SCALES = ('medium','large','half_medium')
TASK_SEED = 20261123


def _archive_env(body):
    folder = local_teacher_source(ogpc_root()/'vendor/teachers/navigation')
    sys.path[:0] = [str(folder/'impls'), str(folder)]
    import ogbench
    if not Path(ogbench.__file__).resolve().is_relative_to(folder):
        raise RuntimeError('Incorrect environment source during bank construction')
    env = ogbench.make_env_and_datasets(body+'-giant-navigate-v0',env_only=True)
    env.unwrapped.mujoco_renderer.close()
    return env


def _seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1,dtype=np.uint32)[0])


def _geometry(graph, start, end):
    a,b=graph.center(start),graph.center(end)
    path=graph.path(a,b)
    directions=np.diff(np.asarray(path),axis=0)
    turns=np.count_nonzero(np.any(directions[1:]!=directions[:-1],axis=1))
    length=(len(path)-1)*graph.unit
    xy=b-a
    line=float(np.linalg.norm(xy))
    return dict(init_ij=list(start),goal_ij=list(end),grid_distance_m=float(length),grid_distance=len(path)-1,
                straight_distance_m=line,detour_ratio=length/line,turn_count=int(turns),
                junction_count=sum(len(graph.adjacency[p])>=3 for p in path[1:-1]),
                heading_deg=float(np.degrees(np.arctan2(xy[1],xy[0]))),
                first_direction=directions[0].tolist())


def _reset(env, kind, case):
    if kind=='official':
        options={'task_id':case['task']}
    else:
        options={'task_info':{'init_ij':case['init_ij'],'goal_ij':case['goal_ij']}}
    return env.reset(seed=case['env_seed'],options=options)


def _registered_cohorts(root,bank_name,banks,limits,official_pairs,maze):
    import mujoco
    use_local_diagnostics()
    from diagnostics.geometry import MazeGraph
    manifest={}
    for body in BODIES:
        env=_archive_env(body)
        try:
            raw=env.unwrapped
            graph=MazeGraph(env)
            orig=[(tuple(t['init_ij']),tuple(t['goal_ij'])) for t in raw.task_infos]
            if orig!=official_pairs or not np.array_equal(graph.maze,maze) or graph.unit!=4.:
                raise ValueError('Giant geometry differs between bodies')
            if (env.spec.max_episode_steps,raw._goal_tol)!=(LIMIT[body],RADIUS[body]):
                raise ValueError('Official time limit or success radius differs')
            for kind,cases in banks.items():
                directory=root/'cohorts'/body
                directory.mkdir(parents=True,exist_ok=True)
                path=directory/(kind+'.json')
                states=[]
                rows=[]
                for case in cases:
                    job=dict(case)
                    for attempt in range(100):
                        state,info=_reset(env,kind,job)
                        delta=np.linalg.norm(raw.get_xy()-raw.cur_goal_xy)
                        if delta >= 1.5*RADIUS[body]:
                            break
                        if kind=='official':
                            raise ValueError('Unexpected degenerate official reset')
                        job['env_seed']=_seed(case['env_seed'],attempt+1)
                    else:
                        raise ValueError('Could not draw a separated initial state')
                    if (graph.cell(state)!=tuple(job['init_ij']) or graph.cell(info['goal'])!=tuple(job['goal_ij'])
                        or not np.array_equal(info['goal'][:2],raw.cur_goal_xy)):
                        raise ValueError('Custom reset did not implement the assigned start/goal')
                    identity=reset_identity(env,state,info)
                    full=np.empty(mujoco.mj_stateSize(raw.model,mujoco.mjtState.mjSTATE_INTEGRATION))
                    mujoco.mj_getState(raw.model,raw.data,full,mujoco.mjtState.mjSTATE_INTEGRATION)
                    if hashlib.sha256(full.tobytes()).hexdigest()!=identity['integration_sha256']:
                        raise ValueError('Mujoco integration snapshot differs')
                    states.append(full)
                    rows.append(dict(**job,**identity,reset_draw=attempt,actual_initial_goal_distance_m=delta))
                np.savez_compressed(path.with_suffix('.npz'),integration_states=np.stack(states))
                write(path,rows)
                manifest[f'{body}/{kind}']=dict(file=str(path.relative_to(root)),sha256=sha(path),
                    physics_sha256=sha(path.with_suffix('.npz')),cap=limits[kind][body],radius=RADIUS[body],
                    step_seconds=raw.dt,resets=len(rows))
        finally:
            env.close()
    return manifest


def _prepare(root,official):
    root=Path(root).resolve()
    file=root/('official_bank.json' if official else 'task_bank.json')
    with (root/(file.stem+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if file.exists():
            previous=read(file)
            for meta in previous['cohorts'].values():
                p=root/meta['file']
                if sha(p)!=meta['sha256'] or sha(p.with_suffix('.npz'))!=meta['physics_sha256']:
                    raise ValueError('Frozen physical cohort changed')
            return previous
        cfg=read(root/'config.json')
        use_local_diagnostics()
        from diagnostics.geometry import MazeGraph
        env=_archive_env('pointmaze')
        try:
            graph=MazeGraph(env)
            orig=[(tuple(t['init_ij']),tuple(t['goal_ij'])) for t in env.unwrapped.task_infos]
        finally:
            env.close()
        limits={}
        banks={}
        if official:
            checkout=root.parent
            used,audit=historical_usage(root,additional_roots=(checkout,),all_bodies=True)
            first=cfg['official_episode_start']
            count=cfg['official_episodes_per_task']
            if cfg['official_max_steps'] != LIMIT or count != 20:
                raise ValueError('Official evaluation horizon or count differs from protocol')
            while any(x in used for x in range(first, first+count)):
                first+=1
            write(root/'official_historical_usage.json',dict(**audit,first=first,last=first+count-1,at=stamp()))
            rows=[]
            for task,(a,b) in enumerate(orig,1):
                for episode in range(first,first+count):
                    rows.append(dict(task=task,episode=episode,pair_id=len(rows)+1,
                        env_seed=_seed(TASK_SEED,4,task,episode,0),actor_seed=_seed(TASK_SEED,4,task,episode,1),
                        **_geometry(graph,a,b)))
            banks['official']=rows
            limits['official']=LIMIT
        else:
            rng=np.random.default_rng(cfg['task_seed'])
            excluded=set(orig)|{(b,a) for a,b in orig}
            for idx,kind in enumerate(SCALES):
                selected=[]
                spec=cfg['banks'][kind]
                for distance,count in sorted(spec['counts'].items(),key=lambda x:int(x[0])):
                    candidates=sorted((a,b) for a,ds in graph.distances.items() for b,n in ds.items()
                                      if n*graph.unit==int(distance) and (a,b) not in excluded)
                    selected.extend(candidates[i] for i in rng.choice(len(candidates),count,replace=False))
                if len(set(selected))!=100:
                    raise ValueError('Expected 100 distinct ordered pairs')
                rows=[]
                for i,(a,b) in enumerate(selected,1):
                    rows.append(dict(task=i,episode=0,pair_id=i,env_seed=_seed(TASK_SEED,idx,i,0),
                                     actor_seed=_seed(TASK_SEED,idx,i,1),**_geometry(graph,a,b)))
                banks[kind]=rows
                limits[kind]=spec['max_steps']
        cohorts=_registered_cohorts(root,file.stem,banks,limits,orig,graph.maze)
        result=dict(at=stamp(),banks=banks,limits=limits,cohorts=cohorts,official_pairs=orig,
                    maze=graph.maze,maze_unit=graph.unit,task_seed=TASK_SEED,
                    protocol_sha256=sha(root/'protocol.json') if (root/'protocol.json').exists() else None,
                    tie_order_ij=[[-1,0],[0,-1],[1,0],[0,1]])
        write(file,result)
        return result


def prepare_bank(root):
    return _prepare(root,False)


def prepare_official(root):
    return _prepare(root,True)


def _cohort(root,record,kind,bank_root=None,episodes_root=None):
    body=record['env'].split('-')[0]
    directory=Path((episodes_root if kind=='official' else bank_root) or root)
    file=directory/('official_bank.json' if kind=='official' else 'task_bank.json')
    bank=read(file)
    meta=bank['cohorts'][f'{body}/{kind}']
    path=directory/meta['file']
    if sha(path)!=meta['sha256'] or sha(path.with_suffix('.npz'))!=meta['physics_sha256']:
        raise ValueError('Physical task bank differs from registered identity')
    return body,read(path),meta,sha(file)


def prepare_cohort(root,record,bank_kind,*,bank_root=None,episodes_root=None):
    return _cohort(root,record,bank_kind,bank_root,episodes_root)[1]


def _distance_series(graph,xy,goal):
    field=np.full(graph.maze.shape,-1,np.int16)
    for cell,d in graph.distances[graph.cell(goal)].items():
        field[cell]=d
    ij=np.floor((xy+graph.offset+.5*graph.unit)/graph.unit).astype(np.int32)[:,::-1]
    inside=np.all((ij>=0)&(ij<np.array(field.shape)),axis=1)
    dist=np.full(len(ij),-1,np.int16)
    dist[inside]=field[tuple(ij[inside].T)]
    return dist


def _simulate(policy,kind,rows,meta,output,batch_size):
    from diagnostics import rollouts
    from diagnostics.geometry import MazeGraph
    graph=MazeGraph(policy.env)
    cap=meta['cap']
    folder=output/'native_rollout'
    folder.mkdir(exist_ok=True)
    def options(job):
        return {'task_id':job['task']} if kind=='official' else {'task_info':{'init_ij':job['init_ij'],'goal_ij':job['goal_ij']}}
    def check(env,state,info,job):
        identity=reset_identity(env,state,info)
        if any(identity[k]!=job[k] for k in identity):
            raise ValueError(f"Registered reset differs in {kind} case {job['pair_id']}")
        return state,info,{'paired_physics_sha256':job['integration_sha256']}
    rollouts.run(policy,folder,{'episodes_per_task':len(rows),'rollout_batch_size':batch_size},
                 variant='generalization',task_rows=rows,reset_options=options,initializer=check,
                 step_limit=cap,save_physical_xy=True)
    records=read(folder/'records.json')
    trace=folder/'trajectories.npz'
    with np.load(trace) as z:
        xy_all,actions,oi,ai=(z[k] for k in ('physical_xy','actions','observation_offsets','action_offsets'))
    if (not np.isfinite(xy_all).all() or not np.isfinite(actions).all() or (actions<policy.env.action_space.low).any()
            or (actions>policy.env.action_space.high).any() or len(records)!=len(rows)):
        raise ValueError('Invalid formal trajectory or denominator')
    for i,(row,job) in enumerate(zip(records,rows)):
        if any(row[k]!=job[k] for k in ('pair_id','task','episode','env_seed','actor_seed','goal')):
            raise ValueError('Registered task identity differs from the rollout')
        xy=xy_all[oi[i]:oi[i+1]]
        acts=actions[ai[i]:ai[i+1]]
        r=meta['radius'];end=job['physical_goal'];steps=row['steps'];success=row['success']
        hits=np.linalg.norm(xy[1:]-end,axis=1)<=r
        if (len(xy)!=steps+1 or len(acts)!=steps or not 0<steps<=cap or hits[:-1].any() or hits[-1]!=success
                or row['environment_terminated']!=success or (not success and steps!=cap)
                or (row['environment_truncated'] and steps!=policy.env.spec.max_episode_steps)):
            raise ValueError(f"Physical endpoint audit failed for {kind} case {job['pair_id']}")
        if not np.array_equal(xy[0],job['initial_state'][:2]) or not np.array_equal(row['policy_goal'],job['goal']):
            raise ValueError('Wrong physical start or policy goal')
        dist=_distance_series(graph,xy,end)
        if dist[0]!=job['grid_distance']:
            raise ValueError('Physical start differs from registered grid distance')
        row.update(initial_state=job['initial_state'],initial_grid_distance=int(dist[0]),
                   final_grid_distance=int(dist[-1]) if dist[-1]>=0 else None,
                   best_grid_distance=int(np.min(dist[dist>=0])),seconds=steps*meta['step_seconds'],
                   first_hit_step=steps if success else None,physical_budget_reached=steps==cap,
                   final_xy=xy[-1].tolist(),first_action=acts[0].tolist())
    trace.replace(output/'trajectories.npz')
    return records


def evaluate(root,record,bank_kind,output,*,bank_root=None,episodes_root=None,preflight=False):
    """Run one verified complete-policy checkpoint, preserving matched physical seeds."""
    root=Path(root).resolve()
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    body,rows,meta,bank_hash=_cohort(root,record,bank_kind,bank_root,episodes_root)
    if preflight:
        rows=rows[:1]
        meta={**meta,'cap':3}
    protocol=sha(root/'protocol.json')
    cfg=read(root/'config.json')
    with (output/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (output/'summary.json').exists():
            result=read(output/'summary.json')
            if (result['preflight'] != preflight or (result['checkpoint_sha256'],result['bank_sha256'],result['cohort_sha256'],result['protocol_sha256']) !=
                    (record['checkpoint_sha256'],bank_hash,meta['sha256'],protocol) or
                    sha(output/'records.json')!=result['records_sha256'] or sha(output/'trajectories.npz')!=result['trajectory_sha256']):
                raise ValueError('Existing formal evaluation differs')
            return result
        use_local_diagnostics()
        from diagnostics.adapter import Policy
        if (sha(record['checkpoint'])!=record['checkpoint_sha256'] or
                sha(Path(record['artifacts'])/'flags.json')!=record['flags_sha256']):
            raise ValueError(f"Checkpoint or flags changed for {record['id']}")
        started=time.monotonic()
        p=Policy(record,platform='cpu')
        try:
            env=p.env
            if (env.spec.id,env.spec.max_episode_steps,env.unwrapped._goal_tol,env.unwrapped.dt)!=(
                    body+'-giant-v0',LIMIT[body],RADIUS[body],meta['step_seconds']):
                raise ValueError('Environment time, radius or version differs')
            if (p.flags['env_name'],p.flags['agent']['agent_name'],p.flags['seed'])!=(record['env'],record['method'],record['seed']):
                raise ValueError('Restored policy identity differs')
            records=_simulate(p,bank_kind,rows,meta,output,min(len(rows),int(cfg.get('rollout_batch_size',16))))
        finally:
            p.env.close()
        write(output/'records.json',records)
        result=dict(at=stamp(),preflight=preflight,method=record['method'],seed=record['seed'],dataset=record['env'],body=body,
                    model_id=record['id'],bank_kind=bank_kind,checkpoint=str(record['checkpoint']),
                    checkpoint_sha256=record['checkpoint_sha256'],flags_sha256=record['flags_sha256'],
                    source_signature=record['source_signature'],episodes=len(records),successes=sum(r['success'] for r in records),
                    max_episode_steps=meta['cap'],radius=meta['radius'],step_seconds=meta['step_seconds'],temperature=0.,
                    wall_seconds=time.monotonic()-started,bank_sha256=bank_hash,cohort_sha256=meta['sha256'],
                    protocol_sha256=protocol,trajectory_sha256=sha(output/'trajectories.npz'),
                    records_sha256=sha(output/'records.json'),policy_interface='native complete sample_actions at temperature 0',
                    physical_steps=sum(r['steps'] for r in records),records='records.json',trajectory='trajectories.npz')
        write(output/'summary.json',result)
        return result
