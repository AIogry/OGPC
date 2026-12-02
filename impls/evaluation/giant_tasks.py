"""Prospectively paired directed tasks and native full-policy control on Giant maps."""
from impls.controllers.graph import ExactGraphController
from collections import deque
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from impls.evaluation.episodes import historical_usage
from impls.evaluation.physics import reset_identity
from impls.runtime.artifacts import read, sha, stamp, write
from impls.runtime.sources import local_teacher_source, ogpc_root

BODIES = ('pointmaze','antmaze','humanoidmaze')
LIMIT = {'pointmaze':1000,'antmaze':1000,'humanoidmaze':4000}
RADIUS = {'pointmaze':1.,'antmaze':.5,'humanoidmaze':.5}
GOAL_DIMENSIONS = {'pointmaze':2,'antmaze':29,'humanoidmaze':69}
ACTION_DIMENSIONS = {'pointmaze':2,'antmaze':8,'humanoidmaze':21}
EXACT_G4_REASONS = ('waypoint','normal_final_goal','start_attach','goal_attach','no_path')
SCALES = ('medium','large','half_medium')
TASK_SEED = 20261123
QUARTER = 'quarter_medium'
QUARTER_SEED = 2026112401
QUARTER_COUNTS = {6:20,8:20,10:60}
QUARTER_LIMIT = {'pointmaze':175,'antmaze':175,'humanoidmaze':700}
NEIGHBORS = ((-1,0),(0,-1),(1,0),(0,1))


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


class MidpointGraph:
    """One midpoint vertex per original edge, using integer half-cell indices."""

    def __init__(self, graph):
        self.unit=graph.unit/2
        self.offset=graph.offset
        vertices={(2*i,2*j) for i,j in graph.cells}
        vertices.update((i+k,j+l) for (i,j),neighbors in graph.adjacency.items() for k,l in neighbors)
        self.adjacency={}
        for i,j in sorted(vertices):
            self.adjacency[i,j]=[(i+di,j+dj) for di,dj in NEIGHBORS if (i+di,j+dj) in vertices]
        self.distances={}
        for source in self.adjacency:
            depth={source:0}
            queue=deque([source])
            while queue:
                current=queue.popleft()
                for neighbor in self.adjacency[current]:
                    if neighbor not in depth:
                        depth[neighbor]=depth[current]+1
                        queue.append(neighbor)
            self.distances[source]=depth

    def center(self, vertex):
        return self.unit*np.asarray(vertex[::-1])-self.offset


def _geometry(graph, start, end):
    a,b=graph.center(start),graph.center(end)
    depth=graph.distances[end]
    path=[start]
    while path[-1]!=end:
        current=path[-1]
        path.append(next(neighbor for neighbor in graph.adjacency[current] if depth[neighbor]<depth[current]))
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


def _reset_options(kind, case, graph):
    if kind=='official':
        return {'task_id':case['task']}
    task_info={key:case[key] for key in ('init_ij','goal_ij')}
    if kind==QUARTER:
        # The frozen environments already convert fractional indices linearly
        # to world positions. Let their native reset place and perturb both ends.
        for key,world in (('init_ij','nominal_initial_xy'),('goal_ij','nominal_goal_xy')):
            index=((np.asarray(case[world])+graph.offset)/graph.unit)[::-1]
            if not np.array_equal(index,task_info[key]):
                raise ValueError('World endpoint differs from its registered maze coordinates')
            task_info[key]=index.tolist()
    return {'task_info':task_info}


def _reset(env, kind, case, graph):
    return env.reset(seed=case['env_seed'],options=_reset_options(kind,case,graph))


def _coarse_end_cells(vertex):
    i,j=vertex
    return {(a//2,b//2) for a in (i-i%2,i+i%2) for b in (j-j%2,j+j%2)}


def _quarter_reset_geometry(raw, graph, case, state, info):
    start=np.asarray(raw.get_xy())
    end=np.asarray(raw.cur_goal_xy)
    if not np.array_equal(state[:2],start) or not np.array_equal(info['goal'][:2],end):
        raise ValueError('Native coordinates differ from the states presented to the policy')
    start_noise=start-case['nominal_initial_xy']
    goal_noise=end-case['nominal_goal_xy']
    extent=raw._noise*graph.unit/4
    endpoints=((start,start_noise,case['initial_fine_ij'],True),
               (end,goal_noise,case['goal_fine_ij'],raw._add_noise_to_goal))
    for xy,noise,vertex,noisy in endpoints:
        if (not np.isfinite(xy).all() or graph.cell(xy) not in _coarse_end_cells(vertex)
                or any(not graph.free(cell) for cell in _coarse_end_cells(vertex))
                or np.any(np.abs(noise)>(extent if noisy else 0)) or bool(np.any(noise))!=bool(noisy)):
            raise ValueError('Quarter reset violates native placement or perturbation')
    return dict(initial_xy=start,initial_xy_perturbation_m=start_noise,goal_xy_perturbation_m=goal_noise,
                reset_xy_perturbation_bound_m=extent,reset_goal_perturbation_enabled=bool(raw._add_noise_to_goal))


def _quarter_cases(graph, cfg, parent, official_pairs):
    from impls.evaluation.geometry import MazeGraph
    count={int(length):size for length,size in cfg['banks'][QUARTER]['counts'].items()}
    seed=cfg['quarter_task_seed']
    if count!=QUARTER_COUNTS or seed!=QUARTER_SEED or cfg['banks'][QUARTER]['max_steps']!=QUARTER_LIMIT:
        raise ValueError('Quarter Medium allocation differs from the protocol')
    parent_pairs=[(row['init_ij'],row['goal_ij']) for rows in parent['banks'].values() for row in rows]
    excluded={tuple(sorted(tuple(2*c for c in vertex) for vertex in pair)) for pair in [*parent_pairs,*official_pairs]}
    fine=MidpointGraph(graph)
    rng=np.random.default_rng(seed)
    cases=[]
    reserve={}
    screen=[]
    with ExitStack() as environments:
        contexts={}
        for body in BODIES:
            env=_archive_env(body)
            environments.callback(env.close)
            contexts[body]=(env,MazeGraph(env))
        for length,quota in sorted(count.items()):
            candidates=sorted((a,b) for a,depth in fine.distances.items() for b,d in depth.items()
                              if a<b and d*fine.unit==length and (a,b) not in excluded)
            permutation=rng.permutation(len(candidates))
            direction=rng.integers(2,size=len(candidates))
            ordered=[candidates[i][::(-1 if reverse else 1)] for i,reverse in zip(permutation,direction)]
            reserve[str(length)]=ordered
            accepted=0
            for rank,(start,end) in enumerate(ordered,1):
                case=_geometry(fine,start,end)
                case.update(init_ij=[i/2 for i in start],goal_ij=[i/2 for i in end],
                            initial_fine_ij=start,goal_fine_ij=end,
                            nominal_initial_xy=fine.center(start),nominal_goal_xy=fine.center(end),
                            initial_endpoint_kind='edge_midpoint' if any(i%2 for i in start) else 'cell_center',
                            goal_endpoint_kind='edge_midpoint' if any(i%2 for i in end) else 'cell_center',
                            grid_edge_m=fine.unit,candidate_rank=rank,env_seed=_seed(seed,length,rank,0),
                            actor_seed=_seed(seed,length,rank,1))
                separation={}
                for body,(env,body_graph) in contexts.items():
                    state,info=_reset(env,QUARTER,case,body_graph)
                    raw=env.unwrapped
                    _quarter_reset_geometry(raw,body_graph,case,state,info)
                    separation[body]=float(np.linalg.norm(raw.get_xy()-raw.cur_goal_xy))
                rejected=[body for body,delta in separation.items() if delta<1.5*RADIUS[body]]
                screen.append(dict(grid_distance_m=length,candidate_rank=rank,env_seed=case['env_seed'],
                                   actual_initial_goal_distance_m=separation,rejected_bodies=rejected))
                if rejected:
                    continue
                index=len(cases)+1
                cases.append(dict(task=index,episode=0,pair_id=index,**case))
                accepted+=1
                if accepted==quota:
                    break
            if accepted!=quota:
                raise ValueError(f'Only {accepted}/{quota} Quarter Medium pairs passed at {length} m')
    if not any(row['initial_endpoint_kind']==row['goal_endpoint_kind']=='edge_midpoint' for row in cases):
        raise ValueError('No frozen case can verify a native reset with both endpoints at midpoints')
    return cases,reserve,screen


def _registered_cohorts(root,bank_name,banks,limits,official_pairs,maze,*,bodies=BODIES):
    import mujoco
    from impls.evaluation.geometry import MazeGraph
    manifest={}
    for body in bodies:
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
                        state,info=_reset(env,kind,job,graph)
                        delta=np.linalg.norm(raw.get_xy()-raw.cur_goal_xy)
                        if delta >= 1.5*RADIUS[body]:
                            break
                        if kind in ('official',QUARTER):
                            raise ValueError(f'Unexpected degenerate {kind} reset')
                        job['env_seed']=_seed(case['env_seed'],attempt+1)
                    else:
                        raise ValueError('Could not draw a separated initial state')
                    placement={}
                    if kind==QUARTER:
                        placement=_quarter_reset_geometry(raw,graph,job,state,info)
                    elif (graph.cell(state)!=tuple(job['init_ij']) or graph.cell(info['goal'])!=tuple(job['goal_ij'])
                          or not np.array_equal(info['goal'][:2],raw.cur_goal_xy)):
                        raise ValueError('Custom reset did not implement the assigned start/goal')
                    identity=reset_identity(env,state,info)
                    full=np.empty(mujoco.mj_stateSize(raw.model,mujoco.mjtState.mjSTATE_INTEGRATION))
                    mujoco.mj_getState(raw.model,raw.data,full,mujoco.mjtState.mjSTATE_INTEGRATION)
                    if hashlib.sha256(full.tobytes()).hexdigest()!=identity['integration_sha256']:
                        raise ValueError('Mujoco integration snapshot differs')
                    states.append(full)
                    rows.append(dict(**job,**identity,**placement,reset_draw=attempt,actual_initial_goal_distance_m=delta))
                np.savez_compressed(path.with_suffix('.npz'),integration_states=np.stack(states))
                write(path,rows)
                manifest[f'{body}/{kind}']=dict(file=str(path.relative_to(root)),sha256=sha(path),
                    physics_sha256=sha(path.with_suffix('.npz')),cap=limits[kind][body],radius=RADIUS[body],
                    step_seconds=raw.dt,resets=len(rows))
        finally:
            env.close()
    return manifest


def _prepare(root,official,*,quarter=False):
    root=Path(root).resolve()
    file=root/('official_bank.json' if official else 'task_bank.json')
    with (root/(file.stem+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if file.exists():
            previous=read(file)
            if quarter and (set(previous['banks'])!={QUARTER} or previous['task_seed']!=QUARTER_SEED
                            or previous['protocol_sha256']!=sha(root/'protocol.json')):
                raise ValueError('Frozen Quarter Medium bank differs from this protocol')
            for meta in previous['cohorts'].values():
                p=root/meta['file']
                if sha(p)!=meta['sha256'] or sha(p.with_suffix('.npz'))!=meta['physics_sha256']:
                    raise ValueError('Frozen physical cohort changed')
            return previous
        cfg=read(root/'config.json')
        from impls.evaluation.geometry import MazeGraph
        env=_archive_env('pointmaze')
        try:
            graph=MazeGraph(env)
            orig=[(tuple(t['init_ij']),tuple(t['goal_ij'])) for t in env.unwrapped.task_infos]
        finally:
            env.close()
        limits={}
        banks={}
        provenance={}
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
                        env_seed=_seed(cfg.get('task_seed',TASK_SEED),4,task,episode,0),actor_seed=_seed(cfg.get('task_seed',TASK_SEED),4,task,episode,1),
                        **_geometry(graph,a,b)))
            banks['official']=rows
            limits['official']=LIMIT
        elif quarter:
            parent_path=Path(cfg['local_root'])/'task_bank.json'
            parent=read(parent_path)
            if (set(parent['banks'])!=set(SCALES) or parent['official_pairs']!=[[list(a),list(b)] for a,b in orig]
                    or parent['maze_unit']!=graph.unit or not np.array_equal(parent['maze'],graph.maze)):
                raise ValueError('Quarter Medium geometry disagrees with the frozen Giant task bank')
            banks[QUARTER],reserve,screen=_quarter_cases(graph,cfg,parent,orig)
            limits[QUARTER]=QUARTER_LIMIT
            provenance=dict(parent_task_bank=parent_path,parent_task_bank_sha256=sha(parent_path),
                            graph_edge_m=graph.unit/2,candidate_reserve_fine_ij=reserve,reset_screen=screen,
                            candidate_order='per length, seeded permutation of sorted unordered pairs; seeded orientation',
                            reserve_coordinates='integer ij on the half-cell lattice, in assigned direction and rank order')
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
                    rows.append(dict(task=i,episode=0,pair_id=i,env_seed=_seed(cfg['task_seed'],idx,i,0),
                                     actor_seed=_seed(cfg['task_seed'],idx,i,1),**_geometry(graph,a,b)))
                banks[kind]=rows
                limits[kind]=spec['max_steps']
        cohorts=_registered_cohorts(root,file.stem,banks,limits,orig,graph.maze)
        result=dict(at=stamp(),banks=banks,limits=limits,cohorts=cohorts,official_pairs=orig,
                    maze=graph.maze,maze_unit=graph.unit,task_seed=cfg['quarter_task_seed'] if quarter else cfg.get('task_seed',TASK_SEED),
                    protocol_sha256=sha(root/'protocol.json') if (root/'protocol.json').exists() else None,
                    tie_order_ij=NEIGHBORS,**provenance)
        write(file,result)
        return result


def prepare_bank(root):
    return _prepare(root,False)


def prepare_official(root):
    return _prepare(root,True)


def prepare_configured_bank(root, cfg):
    """Generate paired official cases from the resolved version-two allocation."""
    from impls.evaluation.geometry import MazeGraph
    from impls.runtime.groups import locked

    root=Path(root)
    bodies=[body+'maze' for body in cfg['bodies']]
    limits={body:cfg['max_steps'][body.removesuffix('maze')] for body in bodies}
    if any(limit > LIMIT[body] for body,limit in limits.items()):
        raise ValueError('Requested rollout cap exceeds the registered official environment limit')
    spec=dict(bodies=bodies,episodes_per_task=cfg['episodes_per_task'],episode_start=cfg['episode_start'],
              task_seed=cfg['task_seed'],max_steps=limits)
    file=root/'official_bank.json'
    with locked(root/'official_bank.lock'):
        if file.exists():
            bank=read(file)
            if bank.get('allocation_spec')!=spec:
                raise ValueError('Existing task bank has different seeds, counts or time limits')
            for meta in bank['cohorts'].values():
                path=root/meta['file']
                if sha(path)!=meta['sha256'] or sha(path.with_suffix('.npz'))!=meta['physics_sha256']:
                    raise ValueError('Existing task-bank artifacts changed')
            return bank
        env=_archive_env(bodies[0])
        try:
            graph=MazeGraph(env)
            official_pairs=[(tuple(t['init_ij']),tuple(t['goal_ij'])) for t in env.unwrapped.task_infos]
            rows=[]
            for task,(start,goal) in enumerate(official_pairs,1):
                for episode in range(cfg['episode_start'],cfg['episode_start']+cfg['episodes_per_task']):
                    rows.append(dict(task=task,episode=episode,pair_id=len(rows)+1,
                                     env_seed=_seed(cfg['task_seed'],4,task,episode,0),
                                     actor_seed=_seed(cfg['task_seed'],4,task,episode,1),**_geometry(graph,start,goal)))
            maze=graph.maze.copy()
            unit=graph.unit
        finally:
            env.close()
        manifest=_registered_cohorts(root,'official_bank',dict(official=rows),dict(official=limits),
                                     official_pairs,maze,bodies=bodies)
        bank=dict(schema_version=2,allocation_spec=spec,banks=dict(official=rows),limits=dict(official=limits),
                  cohorts=manifest,official_pairs=official_pairs,maze=maze,maze_unit=unit,
                  task_seed=cfg['task_seed'],tie_order_ij=NEIGHBORS)
        write(file,bank)
    return bank


def prepare_quarter_bank(root):
    return _prepare(root,False,quarter=True)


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


class _GraphTrace:
    """Log the actual policy command on each physical step without storing full repeated goals."""

    def __init__(self, graph, episodes, cap, lookahead=4.):
        self.graph=graph
        self.controller=ExactGraphController(graph, lookahead=lookahead)
        dims=(episodes,cap)
        self.data={name:np.empty(dims,dtype) for name,dtype in (
            ('start_node',np.int32),('goal_node',np.int32),('landmark_node',np.int32),
            ('start_status',np.uint8),('goal_status',np.uint8),('reason',np.uint8),
            ('route_span_m',np.float64),('euclidean_span_m',np.float64))}
        self.data['reason'].fill(255)
        self.first_commands=np.empty((episodes,graph.representatives.shape[1]),np.float64)

    def commands(self, states, goals, episodes, steps):
        commands,diag=self.controller.commands(states,goals)
        reason=np.where(diag['landmark_node']==diag['goal_node'],1,0).astype(np.uint8)
        reason[diag['no_path']]=4
        reason[diag['goal_status']==2]=3
        reason[diag['start_status']==2]=2
        final=reason!=0
        if not np.array_equal(diag['fallback'],reason>=2) or not np.array_equal(commands[final],goals[final]):
            raise ValueError('Exact graph fallback or normal final-goal command differs from the fixed target')
        for field in ('start_node','goal_node','start_status','goal_status','route_span_m'):
            self.data[field][episodes,steps]=diag[field]
        self.data['landmark_node'][episodes,steps]=np.where(final,-1,diag['landmark_node'])
        self.data['reason'][episodes,steps]=reason
        self.data['euclidean_span_m'][episodes,steps]=np.linalg.norm(commands[:,:2]-states[:,:2],axis=1)
        first=steps==0
        self.first_commands[episodes[first]]=commands[first]
        return commands

    def complete(self, output, records, offsets):
        steps=np.asarray([row['steps'] for row in records])
        mask=np.arange(self.data['reason'].shape[1])[None,:]<steps[:,None]
        if not np.array_equal(np.diff(offsets),steps) or not np.array_equal(self.data['reason']!=255,mask):
            raise ValueError('Graph traces and physical actions cover different control steps')
        for i,row in enumerate(records):
            trace={k:v[i,:steps[i]] for k,v in self.data.items()}
            reason=trace['reason']
            node=trace['landmark_node']
            waypoint=reason==0
            node_switch=node[1:]!=node[:-1]
            counts=np.bincount(reason,minlength=len(EXACT_G4_REASONS))
            row.update(initial_graph_reachable=bool(reason[0]<2),graph_first_reason=EXACT_G4_REASONS[reason[0]],
                       graph_first_policy_goal=self.first_commands[i].tolist(),graph_fallback_steps=int(counts[2:].sum()),
                       graph_fallback_reasons=dict(zip(EXACT_G4_REASONS[2:],counts[2:].tolist())),
                       graph_normal_final_goal_steps=int(counts[1]),graph_waypoint_steps=int(counts[0]),
                       graph_waypoint_switches=int(np.count_nonzero(node_switch & waypoint[1:] & waypoint[:-1])),
                       graph_command_switches=int(np.count_nonzero(node_switch)),
                       graph_waypoint_route_span_sum_m=float(trace['route_span_m'][waypoint].sum()),
                       graph_waypoint_euclidean_span_sum_m=float(trace['euclidean_span_m'][waypoint].sum()))
        np.savez_compressed(output/'graph_trace.npz',action_offsets=offsets,**{k:v[mask] for k,v in self.data.items()})


def _simulate(policy,kind,rows,meta,output,batch_size,route_graph=None,*,lookahead=4.):
    from impls.evaluation import rollouts
    from impls.evaluation.geometry import MazeGraph
    graph=MazeGraph(policy.env)
    cap=meta['cap']
    folder=output/('native_rollout' if route_graph is None else 'graph_rollout')
    folder.mkdir(exist_ok=True)
    def options(job):
        return _reset_options(kind,job,graph)
    def check(env,state,info,job):
        identity=reset_identity(env,state,info)
        if any(identity[k]!=job[k] for k in identity):
            raise ValueError(f"Registered reset differs in {kind} case {job['pair_id']}")
        if kind==QUARTER:
            _quarter_reset_geometry(env.unwrapped,graph,job,state,info)
        return state,info,{'paired_physics_sha256':job['integration_sha256']}
    graph_trace=_GraphTrace(route_graph,len(rows),cap,lookahead=lookahead) if route_graph is not None else None
    rollouts.run(policy,folder,{'episodes_per_task':len(rows),'rollout_batch_size':batch_size},
                 variant='generalization',task_rows=rows,reset_options=options,initializer=check,
                 step_limit=cap,save_physical_xy=True,goal_provider=graph_trace.commands if graph_trace else None)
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
        if dist[0]<0 or (kind!=QUARTER and dist[0]!=job['grid_distance']):
            raise ValueError('Physical start differs from registered grid distance')
        row.update(initial_state=job['initial_state'],initial_grid_distance=int(dist[0]),
                   final_grid_distance=int(dist[-1]) if dist[-1]>=0 else None,
                   best_grid_distance=int(np.min(dist[dist>=0])),seconds=steps*meta['step_seconds'],
                   first_hit_step=steps if success else None,physical_budget_reached=steps==cap,
                   final_xy=xy[-1].tolist(),first_action=acts[0].tolist())
        if kind==QUARTER:
            row.update(physical_grid_edge_m=graph.unit,path_length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    if graph_trace is not None:
        graph_trace.complete(output,records,ai)
    trace.replace(output/'trajectories.npz')
    return records


def evaluate(root,record,bank_kind,output,*,bank_root=None,episodes_root=None,preflight=False,graph=None,condition_spec=None):
    """Run one verified complete-policy checkpoint, preserving matched physical seeds."""
    root=Path(root).resolve()
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    body,rows,meta,bank_hash=_cohort(root,record,bank_kind,bank_root,episodes_root)
    condition='NATIVE' if graph is None else 'EXACT_G4'
    if condition_spec is not None:
        condition=condition_spec['id']
    cfg=read(root/'config.json')
    if graph is not None and (bank_kind!='official' or record['env']!=f'{body}-giant-stitch-v0'
            or record['seed'] not in cfg.get('seeds',[0])):
        raise ValueError('Exact graph evaluation requires the official Giant-Stitch cohort and a registered seed')
    if preflight:
        if bank_kind==QUARTER:
            rows=[next(row for row in rows if row['initial_endpoint_kind']==row['goal_endpoint_kind']=='edge_midpoint')]
        else:
            rows=rows[:1]
        meta={**meta,'cap':min(3,meta['cap'])}
    protocol=sha(root/'protocol.json')
    with (output/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (output/'summary.json').exists():
            result=read(output/'summary.json')
            if (result['preflight'] != preflight or (result['checkpoint_sha256'],result['bank_sha256'],result['cohort_sha256'],result['protocol_sha256']) !=
                    (record['checkpoint_sha256'],bank_hash,meta['sha256'],protocol) or
                    sha(output/'records.json')!=result['records_sha256'] or sha(output/'trajectories.npz')!=result['trajectory_sha256'] or
                    result.get('condition','NATIVE')!=condition or (graph is not None and (
                        result['graph_manifest_sha256']!=graph.identity or sha(output/'graph_trace.npz')!=result['graph_trace_sha256']))):
                raise ValueError('Existing formal evaluation differs')
            if result.get('condition_spec') != condition_spec:
                raise ValueError('Existing result uses a different effective controller configuration')
            return result
        from impls.agents.frozen import Policy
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
            if graph is not None:
                dims=(GOAL_DIMENSIONS[body],)
                if (env.observation_space.shape!=dims or graph.representatives.shape[1:]!=dims or
                        any(np.shape(row['initial_state'])!=dims or np.shape(row['goal'])!=dims for row in rows) or
                        env.action_space.shape!=(ACTION_DIMENSIONS[body],)):
                    raise ValueError('Exact graph observation, full goal, or action dimensions differ')
            lookahead=condition_spec.get('lookahead_m',4.) if condition_spec is not None else cfg.get('lookahead_m',4.)
            records=_simulate(p,bank_kind,rows,meta,output,min(len(rows),int(cfg.get('rollout_batch_size',16))),graph,lookahead=lookahead)
            if preflight:
                for row in records:
                    state=np.asarray(row['initial_state'])[None]
                    goal=np.asarray(row['goal'])[None]
                    command=graph.commands(state,goal,lookahead=lookahead)[0] if graph is not None else goal
                    if not np.array_equal(command[0],row.get('graph_first_policy_goal',row['goal'])):
                        raise ValueError('Actual first policy goal differs from the configured graph query')
                    _,key=p.jax.random.split(p.jax.random.PRNGKey(row['actor_seed']))
                    expected=p.actions(state,command,np.asarray(key)[None])[0]
                    if not np.array_equal(expected,row['first_action']):
                        raise ValueError('First action differs from the complete frozen policy at the configured goal')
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
        if condition_spec is not None:
            result.update(condition=condition,condition_spec=condition_spec)
        if graph is not None:
            result.update(condition=condition,loaded_checkpoint_steps=p.checkpoint_step,state_dimension=GOAL_DIMENSIONS[body],
                          policy_goal_dimension=GOAL_DIMENSIONS[body],action_dimension=ACTION_DIMENSIONS[body],
                          graph_manifest_sha256=graph.identity,graph_trace='graph_trace.npz',
                          graph_trace_sha256=sha(output/'graph_trace.npz'),graph_reason_codes=EXACT_G4_REASONS)
        write(output/'summary.json',result)
        return result
