"""CPU closed-loop controls for baseline training, route timing and checkpoint mixtures."""
from pathlib import Path
import numpy as np
from impls.runtime.artifacts import read,write,status,policy_for,sha


class RouteController:
    def __init__(self,policy,root,condition):
        from diagnostics.empirical_graph import EmpiricalGraph
        self.original=policy.actions;self.graph=EmpiricalGraph(root);self.condition=condition
        self.hold=10 if condition=='graph_hold10' else 25 if condition=='graph_hold25' else 1
        self.distance=2. if condition=='graph_2m' else 8. if condition=='graph_8m' else 4.
        self.count=0;self.fallbacks=0
        self.reset([])

    def reset(self,jobs):
        self.t=0;self.commands=None

    def actions(self,states,goals,keys,targets=None):
        if targets is not None:raise ValueError('Full-policy command only')
        if self.t%self.hold==0:
            commands=[]
            for s,g in zip(states,goals):
                if self.condition=='direct_4m':
                    delta=g[:2]-s[:2];d=np.linalg.norm(delta)
                    if d<=4.:u=g.copy()
                    else:
                        straight=s[:2]+delta*(4./d)
                        _,i=self.graph.tree.query(straight)
                        u=self.graph.nodes[i].copy()
                    found=True
                else:u,found=self.graph.command(s,g,self.distance)
                commands.append(u);self.fallbacks+=not found;self.count+=1
            self.commands=np.asarray(commands,np.float32)
        self.t+=1
        return self.original(states,self.commands,keys)


class CheckpointController:
    def __init__(self,policy,root,condition):
        self.policies=[policy_for(root,policy.record['id'],checkpoint_step=k) for k in (800000,900000)] + [policy]
        self.condition=condition;self.reset([])

    def reset(self,jobs):self.t=0

    def actions(self,states,goals,keys,targets=None):
        self.t+=1
        if self.condition in ('checkpoint_fixed800','checkpoint_fixed900'):
            p=self.policies[0 if self.condition.endswith('800') else 1]
            return np.asarray(p.native(np.asarray(states,np.float32),np.asarray(goals,np.float32),keys))
        if self.condition=='checkpoint_mean':
            return np.mean([p.actions(states,goals,keys) if i<2 else np.asarray(p.native(np.asarray(states,np.float32),np.asarray(goals,np.float32),keys))
                            for i,p in enumerate(self.policies)],axis=0)
        i=((self.t-1)//100)%3;p=self.policies[i]
        return np.asarray(p.native(np.asarray(states,np.float32),np.asarray(goals,np.float32),keys))

    def close(self):
        for p in self.policies[:2]:p.env.close()


def create_transfer_bank(root):
    """New Point start-goal combinations; held out from any training and promotion."""
    root=Path(root);cfg=read(root/'config.json')
    p=policy_for(root,'gcbc__pointmaze-giant-navigate-v0__s0')
    from diagnostics.geometry import MazeGraph
    graph=MazeGraph(p.env);data=p.load_validation();obs=data['observations']
    rng=np.random.default_rng(cfg['sampling_seed']+9876)
    # Distances define evaluation strata only. No map enters a policy's input.
    strata=[(2,6),(7,12),(13,20),(21,30),(31,200)]
    # Sampling raw frames makes the longest supported cell pairs extremely rare.
    # Enumerate support first, then sample cells uniformly within each registered stratum.
    ij=np.floor((obs[:,:2]+graph.offset+.5*graph.unit)/graph.unit).astype(int)
    packed=ij[:,1]*graph.maze.shape[1]+ij[:,0]
    cell_indices={cell:np.flatnonzero(packed==cell[0]*graph.maze.shape[1]+cell[1]) for cell in graph.cells}
    cell_indices={cell:idx for cell,idx in cell_indices.items() if len(idx)}
    rows=[];support_counts=[];used_pairs=set()
    for task,(lo,hi) in enumerate(strata,1):
        supported=[(a,b) for a in cell_indices for b in cell_indices if lo<=graph.distances[a].get(b,float('inf'))<=hi]
        if not supported:raise RuntimeError(f'No supported cell pairs in stratum {lo,hi}')
        support_counts.append(len(supported))
        for ep in range(cfg['transfer_episodes_per_task']):
            for _ in range(100000):
                a,b=supported[int(rng.integers(len(supported)))];i=int(rng.choice(cell_indices[a]));j=int(rng.choice(cell_indices[b]))
                s,g=obs[i,:2],obs[j,:2]
                d=graph.distance(s,g)
                if lo<=d<=hi and np.linalg.norm(s-g)>2. and (i,j) not in used_pairs:break
            else:raise RuntimeError('Unable to construct transfer stratum')
            used_pairs.add((i,j))
            rows.append({'task':task,'episode':ep,'start':s,'goal':g,'grid_distance':d,
                         'validation_indices':[int(i),int(j)]})
    write(root/'transfer_bank.json',{'created_from':data['path'],'source_sha256':sha(data['path']),
        'seed':cfg['sampling_seed']+9876,'strata_grid_distance':strata,'records':rows,
        'sampling_version':2,'sampling':'Uniform observed cell pair within registered distance stratum, then uniform recorded state within each selected cell; unique index pairs.',
        'supported_ordered_cell_pairs_by_stratum':support_counts,
        'scope':'New Point start-goal combinations from validation observations, not new maps. Map used only for evaluation stratification. Never used for training, hyperparameter choice or promotion.'})
    p.env.close()


def evaluate(root,job,condition,output,split='pilot',trained=None,planner=None,count=None):
    root,output=Path(root),Path(output);cfg=read(root/'config.json')
    p=policy_for(root,job,trained=trained)
    from diagnostics.rollouts import run
    ep_start=cfg['confirmation_episode_start'] if split=='confirmation' else 0
    n=count or (cfg['confirmation_episodes_per_task'] if split=='confirmation' else
                cfg['transfer_episodes_per_task'] if split=='transfer' else cfg['pilot_episodes_per_task'])
    controller=None
    if condition.startswith('graph_') or condition=='direct_4m':
        if not p.record['env'].startswith('point'):raise ValueError('Point-only route representation')
        controller=RouteController(p,root,condition)
    elif condition.startswith('checkpoint_'):
        controller=CheckpointController(p,root,condition)
    elif condition=='planner':
        from impls.legacy.networks.baseline_planner import PlannerController
        controller=PlannerController(p,root,planner)
    elif condition not in ('native','goal_alias'):raise ValueError(condition)
    if controller is not None:
        p.actions=controller.actions
        if hasattr(controller,'reset'):p.reset_diagnostic=controller.reset
    initializer=None
    if split=='transfer':
        if not p.record['env'].startswith('point'):raise ValueError('Point-only transfer bank')
        bank={(r['task'],r['episode']):r for r in read(root/'transfer_bank.json')['records']}
        def initialize(env,state,info,task):
            r=bank[(task['task'],task['episode'])];s=np.asarray(r['start']);g=np.asarray(r['goal'])
            env.unwrapped.set_state(s,np.zeros_like(env.unwrapped.data.qvel))
            env.unwrapped.set_goal(goal_xy=g)
            state=np.asarray(env.unwrapped.get_ob()).copy()
            if not np.allclose(state,s,rtol=0,atol=1e-7):raise ValueError('Transfer restoration mismatch')
            return state,{**info,'goal':g.copy()},{'transfer_pair':r,'transfer_bank_sha256':sha(root/'transfer_bank.json')}
        initializer=initialize
    protocol={'job':job,'condition':condition,'split':split,'trained_checkpoint':str(trained) if trained else None,
       'planner_checkpoint':str(planner) if planner else None,'episode_start':ep_start,'episodes_per_task':n,
       'parameter_updates_in_evaluation':0,'backend':'cpu','policy_devices':[str(x) for x in p.jax.devices()],
       'max_episode_steps':int(p.env.spec.max_episode_steps),'goal_tolerance':float(p.env.unwrapped._goal_tol),
       'scope':'Task and budget unchanged except explicit transfer-bank start/goal replacement. Train graph/controller memory is additional resource; map used only for posthoc metrics or transfer-bank stratification.',
       'route_timing':'Whole original policy receives data-node local goals. Hold freezes only the command; policy still recomputes actions every step.',
       'checkpoint_combination':'Same training seed at800k/900k/1M; three snapshots, extra memory. Periodic starts at800k, cycles every100steps; mean queries all three.'}
    write(output/'protocol.json',protocol)
    native_check=condition=='native' and not trained and split!='transfer' and cfg.get('native_reproduction_check',True)
    variant='native' if native_check else 'goal_alias' if condition=='goal_alias' else 'generalization'
    summary=run(p,output,cfg,variant,n,episode_start=ep_start,initializer=initializer)
    summary.update(condition=condition,split=split,trained_checkpoint=str(trained) if trained else None,
                   oracle_scope=protocol['scope'])
    if native_check and not summary['episode_reproduction']['all_success_and_lengths_exact']:
        raise ValueError('Original CPU policy failed exact reproduction')
    if isinstance(controller,RouteController):summary['route_queries_including_padding']={'count':controller.count,'fallbacks':controller.fallbacks}
    write(output/'summary.json',summary)
    if controller is not None and hasattr(controller,'close'):controller.close()
    p.env.close();status(output,'completed',stage='evaluation',episodes=summary['episodes'],success_rate=summary['success_rate'])
