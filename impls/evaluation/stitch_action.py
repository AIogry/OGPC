"""Held-out official PointMaze episodes, fixed interfaces, and physical trace auditing."""
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from impls.utils.baseline_support import read, sha, stamp, use_local_diagnostics, write
from impls.utils.ogpc_sources import local_teacher_source
from impls.utils.stitch_routes import StitchGraph
from impls.utils.stitch_students import load_teacher
from impls.utils.supervision_decomposition import recover_path, read_route
from impls.utils.supervision_action_distillation import DirectActor


def fixed_environment(root,cfg):
    protocol = read(Path(root) / 'protocol.json')
    source = local_teacher_source(protocol['teacher_source'], protocol['teacher_code_signature'])
    sys.path[:0]=[str(source/'impls'),str(source)]
    import ogbench
    if not Path(ogbench.__file__).resolve().is_relative_to(source):raise ValueError('Wrong environment source')
    env=ogbench.make_env_and_datasets(cfg['dataset'],env_only=True);env.unwrapped.mujoco_renderer.close()
    if (env.spec.id,env.spec.max_episode_steps,env.unwrapped._goal_tol,env.unwrapped.num_tasks)!=(cfg['environment'],1000,1.,5):
        raise ValueError('Official PointMaze task has changed')
    return env


def reset_identity(env,s,info):
    import mujoco
    raw=env.unwrapped; spec=mujoco.mjtState.mjSTATE_INTEGRATION
    physical=np.empty(mujoco.mj_stateSize(raw.model,spec));mujoco.mj_getState(raw.model,raw.data,physical,spec)
    return {'initial_state':np.asarray(s).tolist(),'goal':np.asarray(info['goal']).tolist(),
        'physical_goal':np.asarray(raw.cur_goal_xy).tolist(),'integration_sha256':hashlib.sha256(physical.tobytes()).hexdigest()}


def cohort(root,cfg):
    root=Path(root);allocation=read(root/'episodes.json');env=fixed_environment(root,cfg);rows=[]
    for r in allocation:
        s,info=env.reset(seed=r['env_seed'],options={'task_id':r['task']})
        rows.append({**r,**reset_identity(env,s,info)})
    env.close();write(root/'official_cohort.json',{'created_at':stamp(),'episode_seed_table_sha256':sha(root/'episodes.json'),
        'environment':cfg['environment'],'success_radius_m':1.,'step_budget':1000,'rows':rows})
    print(f'Saved {len(rows)} official resets and full-physics identities.',flush=True)


class DirectEnvironment:
    def __init__(self,root,cfg):
        self.root=root;self.cfg=cfg;self.env=self.make_env()
        import jax
        if jax.default_backend()!='cpu':raise ValueError('Official rollouts use CPU actor math')
        self.jax=jax;self.record=read(root/'teacher/identity.json');self.reproducibility=read(root/'teacher/artifacts/reproducibility.json')

    def make_env(self):return fixed_environment(self.root,self.cfg)


class Interface:
    def __init__(self,root,cfg,diagnostics=None,arm=None,seed=0):
        self.arm=arm;self.graph=None;self.cp=None;self.batches=0;self.padded_slots=0;self.flags=[];self.commands=[]
        if arm in cfg['references']:
            self.policy=load_teacher(root);self.act=self.policy.actions
            if arm=='exact_global':self.graph=StitchGraph(root)
        else:
            self.policy=DirectEnvironment(root,cfg)
            self.cp=root/'students'/f'{arm}__s{seed}'/'checkpoint_30000.pkl'
            self.direct=DirectActor(self.policy,self.cp);self.act=self.direct.actions
        self.reset([])

    def reset(self,jobs):self.traces=[];self.goals=[]

    def actions(self,states,goals,keys,targets=None):
        if targets is not None:raise ValueError('No externally supplied targets')
        self.batches+=1;self.padded_slots+=len(states)
        if self.graph is not None:
            i,si=self.graph.attach(states);j,sj=self.graph.attach(goals)
            cmd,_,_,invalid=self.graph.global_labels(states,goals,i,j)
            no_path=(i>=0)&(j>=0)&invalid
            self.traces.append(np.column_stack([si,sj,no_path,invalid]).astype(np.uint8));self.goals.append(cmd.astype(np.float32))
            return self.act(states,cmd,keys)
        return self.act(states,goals,keys)

    def episode_metadata(self,index,steps):
        if self.graph is None:return {'physical_policy_steps':steps}
        # Exclude padded and already terminated slots from all fallback denominators.
        flags=np.asarray(self.traces)[:steps,index];cmd=np.asarray(self.goals)[:steps,index]
        self.flags.append(flags);self.commands.append(cmd)
        return {'physical_policy_steps':steps,'start_nearest':int((flags[:,0]==1).sum()),
            'goal_nearest':int((flags[:,1]==1).sum()),'start_unattached':int((flags[:,0]==2).sum()),
            'goal_unattached':int((flags[:,1]==2).sum()),'no_path_steps':int(flags[:,2].sum()),'fallback_steps':int(flags[:,3].sum())}


def preflight(root,cfg,diagnostics=None,arm=None,seed=0):
    root=Path(root); interface=Interface(root,cfg,arm=arm,seed=seed);env=interface.policy.env;obs,info=env.reset(seed=990817,options={'task_id':3})
    goal=info['goal'].copy(); physical=np.array(env.unwrapped.cur_goal_xy, copy=True);keys=np.zeros((1,2),np.uint32);log=[]
    for step in range(12):
        s=np.array([obs]);g=np.array([goal]);a=interface.actions(s,g,keys)
        if a.shape!=(1,2) or not np.isfinite(a).all() or np.max(abs(a))>1.:raise ValueError('Invalid action')
        if interface.graph is not None:
            graph=interface.graph;i,_=graph.attach(s);j,_=graph.attach(g);u=goal
            if i[0]>=0 and j[0]>=0:
                path=recover_path(graph.hop[j[0]],i[0],j[0]);u=read_route(obs,goal,path,graph.nodes)[0] if len(path) else goal
            if not np.array_equal(interface.goals[-1][0],np.asarray(u,np.float32)) or not np.array_equal(a,interface.act(s,np.array([u]),keys)):
                raise ValueError('Teacher command/action parity failed')
        nxt,_,done,timeout,f=env.step(a[0]);expect=np.linalg.norm(env.unwrapped.get_xy()-physical)<=1.
        if not np.array_equal(physical,env.unwrapped.cur_goal_xy) or bool(f['success'])!=expect or done!=expect or timeout:
            raise ValueError('Goal or original termination changed')
        log.append({'s':obs,'goal':goal,'action':a[0],'success':expect});obs=nxt
        if done:break
    # Independent positive check of original 1m goal rule, excluded from rollouts and offline construction.
    env.reset(seed=990818,options={'task_id':3});env.unwrapped.set_xy(np.array(env.unwrapped.cur_goal_xy, copy=True));_,_,done,_,f=env.step(np.zeros(2))
    if not done or not bool(f['success']):raise ValueError('Positive success check failed')
    env.close();kind=arm if arm in cfg['references'] else 'student'
    write(root/'preflight'/(kind+'.json'),{'passed':True,'arm':arm,'seed':seed,'controller_steps':log,'positive_goal_check':True,
          'original_environment':env.spec.id,'max_steps':env.spec.max_episode_steps,'checkpoint':str(interface.cp) if interface.cp else None,'time':stamp()})


def evaluate(root,cfg,diagnostics=None,arm=None,seed=0):
    root=Path(root);use_local_diagnostics();from diagnostics import rollouts
    for kind in ['native','exact_global','student']:
        if not read(root/'preflight'/(kind+'.json'))['passed']:raise ValueError('Execution preflight missing')
    out=root/'evaluations'/(arm if arm in cfg['references'] else f'{arm}__s{seed}');out.mkdir(parents=True,exist_ok=False)
    interface=Interface(root,cfg,arm=arm,seed=seed);p=interface.policy;prot=read(root/'protocol.json');c=read(root/'official_cohort.json')
    lookup={(r['task'],r['episode']):r for r in c['rows']};raw_rows=rollouts.make_tasks(p,cfg['episodes_per_task'],prot['first_episode'])
    if raw_rows!=read(root/'episodes.json') or sha(root/'episodes.json')!=c['episode_seed_table_sha256']:raise ValueError('Pairing seeds changed')
    def check_reset(env,s,info,job):
        expect=lookup[(job['task'],job['episode'])];observed=reset_identity(env,s,info)
        if any(expect[k]!=v for k,v in observed.items()):raise ValueError('Paired reset physics or goal changed')
        return s,info,{'paired_physics_sha256':observed['integration_sha256']}
    p.actions=interface.actions;p.reset_diagnostic=interface.reset;p.episode_metadata=interface.episode_metadata
    write(out/'protocol.json',{'arm':arm,'student_seed':seed if interface.cp else None,'teacher_seed':0,
        'teacher_sha256':read(root/'teacher/identity.json')['checkpoint_sha256'],'student_sha256':sha(interface.cp) if interface.cp else None,
        'official_cohort_sha256':sha(root/'official_cohort.json'),'evaluation_endpoints':'Original goal success or 1000 steps',
        'inputs':'New physical state at every environment step, temperature zero and paired actor random stream.'})
    started=time.monotonic()
    try:rollouts.run(p,out,cfg,'generalization',cfg['episodes_per_task'],episode_start=prot['first_episode'],initializer=check_reset)
    finally:p.env.close()
    records=read(out/'records.json');steps=sum(r['steps'] for r in records);n=len(records);assert n==200
    if interface.graph is not None:
        np.savez_compressed(out/'commands.npz',commands=np.concatenate(interface.commands),flags=np.concatenate(interface.flags),
            offsets=np.r_[0,np.cumsum([r['steps'] for r in records])],flag_columns=['start_status','goal_status','no_path','fallback'])
    summary={'completed_at':stamp(),'arm':arm,'student_seed':seed if interface.cp else None,'episodes':n,
             'successes':sum(r['success'] for r in records),'success_rate':np.mean([r['success'] for r in records]),
             'physical_steps':steps,'teacher_policy_inputs':steps if interface.cp is None else 0,'student_policy_inputs':steps if interface.cp else 0,
             'graph_route_queries':steps if interface.graph is not None else 0,'fresh_shortest_path_solver_calls':0,
             'graph_execution':'Per-step search/readout using cached goal-specific Dijkstra successors' if interface.graph else 'none',
             'total_batched_network_calls':interface.batches,'slots_including_padding':interface.padded_slots,'wall_seconds':time.monotonic()-started,
             'records_sha256':sha(out/'records.json'),'trajectories_sha256':sha(out/'trajectories.npz')}
    if interface.graph is not None:
        cols=['start_nearest','goal_nearest','start_unattached','goal_unattached','no_path_steps','fallback_steps']
        summary['attachment_counts']={k:sum(r['diagnostic'][k] for r in records) for k in cols};summary['commands_sha256']=sha(out/'commands.npz')
    write(out/'summary.json',summary)
