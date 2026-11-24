"""Complete Point simulator snapshots, replay checks and source-state collection."""
import copy
import argparse
from collections import Counter
from pathlib import Path
import os
import time
import numpy as np

from impls.utils.baseline_support import read, write, sha, stamp, dependencies
from impls.utils.ogpc_sources import local_teacher_source


def time_limit(env):
    current=env
    while True:
        if '_elapsed_steps' in vars(current):return current
        if not hasattr(current,'env'):raise ValueError('Registered TimeLimit wrapper not found')
        current=current.env


def capture(env):
    import mujoco
    e=env.unwrapped;spec=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(e.model,spec),np.float64)
    mujoco.mj_getState(e.model,e.data,state,spec)
    return {'integration':state,'elapsed_steps':int(time_limit(env)._elapsed_steps),
            'rng':copy.deepcopy(e.np_random.bit_generator.state),'goal':np.asarray(e.cur_goal_xy).copy(),
            'observation':np.asarray(e.get_ob()).copy(),'state_spec':int(spec)}


def restore(env,snapshot,env_seed,task):
    import mujoco
    e=env.unwrapped
    _,info=env.reset(seed=int(env_seed),options={'task_id':int(task)})
    if not np.array_equal(info['goal'],snapshot.get('policy_goal',snapshot['goal'])):
        raise ValueError('Snapshot reset changed the original task goal')
    e.set_goal(goal_xy=np.asarray(snapshot['goal']).copy())
    spec=int(snapshot['state_spec']);state=np.asarray(snapshot['integration'],np.float64)
    mujoco.mj_setState(e.model,e.data,state,spec)
    mujoco.mj_forward(e.model,e.data)
    # Forward refreshes derived quantities; reinstate the captured integration
    # fields (including warm-start/control state) before the next true step.
    mujoco.mj_setState(e.model,e.data,state,spec)
    time_limit(env)._elapsed_steps=int(snapshot['elapsed_steps'])
    e.np_random.bit_generator.state=copy.deepcopy(snapshot['rng'])
    if not np.array_equal(e.get_ob(),snapshot['observation']):raise ValueError('Full-state restoration changed observation')


def original_environment(root):
    import sys
    root=Path(root);dependencies(root);record=read(root/'inventory.json')['selected'][0]
    source=local_teacher_source(record);sys.path.insert(0,str(source))
    import ogbench
    if not Path(ogbench.__file__).resolve().is_relative_to(source):raise ValueError('Wrong frozen simulator')
    env=ogbench.make_env_and_datasets(record['env'],env_only=True)
    env.unwrapped.mujoco_renderer.close()
    return env


def replay_preflight(root):
    """Twelve old-case full-state restores, before any new branch outcomes."""
    root=Path(root);cfg=read(root/'config.json');env=original_environment(root);rows=[]
    try:
        for model in read(root/'inventory.json')['selected']:
            if model['method'] not in cfg['core_executors']:continue
            out=root/'evaluations'/f'eval__{model["id"]}__NATIVE__pilot'
            records=read(out/'records.json');i=next(i for i,r in enumerate(records) if r['task']==1 and r['episode']==90);record=records[i]
            with np.load(out/'trajectories.npz') as z:
                actions=z['actions'][z['action_offsets'][i]:z['action_offsets'][i+1]]
                observations=z['observations'][z['observation_offsets'][i]:z['observation_offsets'][i+1]]
            for at in [20,50]:
                state,info=env.reset(seed=record['env_seed'],options={'task_id':record['task']})
                for t,a in enumerate(actions[:at]):
                    state,*_=env.step(a)
                    if not np.array_equal(np.asarray(state,np.float32),observations[t+1]):raise ValueError('Old source replay differs')
                snapshot=capture(env);reference=[]
                for a in actions[at:at+10]:
                    state,_,terminated,truncated,info=env.step(a)
                    reference.append((capture(env),bool(terminated),bool(truncated),bool(info['success'])))
                restore(env,snapshot,record['env_seed'],record['task'])
                for a,(expected,old_done,old_limit,old_success) in zip(actions[at:at+10],reference):
                    state,_,terminated,truncated,info=env.step(a);actual=capture(env)
                    for key in ['integration','observation','goal']:
                        if not np.array_equal(actual[key],expected[key]):raise ValueError('Full-state same-action replay differs:'+key)
                    if actual['rng']!=expected['rng'] or actual['elapsed_steps']!=expected['elapsed_steps']:
                        raise ValueError('Wrapper/RNG restoration differs')
                    if (bool(terminated),bool(truncated),bool(info['success']))!=(old_done,old_limit,old_success):
                        raise ValueError('Restoration changes physical outcomes')
                rows.append({'model':model['id'],'task':1,'episode':90,'snapshot_step':at,'replayed_steps':len(reference),
                             'complete_integration_state_bitwise_equal':True,'wrapper_goal_rng_equal':True})
    finally:env.close()
    result={'passed':True,'verified_at':stamp(),'source_sha256':sha(Path(__file__)),'cases':rows,
            'scope':'Twelve existing PhaseA pilot snapshots with10 stored actions each; no new performance or teacher labels. Checks full integration state, observation, wrapper elapsed steps, goal, RNG and termination flags.'}
    write(root/'analysis/B_snapshot_replay_preflight.json',result)
    return result


class CaptureEnvironment:
    def __init__(self,env,output):
        self.env=env;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)

    def __getattr__(self,name):return getattr(self.env,name)

    def remember(self):
        state=capture(self.env)
        self.integration.append(state['integration']);self.observations.append(state['observation']);self.elapsed.append(state['elapsed_steps'])
        if not self.rng_pool or state['rng']!=self.rng_pool[-1]:self.rng_pool.append(state['rng'])
        self.rng_ids.append(len(self.rng_pool)-1)
        self.spec=state['state_spec']

    def reset(self,*args,**kwargs):
        result=self.env.reset(*args,**kwargs);self.seed=int(kwargs['seed']);self.task=int(kwargs['options']['task_id'])
        self.goal=np.asarray(result[1]['goal']).copy();self.integration=[];self.observations=[];self.elapsed=[]
        self.rng_pool=[];self.rng_ids=[];self.actions=[];self.flags=[];self.remember()
        return result

    def step(self,action):
        result=self.env.step(action);self.actions.append(np.asarray(action).copy())
        self.flags.append([bool(result[2]),bool(result[3]),bool(result[4]['success'])]);self.remember()
        if result[2] or result[3]:
            stem=f'task{self.task}_envseed{self.seed}'
            path=self.output/(stem+'.npz')
            if path.exists():raise FileExistsError('Source physics case repeated: '+str(path))
            np.savez_compressed(path,integration=np.asarray(self.integration),observations=np.asarray(self.observations),
                elapsed_steps=np.asarray(self.elapsed),rng_ids=np.asarray(self.rng_ids),actions=np.asarray(self.actions),flags=np.asarray(self.flags))
            write(self.output/(stem+'.json'),{'task':self.task,'env_seed':self.seed,'goal':self.goal,'state_spec':self.spec,
                  'rng_pool':self.rng_pool,'sha256':sha(path),'steps':len(self.actions)})
        return result


def collect(root,model):
    """One snapshot per new source episode, balanced by task/phase/visited cell."""
    from impls.utils.baseline_support import policy_for
    from impls.evaluation.supervision_decomposition_rollouts import RecordedCommands,planner_path
    root=Path(root);cfg=read(root/'config.json');ext=root/'extensions/B';protocol=read(ext/'protocol.json')
    if not read(root/'analysis/B_snapshot_replay_preflight.json')['passed']:raise ValueError('Full-state replay preflight required')
    out=root/'evaluations'/('snapshots__'+model);out.mkdir(parents=True,exist_ok=False)
    p=policy_for(root,model,platform='cpu');base_actions=p.actions;base_make=p.make_env
    from diagnostics.rollouts import run
    from diagnostics.geometry import MazeGraph
    graph=MazeGraph(p.env);started=time.monotonic()
    write(out/'protocol.json',{'created_at':stamp(),'model':model,'B_protocol_sha256':sha(ext/'protocol.json'),
          'reliability_thresholds_sha256':sha(ext/'reliability_thresholds.json'),'collection_source_sha256':sha(Path(__file__)),
          'source_episode_range':[400,419],'drivers':['NATIVE','G4_student'],'new_source_episodes':200,
          'physical_state_spec':'mjSTATE_INTEGRATION plus wrapper elapsed steps, goal, environment RNG and actor carry key',
          'executor_checkpoint_sha256':p.record['checkpoint_sha256'],
          'G4_student_checkpoint_sha256':sha(planner_path(root,'G4',p.record['seed']))})
    source_rows=[]
    try:
        for driver in ['NATIVE','G4']:
            directory=out/'sources'/driver;directory.mkdir(parents=True,exist_ok=False)
            p.actions=base_actions
            controller=RecordedCommands(p,root,planner_path(root,driver,p.record['seed']))
            p.actions=controller.actions;p.reset_diagnostic=controller.reset;p.episode_metadata=controller.metadata
            p.make_env=lambda directory=directory:CaptureEnvironment(base_make(),directory/'physics')
            summary=run(p,directory,cfg,'generalization',20,episode_start=400);controller.save(directory)
            summary['scope']='Original task/source policy. Full physical-state capture is diagnostic only; all simulator outcomes stay out of offline model and student labels.'
            write(directory/'summary.json',summary)
            for row in read(directory/'records.json'):source_rows.append((driver,row))
        p.actions=base_actions;p.make_env=base_make
        jax=p.jax
        @jax.jit
        def key_after(seed,steps):
            return jax.lax.fori_loop(0,steps,lambda _,key:jax.random.split(key)[0],jax.random.PRNGKey(seed))
        rng=np.random.default_rng(protocol['diagnostic_random_seed']+p.record['seed']+(0 if p.record['method']=='coghp' else 100))
        balance=Counter();selected=[];states=[];observations=[];actor_keys=[];replay_rows=[]
        for driver,row in sorted(source_rows,key=lambda x:(x[0],x[1]['task'],x[1]['episode'])):
            split='development' if row['episode']<410 else 'confirmation'
            offset=row['episode']-(400 if split=='development' else 410);phase=offset%5
            directory=out/'sources'/driver/'physics';stem=f'task{row["task"]}_envseed{row["env_seed"]}'
            meta=read(directory/(stem+'.json'));path=directory/(stem+'.npz')
            if sha(path)!=meta['sha256']:raise ValueError('Source physics changed before snapshot selection')
            with np.load(path) as z:physics={k:z[k] for k in z.files}
            n=len(physics['actions'])
            if len(physics['integration'])!=n+1 or n!=row['steps']:raise ValueError('Physics capture count differs')
            phase_ids=np.minimum(4,np.floor((np.arange(n)+.5)/n*5).astype(int))
            eligible=np.flatnonzero(phase_ids==phase)
            if not len(eligible):raise ValueError('Assigned snapshot phase empty; needs disclosed protocol adjustment')
            cell_members={}
            for t in eligible:cell_members.setdefault(graph.cell(physics['observations'][t]),[]).append(int(t))
            minimum=min(balance[(split,driver,row['task'],cell)] for cell in cell_members)
            cells=sorted(cell for cell in cell_members if balance[(split,driver,row['task'],cell)]==minimum)
            cell=cells[int(rng.integers(len(cells)))];at=int(rng.choice(cell_members[cell]));balance[(split,driver,row['task'],cell)]+=1
            carry=np.asarray(key_after(np.uint32(row['actor_seed']),np.int32(at)),np.uint32)
            snapshot={'integration':physics['integration'][at],'elapsed_steps':int(physics['elapsed_steps'][at]),
                      'rng':meta['rng_pool'][int(physics['rng_ids'][at])],'goal':np.asarray(meta['goal']),
                      'observation':physics['observations'][at],'state_spec':meta['state_spec']}
            restore(p.env,snapshot,row['env_seed'],row['task'])
            replay_steps=min(25,n-at)
            for k,action in enumerate(physics['actions'][at:at+replay_steps],at+1):
                _,_,terminated,truncated,info=p.env.step(action);actual=capture(p.env)
                if not np.array_equal(actual['integration'],physics['integration'][k]) or not np.array_equal(actual['observation'],physics['observations'][k]):
                    raise ValueError('Selected snapshot does not reproduce original full physical sequence')
                if (bool(terminated),bool(truncated),bool(info['success']))!=tuple(physics['flags'][k-1]):
                    raise ValueError('Selected snapshot replay termination differs')
            ident=len(selected);continue_full=offset in [(row['task']-1)%5,(row['task']-1)%5+5]
            selected.append({'snapshot_id':ident,'model':model,'split':split,'driver':driver,'task':row['task'],'episode':row['episode'],
                 'env_seed':row['env_seed'],'actor_seed':row['actor_seed'],'source_step':at,'remaining_budget':1000-at,
                 'goal':snapshot['goal'],'observation':snapshot['observation'],'state_spec':meta['state_spec'],
                 'elapsed_steps':snapshot['elapsed_steps'],'rng':snapshot['rng'],'actor_carry_key':carry,
                 'phase_bin':phase,'spatial_cell':cell,'full_continuation':continue_full,
                 'source_physics':str(path.relative_to(root)),'source_physics_sha256':meta['sha256']})
            states.append(snapshot['integration']);observations.append(snapshot['observation']);actor_keys.append(carry)
            replay_rows.append({'snapshot_id':ident,'stored_actions_replayed':replay_steps,'full_physics_bitwise_equal':True})
        if len(selected)!=200 or sum(x['full_continuation'] for x in selected)!=40:raise ValueError('Snapshot budget differs')
        for split in ['development','confirmation']:
            subset=[x for x in selected if x['split']==split]
            if len(subset)!=100 or sum(x['full_continuation'] for x in subset)!=20:raise ValueError('Snapshot split imbalance')
        np.savez_compressed(out/'snapshots.npz',integration=np.asarray(states),observations=np.asarray(observations),actor_carry_key=np.asarray(actor_keys))
        write(out/'snapshots.json',selected);write(out/'replay_audit.json',{'passed':True,'source_sha256':sha(Path(__file__)),'cases':replay_rows})
        if sha(p.record['checkpoint'])!=p.record['checkpoint_sha256']:raise ValueError('Frozen executor changed')
        summary={'completed_at':stamp(),'model':model,'snapshots':200,'source_episodes':200,'full_continuation_snapshots':40,
                 'environment_steps_source':sum(row['steps'] for _,row in source_rows),
                 'environment_steps_replay':sum(x['stored_actions_replayed'] for x in replay_rows),
                 'wall_seconds':time.monotonic()-started,'snapshot_cache_sha256':sha(out/'snapshots.npz'),
                 'snapshot_records_sha256':sha(out/'snapshots.json'),'all_selected_full_state_replays_exact':True}
        write(out/'summary.json',summary);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'snapshots':200})
        return summary
    finally:p.env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['preflight','collect'])
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--model')
    args=parser.parse_args();result=replay_preflight(args.root) if args.action=='preflight' else collect(args.root,args.model)
    print({k:result[k] for k in result if k in ['passed','model','snapshots','source_episodes','wall_seconds']})
