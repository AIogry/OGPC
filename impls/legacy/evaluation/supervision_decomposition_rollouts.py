"""Original scalar-preserving CPU evaluator with recorded outer commands."""
import os
import hashlib
from pathlib import Path
import resource
import time
import numpy as np

from impls.runtime.artifacts import baseline_artifact, read,write,sha,stamp,policy_for


class RecordedCommands:
    def __init__(self,policy,root,checkpoint=None):
        self.base=policy.actions;self.planner=None;self.commands=[];self.handoffs=[];self.offsets=[0]
        self.scope='Actual input to the complete frozen policy. NATIVE records its final goal, not internal high-actor latent commands.'
        if checkpoint is not None:
            from impls.legacy.networks.baseline_planner import PlannerController
            self.planner=PlannerController(policy,root,checkpoint)
            self.planner.original=self.capture
        self.reset([])

    def reset(self,jobs):
        self.batch_commands=[];self.batch_handoffs=[]

    def capture(self,states,commands,keys):
        self.batch_commands.append(np.asarray(commands,np.float32).copy())
        self.batch_handoffs.append(self.current_handoff.copy())
        return self.base(states,commands,keys)

    def actions(self,states,goals,keys,targets=None):
        if targets is not None:raise ValueError('Only the complete-policy outer interface is registered')
        self.current_handoff=(np.linalg.norm(goals-states,axis=-1)<=1.) if self.planner else np.zeros(len(states),bool)
        if self.planner:return self.planner.actions(states,goals,keys)
        return self.capture(states,goals,keys)

    def metadata(self,index,steps):
        commands=np.asarray(self.batch_commands)[:steps,index];handoff=np.asarray(self.batch_handoffs)[:steps,index]
        self.commands.append(commands);self.handoffs.append(handoff);self.offsets.append(self.offsets[-1]+steps)
        changes=np.linalg.norm(np.diff(commands,axis=0),axis=-1)
        return {'outer_command_steps':steps,'final_goal_handoff_steps':int(handoff.sum()),
            'mean_outer_command_change_m':float(changes.mean()) if len(changes) else 0.,
            'outer_command_changes_over2m':int(np.sum(changes>2.)),
            'scope':self.scope}

    def save(self,out):
        np.savez_compressed(Path(out)/'commands.npz',commands=np.concatenate(self.commands),
            final_goal_handoff=np.concatenate(self.handoffs),action_offsets=np.asarray(self.offsets,np.int64))


def planner_path(root,condition,seed):
    if condition=='NATIVE':return None
    if condition in ('T25','GLEGACY'):return Path(root)/'reused_planners'/f'{condition}__s{seed}'/'planner.pkl'
    return Path(root)/'jobs'/f'train__{condition}__s{seed}'/'checkpoint_30000.pkl'


def evaluate(root,model,condition,split,out,episode_start=None,episodes=None,bank=None,action_checkpoint=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False);cfg=read(root/'config.json')
    p=policy_for(root,model,platform='cpu');record=p.record
    cp=None if action_checkpoint is not None else planner_path(root,condition,record['seed'])
    direct_cp=Path(action_checkpoint) if action_checkpoint is not None else None
    if direct_cp is not None:
        from impls.legacy.utils.supervision_action_distillation import DirectActor
        p.actions=DirectActor(p,direct_cp).actions
    controller=RecordedCommands(p,root,cp);p.actions=controller.actions;p.reset_diagnostic=controller.reset;p.episode_metadata=controller.metadata
    if direct_cp:controller.scope='Original final-goal input to the direct-action student; there is no outer subgoal or frozen-executor call.'
    allocation=read(root/'protocol.json')['allocation']
    if episode_start is None:episode_start=allocation['A_'+split][0]
    if episodes is None:episodes=10 if split=='pilot' else 40
    protocol={'created_at':stamp(),'model':model,'condition':condition,'split':split,'episode_start':episode_start,
        'episodes_per_task':episodes,'model_seed':record['seed'],'planner_seed':record['seed'] if cp else None,
        'original_checkpoint_sha256':record['checkpoint_sha256'],'planner_checkpoint':str(cp) if cp else None,
        'planner_checkpoint_sha256':sha(cp) if cp else None,'backend':'cpu','policy_devices':[str(x) for x in p.jax.devices()],
        'direct_action_checkpoint':str(direct_cp) if direct_cp else None,
        'direct_action_checkpoint_sha256':sha(direct_cp) if direct_cp else None,
        'interface':'direct_action_student' if direct_cp else 'outer_goal_planner' if cp else 'native',
        'max_episode_steps':int(p.env.spec.max_episode_steps),'goal_tolerance':float(p.env.unwrapped._goal_tol),
        'temperature':0.,'physical_task_unchanged':True,'parameter_updates':0,'replan_period':1,
        'scope':'The outer planner calls the original complete policy. Environment goal and observation/action/RNG pathways use the frozen Round4 evaluator. Map is used only in posthoc geometry metrics.'}
    if protocol['max_episode_steps']!=1000 or protocol['goal_tolerance']!=1.:raise ValueError('Point task contract differs')
    from diagnostics import rollouts
    initializer=None;original_make_tasks=rollouts.make_tasks
    if bank is not None:
        import mujoco
        bank=Path(bank);data=read(bank);lookup={(r['task'],r['episode']):r for r in data['records']}
        def make_bank_tasks(policy,count,episode_start=0):
            return [{'task':r['task'],'episode':r['episode'],
                     'env_seed':rollouts.episode_seeds(policy,r['task'],r['episode'])[0],
                     'actor_seed':rollouts.episode_seeds(policy,r['task'],r['episode'])[1]} for r in data['records']]
        def initialize(env,state,info,job):
            row=lookup[(job['task'],job['episode'])];start=np.asarray(row['start'],np.float64);goal=np.asarray(row['goal'],np.float64)
            env.unwrapped.set_state(start,np.zeros_like(env.unwrapped.data.qvel));env.unwrapped.set_goal(goal_xy=goal)
            state=np.asarray(env.unwrapped.get_ob()).copy()
            if not np.array_equal(state,start):raise ValueError('Bank initial position differs')
            spec=mujoco.mjtState.mjSTATE_INTEGRATION;physics=np.empty(mujoco.mj_stateSize(env.unwrapped.model,spec))
            mujoco.mj_getState(env.unwrapped.model,env.unwrapped.data,physics,spec)
            return state,{**info,'goal':goal.copy()},{'bank_pair_id':row['bank_pair_id'],'matched_pair_id':row['matched_pair_id'],
                'bank_covered_at_1m':row['covered_at_1m'],'bank_sha256':sha(bank),
                'bank_initial_physics_sha256':hashlib.sha256(physics.tobytes()).hexdigest()}
        initializer=initialize;rollouts.make_tasks=make_bank_tasks
        protocol.update(bank_path=str(bank),bank_sha256=sha(bank),bank_pairs=len(data['records']),episodes_per_task=None,
            bank_task_counts={str(t):sum(r['task']==t for r in data['records']) for t in range(1,6)},
            physical_task_unchanged=False,task_override='Fixed same-map start/goal bank; original success radius/budget/dynamics unchanged.')
    if direct_cp:
        protocol['scope']='Direct(s,g)->action student; the original executor identifies its teacher and is not called for deployment actions. Original final goal/success/budget and CPU evaluator are retained.'
    write(out/'protocol.json',protocol);start=time.monotonic();cpu0=os.times()
    # No historical CSV exists for the new windows. Native old-case preflights
    # are checked explicitly below rather than inventing historical references.
    try:summary=rollouts.run(p,out,cfg,'generalization',episodes,episode_start=episode_start,initializer=initializer)
    finally:rollouts.make_tasks=original_make_tasks
    controller.save(out)
    with np.load(out/'trajectories.npz') as z:expected=z['action_offsets']
    if not np.array_equal(expected,controller.offsets):raise ValueError('Command/physical-step ledger differs')
    if sha(record['checkpoint'])!=record['checkpoint_sha256']:raise ValueError('Frozen execution checkpoint changed')
    if cp and sha(cp)!=protocol['planner_checkpoint_sha256']:raise ValueError('Planner changed during evaluation')
    if direct_cp and sha(direct_cp)!=protocol['direct_action_checkpoint_sha256']:raise ValueError('Direct actor changed during evaluation')
    cpu1=os.times();summary.update(condition=condition,split=split,model=model,episode_start=episode_start,
        final_goal_handoff_steps=int(sum(x.sum() for x in controller.handoffs)),
        wall_seconds=time.monotonic()-start,process_user_cpu_seconds=cpu1.user-cpu0.user,process_system_cpu_seconds=cpu1.system-cpu0.system,
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        physical_policy_queries=sum(len(x) for x in controller.commands),
        command_cache_sha256=sha(out/'commands.npz'),oracle_scope=protocol['scope'])
    summary.update(interface=protocol['interface'],frozen_executor_deployment_queries=0 if direct_cp else summary['physical_policy_queries'],
                   direct_student_deployment_queries=summary['physical_policy_queries'] if direct_cp else 0,
                   bank_sha256=sha(bank) if bank is not None else None)
    write(out/'summary.json',summary);p.env.close()
    write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'episodes':summary['episodes'],'success_rate':summary['success_rate']})
    return summary


def preflight(root,model,native_only=False,output=None):
    root=Path(root);cfg=read(root/'config.json');out=Path(output) if output else root/'jobs'/('preflight_cpu__'+model);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    conditions=[('NATIVE','native')] if native_only else [('NATIVE','native'),('T25','trajectory_regression'),('GLEGACY','route_regression')]
    for condition,old in conditions:
        current=out/condition;evaluate(root,model,condition,'reproduction',current,episode_start=0,episodes=1)
        origin=baseline_artifact(cfg['origin'])/'jobs'/f'eval__{model}__{old}__pilot'
        if not origin.exists():raise FileNotFoundError('Required original physical reference: '+str(origin))
        actual=read(current/'records.json');reference=read(origin/'records.json');index={(r['task'],r['episode']):i for i,r in enumerate(reference)}
        with np.load(current/'trajectories.npz') as a,np.load(origin/'trajectories.npz') as b:
            for i,record in enumerate(actual):
                j=index[(record['task'],record['episode'])];previous=reference[j]
                for key in ['initial_state','goal','env_seed','actor_seed','success','steps']:
                    if record[key]!=previous[key]:raise ValueError(f'Original reproduction differs:{condition}:{key}')
                obs=a['observations'][a['observation_offsets'][i]:a['observation_offsets'][i+1]]
                old_obs=b['observations'][b['observation_offsets'][j]:b['observation_offsets'][j+1]]
                act=a['actions'][a['action_offsets'][i]:a['action_offsets'][i+1]]
                old_act=b['actions'][b['action_offsets'][j]:b['action_offsets'][j+1]]
                if not np.array_equal(obs,old_obs) or not np.array_equal(act,old_act):
                    raise ValueError('Scalar-preserving physical trace reproduction failed')
                rows.append({'condition':condition,'task':record['task'],'episode':record['episode'],'steps':record['steps'],
                             'actions_bitwise_equal':True,'observations_bitwise_equal':True,'source_records_sha256':sha(origin/'records.json')})
    summary={'passed':True,'verified_at':stamp(),'model':model,'cases':len(rows),'rows':rows,
        'scope':f'Old episode0 for all5tasks and {len(conditions)} reused systems. Reproduction cases are not new performance observations.'}
    write(out/'summary.json',summary);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid()})
    return summary
