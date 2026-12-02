"""Matched closed-loop assessment on the registered Point/Ant Navigate tasks."""
import fcntl
from pathlib import Path
import sys
import time

import numpy as np

from impls.legacy.evaluation.point_ant_episodes import allocate
from impls.evaluation.physics import reset_identity
from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, use_local_diagnostics, write
from impls.runtime.sources import local_teacher_source


def model_record(root, body, method, seed):
    ident = f'{method}__{body}maze-giant-navigate-v0__s{seed}'
    return next(r for r in read(Path(root)/'inventory.json')['selected'] if r['id'] == ident)


class StudentEnvironment:
    """Official simulator and seed metadata for deploying a student without its teacher."""

    def __init__(self, record):
        self.record = record
        self.source = local_teacher_source(record)
        sys.path[:0] = [str(self.source/'impls'), str(self.source)]
        import jax
        import ogbench
        if not Path(ogbench.__file__).resolve().is_relative_to(self.source):
            raise RuntimeError('Wrong frozen environment source')
        if jax.default_backend() != 'cpu':
            raise RuntimeError('Official evaluation requires CPU action math')
        self.jax = jax
        self.ogbench = ogbench
        self.reproducibility = read(Path(record['artifacts'])/'reproducibility.json')
        self.env = self.make_env()

    def make_env(self):
        env = self.ogbench.make_env_and_datasets(self.record['env'],env_only=True)
        env.unwrapped.mujoco_renderer.close()
        return env


DIAGNOSTICS = ('start_status','goal_status','no_path','fallback','landmark_node','route_span_m')


class Controller:
    def __init__(self, root, body, method, seed, condition, *, graph_root=None,
                 checkpoint=None, step=30000, expected_sha256=None, student_condition=None,
                 frame_stride=None):
        from impls.legacy.utils.point_ant_students import load_student, load_teacher, student_checkpoint
        if condition not in ('NATIVE','EXACT_G4','ACTION_G4','EXACT_G2') or (
                condition == 'EXACT_G2' and (body,seed) != ('ant',0)):
            raise ValueError(f'Unregistered evaluation {body}/{method}/{seed}/{condition}')
        self.condition = condition
        self.graph = None
        self.student = None
        if condition == 'ACTION_G4':
            self.policy = StudentEnvironment(model_record(root,body,method,seed))
            self.student = Path(checkpoint) if checkpoint else student_checkpoint(root,body,method,seed,step)
            actor = load_student(root,body,method,seed,step=step,checkpoint=self.student,
                                 expected_sha256=expected_sha256,condition=student_condition)
            self.act = actor.actions
            self.loaded_step = actor.data['steps']
            self.loaded_sha256 = sha(self.student)
            if student_condition == 'L':
                from impls.legacy.utils.point_ant_routes import RouteGraph
                self.graph = RouteGraph(graph_root or root,body)
                self.span = 4.
        else:
            self.policy = load_teacher(root,body,method,seed)
            self.act = self.policy.actions
            self.loaded_step = 1000000
            self.loaded_sha256 = self.policy.record['checkpoint_sha256']
            if condition.startswith('EXACT'):
                from impls.legacy.utils.point_ant_routes import RouteGraph
                self.graph = RouteGraph(graph_root or root,body)
                self.span = 2. if condition == 'EXACT_G2' else 4.
        self.reset_counters()
        self.saved_diagnostics = []
        self.saved_commands = []
        self.frame_stride = frame_stride
        self.saved_frames = []
        self.reset([])

    def reset_counters(self):
        self.batch_calls = self.padded_slots = 0
        self.route_seconds = self.actor_seconds = 0.

    def reset(self, jobs):
        self.batch_diagnostics = []
        self.batch_commands = []
        self.batch_frames = []
        self.batch_steps = 0

    def actions(self, states, goals, keys, targets=None):
        if targets is not None:
            raise ValueError('Unexpected low-level targets')
        self.batch_calls += 1
        self.padded_slots += len(states)
        if self.frame_stride and self.batch_steps % self.frame_stride == 0:
            self.batch_frames.append(states.copy())
        self.batch_steps += 1
        command = goals
        if self.graph is not None:
            begin = time.monotonic()
            command, diagnostics = self.graph.commands(states,goals,lookahead=self.span)
            self.route_seconds += time.monotonic()-begin
            if command.shape != goals.shape:
                raise ValueError('Incomplete landmark')
            self.batch_commands.append(command.copy())
            self.batch_diagnostics.append(np.column_stack([diagnostics[k] for k in DIAGNOSTICS]))
        begin = time.monotonic()
        actions = self.act(states,command,keys)
        self.actor_seconds += time.monotonic()-begin
        return actions

    def metadata(self, i, steps):
        if self.frame_stride:
            self.saved_frames.append(np.asarray(self.batch_frames)[:(steps-1)//self.frame_stride+1,i])
        if self.graph is None:
            return {'physical_policy_steps':steps}
        if i == 0:
            self.batch_diagnostics = np.stack(self.batch_diagnostics)
            self.batch_commands = np.stack(self.batch_commands)
        flags = self.batch_diagnostics[:steps,i]
        cmd = self.batch_commands[:steps,i]
        self.saved_diagnostics.append(flags)
        self.saved_commands.append(cmd)
        start,goal,no_path,fallback,node,span = flags.T
        return dict(physical_policy_steps=steps, start_nearest=int((start==1).sum()),goal_nearest=int((goal==1).sum()),
                    start_unattached=int((start==2).sum()),goal_unattached=int((goal==2).sum()),
                    no_path_steps=int(no_path.sum()),fallback_steps=int(fallback.sum()),initial_reachable=not bool(fallback[0]),
                    landmark_switches=int(np.count_nonzero(np.any(np.diff(cmd,axis=0)!=0,axis=1))),
                    route_span_sum_m=float(span[~fallback.astype(bool)].sum()),
                    routed_steps=int(np.count_nonzero(~fallback.astype(bool))))


def check_environment(env,body):
    radius = 1. if body=='point' else .5
    obs_dim, act_dim = (2,2) if body=='point' else (29,8)
    if (env.spec.id,env.spec.max_episode_steps,env.unwrapped._goal_tol,env.unwrapped.num_tasks,env.action_space.shape) != (
            f'{body}maze-giant-v0',1000,radius,5,(act_dim,)):
        raise ValueError('Official task contract changed')
    return radius, obs_dim, act_dim


def physical_preflight(interface,body):
    env = interface.policy.env
    radius, obs_dim, act_dim = check_environment(env,body)
    state,info = env.reset(seed=990817,options={'task_id':3})
    goal = info['goal'].copy()
    physical = np.asarray(env.unwrapped.cur_goal_xy).copy()
    keys = np.zeros((1,2),np.uint32)
    if state.shape != goal.shape or state.shape != (obs_dim,):
        raise ValueError('Unexpected official observation or goal dimension')
    action = interface.actions(state[None],goal[None],keys)
    if action.shape != (1,act_dim) or not env.action_space.contains(action[0].astype(env.action_space.dtype)):
        raise ValueError('Physical preflight produced invalid action')
    command = interface.batch_commands[-1][0] if interface.graph is not None else goal
    if not np.array_equal(action,interface.act(state[None],command[None],keys)):
        raise ValueError('The deployed control interface did not use the recorded command')
    following,_,done,timeout,info = env.step(action[0])
    success = np.linalg.norm(env.unwrapped.get_xy()-physical)<=radius
    if not np.array_equal(env.unwrapped.cur_goal_xy,physical) or bool(info['success'])!=success or done!=success or timeout:
        raise ValueError('The original physical terminal rule or goal changed')
    record = dict(timestamp=stamp(),s=state,g=goal,command=command,action=action[0],next_state=following,
                  success=success,physical_goal=physical,radius=radius,condition=interface.condition,
                  command_diagnostics=dict(zip(DIAGNOSTICS,interface.batch_diagnostics[-1][0])) if interface.graph else None)
    env.reset(seed=990818,options={'task_id':3})
    env.unwrapped.set_xy(np.array(env.unwrapped.cur_goal_xy,copy=True))
    _,_,done,_,info = env.step(np.zeros(act_dim,dtype=np.float32))
    if not done or not info['success']:
        raise ValueError('Positive control for official success failed')
    interface.reset([])
    return record


def preflight_evaluation(root,body,method,seed,condition):
    interface = Controller(root,body,method,seed,condition)
    try:
        result = physical_preflight(interface,body)
        write(Path(root)/'evaluation_preflights'/body/method/f's{seed}'/f'{condition}.json',result)
        return result
    finally:
        interface.policy.env.close()


def cohort(root,body,seed,policy):
    """Generate the official reset identity once for all methods, after its seed table is frozen."""
    from diagnostics.rollouts import make_tasks
    alloc = read(root/'episode_allocation.json')[body][str(seed)]
    if make_tasks(policy,len(alloc)//5,alloc[0]['episode']) != alloc:
        raise ValueError('Source seed stream differs from registered pairing')
    folder = root/'cohorts'/body
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f's{seed}.json'
    with (folder/f's{seed}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            env = policy.make_env()
            try:
                rows=[]
                for job in alloc:
                    s,info=env.reset(seed=job['env_seed'],options={'task_id':job['task']})
                    rows.append({**job,**reset_identity(env,s,info)})
                write(path,rows)
            finally:
                env.close()
    rows=read(path)
    if [{k:r[k] for k in job} for r,job in zip(rows,alloc)] != alloc or len(rows)!=len(alloc):
        raise ValueError('Registered reset cohort changed')
    return rows,sha(path)


def check_reset(env,state,info,expected):
    identity=reset_identity(env,state,info)
    if any(expected[k]!=v for k,v in identity.items()):
        raise ValueError(f"Physical pairing differs at task {expected['task']} episode {expected['episode']}")


def trace_audit(policy,body,records,trace,cohort_rows):
    radius,obs_dim,act_dim=check_environment(policy.env,body)
    with np.load(trace,allow_pickle=False) as z:
        obs,actions,oi,ai=[z[k] for k in ('observations','actions','observation_offsets','action_offsets')]
    if (obs.ndim!=2 or actions.ndim!=2 or obs.shape[1]!=obs_dim or actions.shape[1]!=act_dim or
            not np.isfinite(obs).all() or not np.isfinite(actions).all() or (actions < policy.env.action_space.low).any()
            or (actions > policy.env.action_space.high).any() or len(records)!=len(cohort_rows)
            or len(oi)!=len(records)+1 or len(ai)!=len(oi) or (oi[0],ai[0],oi[-1],ai[-1])!=(0,0,len(obs),len(actions))):
        raise ValueError('Invalid closed-loop trace arrays')
    replayed=[]
    for i,(r,job) in enumerate(zip(records,cohort_rows)):
        if any(r[k]!=job[k] for k in ('task','episode','env_seed','actor_seed','goal')):
            raise ValueError('Episode/seed/goal identity differs')
        if r['paired_physics_sha256']!=job['integration_sha256'] or not np.array_equal(r['policy_goal'],r['goal']):
            raise ValueError('Physical pairing or policy final goal differs')
        st=obs[oi[i]:oi[i+1]]
        n=int(ai[i+1]-ai[i])
        if len(st)!=n+1 or n!=r['steps'] or not 1<=n<=1000 or not np.array_equal(st[0],np.float32(job['initial_state'])):
            raise ValueError('Episode length or initial state differs')
        d=np.linalg.norm(st[1:,:2].astype(np.float64)-np.array(job['physical_goal']),axis=1)
        # Trace serialization rounds positions to float32. Resolve only boundary cases in original physics.
        if np.any(abs(d-radius)<2e-5):
            env=policy.env
            s,info=env.reset(seed=job['env_seed'],options={'task_id':job['task']})
            check_reset(env,s,info,job)
            for j,a in enumerate(actions[ai[i]:ai[i+1]],1):
                s,_,term,trunc,info=env.step(a)
                if not np.array_equal(s.astype(np.float32),st[j]) or bool(term or trunc)!=(j==n):
                    raise ValueError('Boundary replay diverged')
            success=bool(info['success'])
            replayed.append([job['task'],job['episode']])
        else:
            success=bool(d[-1]<=radius)
            if (d[:-1]<=radius).any():
                raise ValueError('Trajectory continued after reaching the official goal')
        if success!=r['success'] or (not success and n!=1000):
            raise ValueError('Official endpoint audit failed')
    return dict(episodes=len(records),steps=len(actions),boundary_replays=replayed)


def historical_point(interface,cohort_rows,out,method,seed):
    """Confirm archive and deterministic simulator/actor identities before consuming its outcomes."""
    policy=interface.policy
    condition=interface.condition
    old=baseline_artifact('impls/exp/baseline/supervision_decomposition_20261118')
    ident=f'eval__{policy.record["id"]}__{condition}__C_action_confirmation'
    folder=old/'evaluations'/ident
    audit_file=old/'analysis/trace_audit_C_action_confirmation.json'
    audit=read(audit_file)
    if not audit['passed']:
        raise ValueError('Original physical trajectory audit failed')
    item=next(r for r in audit['verified_evaluations'] if r['id']==ident)
    if any(sha(folder/name)!=digest for name,digest in item['artifacts'].items()):
        raise ValueError('Archived result does not match its trajectory audit')
    protocol=read(folder/'protocol.json')
    expected=dict(condition=condition,model=policy.record['id'],episode_start=310,episodes_per_task=40,
                  model_seed=seed,original_checkpoint_sha256=policy.record['checkpoint_sha256'],backend='cpu',
                  physical_task_unchanged=True,temperature=0.,max_episode_steps=1000,goal_tolerance=1.,
                  parameter_updates=0,replan_period=1,planner_checkpoint=None,
                  interface='direct_action_student' if interface.student else 'native',
                  direct_action_checkpoint_sha256=sha(interface.student) if interface.student else None)
    if any(protocol[k]!=v for k,v in expected.items()):
        raise ValueError('Archived protocol differs from current control')
    records=read(folder/'records.json')
    if len(records)!=len(cohort_rows):
        raise ValueError('Historical allocation size differs')
    source_trace=folder/'trajectories.npz'
    with np.load(source_trace) as z:
        actions=z['actions'];observations=z['observations'];ai=z['action_offsets'];oi=z['observation_offsets']
    initial=[]; goals=[]; keys=[]; first_actions=[]
    for i,(r,job) in enumerate(zip(records,cohort_rows)):
        if any(r[k]!=job[k] for k in ('task','episode','env_seed','actor_seed','goal')):
            raise ValueError('Historical episode or goal mismatch')
        state,info=policy.env.reset(seed=job['env_seed'],options={'task_id':job['task']})
        check_reset(policy.env,state,info,job)
        if not np.array_equal(np.asarray(r['initial_state']),state.astype(np.float32)):
            raise ValueError('Historical reset observation differs')
        action=actions[ai[i]]
        following=policy.env.step(action)[0]
        if not np.array_equal(following.astype(np.float32),observations[oi[i]+1]):
            raise ValueError('Historical first-step dynamics differ')
        initial.append(state);goals.append(info['goal'])
        keys.append(policy.jax.random.split(policy.jax.random.PRNGKey(job['actor_seed']))[1])
        first_actions.append(action)
        r['paired_physics_sha256']=job['integration_sha256']
    maximum=0.
    for start in range(0,len(initial),16):
        ids=list(range(start,min(start+16,len(initial))))
        ix=np.pad(ids,(0,16-len(ids)),mode='edge')
        a=interface.actions(np.array(initial)[ix],np.array(goals)[ix],np.array(keys)[ix])
        maximum=max(maximum,float(np.max(abs(a[:len(ids)]-np.array(first_actions)[ids]))))
    if maximum>1e-6:
        raise ValueError(f'Historical first-step policy differs by {maximum}')
    return records,source_trace,dict(source_folder=str(folder),original_audit_sha256=sha(audit_file),
                                    archived_artifacts=item['artifacts'],original_wall_seconds=read(folder/'summary.json')['wall_seconds'],
                                    reconstructed_resets=len(initial),first_transition_bitwise_checks=len(initial),
                                    first_policy_action_max_error=maximum)


def evaluate(root,body,method,seed,condition, *, arm=None, graph_root=None, checkpoint=None,
             step=30000, expected_sha256=None, student_condition=None, frame_stride=None):
    root=Path(root)
    base=root/'evaluations'/body/method/f's{seed}'/(arm or condition)
    base.mkdir(parents=True,exist_ok=True)
    with (base/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (base/'result.json').exists():
            result = read(base/'result.json')
            if expected_sha256 and (result['loaded_checkpoint_sha256'],result['loaded_checkpoint_step']) != (expected_sha256,step):
                raise ValueError('Existing evaluation used a different checkpoint')
            return result
        # Preserve failed workers' partial records as distinct attempts on retry.
        attempts=[int(p.name.split('_')[1]) for p in base.glob('attempt_[0-9]*')]
        out=base/f'attempt_{max(attempts,default=-1)+1:03d}'
        out.mkdir()
        started=time.monotonic()
        interface=Controller(root,body,method,seed,condition,graph_root=graph_root,checkpoint=checkpoint,
                             step=step,expected_sha256=expected_sha256,student_condition=student_condition,
                             frame_stride=frame_stride)
        p=interface.policy
        try:
            write(out/'physical_preflight.json',physical_preflight(interface,body))
            use_local_diagnostics()
            from diagnostics import rollouts
            rows,cohort_hash=cohort(root,body,seed,p)
            lookup={(r['task'],r['episode']):r for r in rows}
            def init(env,s,info,job):
                row=lookup[(job['task'],job['episode'])]
                check_reset(env,s,info,row)
                return s,info,{'paired_physics_sha256':row['integration_sha256']}
            reused=None
            if arm is None and body=='point' and method in ('coghp','gcivl') and condition in ('NATIVE','ACTION_G4'):
                try:
                    records,trace,reused=historical_point(interface,rows,out,method,seed)
                except (ValueError,KeyError,FileNotFoundError,StopIteration) as exc:
                    write(out/'reuse_rejected.json',{'reason':repr(exc),'decision':'execute fresh matched episodes'})
            if reused is None:
                interface.reset_counters()
                p.actions=interface.actions
                p.reset_diagnostic=interface.reset
                p.episode_metadata=interface.metadata
                cfg=read(root/'config.json')
                rollouts.run(p,out,cfg,'generalization',len(rows)//5,episode_start=rows[0]['episode'],initializer=init)
                records=read(out/'records.json')
                trace=out/'trajectories.npz'
                if interface.graph is not None:
                    with np.load(trace) as z:
                        offsets=z['action_offsets']
                    if not np.array_equal(np.diff(offsets),[len(z) for z in interface.saved_commands]):
                        raise ValueError('Landmarks and simulator steps differ')
                    np.savez_compressed(out/'route_commands.npz',commands=np.concatenate(interface.saved_commands).astype(np.float32),
                                        columns=DIAGNOSTICS,diagnostics=np.concatenate(interface.saved_diagnostics),
                                        action_offsets=offsets)
            else:
                write(out/'records.json',records)
            audit=trace_audit(p,body,records,trace,rows)
            if frame_stride:
                offsets = np.r_[0,np.cumsum([len(x) for x in interface.saved_frames])]
                with np.load(trace) as z:
                    for i,group in enumerate(interface.saved_frames):
                        start = z['observation_offsets'][i]
                        if not np.array_equal(group.astype(np.float32),
                                              z['observations'][start:start+records[i]['steps']:frame_stride]):
                            raise ValueError('Native precision diagnostic frame differs from official trace')
                np.savez_compressed(out/'frames.npz',states=np.concatenate(interface.saved_frames),
                                    offsets=offsets,stride=frame_stride)
            if arm is not None:
                with np.load(trace) as z:
                    first_actions = z['actions'][z['action_offsets'][:-1]]
                for row,first in zip(records,first_actions):
                    row['first_action'] = first
                    distances = row['initial_grid_distance'], row['final_grid_distance']
                    row['maze_progress_cells'] = None if None in distances else distances[0] - distances[1]
                write(out/'records.json',records)
                if checkpoint and sha(checkpoint) != interface.loaded_sha256:
                    raise ValueError('Student checkpoint changed during evaluation')
            counts=sum(bool(r['success']) for r in records)
            summary=dict(body=body,method=method,seed=seed,condition=arm or condition,episodes=len(rows),successes=counts,
                         loaded_checkpoint_step=interface.loaded_step,loaded_checkpoint_sha256=interface.loaded_sha256,
                         loaded_checkpoint_path=str(interface.student or p.record['checkpoint']),
                         physical_steps=audit['steps'],trace_audit=audit,records=str((out/'records.json').relative_to(root)),
                         records_sha256=sha(out/'records.json'),trajectory=str(trace.resolve()),trajectory_sha256=sha(trace),
                         frame_sha256=sha(out/'frames.npz') if frame_stride else None,
                         route_commands_sha256=sha(out/'route_commands.npz') if interface.graph is not None else None,
                         cohort_sha256=cohort_hash,reused=reused,teacher_sha256=p.record['checkpoint_sha256'],
                         student_sha256=sha(interface.student) if interface.student else None,
                         interface_cost=None if reused is not None else dict(batch_calls=interface.batch_calls,
                            padded_slots=interface.padded_slots, route_seconds=interface.route_seconds,
                            policy_seconds=interface.actor_seconds, scope='Formal rollout batched CPU calls including first compilation and padding'),
                         source_signature=p.record['source_signature'],completed_at=stamp(),wall_seconds=time.monotonic()-started)
            write(base/'result.json',summary)
            return summary
        finally:
            p.env.close()


def evaluate_continuation(root,seed,arm):
    from impls.legacy.utils.point_ant_students import student_checkpoint
    root=Path(root)
    cfg=read(root/'config.json')
    parent=Path(cfg['parent_root'])
    if arm=='EXACT_G4':
        return evaluate(root,'ant','coghp',seed,arm,arm=arm,graph_root=parent)
    checkpoints={'ACTION_30000':30000,'ACTION_100000':100000,'ACTION_300000':300000}
    step=checkpoints[arm]
    source=parent if step==30000 else root
    cp=student_checkpoint(source,'ant','coghp',seed,step)
    digest=read(cp.with_suffix('.json'))['sha256']
    if step==30000 and digest!=read(cp.parent/'summary.json')['checkpoint_sha256']:
        raise ValueError('Parent 30k checkpoint differs from parent training ledger')
    return evaluate(root,'ant','coghp',seed,'ACTION_G4',arm=arm,step=step,
                    checkpoint=cp,expected_sha256=digest)


def report(root):
    from impls.legacy.evaluation.point_ant_report import report as build_report
    return build_report(root)
