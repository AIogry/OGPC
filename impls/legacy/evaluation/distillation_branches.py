"""Seeded selection, physical restoration and one/ten-action handoff tests."""
from pathlib import Path
import hashlib
import time

import numpy as np

from impls.legacy.evaluation.distillation_frames import old_episodes, replay
from impls.legacy.evaluation.distillation_rollouts import weights
from impls.legacy.evaluation.point_ant import check_environment
from impls.legacy.evaluation.supervision_execution_snapshots import capture, restore
from impls.runtime.artifacts import read, sha, write
from impls.legacy.utils.point_ant_routes import RouteGraph
from impls.legacy.utils.point_ant_students import load_student, load_teacher


BRANCHES = {'teacher':0,'student_1':1,'student_10':10}


def candidates(episodes, task, cfg, stride):
    options = []
    window = cfg['angle_window']
    for i,(row,_,states,_) in enumerate(episodes):
        if row['task']!=task:
            continue
        for at in range(stride,row['steps'],stride):
            before,after = states[at,:2]-states[max(0,at-window),:2], states[min(row['steps'],at+window),:2]-states[at,:2]
            d1,d2 = float(np.linalg.norm(before)),float(np.linalg.norm(after))
            angle = None
            if min(d1,d2)<cfg['minimum_leg_m']:
                kind = 'low_motion'
            else:
                angle = float(np.degrees(np.arccos(np.clip(np.dot(before,after)/(d1*d2),-1,1))))
                kind = 'straight' if angle<=cfg['straight_deg'] else 'turn' if angle>=cfg['turn_deg'] else 'other'
            options.append(dict(archive_row=i,episode=row['episode'],elapsed_steps=at,angle_deg=angle,motion=kind,
                                preceding_m=d1,following_m=d2))
    return options


def prepare_snapshots(root):
    cfg = read(root/'config.json')
    rng = np.random.default_rng(cfg['snapshots']['seed'])
    selection, coverage = [], []
    for seed in cfg['seeds']:
        old = {source:old_episodes(root,seed,source) for source in ('F','D')}
        f_success = {(row['task'],row['episode']):row['success'] for row,*_ in old['F']}
        for task in range(1,6):
            pool = {source:candidates(episodes,task,cfg['snapshots'],cfg['frame_stride']) for source,episodes in old.items()}
            slots = [(source,motion) for source in ('F','D') for motion in ('straight','turn')]
            options = {(source,motion):[r for r in pool[source] if r['motion']==motion] for source,motion in slots}
            used = set()
            coverage.append(dict(seed=seed,task=task,classes={
                source:{kind:sum(r['motion']==kind for r in all_rows) for kind in ('straight','turn','other','low_motion')}
                for source,all_rows in pool.items()}))
            # Try the rarest requested motion first, preferring unused episode IDs.
            for source,motion in sorted(slots,key=lambda k:len({r['episode'] for r in options[k]})):
                eligible = [r for r in options[source,motion] if r['episode'] not in used]
                fallback = not eligible
                if fallback:
                    eligible = [r for r in pool[source] if r['episode'] not in used]
                ident = f's{seed}_task{task}_{source}_{motion}'
                row = dict(snapshot_id=ident,seed=seed,task=task,source=source,requested_motion=motion,
                           candidate_frames=len(options[source,motion]),
                           candidate_episodes=len({r['episode'] for r in options[source,motion]}),motion_fallback=fallback)
                if eligible:
                    episode = int(rng.choice(sorted({r['episode'] for r in eligible})))
                    matching = [r for r in eligible if r['episode']==episode]
                    item = matching[int(rng.integers(len(matching)))]
                    row.update(**item,teacher_original_success=f_success[task,episode],reason=None)
                    used.add(episode)
                else:
                    row['reason'] = 'No eligible 25-step frame in an unused source episode'
                selection.append(row)
    write(root/'analysis/C/selection.json',dict(protocol_seed=cfg['snapshots']['seed'],
          slots=selection,candidate_coverage=coverage,
          rule='Motion angle uses observed XY displacements around the frame. Choose distinct episodes sequentially, prioritizing scarce required motions.'))


def same_physics(left,right):
    return (all(np.array_equal(left[k],right[k]) for k in ('integration','goal','observation'))
            and left['elapsed_steps']==right['elapsed_steps'] and left['rng']==right['rng'])


def restore_verified(env, selected, episode):
    row,case,states,actions = episode
    elapsed = selected['elapsed_steps']
    if (row['episode'],row['task'])!=(selected['episode'],selected['task']):
        raise ValueError('Selection points to a different archived episode')
    prefix = replay(env,row,case,states,actions[:elapsed+1])
    for _ in range(elapsed+1):
        next(prefix)
    snap = capture(env)
    snap['policy_goal'] = row['goal']
    reference_next = next(prefix)
    reference = capture(env)
    restore(env,snap,row['env_seed'],row['task'])
    if not same_physics(snap,capture(env)):
        raise ValueError('Full-state restore differs at the branch origin')
    obs,_,done,truncated,info = env.step(actions[elapsed])
    if not np.array_equal(obs,reference_next) or not same_physics(reference,capture(env)):
        raise ValueError('Full-state next transition differs')
    if bool(done or truncated)!=(elapsed+1==len(actions)) or (done or truncated) and bool(info['success'])!=row['success']:
        raise ValueError('Replay termination differs')
    selected.update(env_seed=row['env_seed'],actor_seed=row['actor_seed'],final_goal=row['goal'],
                    remaining_budget=1000-elapsed,source_steps=row['steps'],
                    integration_sha256=hashlib.sha256(snap['integration'].tobytes()).hexdigest(),
                    verified_prefix_and_next=elapsed+1,verified_full_state_next=True)
    return snap


def branch(root,seed):
    started = time.monotonic()
    cfg = read(root/'config.json')
    parent = Path(cfg['parent_root'])
    graph = RouteGraph(parent,'ant')
    cp,digest,_ = weights(root,cfg,seed,'D')
    student = load_student(root,'ant','coghp',seed,step=300000,checkpoint=cp,expected_sha256=digest)
    policy = load_teacher(root,'ant','coghp',seed)
    check_environment(policy.env,'ant')
    from diagnostics.geometry import MazeGraph
    maze = MazeGraph(policy.env)
    jax = policy.jax

    @jax.jit
    def key_at(seed_value,elapsed):
        return jax.lax.fori_loop(0,elapsed,lambda t,key:jax.random.split(key)[0],jax.random.PRNGKey(seed_value))

    split = jax.jit(jax.vmap(jax.random.split))
    out = root/'analysis/C'/f's{seed}'
    out.mkdir(parents=True,exist_ok=True)
    selection = [r for r in read(root/'analysis/C/selection.json')['slots'] if r['seed']==seed]
    old = {source:old_episodes(root,seed,source) for source in ('F','D')}
    valid = []
    integrals = []
    episodes = []
    snapshots = []
    for row in selection:
        if row['reason']:
            row['status'] = 'missing'
            continue
        exp = old[row['source']][row['archive_row']]
        try:
            snap = restore_verified(policy.env,row,exp)
        except (ValueError, StopIteration) as err:
            row.update(status='unreplayable',reason=str(err))
            continue
        row['status'] = 'verified'
        integrals.append(snap['integration'])
        row['snapshot_array_row'] = len(integrals)-1
        row['rng_state'] = snap['rng']
        row['state_spec'] = snap['state_spec']
        row['physical_goal'] = snap['goal']
        row['observation'] = snap['observation']
        valid.append(row)
        snapshots.append(snap)
        episodes.append(exp)
    write(out/'snapshots.json',selection)
    np.savez_compressed(out/'snapshots.npz',integration=np.asarray(integrals))
    jobs = [(i,name,steps) for i in range(len(valid)) for name,steps in BRANCHES.items()]
    size = cfg['rollout_batch_size']
    envs = [policy.make_env() for _ in range(size)] if jobs else []
    traces,controls,records = [],[],[]
    try:
        for start in range(0,len(jobs),size):
            batch = jobs[start:start+size]
            padded = batch+[batch[-1]]*(size-len(batch))
            states,goals,keys,limits = [],[],[],[]
            for i,(k,_,_) in enumerate(padded):
                row,snap = valid[k],snapshots[k]
                restore(envs[i],snap,row['env_seed'],row['task'])
                if not same_physics(snap,capture(envs[i])):
                    raise ValueError('Branches did not begin at the same physical state')
                states.append(snap['observation'])
                goals.append(snap['policy_goal'])
                keys.append(np.asarray(key_at(np.uint32(row['actor_seed']),row['elapsed_steps'])))
                limits.append(row['remaining_budget'])
            states,goals,keys = np.asarray(states),np.asarray(goals),np.asarray(keys)
            key_digest = [hashlib.sha256(k.tobytes()).hexdigest() for k in keys]
            trajectory = [[s.copy()] for s in states]
            actions = [[] for _ in states]
            active = np.arange(size)<len(batch)
            take = np.array([steps for _,_,steps in padded])
            flags = [None]*size
            t = 0
            while active.any():
                both = np.asarray(split(keys))
                keys,action_keys = both[:,0],both[:,1]
                u,_ = graph.commands(states,goals)
                a = policy.actions(states,u,action_keys).copy()
                switch = active & (t<take)
                if switch.any():
                    a[switch] = student.actions(states,goals,action_keys)[switch]
                for i in np.flatnonzero(active):
                    nxt,_,done,truncated,info = envs[i].step(a[i])
                    if not np.array_equal(envs[i].unwrapped.cur_goal_xy,goals[i,:2]):
                        raise ValueError('The official final goal changed during a branch')
                    states[i] = nxt
                    trajectory[i].append(nxt.copy())
                    actions[i].append(a[i].copy())
                    flags[i] = (bool(done),bool(truncated),bool(info['success']))
                    if done or truncated:
                        active[i] = False
                    elif t+1 >= limits[i]:
                        raise ValueError('Branch overran original remaining time limit')
                t += 1
            for i,(k,name,count) in enumerate(batch):
                row = valid[k]
                seq,a = np.asarray(trajectory[i]),np.asarray(actions[i])
                start_d = maze.distance(seq[0],goals[i])
                progress_at = min(25,len(a))
                d25 = maze.distance(seq[progress_at],goals[i])
                parity = None
                if name=='teacher' and row['source']=='F':
                    old_states,old_actions = episodes[k][2:]
                    at = row['elapsed_steps']
                    parity = (np.array_equal(seq.astype(np.float32),old_states[at:])
                              and np.array_equal(a.astype(np.float32),old_actions[at:]))
                records.append(dict(snapshot_id=row['snapshot_id'],seed=seed,task=row['task'],episode=row['episode'],
                    source=row['source'],motion=row['motion'],teacher_original_success=row['teacher_original_success'],
                    branch=name,student_steps=min(count,len(a)),branch_steps=len(a),remaining_budget=limits[i],
                    progress_measured_at=progress_at,progress_25_cells=start_d-d25,
                    progress_25_m=np.linalg.norm(seq[0,:2]-goals[i,:2])-np.linalg.norm(seq[progress_at,:2]-goals[i,:2]),
                    terminal_progress_cells=start_d-maze.distance(seq[-1],goals[i]),success=flags[i][2],
                    terminated=flags[i][0],truncated=flags[i][1],same_original_teacher_suffix=parity,
                    integration_sha256=row['integration_sha256'],actor_key_after_prefix_sha256=key_digest[i],
                    first_action=a[0]))
                traces.append(seq.astype(np.float32))
                controls.append(a.astype(np.float32))
    finally:
        policy.env.close()
        for env in envs:
            env.close()
    np.savez_compressed(out/'trajectories.npz',
        observations=np.concatenate(traces) if traces else np.empty((0,29)),
        actions=np.concatenate(controls) if controls else np.empty((0,8)),
        observation_offsets=np.r_[0,np.cumsum([len(x) for x in traces],dtype=int)],
        action_offsets=np.r_[0,np.cumsum([len(x) for x in controls],dtype=int)])
    write(out/'branches.json',records)
    write(out/'summary.json',dict(slots=len(selection),verified=len(valid),branch_count=len(records),
         archived_prefix_replay_steps=sum(r['verified_prefix_and_next']+1 for r in valid),
         physical_branch_steps=sum(r['branch_steps'] for r in records),student_sha256=digest,
         teacher_sha256=policy.record['checkpoint_sha256'],wall_seconds=time.monotonic()-started,
         files={name:sha(out/name) for name in ('snapshots.json','snapshots.npz','branches.json','trajectories.npz')}))
