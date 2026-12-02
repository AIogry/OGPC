"""Replay archived Ant episodes and measure action errors at matched frames."""
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from impls.legacy.evaluation.point_ant import check_reset
from impls.runtime.artifacts import read, sha, write
from impls.legacy.utils.point_ant_routes import RouteGraph
from impls.legacy.utils.point_ant_students import load_student, load_teacher, student_checkpoint


def checkpoint_digest(root, checkpoint):
    return read(root/'parent_inputs.json')[str(checkpoint)]


def old_episodes(root, seed, arm):
    path = Path(read(root/'config.json')['student_root'])
    source = 'EXACT_G4' if arm == 'F' else 'ACTION_300000'
    result = read(path/'evaluations/ant/coghp'/f's{seed}'/source/'result.json')
    rows = read(path/result['records'])
    cohort = read(path/'cohorts/ant'/f's{seed}.json')
    with np.load(result['trajectory']) as trace:
        observations, actions = trace['observations'], trace['actions']
        state_at, action_at = trace['observation_offsets'], trace['action_offsets']
    return [(r,c,observations[a:b],actions[u:v]) for r,c,a,b,u,v in
            zip(rows,cohort,state_at[:-1],state_at[1:],action_at[:-1],action_at[1:],strict=True)]


def replay(env, row, case, states, actions):
    """Yield native-precision observations after checking the archived prefix."""
    obs, info = env.reset(seed=row['env_seed'],options={'task_id':row['task']})
    check_reset(env,obs,info,case)
    yield obs
    for t,action in enumerate(actions,1):
        obs,_,done,limit,info = env.step(action)
        if not np.array_equal(np.float32(obs),states[t]):
            raise ValueError(f"Archived physics differs at task {row['task']} episode {row['episode']} step {t}")
        if bool(done or limit) != (t == row['steps']) or (t == row['steps'] and bool(info['success']) != row['success']):
            raise ValueError('Archived episode terminates differently under replay')
        yield obs


def batch_actions(actor, states, goals, keys, size):
    results = []
    for start in range(0,len(states),size):
        indices = np.minimum(np.arange(start,start+size),len(states)-1)
        results.append(actor(states[indices],goals[indices],keys[indices])[:min(size,len(states)-start)])
    return np.concatenate(results)


def key_rows(policy, seed, count):
    jax = policy.jax
    return np.asarray(jax.vmap(lambda i:jax.random.fold_in(jax.random.PRNGKey(seed),i))(
        np.arange(count,dtype=np.uint32)))


def body_gap(left, right, scale):
    """Scaled pose and velocity distances, minimizing over equivalent quaternion signs."""
    delta = (left[...,2:] - right[...,2:])/scale[2:]
    opposite = (left[...,3:7] + right[...,3:7])/scale[3:7]
    sq = np.square(delta)
    quaternion = np.minimum(sq[...,1:5].sum(axis=-1),np.square(opposite).sum(axis=-1))
    pose = np.sqrt(sq[...,0] + quaternion + sq[...,5:13].sum(axis=-1))
    speed = np.linalg.norm(delta[...,13:],axis=-1)
    return pose,speed


def body_nearest(reference, queries, scale):
    """Exact nearest training start in the joint pose/velocity metric."""
    tree = cKDTree(reference[:,2:]/scale[2:],leafsize=48)
    scaled = queries[:,2:]/scale[2:]
    d, i = tree.query(scaled,workers=2)
    scaled[:,1:5] *= -1
    alt, j = tree.query(scaled,workers=2)
    nearest = np.where(alt < d,j,i)
    pose,speed = body_gap(queries,reference[nearest],scale)
    return nearest,pose,speed


def route_distance(graph, diag):
    a,b = diag['start_node'],diag['goal_node']
    valid = (a>=0)&(b>=0)
    distance = np.full(len(a),np.inf)
    distance[valid] = graph.graph.distance[b[valid],a[valid]]
    return distance


def reference_rows(bank, train):
    with np.load(bank) as z:
        states = z['states']
        ids = z['state_indices'][:train]
        _, unique = np.unique(ids,return_index=True)
        # Source observation order breaks ties.
        return ids[unique],states[unique],z['scale']


def coverage_reference(root):
    cfg = read(root/'config.json')
    parent = Path(cfg['parent_root'])
    folder = root/'analysis/A'
    folder.mkdir(parents=True,exist_ok=True)
    train = cfg['training_queries']
    bank = parent/'inputs/ant/bank.npz'
    graph = RouteGraph(parent,'ant')
    ids, reference, scale = reference_rows(bank,train)
    with np.load(bank) as z:
        distance = route_distance(graph,{'start_node':z['start_node'][:train],'goal_node':z['goal_node'][:train]})
        validation = z['states'][train:]
    i,p,v = body_nearest(reference,validation,scale)
    np.savez_compressed(folder/'validation_neighbors.npz',indices=ids[i],pose=p,speed=v)
    q = cfg['support']['quantiles']
    summary = dict(train_rows=train,unique_train_starts=len(ids),quantiles=q,
                   training_graph_distance_cutpoints_m=np.quantile(distance[np.isfinite(distance)],q),
                   validation_pose_cutpoints=np.quantile(p,q),validation_velocity_cutpoints=np.quantile(v,q),
                   empirical_train_within_1m=float(np.mean(distance<=1.)),
                   validation_body_reference='nearest training query start; no XY restriction; joint Euclidean scaled pose/velocity; q and -q equivalent')
    write(folder/'coverage_reference.json',summary)


def archived_frames(root, seed, policy, stride):
    groups = {}
    for arm in ('F','D'):
        ids,step,tasks,episode,success = [],[],[],[],[]
        sampled, previous, goals, actions = [],[],[],[]
        for i,(row,case,path,act) in enumerate(old_episodes(root,seed,arm)):
            states = list(replay(policy.env,row,case,path,act))
            at = np.arange(0,len(act),stride)
            ids.extend([i]*len(at))
            step.extend(at)
            tasks.extend([row['task']]*len(at))
            episode.extend([row['episode']]*len(at))
            success.extend([row['success']]*len(at))
            sampled.append(np.asarray(states)[at])
            previous.append(np.asarray(states)[np.maximum(at-1,0)])
            goals.append(np.repeat([row['goal']],len(at),axis=0))
            actions.append(act[at])
        groups[arm] = dict(states=np.concatenate(sampled),previous=np.concatenate(previous),goals=np.concatenate(goals),
                           recorded_actions=np.concatenate(actions),episode_row=np.array(ids),step=np.array(step),
                           task=np.array(tasks),episode=np.array(episode),original_success=np.array(success))
    f,d = groups['F'],groups['D']
    initial = f['step']==0
    for k in ('states','goals','task','episode'):
        if not np.array_equal(f[k][initial],d[k][d['step']==0]):
            raise ValueError('Archived official resets fail exact pairing')
    groups['start'] = {k:v[initial] for k,v in f.items()}
    return groups


def start_neighborhoods(path, policy, student, graph, starts, reference, ids, scale, cfg, cuts):
    """Same official goal at nearby offline states, tightening body/waypoint support."""
    from impls.evaluation.statistics import write_csv
    tree = cKDTree(reference[:,:2])
    neighborhoods = tree.query_ball_point(starts['states'][:,:2],cfg['physical_radius_m'])
    rows = []
    for j,neighbors in enumerate(neighborhoods):
        neighbors = np.asarray(neighbors,dtype=int)
        s,g = starts['states'][j],starts['goals'][j]
        states = reference[neighbors]
        goals = np.repeat(g[None],len(states),axis=0)
        if len(states):
            u,diag = graph.commands(states,goals)
            p,v = body_gap(states,s,scale)
            xy = np.linalg.norm(states[:,:2]-s[:2],axis=1)
            same_waypoint = (diag['landmark_node']==starts['landmark_node'][j]) & ~diag['fallback']
            bands = {'XY':np.argsort(xy,kind='stable'),
                     'XY+body':np.argsort(np.hypot(p,v),kind='stable'),
                     'XY+body+waypoint':np.flatnonzero(same_waypoint & (p<=cuts[0]) & (v<=cuts[1]))}
            indices = bands['XY+body+waypoint']
            bands['XY+body+waypoint'] = indices[np.argsort(np.hypot(p[indices],v[indices]),kind='stable')]
        else:
            bands = {name:[] for name in ('XY','XY+body','XY+body+waypoint')}
        for tier,band in bands.items():
            selected = band[:cfg['near_neighbors']]
            if not len(selected):
                rows.append(dict(task=int(starts['task'][j]),episode=int(starts['episode'][j]),tier=tier,
                                 row=-1,n_candidates=len(band),xy_m=None,pose=None,velocity=None,
                                 teacher_gap=None,student_l2=None))
                continue
            keys = key_rows(policy,114301,len(selected))
            a = batch_actions(policy.actions,states[selected],u[selected],keys,16)
            pred = batch_actions(student.actions,states[selected],goals[selected],keys,16)
            teacher_gap = np.linalg.norm(a-starts['teacher'][j],axis=1)
            l2 = np.linalg.norm(pred-a,axis=1)
            for index,delta,error in zip(selected,teacher_gap,l2):
                rows.append(dict(task=int(starts['task'][j]),episode=int(starts['episode'][j]),tier=tier,
                                 row=int(ids[neighbors[index]]),n_candidates=len(band),xy_m=float(xy[index]),
                                 pose=float(p[index]),velocity=float(v[index]),teacher_gap=float(delta),
                                 student_l2=float(error)))
    write_csv(path,rows)


def measure_frames(root, seed):
    started = time.monotonic()
    cfg = read(root/'config.json')
    output = root/'analysis/A'/f's{seed}'
    output.mkdir(parents=True,exist_ok=True)
    parent = Path(cfg['parent_root'])
    graph = RouteGraph(parent,'ant')
    cp = student_checkpoint(Path(cfg['student_root']),'ant','coghp',seed,300000)
    student = load_student(root,'ant','coghp',seed,step=300000,checkpoint=cp,
                           expected_sha256=checkpoint_digest(root,cp))
    policy = load_teacher(root,'ant','coghp',seed)
    try:
        groups = archived_frames(root,seed,policy,cfg['frame_stride'])
        train = cfg['training_queries']
        bank = parent/'inputs/ant/bank.npz'
        ids,reference,scale = reference_rows(bank,train)
        with np.load(bank) as z:
            groups['validation'] = {k:z[k][train:] for k in ('states','goals','landmarks','state_indices','goal_indices')}
            train_pairs = np.unique(z['start_node'][:train]*len(graph.graph.nodes)+z['goal_node'][:train])
            train_state_bins = np.unique(z['start_node'][:train])
        with np.load(root/'analysis/A/validation_neighbors.npz') as z:
            validation_nearest = dict(z)
        labels = np.load(parent/'ant/labels'/f'coghp__s{seed}'/'actions.npy',mmap_mode='r')
        coverage = read(root/'analysis/A/coverage_reference.json')
        status = {}
        for name, group in groups.items():
            s,g = group['states'],group['goals']
            u,diag = graph.commands(s,g)
            keys = key_rows(policy,472339+seed,len(s))
            if name=='validation':
                if not np.array_equal(u,group['landmarks']):
                    raise ValueError('Recomputed validation waypoint differs from parent')
                keys = key_rows(policy,38112026+seed,train+len(s))[train:]
                i,p,v = [validation_nearest[k] for k in ('indices','pose','speed')]
            else:
                near,p,v = body_nearest(reference,s,scale)
                i = ids[near]
            a = batch_actions(policy.actions,s,u,keys,16)
            b = batch_actions(student.actions,s,g,keys,16)
            comparison = labels[train:] if name=='validation' else group['recorded_actions']
            ref = b if name=='D' else a
            replay_error = float(np.max(np.abs(ref-comparison)))
            if replay_error>1e-5:
                raise ValueError(f'{name} same-input historical action no longer matches ({replay_error:.3g})')
            sample = np.linspace(0,len(s)-1,min(512,len(s)),dtype=int)
            changed = batch_actions(policy.actions,s[sample],u[sample],np.bitwise_not(keys[sample]),16)
            changed_student = batch_actions(student.actions,s[sample],g[sample],np.bitwise_not(keys[sample]),16)
            switches = np.full(len(s),-1,dtype=np.int8)
            if 'previous' in group:
                prior,_ = graph.commands(group['previous'],g)
                active = group['step']>0
                switches[active] = np.any(prior[active]!=u[active],axis=1)
            pair_support = ((diag['start_node']>=0)&(diag['goal_node']>=0)&
                            np.isin(diag['start_node']*len(graph.graph.nodes)+diag['goal_node'],train_pairs))
            group.update(teacher=a,student=b,commands=u,action_l2=np.linalg.norm(b-a,axis=1),
                         distance_m=route_distance(graph,diag),euclidean_m=np.linalg.norm(g[:,:2]-s[:,:2],axis=1),
                         nearest_train_row=i,pose_distance=p,velocity_distance=v,
                         state_bin_seen=np.isin(diag['start_node'],train_state_bins),pair_bin_seen=pair_support,
                         switch=switches,**diag)
            np.savez_compressed(output/f'{name}.npz',**group)
            status[name] = dict(frames=len(s),history_action_max_abs=replay_error,
                                repeat_key_rows=len(sample),teacher_changed_key_max_abs=np.max(np.abs(changed-a[sample])),
                                student_changed_key_max_abs=np.max(np.abs(changed_student-b[sample])))
        start_neighborhoods(output/'start_neighbors.csv',policy,student,graph,groups['start'],reference,ids,scale,
                            cfg['support'],[coverage['validation_pose_cutpoints'][-1],coverage['validation_velocity_cutpoints'][-1]])
        write(output/'frames.json',dict(sources=status,student_sha256=sha(cp),
               teacher_sha256=policy.record['checkpoint_sha256'],wall_seconds=time.monotonic()-started))
    finally:
        policy.env.close()
