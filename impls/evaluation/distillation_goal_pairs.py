"""Match real same-state/different-goal queries and test action contraction."""
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from impls.evaluation.distillation_frames import batch_actions, body_gap, checkpoint_digest, key_rows, route_distance
from impls.utils.baseline_support import read, write
from impls.utils.point_ant_routes import RouteGraph
from impls.utils.point_ant_students import load_student, load_teacher, student_checkpoint
from impls.utils.supervision_decomposition import episode_layout


def match_pairs(pool, cfg, rng):
    """Equal numbers of same/different-waypoint pairs in shared geometric support."""
    xy,body,route,spread = ('goal_gap_xy','goal_gap_body','average_route','route_gap')
    features = np.column_stack([pool[k] for k in (xy,body,route,spread)])/cfg['matching_calipers']
    same,diff,middle = [np.flatnonzero(pool['angle_class']==i) for i in (0,2,1)]
    options = cKDTree(features[same]).query_ball_point(features[diff],1.,p=np.inf)
    support_diff = np.array([bool(x) for x in options])
    support_same = {i for values in options for i in values}
    # Each proposal is used once. Prefer scarcer candidates, then nearest
    # unused match in all four scaled matching covariates.
    order = np.lexsort((rng.random(len(diff)), np.array([len(x) for x in options])))
    matches = []
    used = set()
    for i in order:
        eligible = np.array([k for k in options[i] if k not in used],dtype=int)
        if not len(eligible):
            continue
        k = eligible[np.argmin(np.linalg.norm(features[same[eligible]]-features[diff[i]],axis=1))]
        used.add(k)
        matches.append((same[k],diff[i]))
    if len(matches)>cfg['matched_blocks_per_split']:
        matches = np.array(matches)[rng.permutation(len(matches))[:cfg['matched_blocks_per_split']]]
    selected = np.asarray(matches,dtype=int).reshape(-1)
    uncapped_n = len(used)
    n = len(selected)//2
    mid = rng.permutation(middle)[:cfg['middle_pairs_per_split']]
    rows = np.r_[selected,mid]
    summary = dict(candidates_same=len(same),candidates_divergent=len(diff),candidates_middle=len(middle),
                   same_with_match_support=len(support_same),divergent_with_match_support=int(support_diff.sum()),
                   matched_blocks_before_cap=uncapped_n,matched_blocks=n,middle_selected=len(mid))
    for name,candidates,support in (('same',same,len(support_same)),('divergent',diff,int(support_diff.sum()))):
        summary[f'{name}_outside_support_fraction'] = (len(candidates)-support)/len(candidates) if len(candidates) else None
        summary[f'{name}_match_rate_before_cap'] = uncapped_n/len(candidates) if len(candidates) else None
        summary[f'{name}_match_rate_selected'] = n/len(candidates) if len(candidates) else None
    return {**{k:v[rows] for k,v in pool.items()}, 'match_block':np.r_[np.repeat(np.arange(n),2),np.full(len(mid),-1)]},summary


def pair_candidates(obs, terminals, episodes, split, graph, scale, cfg, rng):
    goals = np.flatnonzero(np.isin(episodes,split))
    starts = goals[~terminals[goals]]
    starts = rng.choice(starts,min(cfg['source_starts_per_split'],len(starts)),replace=False)
    width = cfg['targets_per_start']
    left,right = np.triu_indices(width,k=1)
    columns = ('state_index','goal1_index','goal2_index','angle_class','angle_deg','route1','route2',
               'goal_gap_xy','goal_gap_body','average_route','route_gap','full_input_gap','state_episode',
               'goal1_episode','goal2_episode')
    rows = []
    for begin in range(0,len(starts),128):
        batch = starts[begin:begin+128]
        goal_ids = rng.choice(goals,(len(batch),width),replace=True)
        state_rows = np.repeat(obs[batch],width,axis=0)
        goal_rows = obs[goal_ids.reshape(-1)]
        u,diag = graph.commands(state_rows,goal_rows)
        lengths = route_distance(graph,diag).reshape(-1,width)
        ray = (u[:,:2] - state_rows[:,:2]).reshape(-1,width,2)
        norm = np.linalg.norm(ray,axis=2)
        good = (~diag['fallback'] & (diag['goal_node']!=diag['landmark_node'])).reshape(-1,width) & (norm>1e-8)
        ray /= np.maximum(norm,1e-8)[...,None]
        for i,start in enumerate(batch):
            ok = good[i,left] & good[i,right] & (goal_ids[i,left]!=goal_ids[i,right])
            a,b = left[ok],right[ok]
            d1,d2 = lengths[i,a],lengths[i,b]
            route = (d1+d2)/2
            gap = np.abs(d1-d2)
            close = (gap<=cfg['route_gap_max_m'])&(gap<=cfg['route_gap_max_fraction']*route)
            a,b,d1,d2,route,gap = [x[close] for x in (a,b,d1,d2,route,gap)]
            angle = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',ray[i,a],ray[i,b]),-1,1)))
            group = np.where(angle<=cfg['same_angle_deg'],0,np.where(angle>=cfg['different_angle_deg'],2,1))
            for kind in (0,1,2):
                possible = np.flatnonzero(group==kind)
                if not len(possible):
                    continue
                k = rng.choice(possible)
                j1,j2 = goal_ids[i,a[k]],goal_ids[i,b[k]]
                diff = obs[j1]-obs[j2]
                pose,speed = body_gap(obs[j1],obs[j2],scale)
                rows.append((start,j1,j2,kind,angle[k],d1[k],d2[k],np.linalg.norm(diff[:2]),np.hypot(pose,speed),
                             route[k],gap[k],np.sqrt(2.)*np.linalg.norm(diff/scale),
                             episodes[start],episodes[j1],episodes[j2]))
    integer = set(columns[:4])|set(columns[-3:])
    values = np.asarray(rows).reshape(-1,len(columns))
    return {key:values[:,i].astype(np.int64 if key in integer else np.float64) for i,key in enumerate(columns)}


def prepare_pairs(root):
    cfg = read(root/'config.json')
    parent = Path(cfg['parent_root'])
    settings = cfg['goal_pairs']
    rng = np.random.default_rng(settings['seed'])
    graph = RouteGraph(parent,'ant')
    raw = read(parent/'inputs/ant/summary.json')['raw_data']
    with np.load(raw) as z:
        obs,terminals = z['observations'],z['terminals'].astype(bool)
    _,ends,episodes = episode_layout(terminals)
    with np.load(parent/'inputs/ant/bank.npz') as z:
        scale = z['scale']
    order = rng.permutation(len(ends))
    folder = root/'analysis/A'
    folder.mkdir(parents=True,exist_ok=True)
    plans = {}
    for name,split in zip(('explore','confirm'),np.array_split(order,2)):
        pool = pair_candidates(obs,terminals,episodes,split,graph,scale,settings,rng)
        data,summary = match_pairs(pool,settings,rng)
        if not len(data['state_index']) or not summary['matched_blocks']:
            raise ValueError(f'No matched goal pairs in {name}')
        if not all(np.isin(data[key],split).all() for key in ('state_episode','goal1_episode','goal2_episode')):
            raise ValueError('Pair crossed the archived record split')
        np.savez_compressed(folder/f'goal_pairs_{name}.npz',**data)
        plans[name] = dict(**summary,trajectories=np.sort(split),selected_rows=len(data['state_index']))
    with np.load(folder/'goal_pairs_explore.npz') as z:
        use = z['angle_class']!=1
        near = np.quantile(z['full_input_gap'][use],0.25)
    write(folder/'goal_pair_design.json',dict(splits=plans,near_full_input_max=float(near),
          scope='Same frozen bank/dataset used historically; episode split is for diagnostic replication only',
          match_covariates=['goal_gap_xy','goal_gap_body','average_route','route_gap'],
          contraction='0<t1,t2<1 and student endpoint separation smaller than teacher; report interior alone as well.'))


def measure_pairs(root, seed):
    started = time.monotonic()
    cfg = read(root/'config.json')
    parent = Path(cfg['parent_root'])
    graph = RouteGraph(parent,'ant')
    cp = student_checkpoint(Path(cfg['student_root']),'ant','coghp',seed,300000)
    student = load_student(root,'ant','coghp',seed,step=300000,checkpoint=cp,
                           expected_sha256=checkpoint_digest(root,cp))
    policy = load_teacher(root,'ant','coghp',seed)
    summary = {}
    cutoff = None
    try:
        with np.load(read(parent/'inputs/ant/summary.json')['raw_data']) as z:
            obs = z['observations']
        folder = root/'analysis/A'/f's{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        for name in ('explore','confirm'):
            with np.load(root/'analysis/A'/f'goal_pairs_{name}.npz') as z:
                data = dict(z)
            s = obs[data['state_index']]
            goals = obs[np.column_stack((data['goal1_index'],data['goal2_index']))]
            shared = np.repeat(s,2,axis=0)
            both = goals.reshape(-1,s.shape[1])
            u,diag = graph.commands(shared,both)
            if np.any(diag['fallback'] | (diag['goal_node']==diag['landmark_node'])):
                raise ValueError('Goal pair requires two nonfallback intermediate waypoints')
            keys = key_rows(policy,554113+seed,len(both))
            teacher = batch_actions(policy.actions,shared,u,keys,16)
            pred = batch_actions(student.actions,shared,both,keys,16)
            switched = batch_actions(policy.actions,shared,u,np.bitwise_not(keys),16)
            key_delta = np.max(np.abs(switched-teacher))
            a1,a2 = teacher.reshape(-1,2,8).transpose(1,0,2)
            p1,p2 = pred.reshape(-1,2,8).transpose(1,0,2)
            direct = a2-a1
            sq = np.einsum('ij,ij->i',direct,direct)
            delta = np.sqrt(sq)
            diff_pred = np.linalg.norm(p2-p1,axis=1)
            if cutoff is None:
                cutoff = float(np.median(delta[data['angle_class']!=1]))
            t1,t2 = [np.divide(np.einsum('ij,ij->i',p-a1,direct),sq,
                               out=np.full(len(sq),np.nan),where=sq>0) for p in (p1,p2)]
            per1,per2 = [np.linalg.norm(p-(a1+t[:,None]*direct),axis=1) for p,t in ((p1,t1),(p2,t2))]
            inside = (t1>0)&(t1<1)&(t2>0)&(t2<1)
            midpoint = (a1+a2)/2
            mask_loss = (np.sum((midpoint-a1)**2,axis=1)+np.sum((midpoint-a2)**2,axis=1))/2
            if not np.allclose(mask_loss,sq/4,atol=1e-6,rtol=1e-6):
                raise ValueError('Masked goal midpoint fails the two-action loss identity')
            np.savez_compressed(folder/f'goal_pairs_{name}.npz',**data,a1=a1,a2=a2,p1=p1,p2=p2,
                teacher_delta=delta,student_delta=diff_pred,endpoint_l2_1=np.linalg.norm(p1-a1,axis=1),
                endpoint_l2_2=np.linalg.norm(p2-a2,axis=1),projection1=t1,projection2=t2,
                perp1=per1,perp2=per2,interior=inside,contracted=inside&(diff_pred<delta),
                strong=delta>cutoff,masked_mean_squared_l2=mask_loss,
                full_information_teacher_squared_l2=np.zeros(len(sq)))
            summary[name] = dict(pairs=len(delta),teacher_delta_exploration_cutoff=cutoff,
                                 teacher_changed_key_max_abs=float(key_delta),
                                 midpoint_squared_l2_max_abs_error=float(np.max(np.abs(mask_loss-sq/4))))
        write(folder/'goal_pairs.json',dict(splits=summary,wall_seconds=time.monotonic()-started))
    finally:
        policy.env.close()
