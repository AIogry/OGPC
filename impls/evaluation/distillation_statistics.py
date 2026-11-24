"""Frame-level coverage and same-state goal-pair summaries."""
import numpy as np

from impls.evaluation.point_ant_report import write_csv
from impls.utils.baseline_support import read


DOMAINS = ('validation','start','F','D')
RANGE_LABELS = ('Q1','Q2','Q3','Q4_to_P95','above_P95')


def episode_mean(values,tasks,episodes):
    """Weight frames within an episode, episodes within a task and tasks equally."""
    values = np.asarray(values)
    valid = np.isfinite(values)
    if not valid.any():
        return None
    if tasks is None:
        return float(values[valid].mean())
    means = []
    for task in np.unique(tasks[valid]):
        ids = np.flatnonzero(valid&(tasks==task))
        _,inverse,counts = np.unique(episodes[ids],return_inverse=True,return_counts=True)
        means.append(np.mean(np.bincount(inverse,weights=values[ids])/counts))
    return float(np.mean(means))


def weighted_stat(data, name, mask):
    return episode_mean(data[name][mask],data['task'][mask] if 'task' in data else None,
                        data['episode'][mask] if 'episode' in data else None)


def bins_for(data, cutpoints):
    bins = np.searchsorted(cutpoints,data,side='left')
    return np.where(np.isfinite(data),bins,-1)


def frame_summary(seed, domain, data, factor, level, mask):
    error = data['action_l2'][mask]
    task_count = len(np.unique(data['task'][mask])) if 'task' in data else None
    episodes = len(np.unique(data['episode_row'][mask])) if 'episode_row' in data else None
    finite = data['distance_m'][mask]
    finite = finite[np.isfinite(finite)]
    return dict(seed=seed,domain=domain,factor=factor,level=level,frames=len(error),episodes=episodes,tasks=task_count,
                action_l2=weighted_stat(data,'action_l2',mask),p90_row_l2=float(np.quantile(error,.9)) if len(error) else None,
                covered_state_bin=weighted_stat(data,'state_bin_seen',mask),
                covered_state_goal_bin_pair=weighted_stat(data,'pair_bin_seen',mask),
                fallback_fraction=weighted_stat(data,'fallback',mask),
                distance_p50_m=float(np.median(finite)) if len(finite) else None,
                finite_distance_rows=len(finite),
                pose_distance=weighted_stat(data,'pose_distance',mask),
                velocity_distance=weighted_stat(data,'velocity_distance',mask))


def coarsened_compare(left,right,left_mask,right_mask,left_keys,right_keys):
    """Compare means in exact coarsened cells with overlap-mass weights."""
    left_cells,right_cells = {},{}
    for data,mask,keys,cells in ((left,left_mask,left_keys,left_cells),(right,right_mask,right_keys,right_cells)):
        groups = {}
        for i in np.flatnonzero(mask):
            groups.setdefault(tuple(keys[i]),[]).append(i)
        for key,ids in groups.items():
            i = np.asarray(ids,dtype=int)
            mean = weighted_stat(data,'action_l2',i)
            cells[key] = (len(ids),mean)
    common = sorted(left_cells.keys() & right_cells.keys())
    nl,nr = int(left_mask.sum()),int(right_mask.sum())
    matched_left = sum(left_cells[k][0] for k in common)
    matched_right = sum(right_cells[k][0] for k in common)
    masses = [min(left_cells[k][0],right_cells[k][0]) for k in common]
    differences = [left_cells[k][1]-right_cells[k][1] for k in common]
    raw_left,raw_right = weighted_stat(left,'action_l2',left_mask),weighted_stat(right,'action_l2',right_mask)
    return dict(left_rows=nl,right_rows=nr,common_cells=len(common),
                left_rows_in_common=matched_left,right_rows_in_common=matched_right,
                left_outside=1-matched_left/nl if nl else None,right_outside=1-matched_right/nr if nr else None,
                unmatched_delta=raw_left-raw_right if raw_left is not None and raw_right is not None else None,
                matched_delta=float(np.average(differences,weights=masses)) if masses else None)


def diagnostics(root,cfg):
    folder = root/'analysis/A'
    summary = read(folder/'coverage_reference.json')
    domains,strata,comparisons,pairs,balance,neighbors = [],[],[],[],[],[]
    near = read(folder/'goal_pair_design.json')['near_full_input_max']
    for seed in cfg['seeds']:
        directory = folder/f's{seed}'
        bank = {}
        for domain in DOMAINS:
            with np.load(directory/f'{domain}.npz') as z:
                data = dict(z)
            bank[domain] = data
            keep = np.ones(len(data['states']),bool)
            d,p,v = [bins_for(data[k],summary[cut]) for k,cut in (
                ('distance_m','training_graph_distance_cutpoints_m'),('pose_distance','validation_pose_cutpoints'),
                ('velocity_distance','validation_velocity_cutpoints'))]
            data.update(distance_bin=d,body_bins=np.c_[p,v],route_body_bins=np.c_[d,p,v],tail=d==4,
                        body_supported=(p<4)&(v<4))
            row = frame_summary(seed,domain,data,'all','all',keep)
            row.update(far_fraction=weighted_stat(data,'tail',keep),body_supported_fraction=weighted_stat(data,'body_supported',keep))
            domains.append(row)
            masks = {'route_distance':(d,(-1,0,1,2,3,4),('unreachable',*RANGE_LABELS)),
                     'pose_distance':(p,range(5),RANGE_LABELS),
                     'velocity_distance':(v,range(5),RANGE_LABELS),
                     'waypoint_switch':(data['switch'],(-1,0,1),('undefined','no','yes')),
                     'fallback':(data['fallback'].astype(int),(0,1),('no','yes'))}
            for factor,(values,levels,names) in masks.items():
                for j,name in zip(levels,names):
                    strata.append(frame_summary(seed,domain,data,factor,name,values==j))
            comparisons.append(dict(seed=seed,domain=domain,contrast='route >P95 minus Q3–P95; match pose/velocity',
                **coarsened_compare(data,data,d==4,d==3,data['body_bins'],data['body_bins'])))
        validation = bank['validation']
        for domain in DOMAINS[1:]:
            data = bank[domain]
            comparisons.append(dict(seed=seed,domain=domain,contrast='domain minus validation; match route/pose/velocity',
                **coarsened_compare(data,validation,data['distance_bin']>=0,validation['distance_bin']>=0,
                                    data['route_body_bins'],validation['route_body_bins'])))
        for split in ('explore','confirm'):
            with np.load(directory/f'goal_pairs_{split}.npz') as z:
                data = dict(z)
            for angle,category in enumerate(('same','middle','divergent')):
                group = data['angle_class']==angle
                balance.append(dict(seed=seed,split=split,direction=category,pairs=int(group.sum()),
                    **{k:float(np.mean(data[k][group])) if group.any() else None
                        for k in ('goal_gap_xy','goal_gap_body','average_route','route_gap','full_input_gap','angle_deg')}))
                for cut,select in [('all',group),('strong',group & data['strong']),
                                    ('near_full_input',group & (data['full_input_gap']<=near)),
                                    ('near_and_strong',group & data['strong'] & (data['full_input_gap']<=near))]:
                    n = int(select.sum())
                    def avg(value):
                        value = np.asarray(value)[select]
                        return float(np.nanmean(value)) if np.isfinite(value).any() else None
                    delta = data['teacher_delta']
                    ratio = np.divide(data['student_delta'],delta,out=np.full(len(delta),np.nan),where=delta>0)
                    h = data['full_input_gap']
                    teacher_slope = np.divide(delta,h,out=np.full(len(delta),np.nan),where=h>0)
                    student_slope = np.divide(data['student_delta'],h,out=np.full(len(delta),np.nan),where=h>0)
                    pairs.append(dict(seed=seed,split=split,direction=category,subset=cut,pairs=n,
                                      teacher_delta=avg(delta),student_delta=avg(data['student_delta']),
                                      student_delta_over_teacher=avg(ratio),student_endpoint1_l2=avg(data['endpoint_l2_1']),
                                      student_endpoint2_l2=avg(data['endpoint_l2_2']),perpendicular1=avg(data['perp1']),
                                      perpendicular2=avg(data['perp2']),both_interior=int(data['interior'][select].sum()),
                                      interior_and_contract=int(data['contracted'][select].sum()),
                                      interior_reversed=int((data['interior']&(data['projection1']>=data['projection2']))[select].sum()),
                                      separation_at_least_teacher=int((data['student_delta'][select]>=delta[select]).sum()),
                                      teacher_delta_per_input_l2=avg(teacher_slope),student_delta_per_input_l2=avg(student_slope),
                                      masked_squared_l2=avg(data['masked_mean_squared_l2'])))
        import csv
        with (directory/'start_neighbors.csv').open() as stream:
            cases = list(csv.DictReader(stream))
        for tier in ('XY','XY+body','XY+body+waypoint'):
            sub = [r for r in cases if r['tier']==tier]
            valid = [r for r in sub if int(r['row'])>=0]
            def per_start(k):
                return episode_mean(np.array([float(r[k]) for r in valid]),np.array([r['task'] for r in valid]),
                                    np.array([r['episode'] for r in valid]))
            starts = len({(r['task'],r['episode']) for r in sub})
            supported = len({(r['task'],r['episode']) for r in valid})
            neighbors.append(dict(seed=seed,tier=tier,official_starts=starts,with_neighbors=supported,neighbors=len(valid),
                                  xy_m=per_start('xy_m'),pose=per_start('pose'),velocity=per_start('velocity'),
                                  teacher_gap=per_start('teacher_gap'),student_l2=per_start('student_l2')))
    for name,rows in [('frame_domains',domains),('frame_strata',strata),('matched_coverage',comparisons),
                      ('pair_statistics',pairs),('pair_covariates',balance),('start_neighborhoods',neighbors)]:
        write_csv(folder/f'{name}.csv',rows)
    return dict(domains=domains,strata=strata,comparisons=comparisons,pairs=pairs,neighbors=neighbors)
