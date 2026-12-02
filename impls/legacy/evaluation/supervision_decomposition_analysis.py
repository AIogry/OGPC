"""Read-only, outcome-separated synthesis for the supervision decomposition."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree

from impls.runtime.artifacts import baseline_artifact, read,write,sha,stamp
from impls.legacy.utils.supervision_decomposition import recover_path,statistics
from impls.legacy.utils.supervision_decomposition_labels import Inputs


def finish_phase0(root):
    root=Path(root);data=Inputs(root);cfg=data.cfg;started=time.monotonic();source_digest=sha(Path(__file__))
    result=read(root/'readonly_analysis.json');graph_check=read(root/'labels/graph/summary.json')
    if not graph_check['passed']:raise ValueError('Legacy graph reconstruction incomplete')
    result['legacy_route_reproduction']=graph_check
    arrays={};metadata={}
    for arm in cfg['new_label_conditions']:
        folder=root/'labels'/arm;meta=read(folder/'metadata.json')
        if read(folder/'status.json')['status']!='completed' or sha(folder/'labels.npz')!=meta['labels_sha256']:
            raise ValueError('Label cache incomplete: '+arm)
        with np.load(folder/'labels.npz') as z:arrays[arm]={k:z[k] for k in z.files}
        if meta['queries']!=520000 or meta['fallbacks'] or not np.array_equal(arrays[arm]['query_id'],np.arange(520000)):
            raise ValueError('Query coverage differs: '+arm)
        metadata[arm]=meta
    # All 520k original graph paths, not merely a selected visualization.
    hops=np.load(root/'labels/graph/legacy_next_hop.npy',mmap_mode='r')
    with np.load(root/'labels/graph/edge_support.npz') as z:sn=z['legacy_start_node'];gn=z['legacy_goal_node']
    legacy={k:np.zeros(data.n_queries,np.int32) for k in ['path_edges','minimum_episode_switches','common_supporting_episodes','min_edge_count']}
    legacy['reachable']=np.zeros(data.n_queries,bool)
    for i,(a,b) in enumerate(zip(sn,gn)):
        path=recover_path(hops[b],a,b)
        if len(path):
            legacy['reachable'][i]=True;evidence=data.route_evidence(path)
            for key in legacy:
                if key!='reachable':legacy[key][i]=evidence['edges' if key=='path_edges' else key]
        if i%100000==0:print({'phase0_legacy_paths':i},flush=True)
    if not np.array_equal(legacy['reachable'],data.q['reachable']):raise ValueError('Legacy path reachability differs')
    np.savez_compressed(root/'analysis/legacy_path_provenance.npz',**legacy)
    result['path_sources']={'GLEGACY':{k:statistics(v) for k,v in legacy.items()},
        'G4':{k:statistics(arrays['G4'][k]) for k in ['path_edges','minimum_episode_switches','common_supporting_episodes','min_edge_count']},
        'scope':'Sources of the selected path. A positive minimum source-switch count does not prove no alternative single-record route exists.'}
    result['new_label_geometry']={arm:meta['label_statistics'] for arm,meta in metadata.items()}
    result['new_label_consistency']={arm:meta['nearby_query_consistency'] for arm,meta in metadata.items()}
    labels={'T25':data.q['trajectory'],'GLEGACY':data.q['route'],**{k:a['label_state'] for k,a in arrays.items()}}
    result['adjacent_label_comparisons']=[]
    for new,old in [('TA4','T25'),('W4','TA4'),('LE4','W4'),('S4','LE4'),('G4','S4'),('G4','GLEGACY')]:
        a=labels[new]-data.q['states'];b=labels[old]-data.q['states'];na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
        moving=(na>1)&(nb>1);cos=(a[moving]*b[moving]).sum(1)/(na[moving]*nb[moving])
        result['adjacent_label_comparisons'].append({'new':new,'reference':old,'queries':data.n_queries,
            'label_change_m':statistics(np.linalg.norm(labels[new]-labels[old],axis=1)),
            'both_displacements_over1m':int(moving.sum()),'direction_over90_fraction':float(np.mean(cos<0))})
    # Full fitting losses and historical physical outcomes stay separate.
    fits=[]
    with np.load(root/'analysis/query_features.npz') as z:features={k:z[k] for k in z.files}
    for seed in cfg['seeds']:
        fit=read(root/'analysis/model_fit'/f'seed{seed}'/'summary.json')
        if not fit['passed']:raise ValueError('Original planner fitting audit incomplete')
        for row in fit['rows']:
            with np.load(root/'analysis/model_fit'/f'seed{seed}'/(row['variant']+'.npz')) as z:error=z['xy_error']
            row['error_by_horizon']=[]
            for lo,hi in [(-1,25),(25,100),(100,500),(500,np.inf)]:
                mask=(features['horizon']>lo)&(features['horizon']<=hi)
                row['error_by_horizon'].append({'lower_exclusive':lo,'upper_inclusive':hi,'xy_error_m':statistics(error[mask])})
            angle=features['label_angle_degrees'];row['error_by_original_label_disagreement']={
                'over90':statistics(error[angle>90]),'at_most90':statistics(error[angle<=90]),'no_direction':statistics(error[~np.isfinite(angle)])}
            fits.append(row)
    origin=baseline_artifact(cfg['origin']);jobs=read(origin/'jobs.json');old_outcomes=[];pairs={};references=[]
    for job in jobs:
        if job['kind']!='eval' or not job.get('planner_job'):continue
        model=job['job'];method=model.split('__')[0]
        if method not in cfg['core_executors']:continue
        folder=origin/'jobs'/job['id'];records=read(folder/'records.json')
        old_outcomes.append({'id':job['id'],'model':model,'condition':job['condition'],'split':job['evaluation_split'],
            'episodes':len(records),'success_rate':sum(r['success'] for r in records)/len(records),
            'records_sha256':sha(folder/'records.json'),'planner_job':job['planner_job']})
        for row in records:
            s=np.asarray(row['initial_state'],np.float64)[:2];g=np.asarray(row['goal'],np.float64)[:2]
            key=tuple(s)+tuple(g)
            if key not in pairs:pairs[key]={'id':len(pairs),'start':s,'goal':g}
            references.append({'pair_id':pairs[key]['id'],'model':model,'condition':job['condition'],'split':job['evaluation_split'],
                'task':row['task'],'episode':row['episode'],'success':bool(row['success']),'steps':row['steps']})
    result['original_planner_fits']=fits;result['historical_planner_rollouts']=old_outcomes
    # Exact 1m-neighborhood ordered witnesses across all 500 training episodes.
    raw_tree=cKDTree(data.obs);node_tree=cKDTree(data.nodes)
    episode=np.searchsorted(data.index['episode_ends'],np.arange(len(data.obs)),side='left')
    distance=np.load(root/'labels/graph/distances.npy',mmap_mode='r');coverage=[]
    for entry in pairs.values():
        starts=np.asarray(raw_tree.query_ball_point(entry['start'],1.),np.int64)
        goals=np.asarray(raw_tree.query_ball_point(entry['goal'],1.),np.int64)
        first=np.full(data.n_episodes,len(data.obs),np.int64);last=np.full(data.n_episodes,-1,np.int64)
        np.minimum.at(first,episode[starts],starts);np.maximum.at(last,episode[goals],goals)
        witnesses=np.flatnonzero(first<last)
        witness=None
        if len(witnesses):
            e=int(witnesses[0]);i,j=int(first[e]),int(last[e]);witness={'episode':e,'start_index':i,'goal_index':j}
            if np.linalg.norm(data.obs[i]-entry['start'])>1.+1e-6 or np.linalg.norm(data.obs[j]-entry['goal'])>1.+1e-6:
                raise ValueError('Ordered coverage witness is outside its stated neighborhood')
        sd,a=node_tree.query(entry['start']);gd,b=node_tree.query(entry['goal']);reachable=bool(np.isfinite(distance[b,a]))
        path=recover_path(hops[b],a,b);evidence=data.route_evidence(path) if len(path) else None
        coverage.append({**entry,'ordered_single_record_coverage':bool(len(witnesses)),'witness_episode_count':len(witnesses),
            'first_witness':witness,'searched_episodes':data.n_episodes,'start_neighborhood_observations':len(starts),
            'goal_neighborhood_observations':len(goals),'graph_reachable':reachable,'start_attachment_m':sd,'goal_attachment_m':gd,
            'category':'graph_unreachable' if not reachable else 'graph_reachable_single_record' if len(witnesses) else 'graph_reachable_no_single_record',
            'legacy_path_evidence':evidence})
    by_id={r['id']:r for r in coverage};support_rows=defaultdict(lambda:{'episodes':0,'successes':0})
    for row in references:
        evidence=by_id[row['pair_id']]['legacy_path_evidence']
        support=evidence['min_edge_count'] if evidence else -1
        band='no_path' if support<0 else 'empty_path' if support==0 else 'one_observation' if support==1 else 'two_to_four' if support<=4 else 'at_least_five'
        key=(row['model'].split('__')[0],row['condition'],row['split'],band)
        support_rows[key]['episodes']+=1;support_rows[key]['successes']+=row['success']
    write(root/'analysis/existing_evaluation_coverage.json',{'checked_at':stamp(),'pairs':coverage,'evaluation_references':references,
        'scope':'Existing Round4 evaluations only, including its known transfer bank; not new confirmation. Exact1m neighborhoods, ordered indices in one raw episode. Graph attachment uses the legacy nearest-node interface.'})
    # Query-bank coverage is directly witnessed by ordered indices; zero-horizon
    # endpoint queries use their previous raw observation, within one step (<1m).
    wi=np.where(data.si<data.gi,data.si,data.si-1);wj=data.gi
    if np.any(wi<0) or np.any(episode[wi]!=episode[wj]) or np.any(wi>=wj):raise ValueError('No ordered query-bank witness')
    if np.any(np.linalg.norm(data.obs[wi]-data.q['states'],axis=1)>1.):raise ValueError('Query witness outside neighborhood')
    np.savez_compressed(root/'analysis/query_coverage_witnesses.npz',query_id=np.arange(data.n_queries),episode_id=episode[wi],
        start_index=wi,goal_index=wj,graph_reachable=np.isfinite(distance[data.node_ids[data.gi],data.node_ids[data.si]]))
    result['coverage']={'query_bank':{'queries':data.n_queries,'ordered_neighborhood_witnesses':data.n_queries,
        'scope':'Queries were sampled within one episode; this fact is expected and does not measure evaluation compositional generalization.'},
        'existing_evaluations':{'unique_position_pairs':len(coverage),'categories':{k:sum(r['category']==k for r in coverage) for k in
            ['graph_unreachable','graph_reachable_single_record','graph_reachable_no_single_record']},'witness_file':'analysis/existing_evaluation_coverage.json'}}
    result['edge_support_outcome_association']=[{'method':key[0],'condition':key[1],'split':key[2],'minimum_edge_support_band':key[3],**value,
        'success_rate':value['successes']/value['episodes']} for key,value in sorted(support_rows.items())]
    result['edge_association_scope']='Initial legacy graph path support paired with historical whole-task outcome. Descriptive; route length, visitation and execution differ, and no threshold is adapted from this analysis.'
    result['status']='completed';result['pending']=[];result['completed_at']=stamp();result['completion_analysis_seconds']=time.monotonic()-started
    result['completion_analysis_source_sha256']=source_digest
    if sha(Path(__file__))!=source_digest:raise ValueError('Analysis implementation changed during execution')
    write(root/'readonly_analysis.json',result)
    requirements=read(root/'requirements.json')
    for row in requirements['items']:
        if row['id'].startswith('0.') or row['id']=='A.label_caches_and_witnesses':row.update(status='completed',evidence='readonly_analysis.json / labels/*/metadata.json')
    write(root/'requirements.json',requirements)
    lines=['# 阶段0机制观察','',f'完成时间：{stamp()}。只读复核与标签构造完成，尚无本轮新学生闭环成绩。','',
        '52万共同查询的索引、episode和训练验证对分离通过检查；原T25、GLEGACY标签逐位复现。全部5种新标签均保留原查询数量，无回退。',
        '','轨迹预测器的训练和验证位置误差均较大，路线预测器两者均较小；这不支持把原差距仅解释成留出集过拟合。',
        '','| 新标签 | 对照 | 平均目标改变m | 两者移动>1m时方向差>90度 |','|---|---|---:|---:|']
    for r in result['adjacent_label_comparisons']:lines.append(f"| {r['new']} | {r['reference']} | {r['label_change_m']['mean']:.4f} | {r['direction_over90_fraction']:.4%} |")
    lines+=['','标签差异不是任务收益。下一步须完成固定15网络和12000回合，再按H1-H6回答问题。图路径的最少记录切换数只是所选路径的属性，跨记录增益仍需SPOOL4条件确认。']
    (root/'PHASE0_FINDINGS.md').write_text('\n'.join(lines)+'\n')
    print({'phase0_completed':True,'existing_position_pairs':len(coverage),'fit_models':len(fits),'seconds':result['completion_analysis_seconds']},flush=True)
    return result
