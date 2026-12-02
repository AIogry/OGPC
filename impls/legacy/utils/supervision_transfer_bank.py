"""Outcome-blind new Point task pairs with ordered-record coverage matching."""
import argparse
from pathlib import Path
import resource
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from impls.runtime.artifacts import baseline_artifact, read,write,sha,stamp
from impls.legacy.utils.supervision_decomposition import recover_path
from impls.legacy.evaluation.supervision_execution_snapshots import original_environment

from impls.legacy.utils.supervision_sources import freeze_stage, verify_snapshot



def prepare(root):
    root=Path(root);ext=root/'extensions/C_bank';ext.mkdir(parents=True,exist_ok=False)
    cfg=read(root/'config.json')
    protocol={'registered_at':stamp(),'phase':'C_bank','target_pairs':200,'target_per_coverage_class':100,
        'conditions':['NATIVE','SPOOL4','G4'],'executors':cfg['core_executors'],'seeds':cfg['seeds'],
        'anchor_rule':'For each observed free map cell, choose the original graph representative nearest that cell center; tie by node ID. Actual recorded coordinates, no synthetic posture.',
        'candidate_pairs':'All distinct directed anchor-cell pairs with finite directed graph path and Euclidean separation>2m. Exclude all old100-transfer-bank cell pairs, the five official task cell pairs, and exact raw index pairs in the500k/20k query bank.',
        'coverage_rule':'At radius1m, a single raw episode has a strictly earlier observation near the start and a later observation near the goal. Save actual first/last witness indices. Repeat fixed-bank coverage at0.5m and0.25m without changing its primary class.',
        'matching_features':['directed graph distance','log1p start-node observation count','log1p goal-node observation count','log1p weakest route-edge observation count'],
        'calipers':[10.,float(np.log(2)),float(np.log(2)),float(np.log(4))],
        'matching_rule':'Find maximum-cardinality feasible matching under all four fixed calipers. Among feasible uncovered pairs, select up to100, stratified by five rank-based graph-distance groups, then minimize standardized squared feature distance to distinct covered pairs. Do not loosen calipers if fewer than100 feasible pairs.',
        'selection_seed':39112026,'coverage_radii_m':[1.,.5,.25],
        'task_assignment':'Sort final directed pairs by graph distance and anchor IDs; split into five rank-based groups. Task IDs1..5 are evaluation strata, not the original task geometry; per-stratum episode IDs start450.',
        'bank_episode_base':450,'max_episode_steps':1000,'goal_tolerance_m':1.,'initial_velocity':'zero; recorded XY, original Point simulator reset followed by set_state and set_goal',
        'evaluation_budget_if_full_bank':3600,'selection_uses_policy_outcomes':False,
        'bootstrap':'Resample directed topological pair IDs jointly across all three fixed model seeds and conditions; report coverage classes and matched-pair balance separately.',
        'scope':'New same-map goal combinations from training-supported positions. No new-map/body claim. Model training saw the original complete dataset; absence of a1m ordered witness is not a claim of global unseen data.'}
    write(ext/'protocol.json',protocol)
    files=['impls/legacy/utils/supervision_transfer_bank.py','impls/legacy/utils/supervision_decomposition.py',
           'impls/runtime/artifacts.py','impls/legacy/evaluation/supervision_execution_snapshots.py']
    freeze_stage(ext/'bank_source', files)
    write(ext/'bank_registration.json',{n:sha(ext/n) for n in ['protocol.json','bank_source_manifest.json']})
    return protocol


def match_groups(features,covered,calipers,seed,desired=100):
    rng=np.random.default_rng(seed);yes=np.flatnonzero(covered);no=np.flatnonzero(~covered)
    yes=yes[rng.permutation(len(yes))];no=no[rng.permutation(len(no))]
    if not len(yes) or not len(no):return [],{'maximum_feasible_matches':0,'reason':'Missing a coverage class'}
    scaled=features/np.asarray(calipers)
    tree=cKDTree(scaled[yes]);neighbors=tree.query_ball_point(scaled[no],r=1.+1e-12,p=np.inf)
    rr=np.repeat(np.arange(len(no)),[len(x) for x in neighbors]);cc=np.concatenate([np.asarray(x,int) for x in neighbors]) if len(rr) else np.empty(0,int)
    adjacency=csr_matrix((np.ones(len(rr),np.int8),(rr,cc)),shape=(len(no),len(yes)))
    match=maximum_bipartite_matching(adjacency,perm_type='column');feasible=no[match>=0]
    wanted=min(desired,len(feasible))
    if wanted==0:return [],{'maximum_feasible_matches':0,'reason':'No pairs satisfy fixed calipers'}
    order=feasible[np.lexsort((feasible,features[feasible,0]))]
    chunks=np.array_split(order,5);quotas=np.full(5,wanted//5);quotas[:wanted%5]+=1
    # The rank groups differ by at most one item; their quotas cannot exceed
    # their capacity when wanted<=the feasible pool size.
    selected=np.concatenate([rng.choice(chunk,int(n),replace=False) for chunk,n in zip(chunks,quotas) if n])
    delta=np.abs(scaled[selected,None]-scaled[yes][None]);allowed=np.all(delta<=1.+1e-12,axis=-1)
    cost=np.sum(delta**2,axis=-1);cost[~allowed]=np.inf
    row,col=linear_sum_assignment(cost)
    if len(row)!=wanted or not np.isfinite(cost[row,col]).all():raise ValueError('Feasible subset lost its injective matching')
    pairs=[(int(yes[c]),int(selected[r])) for r,c in zip(row,col)]
    return pairs,{'maximum_feasible_matches':len(feasible),'selected_matches':wanted,
                 'feasible_edges':len(rr),'mean_standardized_squared_difference':float(cost[row,col].mean())}


def build(root):
    root=Path(root);ext=root/'extensions/C_bank';cfg=read(root/'config.json');protocol=read(ext/'protocol.json')
    for name,digest in read(ext/'bank_registration.json').items():
        if sha(ext/name)!=digest:raise ValueError('Bank registration changed')
    verify_snapshot(ext/'bank_source', ext/'bank_source_manifest.json')
    out=ext/'bank';out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    if sha(cfg['raw_data'])!=cfg['raw_sha256'] or sha(root/'inputs/graph.npz')!=cfg['graph_sha256']:raise ValueError('Bank data changed')
    with np.load(cfg['raw_data']) as z:obs=z['observations'];ends=np.flatnonzero(z['terminals'])
    episode=np.searchsorted(ends,np.arange(len(obs)),side='left')
    with np.load(root/'inputs/graph.npz') as z:graph={k:z[k] for k in z.files}
    with np.load(root/'inputs/queries.npz') as z:query_pairs=np.unique(z['state_indices']*len(obs)+z['goal_indices'])
    distance=np.load(root/'labels/graph/distances.npy',mmap_mode='r');hops=np.load(root/'labels/graph/next_hop.npy',mmap_mode='r')
    env=original_environment(root)
    from diagnostics.geometry import MazeGraph
    geometry=MazeGraph(env);old=read(baseline_artifact(cfg['origin'])/'transfer_bank.json')['records']
    excluded={(*geometry.cell(x['start']),*geometry.cell(x['goal'])) for x in old}
    excluded.update((*tuple(x['init_ij']),*tuple(x['goal_ij'])) for x in env.unwrapped.task_infos)
    by_cell={}
    for node,position in enumerate(graph['nodes']):
        cell=geometry.cell(position)
        if geometry.free(cell):by_cell.setdefault(cell,[]).append(node)
    anchors=[]
    for cell,nodes in sorted(by_cell.items()):
        ordered=sorted(nodes,key=lambda n:(float(np.linalg.norm(graph['nodes'][n]-geometry.center(cell))),n));node=ordered[0]
        anchors.append({'cell':cell,'node':node,'position':graph['nodes'][node],
                        'raw_index':int(graph['representative_indices'][node])})
    env.close();tree=cKDTree(obs);all_first=[];all_last=[]
    for radius in protocol['coverage_radii_m']:
        first=np.full((len(anchors),len(ends)),len(obs),np.int64);last=np.full(first.shape,-1,np.int64)
        for a,anchor in enumerate(anchors):
            ids=np.asarray(tree.query_ball_point(anchor['position'],radius),np.int64)
            # Float64 geometric membership is the explicit neighborhood rule.
            ids=ids[np.linalg.norm(obs[ids].astype(np.float64)-np.asarray(anchor['position'],np.float64),axis=1)<=radius]
            np.minimum.at(first[a],episode[ids],ids);np.maximum.at(last[a],episode[ids],ids)
        all_first.append(first);all_last.append(last)
    edge_counts={int(a)*len(graph['nodes'])+int(b):int(c) for a,b,c in zip(graph['edge_from'],graph['edge_to'],graph['edge_observations'])}
    rows=[];features=[];coverage=[];sensitivity=[]
    for a,start in enumerate(anchors):
        for b,goal in enumerate(anchors):
            if a==b or (*start['cell'],*goal['cell']) in excluded or np.linalg.norm(start['position']-goal['position'])<=2.:continue
            cost=float(distance[goal['node'],start['node']])
            if not np.isfinite(cost):continue
            query_key=start['raw_index']*len(obs)+goal['raw_index'];at=np.searchsorted(query_pairs,query_key)
            if at<len(query_pairs) and query_pairs[at]==query_key:continue
            path=recover_path(hops[goal['node']],start['node'],goal['node'])
            weakest=min(edge_counts[int(x)*len(graph['nodes'])+int(y)] for x,y in zip(path[:-1],path[1:]))
            cov=[];witness=[]
            for first,last in zip(all_first,all_last):
                eps=np.flatnonzero(first[a]<last[b]);cov.append(bool(len(eps)))
                witness.append([int(eps[0]),int(first[a,eps[0]]),int(last[b,eps[0]])] if len(eps) else None)
            feature=[cost,np.log1p(graph['node_counts'][start['node']]),np.log1p(graph['node_counts'][goal['node']]),np.log1p(weakest)]
            rows.append({'pool_id':len(rows),'start_anchor':a,'goal_anchor':b,'start':start['position'],'goal':goal['position'],
                         'start_node':start['node'],'goal_node':goal['node'],'start_cell':start['cell'],'goal_cell':goal['cell'],
                         'raw_state_index':start['raw_index'],'raw_goal_index':goal['raw_index'],'graph_distance':cost,
                         'start_density':int(graph['node_counts'][start['node']]),'goal_density':int(graph['node_counts'][goal['node']]),
                         'minimum_path_edge_support':weakest,'covered_at_1m':cov[0],'coverage_at_radii':cov,'witnesses_at_radii':witness})
            features.append(feature);coverage.append(cov[0]);sensitivity.append(cov)
    features=np.asarray(features);coverage=np.asarray(coverage,bool)
    pairs,matching=match_groups(features,coverage,protocol['calipers'],protocol['selection_seed'],100)
    write(out/'matching_pool_summary.json',{'directed_pairs':len(rows),'covered':int(coverage.sum()),
          'uncovered':int((~coverage).sum()),'matching':matching,'selection_uses_policy_outcomes':False})
    write(out/'pool_records.json',rows)
    if not pairs:raise ValueError('No feasible matched bank; preserve pool evidence and report before redesign')
    selected=[]
    for matched_id,(covered,uncovered) in enumerate(pairs):
        for index in [covered,uncovered]:selected.append({**rows[index],'matched_pair_id':matched_id})
    selected.sort(key=lambda x:(x['graph_distance'],x['start_anchor'],x['goal_anchor']))
    groups=np.array_split(np.arange(len(selected)),5)
    for task,group in enumerate(groups,1):
        for local,idx in enumerate(group):selected[idx].update(bank_pair_id=int(idx),task=task,episode=protocol['bank_episode_base']+local)
    chosen=np.asarray([x['pool_id'] for x in selected]);left=np.asarray([a for a,b in pairs]);right=np.asarray([b for a,b in pairs])
    pooled_scale=np.maximum(np.std(features[np.r_[left,right]],axis=0),1e-12)
    balance={'covered_feature_means':features[left].mean(0),'uncovered_feature_means':features[right].mean(0),
             'standardized_mean_differences':(features[left].mean(0)-features[right].mean(0))/pooled_scale,
             'maximum_pairwise_absolute_difference':np.max(np.abs(features[left]-features[right]),axis=0),
             'near_goal_fraction_both_classes':0.,'scope':'All pairs have Euclidean separation>2m. Finite calipers do not imply perfect distribution balance.'}
    np.savez_compressed(out/'pool.npz',features=features,covered_at_1m=coverage,coverage_at_radii=np.asarray(sensitivity),
                        matched_pool_ids=np.asarray(pairs),selected_pool_ids=chosen)
    np.savez_compressed(out/'coverage_index.npz',first=np.asarray(all_first),last=np.asarray(all_last),radii=protocol['coverage_radii_m'],
                        anchor_nodes=np.asarray([a['node'] for a in anchors]),anchor_positions=np.asarray([a['position'] for a in anchors]))
    write(out/'anchors.json',anchors);write(out/'pool_records.json',rows)
    bank={'created_at':stamp(),'protocol_sha256':sha(ext/'protocol.json'),'records':selected,'pairs':len(selected),
          'coverage_counts':{'covered':len(pairs),'uncovered':len(pairs)},'matching':matching,'balance':balance,
          'pool':{'directed_pairs':len(rows),'covered':int(coverage.sum()),'uncovered':int((~coverage).sum()),
                  'anchor_cells':len(anchors),'excluded_old_directed_cell_pairs':len(excluded)},
          'coverage_sensitivity':{str(radius):{label:sum(x['coverage_at_radii'][j] for x in selected if x['covered_at_1m']==covered)
                     for label,covered in [('primary_covered',True),('primary_uncovered',False)]} for j,radius in enumerate(protocol['coverage_radii_m'])},
          'storage':{'pool_sha256':sha(out/'pool.npz'),'coverage_index_sha256':sha(out/'coverage_index.npz')},
          'seconds':time.monotonic()-began,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'scope':protocol['scope']}
    write(ext/'bank.json',bank);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pairs':len(selected)})
    return bank


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','build']);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();result=prepare(args.root) if args.action=='prepare' else build(args.root)
    print({k:result[k] for k in result if k in ['phase','target_pairs','pairs','coverage_counts','matching','pool','seconds']})
