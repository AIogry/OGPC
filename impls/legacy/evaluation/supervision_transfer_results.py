"""Independent task-bank coverage, action-supervision and transfer statistics."""
import argparse
from pathlib import Path
import pickle
import numpy as np

from impls.runtime.artifacts import baseline_artifact, read,write,sha,stamp,policy_for


def check(value,message):
    if not value:raise ValueError(message)


def audit_bank(root):
    root=Path(root);cfg=read(root/'config.json');ext=root/'extensions/C_bank';bank=read(ext/'bank.json');protocol=read(ext/'protocol.json')
    with np.load(cfg['raw_data']) as z:obs=z['observations'];ends=np.flatnonzero(z['terminals'])
    with np.load(root/'inputs/graph.npz') as z:graph={k:z[k] for k in z.files}
    with np.load(ext/'bank/coverage_index.npz') as z:index={k:z[k] for k in z.files}
    with np.load(ext/'bank/pool.npz') as z:pool={k:z[k] for k in z.files}
    anchors=read(ext/'bank/anchors.json');rows=read(ext/'bank/pool_records.json')
    from impls.legacy.evaluation.supervision_execution_snapshots import original_environment
    env=original_environment(root)
    from diagnostics.geometry import MazeGraph
    geometry=MazeGraph(env)
    old=read(baseline_artifact(cfg['origin'])/'transfer_bank.json')['records']
    excluded={(*geometry.cell(x['start']),*geometry.cell(x['goal'])) for x in old}
    excluded.update((*tuple(x['init_ij']),*tuple(x['goal_ij'])) for x in env.unwrapped.task_infos)
    by_cell={}
    for node,position in enumerate(graph['nodes']):
        cell=geometry.cell(position)
        if geometry.free(cell):by_cell.setdefault(cell,[]).append(node)
    check({tuple(a['cell']) for a in anchors}==set(by_cell),'Anchor cell coverage incomplete')
    for anchor in anchors:
        cell=tuple(anchor['cell']);expected=min(by_cell[cell],key=lambda n:(float(np.linalg.norm(graph['nodes'][n]-geometry.center(cell))),n))
        check(anchor['node']==expected,'Anchor changed after seeing outcomes')
    env.close()
    episode=np.searchsorted(ends,np.arange(len(obs)),side='left');xy=obs.astype(np.float64)
    # Brute geometric membership independently checks the KD-tree enumeration.
    for a,anchor in enumerate(anchors):
        check(np.array_equal(anchor['position'],obs[anchor['raw_index']]),'Anchor is not a real recorded state')
        check(np.array_equal(index['anchor_positions'][a],anchor['position']),'Coverage anchor identity differs')
        delta=xy-np.asarray(anchor['position']);distance=np.sqrt(delta[:,0]**2+delta[:,1]**2)
        for j,radius in enumerate(protocol['coverage_radii_m']):
            ids=np.flatnonzero(distance<=radius);first=np.full(len(ends),len(obs),np.int64);last=np.full(len(ends),-1,np.int64)
            np.minimum.at(first,episode[ids],ids);np.maximum.at(last,episode[ids],ids)
            check(np.array_equal(first,index['first'][j,a]) and np.array_equal(last,index['last'][j,a]),'Exhaustive raw neighborhood coverage differs')
    edges={int(a)*len(graph['nodes'])+int(b):int(c) for a,b,c in zip(graph['edge_from'],graph['edge_to'],graph['edge_observations'])}
    distances=np.load(root/'labels/graph/distances.npy',mmap_mode='r');hops=np.load(root/'labels/graph/next_hop.npy',mmap_mode='r')
    from impls.legacy.utils.supervision_decomposition import recover_path
    for row,feature,covered in zip(rows,pool['features'],pool['covered_at_1m']):
        a,b=row['start_anchor'],row['goal_anchor'];coverage=[]
        for j,radius in enumerate(protocol['coverage_radii_m']):
            eps=np.flatnonzero(index['first'][j,a]<index['last'][j,b]);coverage.append(bool(len(eps)))
            witness=row['witnesses_at_radii'][j]
            if len(eps):
                e,i,k=witness;check(i<k and episode[i]==episode[k]==e,'Invalid ordered episode witness')
                check(np.linalg.norm(xy[i]-np.asarray(row['start']))<=radius and np.linalg.norm(xy[k]-np.asarray(row['goal']))<=radius,'Witness outside declared radius')
            else:check(witness is None,'Invented coverage witness')
        check(coverage==row['coverage_at_radii'] and coverage[0]==covered,'Coverage class mismatch')
        sn,gn=row['start_node'],row['goal_node'];path=recover_path(hops[gn],sn,gn)
        support=min(edges[int(x)*len(graph['nodes'])+int(y)] for x,y in zip(path[:-1],path[1:]))
        actual=[distances[gn,sn],np.log1p(graph['node_counts'][sn]),np.log1p(graph['node_counts'][gn]),np.log1p(support)]
        check(np.allclose(actual,feature,rtol=0,atol=1e-10),'Matching feature differs')
    features=pool['features'];covered=pool['covered_at_1m'];yes=np.flatnonzero(covered);no=np.flatnonzero(~covered)
    calipers=np.asarray(protocol['calipers']);adjacency=[np.flatnonzero(np.all(np.abs(features[yes]-features[n])<=calipers+1e-12,axis=1)) for n in no]
    # Independent augmenting-path matching proves that98, not100, is the
    # maximum feasible number under this registered pool/caliper definition.
    owner=np.full(len(yes),-1,int)
    def augment(u,seen):
        for v in adjacency[u]:
            if seen[v]:continue
            seen[v]=True
            if owner[v]<0 or augment(int(owner[v]),seen):owner[v]=u;return True
        return False
    maximum=sum(augment(u,np.zeros(len(yes),bool)) for u in range(len(no)))
    check(maximum==bank['matching']['maximum_feasible_matches'],'Maximum feasible matching count differs')
    selected=bank['records'];check(len(selected)==2*min(100,maximum),'Bank silently drops feasible requested pairs')
    check(len({(*r['start_cell'],*r['goal_cell']) for r in selected})==len(selected),'Repeated directed topological pair')
    check({r['bank_pair_id'] for r in selected}==set(range(len(selected))),'Bank IDs incomplete')
    for left,right in pool['matched_pool_ids']:
        check(covered[left] and not covered[right],'Matched classes mixed')
        check(np.all(np.abs(features[left]-features[right])<=calipers+1e-12),'Matching caliper relaxed')
    from impls.legacy.utils.supervision_transfer_bank import match_groups
    repeated,_=match_groups(features,covered,calipers,protocol['selection_seed'],100)
    check(np.array_equal(np.asarray(repeated),pool['matched_pool_ids']),'Frozen matching/random selection not reproducible')
    with np.load(root/'inputs/queries.npz') as z:old_pairs=np.unique(z['state_indices']*len(obs)+z['goal_indices'])
    check(not np.isin([r['raw_state_index']*len(obs)+r['raw_goal_index'] for r in selected],old_pairs).any(),'Exact training/validation query reused as new pair')
    expected_pool=set()
    for a,start in enumerate(anchors):
        for b,goal in enumerate(anchors):
            if a==b or (*start['cell'],*goal['cell']) in excluded or np.linalg.norm(np.asarray(start['position'])-goal['position'])<=2.:continue
            if not np.isfinite(distances[goal['node'],start['node']]):continue
            key=start['raw_index']*len(obs)+goal['raw_index'];at=np.searchsorted(old_pairs,key)
            if at<len(old_pairs) and old_pairs[at]==key:continue
            expected_pool.add((a,b))
    check({(x['start_anchor'],x['goal_anchor']) for x in rows}==expected_pool and len(rows)==len(expected_pool),'Candidate pool is not exhaustive under registered rules')
    check(not any((*x['start_cell'],*x['goal_cell']) in excluded for x in selected),'Previously observed topological pair reused')
    result={'passed':True,'verified_at':stamp(),'auditor_sha256':sha(Path(__file__)),'bank_sha256':sha(ext/'bank.json'),
        'exhaustive_anchor_neighborhoods':len(anchors)*3,'raw_episodes_searched':len(ends),'candidate_pairs_checked':len(rows),
        'maximum_feasible_matches_independent_algorithm':maximum,'selected_directed_pairs':len(selected),
        'unique_topological_pairs':True,'training_validation_exact_query_pairs_excluded':True,
        'previously_observed_topological_pairs_excluded':len(excluded),'candidate_pool_exhaustive':True,
        'scope':'Coverage/noncoverage checked against every raw observation, at all three radii. This verifies a position-neighborhood witness criterion, not exact full-state dynamic equivalence.'}
    write(root/'analysis/C_bank_construction_audit.json',result);return result


def audit_actions(root):
    root=Path(root);cfg=read(root/'config.json');ext=root/'extensions/C_action';registration=read(ext/'protocol.json')
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    with np.load(root/'labels/G4/labels.npz') as z:u=z['label_state']
    with np.load(cfg['raw_data']) as z:raw=z['actions'][q['state_indices']]
    results=[]
    for record in read(root/'inventory.json')['selected']:
        if record['method'] not in cfg['core_executors']:continue
        model,seed=record['id'],record['seed'];label=root/'labels'/('ACTION_G4__'+model);out=root/'jobs'/('action__'+model)
        meta=read(label/'metadata.json');train=read(out/'protocol.json');summary=read(out/'summary.json')
        check(read(out/'status.json')['status']=='completed' and summary['updates']==30000,'Action student incomplete')
        check(meta['label_sha256']==sha(label/'actions.npz')==train['label_sha256'],'Action target identity changed')
        check(meta['G4_label_sha256']==sha(root/'labels/G4/labels.npz') and meta['query_sha256']==sha(root/'inputs/queries.npz'),'Action teacher query/goal identity differs')
        check(meta['original_executor_checkpoint_sha256']==record['checkpoint_sha256'],'Wrong teacher executor')
        with np.load(label/'actions.npz') as z:
            actions=z['actions'];check(np.array_equal(z['raw_dataset_actions'],raw),'Raw actions not distinguished correctly')
            check(np.array_equal(z['state_index'],q['state_indices']) and np.array_equal(z['goal_index'],q['goal_indices']) and np.array_equal(z['query_id'],np.arange(520000)),'Action cache query alignment differs')
        check(np.isfinite(actions).all() and np.max(np.abs(actions))<=1.+1e-6,'Invalid teacher action bounds')
        with np.load(label/'probe.npz') as z:probe={k:z[k] for k in z.files}
        ids=probe['query_id'];check(np.array_equal(probe['states'],q['states'][ids]) and np.array_equal(probe['original_goals'],q['goals'][ids]) and np.array_equal(probe['improved_goals'],u[ids]),'Teacher probe goal semantics differ')
        p=policy_for(root,model,platform='cpu');jax=p.jax
        key=jax.random.PRNGKey(registration['teacher_key_seed']+seed)
        keys=np.asarray(jax.vmap(lambda i:jax.random.fold_in(key,i))(ids.astype(np.uint32)))
        check(np.array_equal(keys,probe['keys']),'Teacher key identity changed')
        actual=np.concatenate([p.actions(q['states'][ids[i:i+16]],u[ids[i:i+16]],keys[i:i+16]) for i in range(0,len(ids),16)])
        check(np.array_equal(actual,actions[ids]) and np.array_equal(actual,probe['teacher_actions']),'Independent teacher action reconstruction differs')
        p.env.close()
        check(train['parameter_count']==133890 and train['initial_parameter_sha256']==read(root/'jobs/preflight_gpu0/summary.json')['initial_parameter_sha256_by_seed'][str(seed)],'Direct student initialization/capacity mismatch')
        with np.load(out/'batch_index_hashes.npz') as a,np.load(root/'analysis/batch_streams'/f'seed{seed}.npz') as b:
            check(np.array_equal(a['sha256_bytes'],b['sha256_bytes']),'Action student minibatches differ from outer-planner stream')
        check([x['step'] for x in summary['checkpoints']]==[10000,30000],'Direct action milestones differ')
        for cp in summary['checkpoints']:
            path=out/cp['file'];check(sha(path)==cp['sha256']==read(path.with_suffix('.json'))['sha256'],'Action checkpoint changed')
            with path.open('rb') as f:payload=pickle.load(f)
            with (root/'jobs'/f'train__G4__s{seed}'/f'checkpoint_{cp["step"]}.pkl').open('rb') as f:reference=pickle.load(f)
            check(payload['kind']=='direct_action' and payload['model']==model and payload['steps']==cp['step'],'Direct checkpoint identity differs')
            check(int(payload['optimizer_state'][0].count)==cp['step'] and payload['rng_state']==reference['rng_state'],'Direct Adam/query updates differ')
            check(np.array_equal(payload['offset'],q['offset']) and np.array_equal(payload['scale'],q['scale']),'Direct feature normalization changed')
        check(sha(record['checkpoint'])==record['checkpoint_sha256'],'Frozen teacher changed')
        results.append({'model':model,'teacher_queries':520000,'independently_reconstructed_teacher_actions':len(ids),
                        'teacher_mean_action_change_from_raw':meta['teacher_action_difference_from_record_mean_l2'],
                        'final_fit':summary['checkpoints'][-1],'summary_sha256':sha(out/'summary.json')})
    result={'passed':True,'verified_at':stamp(),'auditor_sha256':sha(Path(__file__)),'students':len(results),'updates':len(results)*30000,
        'models':results,'scope':'Full cache identity/index/action-range checks;512 independent teacher-action reconstructions per model; matched initialization,all batch hashes,both milestone optimizer/RNG states and normalization. Raw actions are not training targets.'}
    write(root/'analysis/C_action_training_audit.json',result);return result


def bank_statistics(root,include_direct=False):
    root=Path(root);ext=root/'extensions/C_bank';bank=read(ext/'bank.json');protocol=read(ext/'protocol.json')
    check(read(root/'analysis/trace_audit_C_bank_confirmation.json')['passed'],'Bank traces must be audited before statistics')
    if include_direct:check(read(root/'analysis/trace_audit_C_bank_action_confirmation.json')['passed'],'Additional direct bank traces must be audited')
    conditions=list(protocol['conditions'])+(['ACTION_G4'] if include_direct else []);n=bank['pairs'];by_id={x['bank_pair_id']:x for x in bank['records']}
    classes=np.asarray([by_id[i]['covered_at_1m'] for i in range(n)]);result={'analyzed_at':stamp(),'bank_sha256':sha(ext/'bank.json'),'pairs':n,'executors':{},
        'scope':'PairID-cluster bootstrap shares each sampled directed pair across all three fixed model seeds and all conditions. Coverage strata remain balanced; intervals do not represent unseen training seeds or maps.'}
    for method in protocol['executors']:
        values=np.empty((3,n,len(conditions)),float)
        paired={}
        for seed in protocol['seeds']:
            for c,condition in enumerate(conditions):
                study='C_bank_action' if condition=='ACTION_G4' else 'C_bank'
                rows=read(root/'evaluations'/f'eval__{method}__{read(root/"config.json")["environment"]}__s{seed}__{condition}__{study}_confirmation'/'records.json')
                check({x['bank_pair_id'] for x in rows}==set(range(n)),'Missing bank pair')
                for row in rows:
                    values[seed,row['bank_pair_id'],c]=row['success']
                    key=(seed,row['bank_pair_id']);identity=[row[k] for k in ['env_seed','actor_seed','initial_state','goal','bank_initial_physics_sha256']]
                    check(key not in paired or paired[key]==identity,'Additional direct condition is not physically paired with original bank conditions')
                    paired[key]=identity
        strata={}
        for label,mask in [('all',np.ones(n,bool)),('covered_1m',classes),('uncovered_1m',~classes)]:
            ids=np.flatnonzero(mask);average=values[:,ids].mean(0);means=average.mean(0)
            rng=np.random.default_rng(39112027);bootstrap=np.zeros((10000,len(conditions)))
            subgroups=[np.flatnonzero(classes[ids]==c) for c in [False,True]] if label=='all' else [np.arange(len(ids))]
            for group in subgroups:
                if not len(group):continue
                selected=rng.integers(len(group),size=(10000,len(group)))
                bootstrap+=average[group[selected]].mean(1)*len(group)/len(ids)
            contrasts=[]
            for new,old in [('SPOOL4','NATIVE'),('G4','NATIVE'),('G4','SPOOL4')]+([('ACTION_G4','G4'),('ACTION_G4','NATIVE')] if include_direct else []):
                i,j=conditions.index(new),conditions.index(old);delta=bootstrap[:,i]-bootstrap[:,j]
                contrasts.append({'new':new,'reference':old,'difference_pp':float(100*(means[i]-means[j])),
                    'conditional_pair_cluster_ci95_pp':(100*np.quantile(delta,[.025,.975])).tolist(),
                    'seed_differences_pp':{str(seed):float(100*np.mean(values[seed,ids,i]-values[seed,ids,j])) for seed in protocol['seeds']},
                    'rescued_seed_pair_cases':int(np.sum((values[:,ids,i]==1)&(values[:,ids,j]==0))),
                    'harmed_seed_pair_cases':int(np.sum((values[:,ids,i]==0)&(values[:,ids,j]==1)))})
            strata[label]={'directed_pairs':len(ids),'episodes_per_condition':3*len(ids),
                'mean_success':dict(zip(conditions,means.tolist())),
                'seed_success':{c:{str(seed):float(values[seed,ids,i].mean()) for seed in protocol['seeds']} for i,c in enumerate(conditions)},'contrasts':contrasts}
        result['executors'][method]=strata
    result['additional_direct_condition']=include_direct
    write(root/('analysis/paired_statistics_C_bank_with_action.json' if include_direct else 'analysis/paired_statistics_C_bank_confirmation.json'),result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['bank-audit','action-audit','bank-statistics']);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--include-direct',action='store_true')
    args=parser.parse_args();result=bank_statistics(args.root,args.include_direct) if args.action=='bank-statistics' else {'bank-audit':audit_bank,'action-audit':audit_actions}[args.action](args.root)
    print({k:result[k] for k in result if k in ['passed','selected_directed_pairs','maximum_feasible_matches_independent_algorithm','students','updates','pairs']})
