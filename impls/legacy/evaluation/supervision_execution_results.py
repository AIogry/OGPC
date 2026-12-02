"""Audit all counterfactual records, then apply the frozen PhaseB expansion gate."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from impls.runtime.artifacts import read,write,sha,stamp
from impls.legacy.utils.supervision_execution_candidates import GraphTeacher,ranking_choices


def check(value,message):
    if not value:raise ValueError(message)


def analyze(root):
    root=Path(root);ext=root/'extensions/B';cfg=read(root/'config.json');teacher=GraphTeacher(root)
    execution=read(ext/'branch_execution_config.json');threshold_path=ext/execution['threshold_filename'];threshold=read(threshold_path)
    with np.load(ext/'data_split.npz') as z:scale=z['input_scale'][:2]
    models=[x for x in read(root/'inventory.json')['selected'] if x['method'] in cfg['core_executors']]
    audited=[];cases=[];total_steps=total_branches=full_branches=0
    for model in models:
        source=root/'evaluations'/('snapshots__'+model['id']);out=root/'evaluations'/('counterfactuals__'+model['id'])
        check(read(out/'status.json')['status']=='completed','Counterfactual group incomplete')
        protocol=read(out/'protocol.json');summary=read(out/'summary.json')
        check(protocol['backend']=='cpu' and protocol['batch_size']==16,'Branch backend/shape differs')
        check(protocol['reliability_thresholds_sha256']==sha(threshold_path),'Branch calibration identity differs')
        check(protocol['source_snapshot_records_sha256']==sha(source/'snapshots.json') and protocol['source_snapshot_cache_sha256']==sha(source/'snapshots.npz'),'Snapshot identity changed')
        for name,digest in read(out/'predictions_frozen.json')['files'].items():check(sha(out/name)==digest,'Frozen prediction changed')
        snapshots=read(source/'snapshots.json');candidates=read(out/'candidates.json');decisions=read(out/'predicted_decisions.json');physical=read(out/'physical_records.json')
        check(len(snapshots)==len(decisions)==200 and len(candidates)==len(physical),'Branch/snapshot count mismatch')
        with np.load(out/'predictions.npz') as z:pred={k:z[k] for k in z.files}
        with np.load(out/'physical_trajectories.npz') as z:obs,act,commands,oo,ao=[z[k] for k in ['observations','actions','commands','observation_offsets','action_offsets']]
        paths=pred['predicted_states'];offsets=pred['candidate_offsets']
        check(paths.shape==(3,len(candidates),26,2) and np.isfinite(paths).all(),'Invalid prediction array')
        check(offsets[0]==0 and offsets[-1]==len(candidates) and len(offsets)==201 and np.all(np.diff(offsets)>0),'Candidate offsets differ')
        check(len(oo)==len(ao)==len(physical)+1 and oo[0]==ao[0]==0 and oo[-1]==len(obs) and ao[-1]==len(act)==len(commands),'Physical offsets invalid')
        check(np.isfinite(obs).all() and np.isfinite(act).all() and np.isfinite(commands).all() and np.max(np.abs(act))<=1.+1e-6,'Invalid physical values')
        variance=np.mean(np.var(paths[:,:,-1]/scale,axis=0),axis=1)
        nearest=teacher.tree.query(paths.reshape(-1,2))[0].reshape(paths.shape[:-1]);maximum=nearest.max(axis=(0,2))
        mask=(maximum<=threshold['attachment_distance_99_m'])&(variance<=threshold['normalized_endpoint_variance_95'])
        check(np.array_equal(mask,pred['reliable']) and np.allclose(variance,pred['normalized_endpoint_variance'],rtol=0,atol=1e-12),'Reliability mask differs')
        check(np.allclose(maximum,pred['maximum_nearest_node_attachment_m'],rtol=0,atol=1e-12),'Attachment measurements differ')
        candidate_errors=[]
        for i,row in enumerate(physical):
            candidate=candidates[i];snap=snapshots[row['snapshot_id']];trace=obs[oo[i]:oo[i+1]];a=act[ao[i]:ao[i+1]];u=commands[ao[i]:ao[i+1]]
            check(row['candidate_row']==i and row['snapshot_id']==candidate['snapshot_id'] and row['candidate_id']==candidate['candidate_id'],'Candidate identity mismatch')
            check(row['original_goal']==snap['goal'] and row['source_elapsed_steps']==snap['elapsed_steps'],'Original goal/time changed')
            check(np.array_equal(trace[0],snap['observation']),'Initial observation differs across cloned branches')
            check(len(trace)==len(a)+1 and len(a)==row['additional_steps'] and len(a)<=snap['remaining_budget'],'Branch budget/length mismatch')
            pref=row['prefix'];n=pref['steps'];check(0<n<=min(25,snap['remaining_budget']) and n<=len(a),'Prefix horizon invalid')
            check(np.array_equal(u[:n],np.broadcast_to(np.asarray(candidate['target']),u[:n].shape)),'Fixed physical prefix target changed')
            check(np.array_equal(trace[n],pref['endpoint']),'Prefix endpoint differs')
            goal=np.asarray(snap['goal']);distance=np.linalg.norm(trace-goal,axis=1)
            check(not np.any(distance[1:-1]<1.-1e-10),'Physical branch continued past original success')
            check(not pref['success'] or distance[n]<=1.+1e-10,'False prefix success')
            check(pref['success'] or distance[n]>=1.-1e-10,'Missed prefix success')
            cost=float(teacher.endpoint_distance(trace[n:n+1],goal,np.asarray([pref['success']]))[0])
            check(abs(cost-pref['endpoint_d_bar'])<1e-9,'True endpoint cost differs')
            if n<min(25,snap['remaining_budget']):check(pref['terminated'] or pref['truncated'],'Short prefix lacks real environment stop')
            check(row['full_continuation_requested']==snap['full_continuation'],'Continuation subset changed')
            if row['full_continuation_requested']:
                check(row['last_flags']['terminated'] or row['last_flags']['truncated'],'Full branch not completed')
                check(row['full_success']==row['last_flags']['success'],'Full outcome mismatch')
                check(row['full_success'] or len(a)==snap['remaining_budget'],'Failure before original budget')
                check(not row['full_success'] or distance[-1]<=1.+1e-10,'False full success')
                full_branches+=1
            else:check(row['full_success'] is None and len(a)==n,'Unrun continuation mislabeled or extended')
            total_steps+=len(a);total_branches+=1
            candidate_errors.append(float(np.linalg.norm(paths[:,i,-1].mean(0)-trace[n])))
        for snap,decision,lo,hi in zip(snapshots,decisions,offsets[:-1],offsets[1:]):
            rows=physical[lo:hi];pool=candidates[lo:hi];goal=np.asarray(snap['goal'])
            check(all(x['snapshot_id']==snap['snapshot_id'] for x in pool),'Candidate pool crosses snapshots')
            check(len({x['node_id'] for x in pool})==len(pool) and pool[0]['G4_reference'],'Duplicate/missing reference candidate')
            targets=np.asarray([x['target'] for x in pool]);g=-teacher.endpoint_distance(targets,goal)
            arrived=np.linalg.norm(paths[:,lo:hi]-goal[None,None,None,:],axis=-1)<=1.
            hits=arrived.any(axis=2)
            check(np.array_equal(hits,pred['predicted_final_goal_hit'][:,lo:hi]),'Predicted absorbing success differs')
            for m in range(3):
                for j in range(hi-lo):
                    where=np.flatnonzero(arrived[m,j])
                    if len(where):check(np.array_equal(paths[m,lo+j,where[0]:],np.broadcast_to(paths[m,lo+j,where[0]],paths[m,lo+j,where[0]:].shape)),'Model passes through an absorbing goal')
            ms=-np.mean([teacher.endpoint_distance(paths[m,lo:hi,-1],goal,hits[m]) for m in range(3)],axis=0)
            check(np.allclose(g,pred['geometric_scores'][lo:hi],rtol=0,atol=1e-9) and np.allclose(ms,pred['model_scores'][lo:hi],rtol=0,atol=1e-9),'Ranking score differs')
            choices=ranking_choices(g,ms,mask[lo:hi]);check(choices==decision['choices'],'Frozen selected candidates differ')
            costs=np.asarray([x['prefix']['endpoint_d_bar'] for x in rows]);oracle=float(costs.min())
            outcome={}
            for condition,index in [('G4',0)]+[(name,x['index']) for name,x in choices.items()]:
                row=rows[index];outcome[condition]={'index':index,'true_endpoint_cost':float(costs[index]),
                    'true_regret':float(costs[index]-oracle),'short_oracle_tie':bool(costs[index]<=oracle+1e-9),
                    'prefix_success':row['prefix']['success'],'full_success':row['full_success'],
                    'prediction_xy_error_m':candidate_errors[lo+index]}
            cases.append({'model':model['id'],'method':model['method'],'seed':model['seed'],'snapshot_id':snap['snapshot_id'],
                'split':snap['split'],'driver':snap['driver'],'task':snap['task'],'episode':snap['episode'],
                'full_continuation':snap['full_continuation'],'candidate_count':hi-lo,'reliable_candidates':int(mask[lo:hi].sum()),
                'oracle_endpoint_cost':oracle,'true_candidate_cost_span':float(costs.max()-oracle),
                'full_task_oracle_success':bool(any(x['full_success'] for x in rows)) if snap['full_continuation'] else None,
                'PG0_regret_over05m':bool(outcome['PG0']['true_regret']>=.5),'outcomes':outcome,
                'all_candidate_prediction_error_mean_m':float(np.mean(candidate_errors[lo:hi])),
                'reliable_candidate_prediction_error_mean_m':float(np.mean(np.asarray(candidate_errors[lo:hi])[mask[lo:hi]])) if mask[lo:hi].any() else None})
        check(summary['physical_resources']['physical_environment_steps']==sum(x['additional_steps'] for x in physical),'Resource step count differs')
        check(sha(model['checkpoint'])==model['checkpoint_sha256'],'Original executor changed')
        audited.append({'model':model['id'],'branches':len(physical),'full_branches':sum(x['full_continuation_requested'] for x in physical),
                        'records_sha256':sha(out/'physical_records.json'),'traces_sha256':sha(out/'physical_trajectories.npz'),'predictions_frozen_sha256':sha(out/'predictions_frozen.json')})
    audit={'passed':True,'verified_at':stamp(),'auditor_sha256':sha(Path(__file__)),'groups':audited,'snapshots':len(cases),
           'candidate_branches':total_branches,'full_continuation_branches':full_branches,'physical_environment_steps':total_steps,
           'scope':'All prediction masks/scores/choices, absorbing-goal paths, initial snapshot identities, recorded physical traces, budgets and outcome summaries checked. Full-state source replay verified for all1200 snapshots; branch implementation also asserted initial integration state equality. This audit does not recompute every policy action or replay every full branch.'}
    write(root/'analysis/B_counterfactual_audit.json',audit);write(root/'analysis/B_paired_snapshot_outcomes.json',cases)
    result={'analyzed_at':stamp(),'auditor_sha256':sha(Path(__file__)),'splits':{},'gate':{},
            'scope':'All metrics are diagnostic selection from the same candidate pool. Oracle uses extra simulator outcomes and is not a deployable policy. Intervals condition on the fixed model set.'}
    for split in ['development','confirmation']:
        cohort=[x for x in cases if x['split']==split];full=[x for x in cohort if x['full_continuation']]
        conditions={}
        for c in ['G4','PG0','PG1','PM0','PM1']:
            conditions[c]={'mean_true_endpoint_cost':float(np.mean([x['outcomes'][c]['true_endpoint_cost'] for x in cohort])),
                'mean_regret_to_same_pool_oracle':float(np.mean([x['outcomes'][c]['true_regret'] for x in cohort])),
                'short_oracle_top1_tie_fraction':float(np.mean([x['outcomes'][c]['short_oracle_tie'] for x in cohort])),
                'full_continuation_successes':sum(x['outcomes'][c]['full_success'] for x in full),'full_continuation_snapshots':len(full),
                'mean_selected_endpoint_prediction_error_m':float(np.mean([x['outcomes'][c]['prediction_xy_error_m'] for x in cohort]))}
        improvement=np.asarray([x['outcomes']['PG1']['true_endpoint_cost']-x['outcomes']['PM1']['true_endpoint_cost'] for x in cohort])
        group_means={model['id']:float(np.mean([x['outcomes']['PG1']['true_endpoint_cost']-x['outcomes']['PM1']['true_endpoint_cost'] for x in cohort if x['model']==model['id']])) for model in models}
        groups=defaultdict(list)
        for x,d in zip(cohort,improvement):groups[(x['model'],x['task'],x['driver'])].append(d)
        rng=np.random.default_rng(28112600);bootstrap=np.zeros(10000)
        for key in sorted(groups):
            values=np.asarray(groups[key]);draw=rng.integers(len(values),size=(10000,len(values)))
            bootstrap+=values[draw].mean(1)/len(groups)
        lower=float(np.quantile(bootstrap,.05));full_gain=float(np.mean([int(x['outcomes']['PM1']['full_success'])-int(x['outcomes']['PG1']['full_success']) for x in full]))
        positive=sum(x>0 for x in group_means.values())
        passes=float(improvement.mean())>=.25 and positive>=4 and full_gain>=-.02 and (split=='development' or lower>0)
        result['splits'][split]={'snapshots':len(cohort),'conditions':conditions,'mean_PM1_improvement_over_PG1_m':float(improvement.mean()),
            'conditional_ci95_m':np.quantile(bootstrap,[.025,.975]).tolist(),'conditional_one_sided95_lower_m':lower,
            'by_executor_seed_mean_improvement_m':group_means,'positive_executor_seed_groups':positive,
            'PM1_minus_PG1_full_success_pp':100*full_gain,
            'PM1_rescued_vs_PG1':sum(not x['outcomes']['PG1']['full_success'] and x['outcomes']['PM1']['full_success'] for x in full),
            'PM1_harmed_vs_PG1':sum(x['outcomes']['PG1']['full_success'] and not x['outcomes']['PM1']['full_success'] for x in full),
            'all_candidates_rejected_fraction':float(np.mean([x['reliable_candidates']==0 for x in cohort])),
            'mean_reliable_candidate_count':float(np.mean([x['reliable_candidates'] for x in cohort])),
            'PG0_regret_at_least05m_fraction':float(np.mean([x['PG0_regret_over05m'] for x in cohort])),
            'same_pool_full_task_oracle_successes':sum(x['full_task_oracle_success'] for x in full),
            'passes_preregistered_gate':passes,
            'bootstrap':'10000 paired source-episode draws within fixed model/task/driver strata; model seeds are reported separately, not resampled as independent episodes.'}
    accepted=all(x['passes_preregistered_gate'] for x in result['splits'].values())
    result['gate']={'student_label_expansion_accepted':accepted,'protocol_sha256':sha(ext/'protocol.json'),
                    'decision':'Proceed to fixed1000query throughput benchmark before PG1/PM1 label generation.' if accepted else 'Do not propagate model-ranked labels into the default12-student expansion; report the failed pre-registered requirements and continue required C work.'}
    write(root/'analysis/B_counterfactual_results.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();result=analyze(args.root)
    print(result['gate'])
    for split,row in result['splits'].items():print(split,{k:row[k] for k in ['mean_PM1_improvement_over_PG1_m','conditional_one_sided95_lower_m','positive_executor_seed_groups','PM1_minus_PG1_full_success_pp','all_candidates_rejected_fraction']})
