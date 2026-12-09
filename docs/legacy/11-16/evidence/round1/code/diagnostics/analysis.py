"""Aggregate only completed, paired diagnostics with explicit denominators."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .common import read,write,stamp,sha256

PHASES={'screen':33,'native_cpu':33,'goal_alias_cpu':18,'oracle_route_cpu':33,
        'point_field':6,'point_counterfactual_cpu':6,'action_gain2_cpu':6,
        'local_witness_cpu':33,'oracle_near_cpu':15,'point_counterfactual_long_cpu':6,
        'oracle_matched_scale_cpu':15,'local_scale_cpu':15,'goal_alias_scores':18}


def aggregate(root):
    root=Path(root);inventory=read(root/'inventory.json');models={r['id']:r for r in inventory['selected']}
    phase_data={};inputs={}
    for phase,expected in PHASES.items():
        values={}
        for p in (root/phase).glob('*/summary.json'):
            if read(p.parent/'status.json')['status']!='completed':raise ValueError(f'Incomplete output {p}')
            d=read(p);values[d['job']]=d;inputs[str(p.relative_to(root))]=sha256(p)
        if len(values)!=expected:raise ValueError(f'{phase}: {len(values)} completed, expected {expected}')
        phase_data[phase]=values
    native=phase_data['native_cpu']
    for d in native.values():
        if not d['episode_reproduction']['all_success_and_lengths_exact']:
            raise ValueError('Native CPU reproduction differs from source episode records.')
    paired=[]
    for phase in ('goal_alias_cpu','oracle_route_cpu','action_gain2_cpu','oracle_near_cpu','oracle_matched_scale_cpu'):
        for job,summary in phase_data[phase].items():
            a=read(root/'native_cpu'/job/'records.json');b=read(root/phase/job/'records.json')
            if len(a)!=len(b) or len(a)!=250:raise ValueError('Paired episode coverage differs.')
            wins=losses=0;both_success_deltas=[]
            for x,y in zip(a,b):
                for key in ('task','episode','env_seed','actor_seed'):
                    if x[key]!=y[key]:raise ValueError('Paired random stream differs.')
                for key in ('initial_state','goal'):
                    if not np.array_equal(x[key],y[key]):raise ValueError(f'Paired {key} differs.')
                wins+=int(not x['success'] and y['success']);losses+=int(x['success'] and not y['success'])
                if x['success'] and y['success']:both_success_deltas.append(y['steps']-x['steps'])
            row={'job':job,'method':models[job]['method'],'env':models[job]['env'],'seed':models[job]['seed'],
                 'phase':phase,'n':len(a),'native_success_rate':native[job]['success_rate'],
                 'intervention_success_rate':summary['success_rate'],'rescued':wins,'harmed':losses,
                 'delta_pp':100*(wins-losses)/len(a),
                 'mean_step_change_common_successes':float(np.mean(both_success_deltas)) if both_success_deltas else None}
            paired.append(row)
    groups=defaultdict(dict)
    for job,summary in native.items():
        record=models[job];key=record['env']+'::'+record['method']
        groups[key].setdefault('native',[]).append({'seed':record['seed'],'success':summary['success_rate'],
          'never_left_start_cell_fraction':summary['never_left_start_cell_fraction'],
          'mean_cell_returns':summary['metrics']['immediate_returns']['mean']})
    for row in paired:
        key=row['env']+'::'+row['method'];groups[key].setdefault(row['phase'],[]).append(row)
    fields=defaultdict(list)
    for job,d in phase_data['screen'].items():
        record=models[job];key=record['env']+'::'+record['method']
        fields[key].append({'seed':record['seed'],'geometry_ranking':d['geometric_ranking']['correct_fraction'],
           'goal_nuisance_action_l2':d['goal_nuisance']['action_l2_difference']['mean'],
           'self_value_mean':d['value_self']['mean'],'hard_invariants':d.get('quasimetric_hard_invariants'),
           'replay':d['replay'],'mapped_vs_scalar_action_error':d['action_validity']['batched_vs_single_max_error']})
    local=defaultdict(list)
    for job,d in phase_data['local_witness_cpu'].items():
        if not d['witnesses_all_verified']:raise ValueError('Unverified local reachability.')
        record=models[job];key=record['env']+'::'+record['method']
        local[key].append({'seed':record['seed'],'n':d['count_by_horizon'],'outcomes':d['by_variant_horizon']})
    counter={}
    for phase in ('point_counterfactual_cpu','point_counterfactual_long_cpu'):
        methods={}
        for method in ('qrl','mqe'):
            summaries=[d for job,d in phase_data[phase].items() if models[job]['method']==method]
            rows=[];audits=[]
            for d in summaries:
                if not d['native_reproduction_all']:raise ValueError('Counterfactual factual control differs.')
                folder=root/phase/d['job']/'interventions'
                rows.extend(read(folder/'records.json'));audits.extend(read(folder/'action_audits.json'))
            conditions=sorted({r['condition'] for r in rows});by={}
            for c in conditions:
                subset=[r for r in rows if r['condition']==c]
                by[c]={'selected_failures':sum(not r['native_success'] for r in subset),
                       'rescued':sum(not r['native_success'] and r['success'] for r in subset),
                       'selected_successes':sum(r['native_success'] for r in subset),
                       'harmed':sum(r['native_success'] and not r['success'] for r in subset)}
            methods[method]={'cases':len(audits),'conditions':by,
                 'exact_non_goal_fixed_points':sum(x['native_non_goal_fixed_point_exact'] for x in audits if not x['native_success']),
                 'selected_failure_model_q_gaps':[x['model_best_gain_over_native'] for x in audits if not x['native_success']],
                 'selected_failure_one_step_ranking':[x['model_vs_true_next_value_ordering'] for x in audits if not x['native_success']]}
        counter[phase]=methods
    hyperparameters={}
    for job,record in models.items():
        c=read(Path(record['artifacts'])/'flags.json')['agent']
        key=record['env']+'::'+record['method']
        hyperparameters[key]={k:c[k] for k in ('subgoal_steps','num_subgoals','discount','high_discount','low_discount','alpha','rep_dim','feature_dim','batch_size') if k in c}
    result={'created_at':stamp(),'model_count':len(models),'training_seeds':[0,1,2],
        'official_cpu_episode_reproductions':sum(x['episodes'] for x in native.values()),
        'all_native_episode_success_and_lengths_exact':True,
        'benchmark_format_rollouts':sum(sum(d['episodes'] for d in phase_data[p].values())
            for p in ('native_cpu','goal_alias_cpu','oracle_route_cpu','action_gain2_cpu','oracle_near_cpu','oracle_matched_scale_cpu')),
        'phases':{p:len(v) for p,v in phase_data.items()},'groups':dict(groups),'paired':paired,
        'screen':dict(fields),'local_witness':dict(local),'counterfactuals':counter,
        'point_field':phase_data['point_field'],'local_scale':phase_data['local_scale_cpu'],
        'goal_alias_scores':phase_data['goal_alias_scores'],
        'hyperparameters':hyperparameters,'source_summaries':inputs,
        'scope_notes':['All native comparisons use final1M checkpoint, not late-checkpoint averages.',
            'Three trained seeds per method/environment; episode counts are not independent training seeds.',
            'Oracle interventions are privileged diagnostics, not new baseline scores.',
            'BFS rankings are geometric proxies, not true dynamic returns.',
            'Local-scale reference controller certifies reachability; it can slide along obstacles and does not certify an optimal straight path.',
            'local_scale legacy wrong_initial_direction means negative radial action projection, not a proven suboptimal first action.',
            'Initial GPU closed-loop outputs are backend controls only; see protocol_correction.json.']}
    write(root/'analysis/aggregate.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);args=p.parse_args()
    a=aggregate(args.campaign);print(a['model_count'],a['benchmark_format_rollouts'])
