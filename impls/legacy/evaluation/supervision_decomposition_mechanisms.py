"""Descriptive mechanism checks requested by the supervision-decomposition design."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from impls.runtime.artifacts import read,write,sha,stamp,policy_for
from impls.legacy.evaluation.supervision_execution_snapshots import original_environment


def regions(root):
    root=Path(root);cfg=read(root/'config.json')
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    labels={'T25':q['trajectory'],'GLEGACY':q['route']}
    for c in ['TA4','W4','LE4','S4','G4']:
        with np.load(root/'labels'/c/'labels.npz') as z:labels[c]=z['label_state']
    with np.load(root/'labels/LE4/loop_events.npz') as z:deletion=z['node_deletion_fraction']
    with np.load(root/'labels/G4/labels.npz') as z:support=z['min_edge_count'];edges=z['path_edges']
    env=original_environment(root)
    from diagnostics.geometry import MazeGraph
    geometry=MazeGraph(env);env.close()
    degree=np.zeros(geometry.maze.size,int)
    for cell,neighbors in geometry.adjacency.items():degree[cell[0]*geometry.maze.shape[1]+cell[1]]=len(neighbors)
    def cells(positions):
        xy=np.floor((np.asarray(positions)+geometry.offset+.5*geometry.unit)/geometry.unit).astype(int)
        inside=(xy[:,0]>=0)&(xy[:,0]<geometry.maze.shape[1])&(xy[:,1]>=0)&(xy[:,1]<geometry.maze.shape[0])
        packed=np.clip(xy[:,1],0,geometry.maze.shape[0]-1)*geometry.maze.shape[1]+np.clip(xy[:,0],0,geometry.maze.shape[1]-1)
        return packed,inside
    packed,inside=cells(q['states']);junction=inside&(degree[packed]>=3)
    distance=np.linalg.norm(q['states']-q['goals'],axis=1);low=np.linalg.norm(labels['W4']-q['states'],axis=1)<=1.
    masks={'all':np.ones(len(distance),bool),'current_to_final_goal_at_most1m':distance<=1.,'current_to_final_goal_over1m':distance>1.,
           'W4_displacement_at_most1m':low,'W4_displacement_over1m':~low,'loop_deleted_fraction_at_least_half':deletion>=.5,
           'loop_deleted_fraction_below_half':deletion<.5,'map_junction_degree_at_least3':junction,
           'map_degree_below3':~junction,'G4_weakest_edge_support1or2':(edges>0)&(support<=2),
           'G4_weakest_edge_support_over2':(edges>0)&(support>2)}
    fits={}
    for c in ['TA4','W4','LE4','S4','G4']:
        values=[]
        for seed in range(3):
            with np.load(root/'jobs'/f'train__{c}__s{seed}'/'fit_error_30000.npz') as z:values.append(z['xy_error'])
        fits[c]=np.mean(values,axis=0)
    comparisons=[]
    for new,old in [('TA4','T25'),('W4','TA4'),('LE4','W4'),('S4','LE4'),('G4','S4')]:
        change=np.linalg.norm(labels[new]-labels[old],axis=1);a=labels[new]-q['states'];b=labels[old]-q['states']
        moving=(np.linalg.norm(a,axis=1)>1)&(np.linalg.norm(b,axis=1)>1);reverse=np.sum(a*b,axis=1)<0
        for name,mask in masks.items():
            active=mask&moving
            comparisons.append({'new':new,'reference':old,'stratum':name,'queries':int(mask.sum()),
                'mean_label_change_m':float(change[mask].mean()) if mask.any() else None,
                'both_moving_queries':int(active.sum()),'direction_over90_fraction':float(reverse[active].mean()) if active.any() else None,
                'mean_own_label_fit_error_m':{c:float(fits[c][mask].mean()) for c in [new,old] if c in fits} if mask.any() else {}})
    # Coarse joint query groups give an explicit coverage denominator; do not
    # assign nearby training-label errors to arbitrarily distant rollout states.
    quantized=np.floor(np.c_[q['states'][:500000],q['goals'][:500000]]).astype(np.int64)
    lower=quantized.min(0);span=quantized.max(0)-lower+1
    def keys(bins):
        value=np.zeros(len(bins),np.int64)
        for i in range(4):value=value*span[i]+bins[:,i]-lower[i]
        return value
    unique,inverse,count=np.unique(keys(quantized),return_inverse=True,return_counts=True)
    changes=np.linalg.norm(labels['G4'][:500000]-labels['S4'][:500000],axis=1)
    mean_change=np.bincount(inverse,weights=changes)/count;mean_fit=np.bincount(inverse,weights=fits['G4'][:500000])/count
    eligible=count>=3;cut=float(np.quantile(mean_change[eligible],.75))
    summaries=defaultdict(list)
    jobs=[j for j in read(root/'jobs.json') if j['kind']=='eval' and j['split']=='confirmation']
    for job in jobs:
        out=root/job['output'];records=read(out/'records.json')
        with np.load(out/'trajectories.npz') as z:observations=z['observations'];oo=z['observation_offsets'];ao=z['action_offsets']
        with np.load(out/'commands.npz') as z:commands=z['commands']
        for i,row in enumerate(records):
            trace=observations[oo[i]:oo[i+1]];cmd=commands[ao[i]:ao[i+1]];ix=np.unique(np.r_[np.arange(0,len(cmd),25),len(cmd)-1])
            state=trace[ix];goal=np.broadcast_to(row['goal'],state.shape)
            bins=np.floor(np.c_[state,goal]).astype(np.int64);valid=np.all((bins>=lower)&(bins<lower+span),axis=1)
            query=keys(bins);at=np.searchsorted(unique,query);safe=np.minimum(at,len(unique)-1)
            matched=valid&(at<len(unique))&(unique[safe]==query)&(count[safe]>=3)
            cp,ci=cells(cmd[ix]);sp,si=cells(state);wall=(~ci)|(geometry.maze.ravel()[cp]!=0)
            transitions=np.linalg.norm(np.diff(cmd,axis=0),axis=1)
            sample={'episode_samples':len(ix),'matched_joint_groups':int(matched.sum()),
                'fraction_samples_with_training_group':float(matched.mean()),'fraction_commands_in_wall_or_outside':float(wall.mean()),
                'fraction_samples_at_junction':float((si&(degree[sp]>=3)).mean()),
                'large_command_changes_per100steps':float(100*np.sum(transitions>2)/max(1,len(cmd))),
                'repeated_cell_visits':max(0,row['cell_transitions']+1-row['distinct_cells']),
                'nearby_G4_fit_error_m':float(mean_fit[safe[matched]].mean()) if matched.any() else None,
                'fraction_matched_samples_in_high_label_change_groups':float((mean_change[safe[matched]]>=cut).mean()) if matched.any() else None}
            summaries[(job['model'].split('__')[0],job['condition'],bool(row['success']))].append(sample)
    online=[]
    for (method,condition,success),rows in summaries.items():
        metrics={}
        for key in rows[0]:
            values=[r[key] for r in rows if r[key] is not None]
            metrics[key]={'episodes_with_value':len(values),'mean_across_episodes':float(np.mean(values)) if values else None}
        online.append({'method':method,'condition':condition,'success':success,'episodes':len(rows),'metrics':metrics})
    result={'analyzed_at':stamp(),'source_sha256':sha(Path(__file__)),'label_comparisons_by_region':comparisons,
        'rollout_associations':online,'joint_group_definition':'1m quantization of(sx,sy,gx,gy),at least3 training queries; no nearest-neighbor extrapolation outside a matching bucket.',
        'high_label_change_threshold_m':cut,'eligible_training_groups':int(eligible.sum()),'covered_training_queries':int(count[eligible].sum()),
        'scope':'Exploratory descriptive strata, not causal isolation. Static fits are to each method own labels. Online samples every25steps plus the last pre-action state; metrics average per episode to avoid weighting longer failures more. Map is used only for posthoc junction/wall labels; occupied-cell commands are not a complete dynamic-legality test.'}
    write(root/'analysis/label_and_rollout_regions.json',result);return result


def action_fidelity(root):
    from impls.legacy.networks.baseline_planner import PlannerController
    from impls.legacy.utils.supervision_action_distillation import DirectActor
    root=Path(root);cfg=read(root/'config.json');rows=[]
    with np.load(root/'inputs/queries.npz') as z:states=z['states'][500000:];goals=z['goals'][500000:]
    with np.load(root/'labels/G4/labels.npz') as z:teacher_goals=z['label_state'][500000:]
    active=np.linalg.norm(states-goals,axis=1)>1.
    for record in read(root/'inventory.json')['selected']:
        if record['method'] not in cfg['core_executors']:continue
        model=record['id'];p=policy_for(root,model,platform='cpu');jax=p.jax
        meta=read(root/'labels'/('ACTION_G4__'+model)/'metadata.json')
        with np.load(root/'labels'/('ACTION_G4__'+model)/'actions.npz') as z:teacher=z['actions'][500000:]
        planner=PlannerController(p,root,root/'jobs'/f'train__G4__s{record["seed"]}'/'checkpoint_30000.pkl')
        direct=DirectActor(p,root/'jobs'/('action__'+model)/'checkpoint_30000.pkl')
        key=jax.random.PRNGKey(meta['teacher_key_seed']);key_for=jax.jit(jax.vmap(lambda i:jax.random.fold_in(key,i)))
        outer=[];student=[];proposals=[]
        for at in range(0,len(states),16):
            keys=np.asarray(key_for(np.arange(500000+at,500000+at+16,dtype=np.uint32)))
            s,g=states[at:at+16],goals[at:at+16]
            outer.append(planner.actions(s,g,keys));student.append(direct.actions(s,g,keys))
            original=planner.original;planner.original=lambda s,u,k:u
            proposals.append(planner.actions(s,g,keys));planner.original=original
        outer=np.concatenate(outer);student=np.concatenate(student);proposals=np.concatenate(proposals)
        old_error=np.linalg.norm(outer-teacher,axis=1);new_error=np.linalg.norm(student-teacher,axis=1);goal_error=np.linalg.norm(proposals-teacher_goals,axis=1)
        for name,mask in [('all_validation',np.ones(len(active),bool)),('active_goal_over1m',active)]:
            rows.append({'model':model,'stratum':name,'queries':int(mask.sum()),
                'outer_G4_action_error_l2':float(old_error[mask].mean()),'direct_action_error_l2':float(new_error[mask].mean()),
                'outer_goal_error_m':float(goal_error[mask].mean()),
                'direct_better_action_fraction':float((new_error[mask]<old_error[mask]).mean())})
        p.env.close()
    result={'analyzed_at':stamp(),'source_sha256':sha(Path(__file__)),'rows':rows,
        'scope':'All20k original held-out queries per core executor/seed, common teacher actions pi(s,exactG4goal),same keys. Compares action-unit fidelity, avoiding comparison of meter-valued goal error with action error. Does not establish a unique causal explanation for rollout differences.'}
    write(root/'analysis/C_action_teacher_fidelity.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['regions','action-fidelity']);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();result=regions(args.root) if args.action=='regions' else action_fidelity(args.root)
    print({'completed':args.action,'rows':len(result.get('rows',result.get('rollout_associations',[])))})
