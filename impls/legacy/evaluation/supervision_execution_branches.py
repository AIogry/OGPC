"""Frozen-candidate predicted and true executor consequences from exact snapshots."""
import argparse
from pathlib import Path
import os
import time
import numpy as np

from impls.runtime.artifacts import read,write,sha,stamp,policy_for
from impls.legacy.utils.supervision_execution_candidates import GraphTeacher,ranking_choices
from impls.legacy.evaluation.supervision_execution_model import load_members
from impls.legacy.evaluation.supervision_execution_snapshots import restore,capture
from impls.legacy.evaluation.supervision_decomposition_rollouts import planner_path


def cpu_model_parity(parameters,predict,data):
    root,ext,cfg,p,split,obs,actions,terminals=data
    ids=np.arange(0,10000,40);windows=split['calibration_window_starts'][ids]
    calibration=read(ext/'branch_execution_config.json')['calibration_directory']
    with np.load(ext/calibration/'calibration_predictions.npz') as z:reference=z['predicted_observations'][:,ids]
    chunks=[]
    for begin in range(0,len(windows),16):
        ix=windows[begin:begin+16];n=len(ix)
        if n<16:ix=np.pad(ix,(0,16-n),mode='edge')
        states=np.broadcast_to(obs[ix],(3,16,2)).copy();history=[states.copy()]
        for t in range(25):
            states=np.stack([np.asarray(predict(parameters[m],states[m],actions[ix+t])) for m in range(3)])
            history.append(states.copy())
        chunks.append(np.stack(history,axis=2)[:,:n])
    actual=np.concatenate(chunks,axis=1);error=np.linalg.norm(actual-reference,axis=-1)
    if not np.isfinite(error).all() or error.max()>1e-3:raise ValueError('CPU model rollout materially differs from its registered calibration implementation')
    return {'windows':len(windows),'maximum_position_difference_m':float(error.max()),'mean_position_difference_m':float(error.mean()),
            'tolerance_m':1e-3,'scope':'Same250 calibration windows,3 members,25 recorded actions; CPU16-row inference versus saved matching CPU16-row calibration. No physical branch outcomes used.'}


def predict_candidates(policy,root,snapshots,parameters,predict,teacher):
    jax=policy.jax;ext=Path(root)/'extensions/B'
    threshold=read(ext/read(ext/'branch_execution_config.json')['threshold_filename'])
    rows=[];offsets=[0];references=[]
    for snap in snapshots:
        candidates,ref=teacher.candidates(snap['observation'],snap['goal']);references.append(ref)
        for candidate in candidates:rows.append({'snapshot_id':snap['snapshot_id'],**candidate})
        offsets.append(len(rows))
    all_paths=[];all_hit=[];model_calls=policy_calls=0
    split=jax.jit(jax.vmap(jax.random.split))
    for begin in range(0,len(rows),16):
        batch=rows[begin:begin+16];n=len(batch);batch=batch+[batch[-1]]*(16-n)
        source=[snapshots[x['snapshot_id']] for x in batch]
        initial=np.asarray([s['observation'] for s in source],np.float32)
        states=np.broadcast_to(initial,(3,16,2)).copy();goals=np.asarray([s['goal'] for s in source])
        targets=np.asarray([x['target'] for x in batch],np.float32);keys=np.asarray([s['actor_carry_key'] for s in source],np.uint32)
        duration=np.asarray([min(25,s['remaining_budget']) for s in source]);hit=np.linalg.norm(states-goals[None],axis=-1)<=1.
        history=[states.copy()]
        for t in range(25):
            pairs=np.asarray(split(keys));keys,action_keys=pairs[:,0],pairs[:,1]
            actions=policy.actions(states.reshape(-1,2),np.tile(targets,(3,1)),np.tile(action_keys,(3,1))).reshape(3,16,2)
            if not np.isfinite(actions).all():raise FloatingPointError('Nonfinite model-closed-loop executor action')
            proposed=np.stack([np.asarray(predict(parameters[m],states[m],actions[m])) for m in range(3)])
            active=(~hit)&(t<duration[None]);states=np.where(active[:,:,None],proposed,states)
            if not np.isfinite(states).all():raise FloatingPointError('Nonfinite model-closed-loop state')
            hit|=np.linalg.norm(states-goals[None],axis=-1)<=1.;history.append(states.copy())
            model_calls+=48;policy_calls+=48
        all_paths.append(np.stack(history,axis=2)[:,:n]);all_hit.append(hit[:,:n])
    paths=np.concatenate(all_paths,axis=1);hits=np.concatenate(all_hit,axis=1)
    with np.load(Path(root)/'extensions/B/data_split.npz') as z:scale=z['input_scale'][:2]
    disagreement=np.mean(np.var(paths[:,:,-1]/scale,axis=0),axis=1)
    nearest=teacher.tree.query(paths.reshape(-1,2))[0].reshape(paths.shape[:-1])
    max_attachment=nearest.max(axis=(0,2))
    reliable=(max_attachment<=threshold['attachment_distance_99_m'])&(disagreement<=threshold['normalized_endpoint_variance_95'])
    geometric=np.empty(len(rows));model_score=np.empty(len(rows));decisions=[]
    for snap,lo,hi,ref in zip(snapshots,offsets[:-1],offsets[1:],references):
        targets=np.asarray([x['target'] for x in rows[lo:hi]])
        geometric[lo:hi]=-teacher.endpoint_distance(targets,snap['goal'])
        model_score[lo:hi]=-np.mean([teacher.endpoint_distance(paths[m,lo:hi,-1],snap['goal'],hits[m,lo:hi]) for m in range(3)],axis=0)
        decisions.append({'snapshot_id':snap['snapshot_id'],'split':snap['split'],'candidate_offset':[lo,hi],
            'choices':ranking_choices(geometric[lo:hi],model_score[lo:hi],reliable[lo:hi]),
            'reliable_candidates':int(reliable[lo:hi].sum()),'candidates':hi-lo,
            'reference_attachment':{k:v for k,v in ref.items() if k not in ['target','path']}})
    arrays={'predicted_states':paths,'predicted_final_goal_hit':hits,'candidate_offsets':np.asarray(offsets),
            'geometric_scores':geometric,'model_scores':model_score,'reliable':reliable,
            'maximum_nearest_node_attachment_m':max_attachment,'normalized_endpoint_variance':disagreement}
    return rows,decisions,arrays,{'model_transition_calls_including_padding_and_absorbed_rows':model_calls,
                               'executor_queries_including_padding_and_absorbed_rows':policy_calls}


def true_branches(policy,root,snapshots,integration,candidates,teacher,out):
    from impls.legacy.networks.baseline_planner import PlannerController
    jax=policy.jax;split=jax.jit(jax.vmap(jax.random.split))
    planner=PlannerController(policy,root,planner_path(root,'G4',policy.record['seed']))
    planner.original=lambda states,commands,keys:commands
    envs=[policy.make_env() for _ in range(16)]
    records=[];all_obs=[];all_actions=[];all_commands=[];oo=[0];ao=[0]
    policy_queries=0;planner_queries=0
    try:
        for begin in range(0,len(candidates),16):
            batch=candidates[begin:begin+16];n=len(batch);padded=batch+[batch[-1]]*(16-n)
            sources=[snapshots[x['snapshot_id']] for x in padded]
            states=[];goals=[];targets=[];keys=[];history=[];action_history=[];command_history=[]
            for i,(candidate,snap) in enumerate(zip(padded,sources)):
                snapshot={**snap,'integration':integration[snap['snapshot_id']]}
                restore(envs[i],snapshot,snap['env_seed'],snap['task'])
                if not np.array_equal(capture(envs[i])['integration'],snapshot['integration']):raise ValueError('Branch initial full state differs')
                state=np.asarray(envs[i].unwrapped.get_ob()).copy();states.append(state);goals.append(snap['goal']);targets.append(candidate['target']);keys.append(snap['actor_carry_key'])
                history.append([state]);action_history.append([]);command_history.append([])
            states=np.asarray(states);goals=np.asarray(goals);targets=np.asarray(targets);keys=np.asarray(keys,np.uint32)
            duration=np.asarray([min(25,s['remaining_budget']) for s in sources]);full=np.asarray([s['full_continuation'] for s in sources])
            active=np.arange(16)<n;elapsed=np.zeros(16,int);prefix=[None]*16;last_flags=[None]*16
            while active.any():
                pairs=np.asarray(split(keys));keys,action_keys=pairs[:,0],pairs[:,1]
                continuing=active & full & (elapsed>=duration)
                commands=targets.copy()
                if continuing.any():
                    g4_commands=planner.actions(states,goals,action_keys);commands[continuing]=g4_commands[continuing];planner_queries+=16
                actions=policy.actions(states,commands,action_keys);policy_queries+=16
                if not np.isfinite(actions).all():raise FloatingPointError('Nonfinite true branch action')
                for i in np.flatnonzero(active):
                    nxt,_,terminated,truncated,info=envs[i].step(actions[i]);elapsed[i]+=1;states[i]=nxt
                    history[i].append(np.asarray(nxt).copy());action_history[i].append(actions[i].copy());command_history[i].append(commands[i].copy())
                    flags={'terminated':bool(terminated),'truncated':bool(truncated),'success':bool(info['success'])};last_flags[i]=flags
                    if prefix[i] is None and (elapsed[i]>=duration[i] or terminated or truncated):
                        prefix[i]={'steps':int(elapsed[i]),'endpoint':np.asarray(nxt).copy(),**flags,
                            'endpoint_d_bar':float(teacher.endpoint_distance(np.asarray(nxt)[None],goals[i],np.asarray([bool(info['success'])]))[0]),
                            'displacement_m':float(np.linalg.norm(nxt-history[i][0]))}
                    if terminated or truncated or (elapsed[i]>=duration[i] and not full[i]):active[i]=False
            for i,candidate in enumerate(batch):
                snap=sources[i];obs=np.asarray(history[i]);actions=np.asarray(action_history[i]);commands=np.asarray(command_history[i])
                if len(actions)>snap['remaining_budget'] or prefix[i] is None:raise ValueError('Branch budget/prefix invalid')
                if snap['full_continuation'] and not (last_flags[i]['terminated'] or last_flags[i]['truncated']):raise ValueError('Full branch unfinished')
                records.append({'candidate_row':begin+i,'snapshot_id':snap['snapshot_id'],'candidate_id':candidate['candidate_id'],
                    'split':snap['split'],'source_driver':snap['driver'],'task':snap['task'],'source_episode':snap['episode'],
                    'original_goal':snap['goal'],'fixed_prefix_target':candidate['target'],'source_elapsed_steps':snap['elapsed_steps'],
                    'remaining_budget':snap['remaining_budget'],'prefix':prefix[i],
                    'full_continuation_requested':bool(full[i]),'full_success':last_flags[i]['success'] if full[i] else None,
                    'last_flags':last_flags[i],'additional_steps':len(actions),
                    'full_budget_scope':'Prefix counts against original remaining budget; all continuation policies are the same trained G4 student.'})
                all_obs.append(obs);all_actions.append(actions);all_commands.append(commands);oo.append(oo[-1]+len(obs));ao.append(ao[-1]+len(actions))
            write(out/'status.json',{'status':'running','stage':'true_counterfactual_branches','updated_at':stamp(),'pid':os.getpid(),'branches_completed':len(records),'total':len(candidates)})
    finally:
        for env in envs:env.close()
    np.savez_compressed(out/'physical_trajectories.npz',observations=np.concatenate(all_obs),actions=np.concatenate(all_actions),
                        commands=np.concatenate(all_commands),observation_offsets=np.asarray(oo),action_offsets=np.asarray(ao))
    write(out/'physical_records.json',records)
    return records,{'physical_environment_steps':sum(r['additional_steps'] for r in records),
                    'executor_queries_including_inactive_and_padded_rows':policy_queries,'G4_student_queries_including_inactive_rows':planner_queries}


def evaluate(root,model):
    root=Path(root);ext=root/'extensions/B';source=root/'evaluations'/('snapshots__'+model)
    if read(source/'status.json')['status']!='completed':raise ValueError('Source snapshot group incomplete')
    out=root/'evaluations'/('counterfactuals__'+model);out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    parameters,predict,identities,data=load_members(root)
    p=policy_for(root,model,platform='cpu');teacher=GraphTeacher(root)
    try:
        parity=cpu_model_parity(parameters,predict,data)
        snapshots=read(source/'snapshots.json')
        with np.load(source/'snapshots.npz') as z:integration=z['integration']
        protocol={'created_at':stamp(),'model':model,'source_sha256':sha(Path(__file__)),
            'candidate_source_sha256':sha(Path(__file__).parents[1]/'utils/supervision_execution_candidates.py'),
            'B_protocol_sha256':sha(ext/'protocol.json'),
            'reliability_thresholds_sha256':sha(ext/read(ext/'branch_execution_config.json')['threshold_filename']),
            'branch_execution_config_sha256':sha(ext/'branch_execution_config.json'),
            'source_snapshot_records_sha256':sha(source/'snapshots.json'),'source_snapshot_cache_sha256':sha(source/'snapshots.npz'),
            'model_identities':identities,'backend':'cpu','batch_size':16,'D_max':teacher.D_max,'CPU_model_parity':parity,
            'scope':'Predictions and choices frozen before true counterfactual branches. Both use the original complete executor, fixed physical targets, original final-goal success and remaining budget.'}
        write(out/'protocol.json',protocol)
        candidates,decisions,arrays,pred_resource=predict_candidates(p,root,snapshots,parameters,predict,teacher)
        write(out/'candidates.json',candidates);write(out/'predicted_decisions.json',decisions);np.savez_compressed(out/'predictions.npz',**arrays)
        write(out/'predictions_frozen.json',{'frozen_at':stamp(),'before_true_candidate_branches':True,
            'files':{name:sha(out/name) for name in ['protocol.json','candidates.json','predicted_decisions.json','predictions.npz']}})
        rows,physical_resource=true_branches(p,root,snapshots,integration,candidates,teacher,out)
        summary={'completed_at':stamp(),'model':model,'snapshots':len(snapshots),'candidate_branches':len(rows),
            'full_continuation_branches':sum(r['full_continuation_requested'] for r in rows),
            'predicted_reliable_candidates':int(arrays['reliable'].sum()),
            'wall_seconds':time.monotonic()-began,'prediction_resources':pred_resource,'physical_resources':physical_resource,
            'physics_records_sha256':sha(out/'physical_records.json'),'physics_traces_sha256':sha(out/'physical_trajectories.npz'),
            'scope':'Simulator outcomes are diagnostic only, not offline training or confidence-calibration labels.'}
        write(out/'summary.json',summary);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'branches':len(rows)})
        return summary
    finally:p.env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--model',required=True)
    args=parser.parse_args();result=evaluate(args.root,args.model)
    print({k:result[k] for k in ['model','snapshots','candidate_branches','full_continuation_branches','wall_seconds']})
