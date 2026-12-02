"""Free-rollout diagnostics and calibration without simulator outcome labels."""
import argparse
import hashlib
from pathlib import Path
import pickle
import time
import numpy as np
from scipy.spatial import cKDTree

from impls.runtime.artifacts import read, write, sha, stamp
from impls.legacy.evaluation.supervision_execution_snapshots import original_environment
from impls.legacy.utils.supervision_execution_model import inputs, model_functions


def load_members(root):
    root,ext,cfg,p,split,obs,actions,terminals=inputs(root)
    import jax
    _,_,predict=model_functions(p,split,p['member_initialization_seed_base'])
    parameters=[];identities=[]
    for member in range(3):
        out=root/'jobs'/f'dynamics__member{member}'
        if read(out/'status.json')['status']!='completed':raise ValueError('Dynamics member incomplete')
        cp=out/'checkpoint_50000.pkl'
        if sha(cp)!=read(cp.with_suffix('.json'))['sha256']:raise ValueError('Dynamics checkpoint changed')
        with cp.open('rb') as stream:payload=pickle.load(stream)
        if payload['steps']!=50000 or payload['member']!=member or payload['B_protocol_sha256']!=sha(ext/'protocol.json'):
            raise ValueError('Dynamics identity mismatch')
        for key,value in payload['normalization'].items():
            if not np.array_equal(value,split[key]):raise ValueError('Member normalization differs')
        parameters.append(payload['params']);identities.append({'member':member,'checkpoint_sha256':sha(cp)})
    return parameters,predict,identities,(root,ext,cfg,p,split,obs,actions,terminals)


def audit_models(root):
    root,ext,cfg,p,split,obs,actions,terminals=inputs(root)
    subsets=[set(split[k].tolist()) for k in ['fit_episodes','calibration_episodes','test_episodes']]
    if list(map(len,subsets))!=[400,50,50] or set.union(*subsets)!=set(range(500)) or any(subsets[i]&subsets[j] for i in range(3) for j in range(i)):
        raise ValueError('Dynamics episode split overlaps or omits data')
    fit=split['fit_transition_indices'];x=np.concatenate([obs[fit],actions[fit]],axis=1).astype(np.float64);delta=(obs[fit+1]-obs[fit]).astype(np.float64)
    actual={'input_mean':x.mean(0).astype(np.float32),'input_scale':np.maximum(x.std(0),1e-6).astype(np.float32),
            'delta_mean':delta.mean(0).astype(np.float32),'delta_scale':np.maximum(delta.std(0),1e-6).astype(np.float32)}
    if any(not np.array_equal(value,split[key]) for key,value in actual.items()):raise ValueError('Normalization is not fit-only')
    ep=np.searchsorted(split['episode_ends'],np.arange(len(obs)),side='left')
    if not np.isin(ep[fit],split['fit_episodes']).all() or np.any(terminals[fit]):raise ValueError('Invalid dynamics training indices')
    for name in ['calibration','test']:
        ix=split[name+'_window_starts']
        if len(ix)!=10000 or len(np.unique(ix))!=10000 or not np.isin(ep[ix],split[name+'_episodes']).all() or np.any(ep[ix]!=ep[ix+25]) or np.any(ep[ix]!=ep[ix-1]):
            raise ValueError('Invalid free-rollout cohort')
    rows=[]
    for member in range(3):
        out=root/'jobs'/f'dynamics__member{member}';summary=read(out/'summary.json');protocol=read(out/'protocol.json')
        bootstrap=np.load(out/'bootstrap_episodes.npy')
        expected=np.random.default_rng(p['bootstrap_seed_base']+member).choice(split['fit_episodes'],400,replace=True)
        if not np.array_equal(bootstrap,expected):raise ValueError('Episode bootstrap differs')
        rng=np.random.default_rng(p['minibatch_seed_base']+member);digest=hashlib.sha256();milestones={}
        with np.load(out/'batch_indices_hashes.npz') as z:hashes=z['sha256_bytes']
        for step in range(1,50001):
            batch_ep=bootstrap[rng.integers(400,size=256)];lengths=split['episode_ends'][batch_ep]-split['episode_starts'][batch_ep]
            ix=split['episode_starts'][batch_ep]+rng.integers(lengths)
            encoded=ix.astype(np.int64).tobytes();digest.update(encoded)
            if not np.array_equal(np.frombuffer(hashlib.sha256(encoded).digest(),np.uint8),hashes[step-1]):raise ValueError('Actual dynamics minibatch identity differs')
            if step in [10000,50000]:milestones[step]=rng.bit_generator.state
        if summary['updates']!=50000 or summary['training_index_stream_sha256']!=digest.hexdigest():raise ValueError('Dynamics update/stream identity mismatch')
        if protocol['visible_gpu_uuid'] not in {g['uuid'] for g in cfg['gpu_slots']}:raise ValueError('Dynamics trained on wrong GPU')
        for checkpoint in summary['checkpoints']:
            path=Path(checkpoint['path'])
            if sha(path)!=checkpoint['sha256']:raise ValueError('Dynamics milestone changed')
            with path.open('rb') as stream:payload=pickle.load(stream)
            if payload['rng_state']!=milestones[payload['steps']] or int(payload['optimizer_state'][0].count)!=payload['steps']:
                raise ValueError('Dynamics saved update/RNG state differs')
        rows.append({'member':member,'updates':50000,'summary_sha256':sha(out/'summary.json'),'bootstrap_unique_episodes':len(np.unique(bootstrap))})
    result={'passed':True,'verified_at':stamp(),'auditor_sha256':sha(Path(__file__)),
            'fit_calibration_test_episodes':[400,50,50],'disjoint_episode_split':True,'fit_only_normalization':True,
            'free_rollout_windows_per_cohort':10000,'models':rows,'total_updates':150000}
    write(root/'analysis/B_model_training_audit.json',result)
    return result


def physical_diagnostic_strata(root,split,obs,indices,node_ids,node_counts):
    """Map is used only to label evaluation strata, never a dynamics input."""
    env=original_environment(root)
    from diagnostics.geometry import MazeGraph
    try:
        graph=MazeGraph(env)
        walls=np.argwhere(graph.maze==1)
        centers=np.stack([graph.center(tuple(cell)) for cell in walls])
        state=obs[indices];wall_distance=np.full(len(indices),np.inf)
        for center in centers:
            outside=np.maximum(np.abs(state-center)-graph.unit/2,0.)
            wall_distance=np.minimum(wall_distance,np.linalg.norm(outside,axis=1))
    finally:env.close()
    first=obs[indices+5]-obs[indices];last=obs[indices+25]-obs[indices+20]
    denom=np.linalg.norm(first,axis=1)*np.linalg.norm(last,axis=1)
    cosine=np.divide(np.sum(first*last,axis=1),denom,out=np.ones_like(denom),where=denom>1e-6)
    support_threshold=float(np.quantile(node_counts[node_ids[split['fit_transition_indices']]],.25))
    return {'all':np.ones(len(indices),bool),'observed_turn_over45deg':(denom>1e-6)&(cosine<np.sqrt(.5)),
            'near_wall_within05m':wall_distance<.5,'observed25step_stagnation_under025m':np.linalg.norm(obs[indices+25]-obs[indices],axis=1)<.25,
            'low_support_at_fit_quartile':node_counts[node_ids[indices]]<=support_threshold},wall_distance,support_threshold


def evaluate(root,mode='vectorized_scan'):
    parameters,predict,identities,data=load_members(root)
    root,ext,cfg,p,split,obs,actions,terminals=data
    import jax
    import jax.numpy as jnp
    if mode=='cpu16' and jax.default_backend()!='cpu':raise ValueError('CPU calibration must use the executor-diagnostic backend')
    out=ext/('recorded_action_diagnostics_cpu16' if mode=='cpu16' else 'recorded_action_diagnostics');out.mkdir(parents=True,exist_ok=False)
    begun=time.monotonic();stacked=jax.tree_util.tree_map(lambda *x:jnp.stack(x),*parameters)
    @jax.jit
    def rollout(initial,sequence):
        state=jnp.broadcast_to(initial,(3,*initial.shape))
        def step(current,act):
            nxt=jax.vmap(predict,in_axes=(0,0,None))(stacked,current,act)
            return nxt,nxt
        _,future=jax.lax.scan(step,state,jnp.swapaxes(sequence,0,1))
        return jnp.concatenate([state[:,:,None,:],jnp.transpose(future,(1,2,0,3))],axis=2)
    with np.load(root/'inputs/graph.npz') as z:nodes=z['nodes']
    with np.load(root/'analysis/recording_index.npz') as z:node_ids=z['node_ids']
    tree=cKDTree(nodes);node_counts=np.bincount(node_ids,minlength=len(nodes))
    ep=np.searchsorted(split['episode_ends'],np.arange(len(obs)),side='left')
    calibration_obs=obs[np.isin(ep,split['calibration_episodes'])]
    attachment_threshold=float(np.quantile(tree.query(calibration_obs)[0],.99,method='linear'))
    result={'created_at':stamp(),'scope':'Recorded-action free dynamics rollout, not the current-executor counterfactual. Each next state is predicted from the previous prediction; actual future states are only targets.',
            'source_sha256':sha(Path(__file__)),'model_identities':identities,'cohorts':{}}
    predictions={};error_by_cohort={};disagreement={}
    for cohort in ['calibration','test']:
        ix=split[cohort+'_window_starts'];future_actions=actions[ix[:,None]+np.arange(25)]
        batches=[]
        batch_size=16 if mode=='cpu16' else 512
        for start in range(0,len(ix),batch_size):
            block=ix[start:start+batch_size];a=future_actions[start:start+batch_size];valid=len(block)
            if valid<batch_size:block=np.pad(block,(0,batch_size-valid),mode='edge');a=np.pad(a,((0,batch_size-valid),(0,0),(0,0)),mode='edge')
            if mode=='cpu16':
                state=np.broadcast_to(obs[block],(3,batch_size,2)).copy();history=[state.copy()]
                for t in range(25):
                    state=np.stack([np.asarray(predict(parameters[m],state[m],a[:,t])) for m in range(3)]);history.append(state.copy())
                batches.append(np.stack(history,axis=2)[:,:valid])
            else:batches.append(np.asarray(rollout(obs[block],a))[:,:valid])
        predicted=np.concatenate(batches,axis=1)
        if not np.isfinite(predicted).all():raise FloatingPointError('Nonfinite free dynamics prediction')
        predictions[cohort]=predicted
        np.savez_compressed(out/(cohort+'_predictions.npz'),window_start=ix,predicted_observations=predicted)
        masks,wall_distance,support_threshold=physical_diagnostic_strata(root,split,obs,ix,node_ids,node_counts)
        rows=[];initial=obs[ix];velocity=obs[ix]-obs[ix-1]
        for h in [1,5,10,25]:
            target=obs[ix+h];mean=predicted[:,:,h].mean(0)
            errors={'hold':np.linalg.norm(initial-target,axis=1),
                    'constant_observed_velocity':np.linalg.norm(initial+h*velocity-target,axis=1),
                    'ensemble_mean':np.linalg.norm(mean-target,axis=1)}
            for member in range(3):errors[f'member{member}']=np.linalg.norm(predicted[member,:,h]-target,axis=1)
            if h==25:error_by_cohort[cohort]=errors['ensemble_mean']
            for name,mask in masks.items():
                measures={method:{'mean_m':float(values[mask].mean()),'median_m':float(np.median(values[mask])),
                          'p90_m':float(np.quantile(values[mask],.9))} if mask.any() else None for method,values in errors.items()}
                rows.append({'horizon':h,'stratum':name,'windows':int(mask.sum()),'endpoint_errors':measures})
        normalized=predicted[:,:,25,:]/split['input_scale'][:2]
        disagreement[cohort]=np.mean(np.var(normalized,axis=0),axis=1)
        displacement=obs[ix+25]-initial;predicted_displacement=predicted[:,:,25].mean(0)-initial
        lengths=np.linalg.norm(displacement,axis=1);plengths=np.linalg.norm(predicted_displacement,axis=1)
        direction=(lengths>.5)&(plengths>1e-6)
        cosine=np.sum(displacement*predicted_displacement,axis=1)/np.maximum(lengths*plengths,1e-12)
        angles=np.degrees(np.arccos(np.clip(cosine[direction],-1,1)))
        result['cohorts'][cohort]={'episode_count':50,'windows':len(ix),'rows':rows,
            'direction25step_displacement_over05m':{'windows':int(direction.sum()),'mean_degrees':float(angles.mean()) if len(angles) else None},
            'low_support_threshold':support_threshold,'strata_scope':'Overlapping exploratory strata. Turns/stagnation use held-out true trajectories only to describe errors. Wall distance is point-center to registered wall-box distance, a diagnostic geometry measure.'}
        np.savez_compressed(out/(cohort+'_diagnostics.npz'),window_start=ix,normalized_endpoint_disagreement=disagreement[cohort],
                            endpoint_error_25=error_by_cohort[cohort],wall_distance=wall_distance,**masks)
    disagreement_threshold=float(np.quantile(disagreement['calibration'],.95,method='linear'))
    bins=np.unique(np.quantile(disagreement['calibration'],[0,.2,.4,.6,.8,1.],method='linear'))
    calibration_rows=[]
    for j in range(len(bins)-1):
        mask=(disagreement['test']>=bins[j]) & ((disagreement['test']<bins[j+1]) if j<len(bins)-2 else (disagreement['test']<=bins[j+1]))
        calibration_rows.append({'calibration_quantile_bin':j,'disagreement_range':[float(bins[j]),float(bins[j+1])],
                                 'test_windows':int(mask.sum()),'test_mean_error25_m':float(error_by_cohort['test'][mask].mean()) if mask.any() else None})
    thresholds={'calibrated_at':stamp(),'before_simulator_counterfactual_outcomes':True,'inference_implementation':mode,
        'attachment_distance_99_m':attachment_threshold,'normalized_endpoint_variance_95':disagreement_threshold,
        'attachment_calibration_observations':len(calibration_obs),'disagreement_calibration_windows':10000,
        'calibration_episode_ids':split['calibration_episodes'].tolist(),'data_split_sha256':sha(ext/'data_split.npz'),
        'model_identities':identities,'calibration_predictions_sha256':sha(out/'calibration_predictions.npz'),
        'quantile_method':'linear','disagreement_definition':'Mean overXY of population variance across3 members after dividing by fitXY scales.',
        'warning':'Calibration uses recorded-action trajectories; it is not a reliability guarantee for the current controller action distribution.'}
    threshold_path=ext/('reliability_thresholds_cpu16.json' if mode=='cpu16' else 'reliability_thresholds.json')
    write(threshold_path,thresholds)
    result.update(disagreement_error_bins=calibration_rows,test_disagreement_above_calibration_max=int(np.sum(disagreement['test']>bins[-1])),
                  wall_seconds=time.monotonic()-begun,model_transition_predictions=2*10000*25*3,
                  reliability_thresholds_sha256=sha(threshold_path),backend=jax.default_backend(),inference_implementation=mode,
                  numerical_failures=0)
    write(out/'summary.json',result);write(out/'status.json',{'status':'completed','updated_at':stamp(),'windows':20000})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['audit','evaluate']);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--mode',choices=['vectorized_scan','cpu16'],default='vectorized_scan')
    args=parser.parse_args();result=audit_models(args.root) if args.action=='audit' else evaluate(args.root,args.mode)
    print({k:result[k] for k in result if k in ['passed','total_updates','wall_seconds','model_transition_predictions','numerical_failures']})
