"""Read-only label and command diagnostics for the supervised planner factorial."""
import argparse
import os
from pathlib import Path
import pickle
import numpy as np
from impls.runtime.artifacts import read,write,sha,stamp,dependencies


def audit(root):
    root=Path(root);dependencies(root)
    import jax
    if jax.default_backend()!='cpu':raise ValueError('This independent audit is CPU-only')
    from impls.legacy.networks.baseline_planner import model_class
    from diagnostics.empirical_graph import EmpiricalGraph
    graph=EmpiricalGraph(root);cfg=read(root/'config.json')
    with np.load(root/'planner_data/queries.npz') as z:d={k:z[k] for k in z.files}
    model=next(r for r in read(root/'inventory.json')['selected'] if r['id']=='gcbc__pointmaze-giant-navigate-v0__s0')
    raw=Path(read(Path(model['artifacts'])/'flags.json')['dataset_dir'])/(model['env']+'.npz')
    with np.load(raw) as z:obs=z['observations'];ends=np.flatnonzero(z['terminals'])
    idx=d['state_indices'];goals=d['goal_indices'];target=np.minimum(idx+cfg['planner_label_horizon'],goals)
    assert np.array_equal(d['states'],obs[idx])
    assert np.array_equal(d['goals'],obs[goals])
    assert np.array_equal(d['trajectory'],obs[target])
    assert np.all((goals>=idx)&(goals<=ends[np.searchsorted(ends,idx)]))
    n=cfg['planner_training_queries'];keys=idx*np.int64(len(obs))+goals
    assert not np.intersect1d(keys[:n],keys[n:]).size
    _,nearest=graph.tree.query(d['trajectory'])
    assert np.array_equal(nearest,d['trajectory_class'])
    labels={}
    for name in ['trajectory','route']:
        delta=np.linalg.norm(d[name]-d['states'],axis=1)
        labels[name]={'median_displacement':np.median(delta),'mean_displacement':delta.mean(),
                      'fraction_within1m':np.mean(delta<=1.),'p10':np.quantile(delta,.1),'p90':np.quantile(delta,.9)}
    native_path=root/'jobs/eval__coghp__pointmaze-giant-navigate-v0__s0__native__pilot/records.json'
    records=read(native_path)
    s=np.asarray([r['initial_state'] for r in records],np.float32)
    g=np.asarray([r['goal'] for r in records],np.float32)
    current=np.asarray([graph.pair(x,y)['graph_distance_m'] for x,y in zip(s,g)])
    rows=[]
    for seed in cfg['planner_seeds']:
        for variant in cfg['planner_variants']:
            cp=root/'jobs'/f'planner__seed{seed}__{variant}'/'planner.pkl'
            if not cp.exists():continue
            if sha(cp)!=read(cp.with_suffix('.json'))['sha256']:raise ValueError('Planner checkpoint changed')
            with cp.open('rb') as f:p=pickle.load(f)
            net=model_class()(tuple(p['hidden']),p['outputs'])
            x=np.concatenate(((s-p['offset'])/p['scale'],(g-p['offset'])/p['scale'],(g-s)/p['scale']),axis=-1)
            out=np.asarray(net.apply({'params':p['params']},x))
            u=p['nodes'][out.argmax(-1)] if variant.endswith('classification') else out*p['scale']+p['offset']
            delta=np.linalg.norm(u-s,axis=1);support,_=graph.tree.query(u)
            after=np.asarray([graph.pair(x,y)['graph_distance_m'] for x,y in zip(u,g)])
            finite=np.isfinite(current)&np.isfinite(after)
            progress=current[finite]-after[finite]
            rows.append({'variant':variant,'seed':seed,'queries':len(s),'median_command_displacement':np.median(delta),
                'fraction_commands_within1m_of_current_state':np.mean(delta<=1.),
                'mean_nearest_data_node_distance':np.mean(support),
                'graph_progress_finite_queries':int(finite.sum()),
                'initial_graph_unreachable_queries':int(np.sum(~np.isfinite(current))),
                'mean_empirical_graph_progress':np.mean(progress),
                'fraction_positive_empirical_graph_progress':np.mean(progress>0),
                'checkpoint_sha256':sha(cp)})
    result={'created_at':stamp(),'passed':True,'raw_training_sha256':sha(raw),
       'queries_reconstructed':len(idx),'trajectory_labels_exact':True,'future_goals_within_episode':True,
       'classification_labels_exact_nearest_node':True,'train_validation_index_pairs_disjoint':True,
       'label_displacement_statistics':labels,'common_initial_query_file':str(native_path),
       'common_initial_query_sha256':sha(native_path),'command_statistics':rows,
       'scope':'No policy changes or new rollout. Uses common original seed0 task starts to inspect commanded goals; graph progress is an empirical proxy, not physical execution or causal proof.'}
    write(root/'analysis/planner_label_and_command_audit.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,available[:2])
    print(__import__('json').dumps(audit(args.root),ensure_ascii=False,default=lambda x:x.tolist()))
