"""Registered decomposition of Round4 planning supervision and its extensions."""
import argparse
from collections import defaultdict
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from impls.runtime.artifacts import baseline_artifact, read, write, sha, stamp
from impls.runtime.sources import ogpc_root
from impls.legacy.utils.supervision_sources import freeze_stage, verify_snapshot
from impls.legacy.utils.supervision_decomposition import (
    episode_layout, map_observations, original_arc_prefix, label_statistics,
    grouped_consistency, statistics)

PROJECT = ogpc_root()
CONFIG = PROJECT/'configs/legacy/baseline_mechanisms/supervision_decomposition.json'
PREPARATION_FILES = ['scripts/legacy/navigation/navigation.py', 'configs/legacy/baseline_mechanisms/supervision_decomposition.json',
    'impls/runtime/artifacts.py', 'impls/legacy/utils/supervision_decomposition.py',
    'impls/legacy/experiments/supervision_decomposition.py', 'tests/graphs/test_supervision_decomposition.py',
    'docs/legacy/experiments/round4_supervision_decomposition_20261118.md']


def progress(root, phase, **extra):
    write(root/'progress.json', {'updated_at':stamp(), 'status':'active', 'phase':phase, **extra})
    print(json.dumps({'phase':phase, **extra},ensure_ascii=False),flush=True)


def scan_episode_usage(root, cfg=None):
    """Audit existing official fixed-task ledgers, not just previous config limits."""
    bases = [PROJECT/'impls/exp', Path('/data/qijunrong/06-RL/offline-rl/exp')]
    artifact_root = os.environ.get('OGPC_BASELINE_ARTIFACTS')
    if artifact_root:
        bases.append(Path(artifact_root).expanduser())
    historical = (cfg if cfg is not None else read(CONFIG)).get('historical_evaluation_root')
    if historical:
        bases.append(Path(historical))
    seen = set(); files = []; used = set(); skipped_transfer = 0; unreadable = []
    for base in bases:
        for directory, dirs, names in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ('source','preparation_source','__pycache__','wandb','report_archive_20261117')
                       and not d.endswith('_source')]
            folder = Path(directory)
            if folder == root:
                dirs[:] = []; continue
            if 'pointmaze-giant-navigate-v0' not in str(folder):
                continue
            for name in ('records.json','eval_episodes.csv'):
                if name not in names:
                    continue
                path=folder/name; resolved=path.resolve()
                if resolved in seen:continue
                seen.add(resolved)
                try:
                    if name.endswith('.csv'):
                        with path.open() as stream:rows=list(csv.DictReader(stream))
                        valid=[int(r['episode']) for r in rows if 'episode' in r and 'environment_seed' in r and 'task_id' in r]
                    else:
                        rows=read(path)
                        if not isinstance(rows,list):continue
                        valid=[]
                        for r in rows:
                            if not isinstance(r,dict) or not {'task','episode','env_seed','actor_seed'}.issubset(r):continue
                            if 'transfer_pair' in r:
                                skipped_transfer+=1;continue
                            valid.append(int(r['episode']))
                    if valid:
                        used.update(valid);files.append({'path':str(path),'sha256':sha(path),'rows':len(valid),
                                                       'episode_ids':sorted(set(valid))})
                except (ValueError,KeyError,OSError) as error:
                    unreadable.append({'path':str(path),'error':repr(error)})
    if unreadable:
        raise ValueError('Prior ledger inspection incomplete: '+json.dumps(unreadable[:5]))
    result={'scanned_at':stamp(),'inspected_ledgers':files,'used_fixed_task_episode_ids':sorted(used),
            'excluded_transfer_bank_records':skipped_transfer,
            'scope':'All accessible Point-giant records.json/eval_episodes.csv in the project and historical exp roots. Transfer-pair overrides are different physical tasks and are not treated as official fixed-task episode reuse. Missing required identity fields are not treated as an official evaluation ledger.'}
    write(root/'analysis/episode_usage_before.json',result)
    return used


def prepare(config=CONFIG, root=None):
    cfg=read(config)
    root=(Path(root) if root is not None else PROJECT/cfg['run_root']).resolve()
    origin=baseline_artifact(cfg['origin'])
    if root.exists():raise FileExistsError(root)
    for path,expected in [(Path(cfg['raw_data']),cfg['raw_sha256']),
                          (origin/'planner_data/queries.npz',cfg['query_sha256']),
                          (origin/'data_graph/graph.npz',cfg['graph_sha256'])]:
        if sha(path)!=expected:raise ValueError('Original input hash mismatch: '+str(path))
    inv=read(origin/'inventory.json');methods=cfg['core_executors']+cfg['extension_executors']
    selected=[r for r in inv['selected'] if r['env']==cfg['environment'] and r['method'] in methods and r['seed'] in cfg['seeds']]
    if len(selected)!=21:raise ValueError('Missing registered execution models')
    root.mkdir(parents=True)
    for folder in ['inputs','labels','jobs','evaluations','analysis','reused_planners','preparation_source']:(root/folder).mkdir()
    cfg['run_root']=str(root)
    write(root/'config.json',cfg)
    write(root/'inventory.json',{**inv,'selected':selected})
    progress(root,'input_audit',original_models=len(selected))
    original=[];versions={}
    for r in selected:
        flags=Path(r['artifacts'])/'flags.json'
        if sha(r['checkpoint'])!=r['checkpoint_sha256'] or sha(flags)!=r['flags_sha256']:
            raise ValueError('Original execution asset changed: '+r['id'])
        original.append({'id':r['id'],'checkpoint':r['checkpoint'],'checkpoint_sha256':r['checkpoint_sha256'],
                         'flags':str(flags),'flags_sha256':r['flags_sha256'],'source':r['source'],'source_signature':r['source_signature']})
        repro=read(Path(r['artifacts'])/'reproducibility.json')
        for package,version in repro['package_versions'].items():
            if importlib.metadata.version(package)!=version:raise ValueError('Runtime version differs: '+package)
            versions[package]=version
    copied=[]
    for source,dest in [(origin/'planner_data/queries.npz','queries.npz'),(origin/'data_graph/graph.npz','graph.npz'),
                        (origin/'planner_data/metadata.json','query_metadata.json'),(origin/'data_graph/metadata.json','graph_metadata.json')]:
        shutil.copyfile(source,root/'inputs'/dest)
        copied.append({'file':'inputs/'+dest,'source':str(source),'sha256':sha(root/'inputs'/dest)})
    reuse=[]
    for seed in cfg['seeds']:
        for condition,variant in [('T25','trajectory_regression'),('GLEGACY','route_regression')]:
            folder=origin/'jobs'/f'planner__seed{seed}__{variant}';meta=read(folder/'planner.json');protocol=read(folder/'protocol.json')
            if sha(folder/'planner.pkl')!=meta['sha256'] or protocol['queries_sha256']!=cfg['query_sha256']:
                raise ValueError('Legacy planner identity mismatch')
            if protocol['steps']!=30000 or protocol['parameter_count']!=133890:
                raise ValueError('Legacy planner recipe differs')
            target=root/'reused_planners'/f'{condition}__s{seed}';target.mkdir()
            for name in ['planner.pkl','planner.json','protocol.json','summary.json','history.json']:
                shutil.copyfile(folder/name,target/name)
            reuse.append({'condition':condition,'seed':seed,'source':str(folder),'files':{
                p.name:sha(p) for p in target.iterdir() if p.is_file()}})
    freeze_stage(root/'preparation_source', PREPARATION_FILES)
    freeze_stage(root/'label_source', PREPARATION_FILES + [
        'impls/legacy/utils/supervision_decomposition_labels.py', 'vendor/navigate/round4_planner.py'])
    freeze_stage(root/'model_audit_source', PREPARATION_FILES + [
        'impls/legacy/evaluation/supervision_decomposition_models.py', 'impls/legacy/networks/baseline_planner.py'])
    origin_manifest=read(origin/'source_manifest.json')
    if sha(origin/'source_manifest.json')!=read(origin/'campaign.json')['source_manifest_sha256']:
        raise ValueError('Original Round4 source manifest changed')
    if sha(PROJECT/'vendor/navigate/round4_planner.py')!=origin_manifest['impls/legacy/networks/baseline_planner.py']:
        raise ValueError('Round4 source manifest identifies another reference planner')
    frozen_origin={name:origin_manifest[name] for name in ['impls/legacy/networks/baseline_planner.py','diagnostics/empirical_graph.py',
        'impls/legacy/evaluation/baseline_interventions.py','impls/legacy/experiments/baseline_study.py']}
    write(root/'input_manifest.json',{'created_at':stamp(),'raw_data':{'path':cfg['raw_data'],'sha256':cfg['raw_sha256']},
        'copied_inputs':copied,'original_models':original,'legacy_planners':reuse,'runtime_versions':versions,
        'round4_frozen_source':frozen_origin,'design_sha256':sha(PROJECT/cfg['design'])})
    used=scan_episode_usage(root,cfg)
    start=cfg['pilot_episode_start']
    while set(range(start,start+50)) & used:start+=50
    allocation={'A_pilot':[start,start+9],'A_confirmation':[start+10,start+49]}
    occupied=used|set(range(start,start+50));cursor=max(start+50,140)
    for phase,minimum in [('SPOOL4',140),('B_students',200),('C_reuse',250),('C_action_distillation',300),('SSEG4',350)]:
        cursor=max(cursor,minimum)
        while set(range(cursor,cursor+50)) & occupied:cursor+=50
        allocation[phase+'_pilot']=[cursor,cursor+9];allocation[phase+'_confirmation']=[cursor+10,cursor+49]
        occupied.update(range(cursor,cursor+50));cursor+=50
    conditions=[{'id':'NATIVE','source':'Original complete policy; no outer network','trained':False},
        {'id':'T25','source':'Original ordered future25 label/model','trained':False},
        {'id':'GLEGACY','source':'Original nearest-node graph4m label/model','trained':False},
        {'id':'TA4','source':'First recorded observation after4m cumulative raw arc, clamp exact goal','trained':True},
        {'id':'W4','source':'Raw query node walk, consecutive repeats compressed','trained':True},
        {'id':'LE4','source':'Chronological stack erasure of the complete W4 query walk','trained':True},
        {'id':'S4','source':'Shortest directed route using only query episode edge witnesses','trained':True},
        {'id':'G4','source':'Shortest directed route using all training episodes','trained':True}]
    write(root/'conditions.json',conditions)
    write(root/'protocol.json',{'registered_at':stamp(),'design':cfg['design'],'design_sha256':sha(PROJECT/cfg['design']),
        'authorization':cfg['resource_authorization'],'core_scope':{'conditions':cfg['conditions'],'executors':cfg['core_executors'],
        'seeds':cfg['seeds'],'new_networks':15,'new_updates':450000,'pilot_episodes':2400,'confirmation_episodes':9600},
        'allocation':allocation,'legacy_result_reuse':'Reuse six30k networks, not their outcomes. All new official task episodes rerun.',
        'primary_endpoint':30000,'milestones':[10000,30000],
        'routing':{'observation_attachment':'Actual training bin for W4/LE4/S4/G4; GLEGACY retains original nearest representative.',
        'test_attachment':'Direct teacher uses actual bin if present, otherwise nearest training representative and records fallback distance.',
        'equal_cost_rule':'Original frozen SciPy directed Dijkstra predecessor rule on sorted CSR; episode-local node IDs preserve global node ordering. Keep GLEGACY tie behavior to isolate the attachment comparison.',
        'LE4_sequence':'Compress consecutive nodes over complete t..t_g query, erase loops on that sequence; common readout stops at first goal node or4m.',
        'loop_witnesses':'Keep incoming/outgoing real transition indices and deleted raw index intervals. Node equality is an abstraction assumption.',
        'episode_switches':'Exact minimal contiguous source-episode segmentation; greedy longest feasible prefix cross-checked against explicit DP.'},
        'statistics':{'paired_bootstrap':'10000 repetitions resampling episodes within each fixed seed/task; equal model and task weighting.',
        'one_sided_lower_quantile':.05,'noninferiority_margin_pp':5,'recovery_threshold':.8,
        'minimum_G4_gain_for_recovery_pp':10,'multiple_testing':'If p-values reported, Holm over the six adjacent contrasts for each of two core executors (12 tests).'},
        'conditional_stages':{'SPOOL4':'If G4 has a positive mean gain over S4 in either executor and a cross-record explanation is pursued, run all3 additional networks and4500 reserved episodes before that claim.',
        'SSEG4':'Consider if S4 materially improves on LE4; otherwise interpret their difference as full-episode search plus broader within-record experience, not pure search.',
        'B':'Assess all three design entry conditions after completed A. Fix a numerical entry decision and diagnostic gates before new B outcomes; no student-label expansion merely from a hindsight oracle.',
        'C':'After selecting reliable supervision, cover all five specified extra executors, a new coverage-matched200-pair bank (or disclosed available pool), and one teacher-action direct-policy interface. Register exact budgets before these new results.',
        'other_bodies_maps_HRM':'Optional separate extensions, not substituted for required Point controls.'},
        'final_requirements':['All seven Phase0 analyses','Complete fixed A including negative conditions','Required conditional single-record confirmation',
          'Explicit B entry and diagnostic/student decisions','C reuse and new-bank/interface checks for selected supervision',
          'Original input integrity and paired trajectory audit','FINDINGS.md answering H1-H6','NEXT_DECISION.md with supported/unsupported/uncertain conclusions'],
        'phase0_source_manifest_sha256':sha(root/'preparation_source_manifest.json')})
    write(root/'requirements.json',{'status':'active','items':[{'id':i,'status':'pending'} for i in [
        '0.inputs','0.query_integrity','0.label_geometry','0.strata','0.consistency','0.fit_vs_rollouts','0.coverage','0.edge_sources',
        'A.label_contract_tests','A.label_caches_and_witnesses','A.freeze_formal_source','A.15_networks','A.12000_episodes','A.paired_statistics',
        'A.SPOOL4_decision','A.H4_decision','B.entry_and_diagnostics_decision','B.students_if_accepted','C.cross_executor','C.new_task_bank','C.interface',
        'final.input_integrity','final.result_integrity','final.findings','final.next_decision']]})
    progress(root,'prepared_phase0',original_models=21,reused_planners=6,allocation=allocation)
    return root


def analyze_queries(root):
    root=Path(root);cfg=read(root/'config.json');started=time.monotonic()
    verify_snapshot(root/'preparation_source', root/'preparation_source_manifest.json')
    with np.load(cfg['raw_data']) as z:states=z['observations'];terminals=z['terminals']
    with np.load(root/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    with np.load(root/'inputs/graph.npz') as z:graph={k:z[k] for k in z.files}
    starts,ends,episode=episode_layout(terminals);si=q['state_indices'];gi=q['goal_indices'];n=len(si);train=cfg['training_queries']
    if n!=520000 or np.any(si<0) or np.any(gi>=len(states)) or np.any(si>gi):raise ValueError('Query index contract differs')
    if np.any(episode[si]!=episode[gi]):raise ValueError('Query crosses recording boundary')
    if not np.array_equal(states[si],q['states']) or not np.array_equal(states[gi],q['goals']):raise ValueError('Cached query observations differ')
    if not np.array_equal(states[np.minimum(si+25,gi)],q['trajectory']):raise ValueError('Legacy25 labels differ')
    pairs=si.astype(np.int64)*len(states)+gi
    intersection=np.intersect1d(pairs[:train],pairs[train:])
    if len(intersection) or len(np.unique(pairs[train:]))!=len(pairs[train:]):raise ValueError('Validation pair separation failed')
    node_ids=map_observations(states,graph['node_bins'],.5)
    if not np.array_equal(states[graph['representative_indices']],graph['nodes']):raise ValueError('Representatives are not original observations')
    valid=np.flatnonzero(~terminals);a=node_ids[valid];b=node_ids[valid+1];mask=a!=b;indices=valid[mask]
    edge_keys=graph['edge_from'].astype(np.int64)*len(graph['nodes'])+graph['edge_to']
    packed=a[mask].astype(np.int64)*len(graph['nodes'])+b[mask]
    uniq,count=np.unique(packed,return_counts=True)
    if not np.array_equal(uniq,edge_keys) or not np.array_equal(count,graph['edge_observations']):raise ValueError('Graph edge evidence differs')
    eid=np.searchsorted(edge_keys,packed);order=np.argsort(eid,kind='stable');ptr=np.r_[0,np.cumsum(count)]
    epacked=eid.astype(np.int64)*len(ends)+episode[indices]
    epkeys,first,epcounts=np.unique(epacked,return_index=True,return_counts=True)
    np.savez_compressed(root/'analysis/recording_index.npz',episode_starts=starts,episode_ends=ends,node_ids=node_ids,
        query_episode=episode[si],edge_keys=edge_keys,edge_witness_ptr=ptr,edge_witness_indices=indices[order],
        edge_episode_edge=(epkeys//len(ends)).astype(np.int32),edge_episode_episode=(epkeys%len(ends)).astype(np.int32),
        edge_episode_first_index=indices[first],edge_episode_count=epcounts)
    prefix=original_arc_prefix(states,terminals);arc=prefix[gi]-prefix[si];distance=np.linalg.norm(q['goals']-q['states'],axis=1)
    delta_a=q['trajectory']-q['states'];delta_b=q['route']-q['states'];na=np.linalg.norm(delta_a,axis=1);nb=np.linalg.norm(delta_b,axis=1)
    meaningful=(na>1)&(nb>1);cosine=np.full(n,np.nan);cosine[meaningful]=np.sum(delta_a[meaningful]*delta_b[meaningful],axis=1)/(na[meaningful]*nb[meaningful])
    angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    np.savez_compressed(root/'analysis/query_features.npz',horizon=gi-si,raw_arc_m=arc,euclidean_goal_distance_m=distance,
        straightness_ratio=arc/np.maximum(distance,.1),label_angle_degrees=angle,
        state_node=node_ids[si],goal_node=node_ids[gi],state_node_support=graph['node_counts'][node_ids[si]],
        goal_node_support=graph['node_counts'][node_ids[gi]])
    result={'analyzed_at':stamp(),'status':'partial','query_integrity':{'queries':n,'training':train,'validation':n-train,
        'index_bounds_valid':True,'same_episode':True,'training_validation_pair_intersection':0,'unique_training_pairs':len(np.unique(pairs[:train])),
        'unique_validation_pairs':len(np.unique(pairs[train:])),'zero_horizon_queries':int(np.sum(si==gi)),
        'horizon':statistics(gi-si),'source_episode_count':len(ends),'legacy_T25_exact':True},
        'graph_integrity':{'nodes':len(graph['nodes']),'edges':len(edge_keys),'observed_cross_bin_transitions':len(indices),
        'all_edges_have_nonterminal_witness':True,'representatives_exact':True,'edge_episode_pairs':len(epkeys)},
        'label_geometry':{},'strata':{},'label_consistency':{},
        'pending':['Complete legacy route reproduction and path-edge provenance','Existing evaluation coverage and edge/failure diagnostics',
                   'All-model fitted training/validation errors and physical outcomes','New A label caches and associated consistency diagnostics']}
    for split,part in [('training',slice(0,train)),('validation',slice(train,n)),('all',slice(0,n))]:
        result['label_geometry'][split]={'T25':label_statistics(q['states'][part],q['goals'][part],q['trajectory'][part]),
            'GLEGACY':label_statistics(q['states'][part],q['goals'][part],q['route'][part]),
            'both_displacements_over_1m':int(meaningful[part].sum()),'angle_over_90_count':int(np.sum(angle[part]>90)),
            'angle_over_90_fraction_among_moving':float(np.mean(angle[part][meaningful[part]]>90)),
            'angle_degrees_among_moving':statistics(angle[part][meaningful[part]]),
            'current_within_1m_of_final':int(np.sum(distance[part]<=1.))}
    strata={'future_steps':(gi-si,[-.5,.5,25,100,500,np.inf]),
            'goal_euclidean_m':(distance,[-.1,1,4,12,24,np.inf]),
            'raw_arc_to_euclidean_ratio':(arc/np.maximum(distance,.1),[-.1,1.25,2,4,8,np.inf]),
            'minimum_endpoint_node_support':(np.minimum(graph['node_counts'][node_ids[si]],graph['node_counts'][node_ids[gi]]),[-1,10,50,200,500,np.inf])}
    for name,(values,bins) in strata.items():
        rows=[]
        for lo,hi in zip(bins[:-1],bins[1:]):
            mask=(values>lo)&(values<=hi);rows.append({'lower_exclusive':lo,'upper_inclusive':hi,'queries':int(mask.sum()),
                'T25':label_statistics(q['states'][mask],q['goals'][mask],q['trajectory'][mask]),
                'GLEGACY':label_statistics(q['states'][mask],q['goals'][mask],q['route'][mask])})
        result['strata'][name]=rows
    progress(root,'phase0_consistency',queries=n)
    for condition,key in [('T25','trajectory'),('GLEGACY','route')]:
        result['label_consistency'][condition]=[grouped_consistency(q['states'][:train],q['goals'][:train],q[key][:train],width,
            cfg['condition_group_minimum_size']) for width in cfg['condition_group_widths_m']]
    result['elapsed_seconds']=time.monotonic()-started
    result['artifact_sha256']={p.name:sha(p) for p in (root/'analysis').glob('*.npz')}
    write(root/'readonly_analysis.json',result)
    requirements=read(root/'requirements.json')
    done={'0.inputs','0.query_integrity','0.label_geometry','0.strata','0.consistency'}
    for item in requirements['items']:
        if item['id'] in done:item.update(status='completed',evidence='input_manifest.json / readonly_analysis.json')
    write(root/'requirements.json',requirements)
    progress(root,'phase0_queries_complete',queries=n,elapsed_seconds=result['elapsed_seconds'],pending=result['pending'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','analyze-queries','audit-models','graph-cache','benchmark-labels','generate-labels','finish-phase0','prepare-A','execute-A','worker','status'])
    parser.add_argument('--config',type=Path,default=CONFIG);parser.add_argument('--root',type=Path)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--condition')
    parser.add_argument('--job')
    args=parser.parse_args();root=(args.root or PROJECT/read(args.config)['run_root']).resolve()
    if args.action=='prepare':print(prepare(args.config,root))
    elif args.action=='analyze-queries':analyze_queries(root)
    elif args.action=='audit-models':
        if args.seed not in (0,1,2):raise ValueError('Registered seed required')
        from impls.legacy.evaluation.supervision_decomposition_models import run
        run(root,args.seed)
    elif args.action=='graph-cache':
        from impls.legacy.utils.supervision_decomposition_labels import graph_cache
        graph_cache(root)
    elif args.action=='generate-labels':
        from impls.legacy.utils.supervision_decomposition_labels import generate
        out=root/'labels'/str(args.condition);existed=out.exists()
        try:generate(root,args.condition)
        except BaseException as error:
            if not existed:write(out/'status.json',{'status':'failed','updated_at':stamp(),'error':repr(error),'pid':os.getpid()})
            raise
    elif args.action=='benchmark-labels':
        from impls.legacy.utils.supervision_decomposition_labels import benchmark
        benchmark(root)
    elif args.action=='finish-phase0':
        from impls.legacy.evaluation.supervision_decomposition_analysis import finish_phase0
        finish_phase0(root)
    elif args.action=='prepare-A':
        from impls.legacy.experiments.supervision_decomposition_runner import prepare as prepare_a
        prepare_a(root)
    elif args.action=='execute-A':
        from impls.legacy.experiments.supervision_decomposition_runner import execute
        execute(root)
    elif args.action=='worker':
        from impls.legacy.experiments.supervision_decomposition_runner import worker
        worker(root,args.job)
    else:print(json.dumps(read(root/'progress.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
