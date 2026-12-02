"""Witness-preserving labels from raw walks, loop erasure and empirical graphs."""
from array import array
import os
from pathlib import Path
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from impls.runtime.artifacts import read,write,sha,stamp
from impls.legacy.utils.supervision_sources import round4_planner, verify_snapshot
from impls.legacy.utils.supervision_decomposition import (
    original_arc_prefix,arc_target_indices,compress_walk,erase_loops,read_route,
    canonical_paths,recover_path,minimum_episode_switches,statistics,label_statistics,grouped_consistency)


def source_check(root):
    verify_snapshot(root/'label_source', root/'label_source_manifest.json')


class Inputs:
    def __init__(self,root):
        self.root=Path(root);self.cfg=read(self.root/'config.json');source_check(self.root)
        for filename,expected in [('queries.npz',self.cfg['query_sha256']),('graph.npz',self.cfg['graph_sha256'])]:
            if sha(self.root/'inputs'/filename)!=expected:raise ValueError('Label input changed')
        with np.load(self.cfg['raw_data']) as z:self.obs=z['observations'];self.terminals=z['terminals']
        with np.load(self.root/'inputs/queries.npz') as z:self.q={k:z[k] for k in z.files}
        with np.load(self.root/'inputs/graph.npz') as z:self.graph={k:z[k] for k in z.files}
        with np.load(self.root/'analysis/recording_index.npz') as z:self.index={k:z[k] for k in z.files}
        self.nodes=self.graph['nodes'];self.n_nodes=len(self.nodes);self.n_queries=len(self.q['states'])
        self.si=self.q['state_indices'];self.gi=self.q['goal_indices'];self.ep=self.index['query_episode']
        self.n_episodes=len(self.index['episode_ends']);self.node_ids=self.index['node_ids']
        self.episode_keys=self.index['edge_episode_edge'].astype(np.int64)*self.n_episodes+self.index['edge_episode_episode']
        self.edge_lookup={int(a)*self.n_nodes+int(b):i for i,(a,b) in enumerate(zip(self.graph['edge_from'],self.graph['edge_to']))}
        support=[0]*len(self.graph['edge_from'])
        for e,ep in zip(self.index['edge_episode_edge'],self.index['edge_episode_episode']):support[int(e)] |= 1<<int(ep)
        self.support_bits=support

    def route_evidence(self,path,episode=None):
        ids=[self.edge_lookup[int(a)*self.n_nodes+int(b)] for a,b in zip(path[:-1],path[1:])]
        if not ids:return {'edges':0,'min_edge_count':0,'mean_edge_count':0.,'minimum_episode_switches':0,'common_supporting_episodes':0}
        counts=self.graph['edge_observations'][ids]
        if episode is None:
            switches,_,common=minimum_episode_switches([self.support_bits[i] for i in ids])
        else:
            if any(not(self.support_bits[i] & (1<<int(episode))) for i in ids):
                raise ValueError('Single-record route uses an unsupported edge')
            switches=0;common=1
        return {'edges':len(ids),'min_edge_count':int(counts.min()),'mean_edge_count':float(counts.mean()),
                'minimum_episode_switches':switches,'common_supporting_episodes':common}


def graph_cache(root):
    data=Inputs(root);root=data.root;out=root/'labels/graph';out.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
    graph=data.graph;n=data.n_nodes;goal_nodes=np.arange(n)
    reverse=csr_matrix((graph['edge_cost'],(graph['edge_to'],graph['edge_from'])),shape=(n,n))
    legacy_distance,legacy_predecessor=dijkstra(reverse,directed=True,indices=goal_nodes,return_predecessors=True)
    module=round4_planner(root)
    tree=cKDTree(data.nodes);classes,reachable=module.vector_route_targets(data.q['states'],data.q['goals'],data.nodes,legacy_predecessor,tree,4.)
    _,sn=tree.query(data.q['states']);_,gn=tree.query(data.q['goals'])
    route=data.nodes[classes].copy();at_goal=classes==gn;route[at_goal]=data.q['goals'][at_goal]
    if not np.array_equal(route,data.q['route']) or not np.array_equal(classes,data.q['route_class']) or not np.array_equal(reachable,data.q['reachable']):
        raise ValueError('Original GLEGACY reconstruction differs')
    distance,next_hop=canonical_paths(n,graph['edge_from'],graph['edge_to'],graph['edge_cost'],goal_nodes,
                                    data.cfg['equal_path_atol'],data.cfg['equal_path_rtol'])
    if not np.allclose(distance,legacy_distance,rtol=1e-12,atol=1e-10,equal_nan=True):
        raise ValueError('Canonical tie break changed graph distances')
    expected=np.where(legacy_predecessor>=0,legacy_predecessor,-1).astype(np.int32)
    expected[np.arange(n),np.arange(n)]=np.arange(n)
    if not np.array_equal(next_hop,expected):raise ValueError('Shared routing changed the legacy equal-cost rule')
    np.save(out/'distances.npy',distance);np.save(out/'next_hop.npy',next_hop);np.save(out/'legacy_next_hop.npy',legacy_predecessor)
    packed=np.stack([np.frombuffer(x.to_bytes((data.n_episodes+7)//8,'little'),dtype=np.uint8) for x in data.support_bits])
    np.savez_compressed(out/'edge_support.npz',episode_bits_little_endian=packed,legacy_start_node=sn,legacy_goal_node=gn)
    summary={'completed_at':stamp(),'passed':True,'legacy_queries':data.n_queries,'legacy_labels_bitwise_equal':True,
        'legacy_class_labels_equal':True,'legacy_reachability_mask_equal':True,'legacy_unreachable_queries':int(np.sum(~reachable)),
        'canonical_distances_equal':True,'canonical_next_hops_equal_legacy':True,
        'seconds':time.monotonic()-t0,'source_manifest_sha256':sha(root/'label_source_manifest.json'),
        'files':{p.name:sha(p) for p in out.iterdir() if p.is_file()},
        'scope':'Exact original graph/query reconstruction. G4 canonical tie rule and actual-bin attachment are independent conditions, not claimed bitwise equal to GLEGACY.'}
    write(out/'summary.json',summary);print(summary,flush=True)


def benchmark(root):
    """Timing only, fixed training queries; no reduced formal training bank."""
    import resource
    data=Inputs(root);rng=np.random.default_rng(data.cfg['analysis_seed']);ids=np.sort(rng.choice(500000,1000,replace=False))
    rows={};next_hop=np.load(data.root/'labels/graph/next_hop.npy',mmap_mode='r')
    for condition in ['W4','LE4','G4']:
        began=time.monotonic()
        for i in ids:
            if condition=='G4':
                path=recover_path(next_hop[data.node_ids[data.gi[i]]],data.node_ids[data.si[i]],data.node_ids[data.gi[i]])
                data.route_evidence(path)
            else:
                path,times,edges=compress_walk(data.node_ids[data.si[i]:data.gi[i]+1],int(data.si[i]))
                if condition=='LE4':path,times,edges,_=erase_loops(path,times,edges)
            read_route(data.q['states'][i],data.q['goals'][i],path,data.nodes,4.)
            full_length(data.q['states'][i],data.q['goals'][i],path,data.nodes)
        seconds=time.monotonic()-began;rows[condition]={'queries':len(ids),'seconds':seconds,'extrapolated_520k_seconds':seconds*520}
    selected=np.sort(rng.choice(data.n_episodes,16,replace=False));seconds=queries=0;maximum_matrix_bytes=0;cache_seconds=0
    for ep in selected:
        lo=data.index['episode_starts'][ep];hi=data.index['episode_ends'][ep]
        nodes=np.unique(data.node_ids[lo:hi+1]);edge_ids=data.index['edge_episode_edge'][data.index['edge_episode_episode']==ep]
        a=np.searchsorted(nodes,data.graph['edge_from'][edge_ids]);b=np.searchsorted(nodes,data.graph['edge_to'][edge_ids])
        began=time.monotonic();distance,hops=canonical_paths(len(nodes),a,b,data.graph['edge_cost'][edge_ids],np.arange(len(nodes)))
        cache_seconds+=time.monotonic()-began;maximum_matrix_bytes=max(maximum_matrix_bytes,distance.nbytes+hops.nbytes)
        qids=np.flatnonzero(data.ep[:500000]==ep)[:64];began=time.monotonic()
        for i in qids:
            sn=np.searchsorted(nodes,data.node_ids[data.si[i]]);gn=np.searchsorted(nodes,data.node_ids[data.gi[i]])
            path=nodes[recover_path(hops[gn],sn,gn)];data.route_evidence(path,ep)
            read_route(data.q['states'][i],data.q['goals'][i],path,data.nodes,4.)
        seconds+=time.monotonic()-began;queries+=len(qids)
    rows['S4']={'sampled_episodes':selected.tolist(),'query_count':queries,'route_seconds':seconds,'cache_seconds':cache_seconds,
                'estimated_full_seconds_excluding_io_and_group_analysis':cache_seconds*500/16+seconds*520000/queries,
                'maximum_sampled_compact_matrix_bytes':maximum_matrix_bytes}
    result={'benchmarked_at':stamp(),'training_query_ids':ids.tolist(),'timings':rows,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'decision':'Retain all500k training/20k validation queries for every arm; resource estimate does not justify shrinking.',
        'scope':'Wall-clock extrapolation on this CPU/process, excludes compression and some audits; actual resource times will also be recorded.'}
    write(data.root/'analysis/label_generation_benchmark.json',result);print({k:v for k,v in result.items() if k!='training_query_ids'},flush=True)
    return result


def full_length(state,goal,path,nodes):
    if len(path)<=1:return float(np.linalg.norm(goal-state))
    points=nodes[path].copy();points[0]=state;points[-1]=goal
    return float(np.linalg.norm(np.diff(points.astype(np.float64),axis=0),axis=1).sum())


def empty_arrays(data):
    n=data.n_queries
    return {'query_id':np.arange(n,dtype=np.int32),'state_index':data.si,'goal_index':data.gi,'episode_id':data.ep,
        'label_state':np.empty((n,2),np.float32),'label_node_id':np.empty(n,np.int32),
        'state_node':data.node_ids[data.si],'goal_node':data.node_ids[data.gi],
        'geometric_length':np.zeros(n,np.float64),'readout_arc_m':np.zeros(n,np.float64),
        'elapsed_record_steps':np.full(n,-1,np.int32),'source_label_index':np.full(n,-1,np.int64),
        'fallback':np.zeros(n,bool),'fallback_reason':np.zeros(n,np.int8),
        'path_edges':np.zeros(n,np.int32),'min_edge_count':np.zeros(n,np.int32),'mean_edge_count':np.zeros(n,np.float32),
        'minimum_episode_switches':np.zeros(n,np.int16),'common_supporting_episodes':np.zeros(n,np.int16)}


def save_label_result(data,condition,arrays,provenance,t0,extra=None):
    root=data.root;out=root/'labels'/condition
    if arrays['fallback'].any():raise ValueError('Unexpected new-label fallbacks must be resolved before training')
    if not np.isfinite(arrays['label_state']).all():raise FloatingPointError('Nonfinite supervised targets')
    np.savez_compressed(out/'labels.npz',**arrays)
    metadata={'completed_at':stamp(),'condition':condition,'queries':data.n_queries,'training_queries':500000,'validation_queries':20000,
        'source_manifest_sha256':sha(root/'label_source_manifest.json'),'raw_sha256':data.cfg['raw_sha256'],
        'query_sha256':data.cfg['query_sha256'],'graph_sha256':data.cfg['graph_sha256'],
        'labels_sha256':sha(out/'labels.npz'),'fallbacks':0,'path_reconstruction':provenance,
        'elapsed_record_steps_definition':'For TA4/W4/LE4, raw-record index offset to the selected actual observation or witnessed node arrival; not physical execution time to a representative state. -1 for nonchronological graph routes.',
        'geometric_length_definition':'TA4 raw arc from s to g; W4/LE4 node route truncated at first goal node; S4/G4 shortest node path with actual endpoints substituted. Reader arc is recorded separately.',
        'seconds':time.monotonic()-t0,'label_statistics':label_statistics(data.q['states'],data.q['goals'],arrays['label_state']),
        'nearby_query_consistency':[],'extra':extra or {}}
    for width in data.cfg['condition_group_widths_m']:
        metadata['nearby_query_consistency'].append(grouped_consistency(data.q['states'][:500000],data.q['goals'][:500000],
            arrays['label_state'][:500000],width,data.cfg['condition_group_minimum_size']))
    metadata['teacher_version']=sha(root/'label_source_manifest.json')+':'+data.cfg['query_sha256']+':'+condition
    write(out/'metadata.json',metadata);write(out/'status.json',{'status':'completed','updated_at':stamp(),'pid':os.getpid(),'queries':data.n_queries})
    return metadata


def generate(root,condition,limit=None):
    data=Inputs(root);root=data.root
    if condition not in data.cfg['new_label_conditions']:raise ValueError('Unregistered label condition')
    if limit is not None:raise ValueError('Do not shrink the formal shared query bank; use benchmark action for timing')
    out=root/'labels'/condition;out.mkdir(parents=True,exist_ok=False);t0=time.monotonic();arrays=empty_arrays(data)
    write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'queries_completed':0})
    if condition=='TA4':
        prefix=original_arc_prefix(data.obs,data.terminals);target=arc_target_indices(prefix,data.si,data.gi,4.)
        arrays['label_state'][:]=data.obs[target];arrays['label_node_id'][:]=data.node_ids[target]
        arrays['source_label_index'][:]=target;arrays['elapsed_record_steps'][:]=target-data.si
        arrays['readout_arc_m'][:]=prefix[target]-prefix[data.si];arrays['geometric_length'][:]=prefix[data.gi]-prefix[data.si]
        active=target<data.gi
        if np.any(arrays['readout_arc_m'][active]<4.-1e-10) or np.any(prefix[target[active]-1]-prefix[data.si[active]]>=4.):
            raise ValueError('TA4 first-crossing contract failed')
        return save_label_result(data,condition,arrays,{'type':'raw_index_interval','inputs':'state_index..source_label_index; raw data and terminal identities pinned'},t0,
            {'arc_overshoot_m':statistics(arrays['readout_arc_m'][active]-4.),'endpoint_before_4m':int(np.sum(arrays['readout_arc_m']<4.))})
    if condition in ('W4','LE4'):
        event_offsets=np.zeros(data.n_queries+1,np.int64);events=array('q');deleted_fraction=np.zeros(data.n_queries,np.float32)
        state_differences=array('f')
        for i,(start,goal) in enumerate(zip(data.si,data.gi)):
            path,times,witness=compress_walk(data.node_ids[start:goal+1],int(start));walk_count=len(path)
            if condition=='LE4':
                path,times,witness,removed=erase_loops(path,times,witness)
                events.extend(removed.ravel());event_offsets[i+1]=len(events)//3
                state_differences.extend(np.linalg.norm(data.obs[removed[:,1]]-data.obs[removed[:,0]],axis=1))
                deleted_fraction[i]=(walk_count-len(path))/max(1,walk_count-1)
            # Check every retained edge against its specific actual transition.
            if len(witness) and (not np.array_equal(data.node_ids[witness],path[:-1]) or
                                 not np.array_equal(data.node_ids[witness+1],path[1:]) or np.any(data.terminals[witness])):
                raise ValueError('Loop/walk edge witness invalid')
            label,node,length,at=read_route(data.q['states'][i],data.q['goals'][i],path,data.nodes,4.)
            arrays['label_state'][i]=label;arrays['label_node_id'][i]=node;arrays['readout_arc_m'][i]=length
            # Common route semantics truncate at the first occurrence of the goal node.
            goal_at=int(np.flatnonzero(path==path[-1])[0]);used_path=path[:goal_at+1]
            arrays['geometric_length'][i]=full_length(data.q['states'][i],data.q['goals'][i],used_path,data.nodes)
            arrays['source_label_index'][i]=data.gi[i] if node==path[-1] else times[at]
            arrays['elapsed_record_steps'][i]=arrays['source_label_index'][i]-start
            arrays['path_edges'][i]=len(used_path)-1
            if i%10000==0:write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'queries_completed':i,'seconds':time.monotonic()-t0})
        extra={}
        if condition=='LE4':
            np.savez_compressed(out/'loop_events.npz',query_offsets=event_offsets,
                raw_start_end_removed_node_count=np.asarray(events,np.int64).reshape(-1,3),
                endpoint_xy_difference=np.asarray(state_differences,np.float32),node_deletion_fraction=deleted_fraction)
            extra={'loop_event_count':len(events)//3,'event_cache_sha256':sha(out/'loop_events.npz'),
                   'node_deletion_fraction':statistics(deleted_fraction),'deleted_interval_endpoint_xy_difference':statistics(np.asarray(state_differences)),
                   'scope':'Intervals may nest; their durations must not simply be summed as uniquely removed physical time.'}
        return save_label_result(data,condition,arrays,{'type':'raw_query_node_walk','index_cache_sha256':sha(root/'analysis/recording_index.npz'),
            'rule':'compress_walk; erase_loops for LE4; raw t..tg, exact retained edge witnesses reconstructed by the frozen routine'},t0,extra)
    if condition=='G4':
        hops=np.load(root/'labels/graph/next_hop.npy',mmap_mode='r')
        for i,(start,goal) in enumerate(zip(arrays['state_node'],arrays['goal_node'])):
            path=recover_path(hops[goal],start,goal)
            if not len(path):raise ValueError('G4 path missing despite raw ordered witness')
            label,node,length,_=read_route(data.q['states'][i],data.q['goals'][i],path,data.nodes,4.)
            arrays['label_state'][i]=label;arrays['label_node_id'][i]=node;arrays['readout_arc_m'][i]=length
            arrays['geometric_length'][i]=full_length(data.q['states'][i],data.q['goals'][i],path,data.nodes)
            evidence=data.route_evidence(path)
            for key in ['path_edges','min_edge_count','mean_edge_count','minimum_episode_switches','common_supporting_episodes']:
                arrays[key][i]=evidence['edges' if key=='path_edges' else key]
            if i%10000==0:write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'queries_completed':i,'seconds':time.monotonic()-t0})
        return save_label_result(data,condition,arrays,{'type':'canonical_all_data_graph','next_hop_sha256':sha(root/'labels/graph/next_hop.npy'),
            'edge_source_cache_sha256':sha(root/'analysis/recording_index.npz'),
            'edge_witness_rule':'Reconstruct edge IDs; episode support sets in recording_index; minimum-switch contiguous segments choose smallest supporting episode, then earliest witnessed transition in that episode.'},t0,
            {'minimum_episode_switches':statistics(arrays['minimum_episode_switches']),
             'paths_with_positive_minimum_switches':int(np.sum(arrays['minimum_episode_switches']>0)),
             'scope':'Positive switch count is required for this selected canonical abstract path; another equally good or longer single-record path may exist. SPOOL4 is needed for a system-level claim.'})
    # S4: all-pairs route caches on each episode's visited nodes. The compact
    # caches also permit exhaustive SPOOL4 later without resampling episodes.
    cache=root/'labels/episode_graphs';cache.mkdir(exist_ok=False);cache_rows=[]
    for ep in range(data.n_episodes):
        lo=data.index['episode_starts'][ep];hi=data.index['episode_ends'][ep]
        local_nodes=np.unique(data.node_ids[lo:hi+1]);edge_ids=data.index['edge_episode_edge'][data.index['edge_episode_episode']==ep]
        a=np.searchsorted(local_nodes,data.graph['edge_from'][edge_ids]);b=np.searchsorted(local_nodes,data.graph['edge_to'][edge_ids])
        distance,hops=canonical_paths(len(local_nodes),a,b,data.graph['edge_cost'][edge_ids],np.arange(len(local_nodes)),
                                     data.cfg['equal_path_atol'],data.cfg['equal_path_rtol'])
        path=cache/f'episode_{ep:03d}.npz';np.savez_compressed(path,nodes=local_nodes,edge_ids=edge_ids,distances=distance,next_hop=hops)
        cache_rows.append({'episode':ep,'nodes':len(local_nodes),'edges':len(edge_ids),'file':path.name,'sha256':sha(path)})
        for i in np.flatnonzero(data.ep==ep):
            start=np.searchsorted(local_nodes,arrays['state_node'][i]);goal=np.searchsorted(local_nodes,arrays['goal_node'][i])
            node_path=local_nodes[recover_path(hops[goal],start,goal)]
            if not len(node_path):raise ValueError('S4 path missing despite same-episode witness')
            label,node,length,_=read_route(data.q['states'][i],data.q['goals'][i],node_path,data.nodes,4.)
            arrays['label_state'][i]=label;arrays['label_node_id'][i]=node;arrays['readout_arc_m'][i]=length
            arrays['geometric_length'][i]=full_length(data.q['states'][i],data.q['goals'][i],node_path,data.nodes)
            evidence=data.route_evidence(node_path,ep)
            for key in ['path_edges','min_edge_count','mean_edge_count','minimum_episode_switches','common_supporting_episodes']:
                arrays[key][i]=evidence['edges' if key=='path_edges' else key]
        if ep%10==0:write(out/'status.json',{'status':'running','updated_at':stamp(),'pid':os.getpid(),'episodes_completed':ep+1,'seconds':time.monotonic()-t0})
    write(cache/'manifest.json',cache_rows)
    return save_label_result(data,condition,arrays,{'type':'complete_query_episode_graph','episode_cache_manifest_sha256':sha(cache/'manifest.json'),
        'edge_source_cache_sha256':sha(root/'analysis/recording_index.npz'),
        'edge_witness_rule':'Every retained route edge has an observed transition in query episode; earliest such source index is recoverable from edge_episode_first_index.'},t0,
        {'episode_graphs':len(cache_rows),'all_retained_edges_episode_witnessed':True})
