"""Empirical routes and matched query distributions for PointMaze-Giant-Stitch."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from impls.utils.baseline_support import read, sha, stamp, use_local_diagnostics, write
from impls.utils.supervision_decomposition import (canonical_paths, episode_layout,
    map_observations, read_route, recover_path, statistics)


def build_graph(root, cfg, diagnostics=None):
    root = Path(root)
    use_local_diagnostics()
    from diagnostics.empirical_graph import build
    info = read(root/'protocol.json')['dataset_identity']['train']
    flags = read(root/'teacher/artifacts/flags.json')
    if Path(flags['dataset_dir'])/(flags['env_name']+'.npz') != Path(info['path']):
        raise ValueError('Teacher and training graph would use different data')
    # This is the original graph builder's input contract. It needs no teacher weights.
    write(root/'inventory.json', {'selected':[{'env': cfg['dataset'], 'artifacts': str(root/'teacher/artifacts')}],
                                  'purpose':'Graph builder input while the teacher is training.'})
    folder=root/'data_graph'
    if not (folder/'metadata.json').exists():
        build(root)
    with np.load(folder/'graph.npz') as data:
        nodes = data['nodes']; costs=data['edge_cost']
        if (len(nodes),len(costs)) != (3583,18918) or not np.isclose(costs.max(),1.052,atol=.001):
            raise ValueError('Unexpected empirical graph dimensions or edge lengths')
        d,h=canonical_paths(len(nodes),data['edge_from'],data['edge_to'],costs,np.arange(len(nodes)))
    np.save(folder/'distance_by_goal.npy',d);np.save(folder/'next_by_goal.npy',h)
    meta=read(folder/'metadata.json')
    assert meta['training_sha256']==info['sha256']
    write(folder/'paths.json',{'distances_sha256':sha(folder/'distance_by_goal.npy'),
        'next_by_goal_sha256':sha(folder/'next_by_goal.npy'),'max_edge_m':float(costs.max()),
        'finite_directed_pairs':int(np.isfinite(d).sum()),'tie_rule':'SciPy directed Dijkstra on sorted reverse CSR as in original G4.'})


class StitchGraph:
    def __init__(self,root):
        folder = Path(root)/'data_graph'
        with np.load(folder/'graph.npz') as data:
            self.nodes=data['nodes']; self.bins=data['node_bins']; self.max_edge=float(data['edge_cost'].max())
        self.distance=np.load(folder/'distance_by_goal.npy',mmap_mode='r')
        self.hop=np.load(folder/'next_by_goal.npy',mmap_mode='r')
        self.tree=cKDTree(self.nodes)
        self.lower=self.bins.min(0); self.upper=self.bins.max(0); self.lookup=np.full(self.upper-self.lower+1,-1,np.int32)
        self.lookup[tuple((self.bins-self.lower).T)]=np.arange(len(self.nodes))

    def attach(self, xy, limit=1.):
        xy=np.asarray(xy)
        bins=np.floor(xy/.5).astype(np.int64); inside=np.all((bins>=self.lower)&(bins<=self.upper),axis=1)
        ids=np.full(len(xy),-1,np.int32); ids[inside]=self.lookup[tuple((bins[inside]-self.lower).T)]
        status=np.zeros(len(xy),np.uint8)  # 0 actual bin, 1 nearest accepted, 2 unavailable
        empty=np.flatnonzero(ids<0)
        if len(empty):
            distance,near=self.tree.query(xy[empty]); ok=distance<=limit
            status[empty]=np.where(ok,1,2);ids[empty[ok]]=near[ok]
        return ids,status

    def global_labels(self,s,g,i,j,lookahead=4.):
        """Vectorized original read_route; the goal node always returns the actual requested goal."""
        result=g.copy(); chosen=j.copy();length=np.zeros(len(s));current=i.copy(); previous=s.copy()
        ok=(i>=0)&(j>=0)
        ok[ok]=np.isfinite(self.distance[j[ok],i[ok]])
        pending=np.flatnonzero(ok&(i!=j)); chosen[~ok]=-1
        for step in range(len(self.nodes)):
            if not len(pending):break
            nxt=self.hop[j[pending],current[pending]]
            if (nxt<0).any():raise ValueError('Broken finite shortest path')
            vertex=self.nodes[nxt]
            delta=vertex-previous[pending].astype(vertex.dtype) if step else vertex.astype(np.float64)-previous[pending].astype(np.float64)
            length[pending]+=np.linalg.norm(delta,axis=1)
            reached=nxt==j[pending]; stop=reached|(length[pending]>=lookahead)
            cross=pending[stop&~reached]; result[cross]=vertex[stop&~reached]
            chosen[pending[stop]]=nxt[stop]
            current[pending]=nxt;previous[pending]=vertex
            pending=pending[~stop]
        if len(pending):raise ValueError('Cyclic path')
        return result,chosen,length,~ok

    def local_labels(self,s,g,i,j,global_xy,global_node,global_fallback):
        """Use directed *outward* distances at the start. Rank far candidates by XY only."""
        eps=1e-5; batch=256
        out=g.copy(); selected=j.copy(); near=np.zeros(len(s),bool);fallback=np.zeros(len(s),bool)
        valid_global=(~global_fallback)
        delta=np.linalg.norm(s.astype(np.float64)-self.nodes[i],axis=1)
        order=np.argsort(i,kind='stable');cuts=np.r_[0,np.flatnonzero(np.diff(i[order]))+1,len(order)]
        for off,end in zip(cuts[:-1],cuts[1:]):
            rows=order[off:end]; sn=i[rows[0]];outward=self.distance[:,sn]
            # A bounded source-centered field, materialized from the shared distance cache.
            max_radius=4+delta[rows].max()+self.max_edge+eps
            nodes=np.flatnonzero((outward<=max_radius)&(np.arange(len(outward))!=sn))
            nodes=nodes[np.lexsort((nodes,np.abs(outward[nodes]-4.)))]
            for k in range(0,len(rows),batch):
                ids=rows[k:k+batch];r=4+delta[ids]+self.max_edge
                close=outward[j[ids]]<=r+eps
                near[ids]=close; c=ids[close];out[c]=global_xy[c];selected[c]=global_node[c]
                fallback[c]=global_fallback[c]; far=ids[~close];r=r[~close]
                if not len(far):continue
                # Independently verify each far global landmark is in this same local band.
                check=valid_global[far]; v=global_node[far[check]];gd=outward[v]
                if np.any((gd<4-delta[far[check]]-eps)|(gd>r[check]+eps)) or np.any(v==sn):
                    raise ValueError('Global landmark outside the local candidate set')
                band=(outward[nodes][None,:]>=(4-delta[far,None]-eps))&(outward[nodes][None,:]<=r[:,None]+eps)
                good=band.any(axis=1);fallback[far[~good]]=True;selected[far[~good]]=-1
                if good.any():
                    dist2=np.sum((g[far[good],None,:].astype(np.float64)-self.nodes[nodes])**2,axis=-1)
                    winner=nodes[np.argmin(np.where(band[good],dist2,np.inf),axis=1)]
                    out[far[good]]=self.nodes[winner];selected[far[good]]=winner
        return out,selected,near,fallback


class QuerySampler:
    def __init__(self,obs,term,graph):
        self.obs=obs; self.g=graph
        _,self.ends,self.ep=episode_layout(term)
        self.starts=np.flatnonzero(~term)
        self.node=map_observations(obs,graph.bins,.5)
        self.order=np.argsort(self.node,kind='stable'); count=np.bincount(self.node,minlength=len(graph.nodes))
        self.ptr=np.r_[0,np.cumsum(count)]; lo=self.order[self.ptr[:-1]];hi=self.order[self.ptr[1:]-1]
        self.epmin=self.ep[lo];self.epmax=self.ep[hi]
        self.eligible=[np.flatnonzero(np.isfinite(d)&(d>=8.)) for d in graph.distance.T]

    def draw(self,rng,replace):
        si=rng.choice(self.starts,len(replace)); own=rng.integers(si+1,self.ends[self.ep[si]]+1)
        mixed=own.copy();fallback=np.zeros(len(si),bool)
        for k in np.flatnonzero(replace):
            src=si[k];e=self.ep[src]; candidates=self.eligible[self.node[src]]
            def eligible(n):
                return (self.epmin[n]!=e or self.epmax[n]!=e) and np.sum((self.g.nodes[n]-self.obs[src]).astype(np.float64)**2)>4.
            n=None
            for _ in range(8):
                if not len(candidates):break
                proposed=candidates[rng.integers(len(candidates))]
                if eligible(proposed):n=proposed;break
            if n is None:
                supported=(self.epmin[candidates]!=e)|(self.epmax[candidates]!=e)
                valid=candidates[supported & (np.sum((self.g.nodes[candidates]-self.obs[src]).astype(np.float64)**2,axis=1)>4.)]
                if not len(valid):fallback[k]=True;continue
                n=rng.choice(valid)
            # Observation order in each node is chronological. Skip the whole start-record interval.
            members=self.order[self.ptr[n]:self.ptr[n+1]]
            ep_start=self.ends[e-1]+1 if e else 0
            left,right=np.searchsorted(members,[ep_start,self.ends[e]+1]); index=rng.integers(len(members)-right+left)
            mixed[k]=members[index+(right-left) if index>=left else index]
        return {'start':si,'same_goal':own,'mixed_goal':mixed,'requested_cross':replace.copy(),'cross_fallback':fallback}


def prepare(root,cfg,diagnostics=None):
    root=Path(root); build_graph(root,cfg); graph=StitchGraph(root)
    raw=read(root/'protocol.json')['dataset_identity']['train']
    with np.load(raw['path']) as z:
        obs=z['observations'].astype(np.float32); term=z['terminals'].astype(bool)
    sampler=QuerySampler(obs,term,graph); output=root/'inputs';output.mkdir(exist_ok=True)
    sets={}; train_pairs=None;redrawn=0
    for split,count,seed in [('train',cfg['training_queries'],cfg['query_train_seed']),('validation',cfg['validation_queries'],cfg['query_validation_seed'])]:
        rng=np.random.default_rng(seed);replace=np.zeros(count,bool);replace[rng.choice(count,count//2,replace=False)]=True
        q=sampler.draw(rng,replace)
        def pack(arm):return q['start'].astype(np.int64)*len(obs)+q[arm]
        if split=='train':train_pairs=np.union1d(pack('same_goal'),pack('mixed_goal'))
        else:
            while True:
                collision=np.isin(pack('same_goal'),train_pairs)|np.isin(pack('mixed_goal'),train_pairs)
                if not collision.any():break
                redrawn+=int(collision.sum());replacement=sampler.draw(rng,replace[collision]);
                for key in q:q[key][collision]=replacement[key]
        i=sampler.node[q['start']];q['start_episode']=sampler.ep[q['start']];q['start_node']=i
        q['replaced']=q['requested_cross']&~q['cross_fallback']
        s=obs[q['start']]
        for which in ('same','mixed'):
            gi=q[which+'_goal'];gn=sampler.node[gi];g=obs[gi];q[which+'_goal_episode']=sampler.ep[gi];q[which+'_goal_node']=gn
            q[which+'_graph_distance']=graph.distance[gn,i];q[which+'_euclidean_distance']=np.linalg.norm(g-s,axis=1)
            u,n,l,fb=graph.global_labels(s,g,i,gn)
            q[which+'_global_xy']=u;q[which+'_global_node']=n;q[which+'_global_route_span']=l;q[which+'_global_fallback']=fb
            if which=='mixed':
                lu,ln,near,lf=graph.local_labels(s,g,i,gn,u,n,fb)
                q.update(mixed_local_xy=lu,mixed_local_node=ln,mixed_local_near=near,mixed_local_fallback=lf)
                if not np.array_equal(u[near],lu[near]):raise ValueError('Near landmarks differ')
            probe=rng.choice(len(s),min(512,len(s)),replace=False)
            for k in probe:
                path=recover_path(graph.hop[gn[k]],i[k],gn[k]);expected=read_route(s[k],g[k],path,graph.nodes)[0] if len(path) else g[k]
                if not np.array_equal(expected,u[k]):raise ValueError('Global labels deviate from scalar frozen readout')
        crossed=q['start_episode']!=q['mixed_goal_episode']; assert np.array_equal(crossed,q['replaced'])
        assert np.all(q['mixed_graph_distance'][crossed]>=8.) and np.all(np.linalg.norm(graph.nodes[q['mixed_goal_node'][crossed]]-s[crossed],axis=1)>2.)
        path=output/(split+'.npz');np.savez_compressed(path,**q); changed=np.any(q['mixed_local_xy']!=q['mixed_global_xy'],axis=1); near=q['mixed_local_near']
        props={}
        for which in ('same','mixed'):
            props[which]={'graph_distance_m':statistics(q[which+'_graph_distance']),'euclidean_within_1m':float(np.mean(q[which+'_euclidean_distance']<=1.))}
        spans={}
        for which in ('same_global','mixed_global','mixed_local'):
            n=q[which+'_node'];valid=n>=0
            spans[which]={'euclidean_m':statistics(np.linalg.norm(q[which+'_xy']-s,axis=1)),
                'node_graph_distance_m':statistics(graph.distance[n[valid],i[valid]]),'fallbacks':int(q[which+'_fallback'].sum())}
        sets[split]={'rows':count,'sha256':sha(path),'requested_cross':int(replace.sum()),'actual_cross':int(crossed.sum()),
            'cross_fraction':float(crossed.mean()),'goal_sampling_fallbacks':int(q['cross_fallback'].sum()),'query_distribution':props,'landmark_spans':spans,
            'near_count':int(near.sum()),'near_match':float(np.mean(~changed[near])),'far_count':int((~near).sum()),
            'far_changed':int(changed[~near].sum()),'far_changed_fraction':float(changed[~near].mean()),'all_changed_fraction':float(changed.mean()),
            'far_global_in_candidate_band_checked':int((~near&~q['mixed_global_fallback']).sum())}
        print(split,count,'actual cross',crossed.sum(),'far changed',sets[split]['far_changed_fraction'],flush=True)
    np.savez(output/'normalization.npz',offset=obs.mean(axis=0),scale=obs.std(axis=0).clip(1.))
    write(output/'summary.json',{'completed_at':stamp(),'train_sha256':raw['sha256'],'splits':sets,'redrawn_validation_rows':redrawn,
        'train_validation_exact_index_pair_intersection':0,'normalization_sha256':sha(output/'normalization.npz')})
