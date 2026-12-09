"""Directed empirical connectivity from observed training transitions only."""
from collections import OrderedDict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from .common import read,write,sha256,stamp


def build(root):
    root=Path(root);out=root/'data_graph'
    if out.exists():raise FileExistsError(out)
    config=read(root/'config.json');record=read(root/'inventory.json')['selected'][0]
    flags=read(Path(record['artifacts'])/'flags.json');path=Path(flags['dataset_dir'])/(record['env']+'.npz')
    with np.load(path,allow_pickle=False) as z:
        states=np.asarray(z['observations'],np.float32);terminal=np.asarray(z['terminals'],bool)
    if states.shape[1]!=2 or not terminal[-1]:raise ValueError('Expected complete PointMaze training trajectories.')
    width=float(config['graph_bin_width']);bins=np.floor(states/width).astype(np.int32)
    unique,inverse,counts=np.unique(bins,axis=0,return_inverse=True,return_counts=True);n=len(unique)
    means=np.stack([np.bincount(inverse,weights=states[:,i],minlength=n)/counts for i in range(2)],axis=1)
    squared=np.sum((states-means[inverse])**2,axis=1);order=np.lexsort((squared,inverse))
    first=np.r_[True,np.diff(inverse[order])!=0];rep_indices=order[first];nodes=states[rep_indices]
    if not np.array_equal(inverse[rep_indices],np.arange(n)):raise ValueError('Representative ordering error.')
    ids=np.flatnonzero(~terminal);src=inverse[ids];dst=inverse[ids+1];cross=src!=dst
    packed,count=np.unique(src[cross]*np.int64(n)+dst[cross],return_counts=True)
    keep=count>=config['graph_min_edge_observations'];packed,count=packed[keep],count[keep]
    a,b=packed//n,packed%n;cost=np.maximum(np.linalg.norm(nodes[a]-nodes[b],axis=1),1e-6)
    matrix=csr_matrix((cost,(a,b)),shape=(n,n));components,labels=connected_components(matrix,directed=True,connection='strong')
    ends=np.flatnonzero(terminal);episode=np.searchsorted(ends,np.arange(len(states))).astype(np.int32);ne=len(ends)
    key=inverse*np.int64(ne)+episode;order=np.argsort(key,kind='stable');start=np.r_[0,np.flatnonzero(np.diff(key[order]))+1]
    keys=key[order[start]];first_index=np.minimum.reduceat(order,start);last_index=np.maximum.reduceat(order,start)
    support_node=keys//ne;support_episode=keys%ne;ptr=np.r_[0,np.cumsum(np.bincount(support_node,minlength=n))]
    out.mkdir(parents=True)
    np.savez_compressed(out/'graph.npz',nodes=nodes,node_bins=unique,node_counts=counts,representative_indices=rep_indices,
       edge_from=a,edge_to=b,edge_cost=cost,edge_observations=count,component=labels,
       support_ptr=ptr,support_episode=support_episode,first_index=first_index,last_index=last_index)
    meta={'created_at':stamp(),'training_file':str(path),'training_sha256':sha256(path),'nodes':n,
      'directed_edges':len(a),'strong_components':int(components),'largest_strong_component_fraction':float(np.bincount(labels).max()/n),
      'bin_width_m':width,'minimum_observed_edge_count':config['graph_min_edge_observations'],
      'recorded_transition_xy_displacement_quantiles':np.quantile(np.linalg.norm(states[ids+1]-states[ids],axis=1),[0,.5,.99,1]),
      'graph_sha256':sha256(out/'graph.npz'),
      'scope':'Nodes merge training observations in fixed XY bins; representatives are actual observations. Directed edges require an observed nonterminal transition. No validation observations, map, test outcome or simulator query builds the graph. Node merging/attachment can create optimistic connectivity; this is not a true dynamics or shortest-path certificate.'}
    write(out/'metadata.json',meta);return meta


class EmpiricalGraph:
    def __init__(self,root):
        root=Path(root);self.meta=read(root/'data_graph/metadata.json')
        path=root/'data_graph/graph.npz'
        if sha256(path)!=self.meta['graph_sha256']:raise ValueError('Empirical graph changed.')
        with np.load(path) as z:self.data={k:z[k] for k in z.files}
        self.nodes=self.data['nodes'];n=len(self.nodes);self.tree=cKDTree(self.nodes)
        self.reverse=csr_matrix((self.data['edge_cost'],(self.data['edge_to'],self.data['edge_from'])),shape=(n,n))
        self.edge_counts={(int(a),int(b)):int(c) for a,b,c in zip(self.data['edge_from'],self.data['edge_to'],self.data['edge_observations'])}
        self.cache=OrderedDict()

    def field(self,goal_node):
        key=int(goal_node)
        if key not in self.cache:
            self.cache[key]=dijkstra(self.reverse,directed=True,indices=key,return_predecessors=True)
            if len(self.cache)>96:self.cache.popitem(last=False)
        self.cache.move_to_end(key);return self.cache[key]

    def pair(self,state,goal):
        sd,sn=self.tree.query(np.asarray(state)[:2]);gd,gn=self.tree.query(np.asarray(goal)[:2]);dist,pred=self.field(gn)
        p=self.data['support_ptr'];si=slice(p[sn],p[sn+1]);gi=slice(p[gn],p[gn+1])
        _,ix,iy=np.intersect1d(self.data['support_episode'][si],self.data['support_episode'][gi],return_indices=True)
        joint=np.sum(self.data['first_index'][si][ix]<self.data['last_index'][gi][iy])
        path_counts=[];current=int(sn)
        if np.isfinite(dist[sn]):
            while current!=gn:
                nxt=int(pred[current]);path_counts.append(self.edge_counts[current,nxt]);current=nxt
        return {'start_attachment_m':float(sd),'goal_attachment_m':float(gd),'graph_distance_m':float(dist[sn]),
          'graph_reachable':bool(np.isfinite(dist[sn])),'same_trajectory_coarse_witnesses':int(joint),
          'path_min_observed_edge_count':min(path_counts) if path_counts else None,
          'path_median_observed_edge_count':float(np.median(path_counts)) if path_counts else None,
          'start_node_observations':int(self.data['node_counts'][sn]),'goal_node_observations':int(self.data['node_counts'][gn])}

    def command(self,state,goal,lookahead=4.,reference=False):
        _,sn=self.tree.query(np.asarray(state)[:2]);_,gn=self.tree.query(np.asarray(goal)[:2]);dist,pred=self.field(gn)
        if not np.isfinite(dist[sn]):return np.asarray(goal).copy(),False
        if sn==gn:return np.asarray(goal).copy(),True
        point=np.asarray(state)[:2];total=0.;current=int(sn)
        for _ in range(len(self.nodes)):
            nxt=int(pred[current])
            if nxt<0:return np.asarray(goal).copy(),False
            vertex=self.nodes[nxt];total+=float(np.linalg.norm(vertex-point));point=vertex;current=nxt
            if current==gn:return np.asarray(goal).copy(),True
            if reference or total>=lookahead:return vertex.copy(),True
        raise RuntimeError('Positive-cost predecessor chain cycled.')
