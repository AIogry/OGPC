"""Fixed offline candidate pool and shared endpoint metric for Phase B."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from impls.runtime.artifacts import read, sha
from impls.legacy.utils.supervision_decomposition import recover_path, read_route


class GraphTeacher:
    def __init__(self,root):
        self.root=Path(root)
        cfg=read(self.root/'config.json')
        if sha(self.root/'inputs/graph.npz')!=cfg['graph_sha256']:raise ValueError('Shared candidate graph changed')
        with np.load(self.root/'inputs/graph.npz') as z:self.graph={k:z[k] for k in z.files}
        self.nodes=self.graph['nodes'];self.tree=cKDTree(self.nodes)
        self.dictionary={tuple(x):i for i,x in enumerate(self.graph['node_bins'])}
        self.distances=np.load(self.root/'labels/graph/distances.npy',mmap_mode='r')
        self.hops=np.load(self.root/'labels/graph/next_hop.npy',mmap_mode='r')
        self.D_max=float(self.distances[np.isfinite(self.distances)].max()+6.)

    def attach(self,points):
        points=np.asarray(points);shape=points.shape[:-1];flat=points.reshape(-1,2)
        nearest_distance,nearest=self.tree.query(flat)
        bins=np.floor(flat/.5).astype(np.int64)
        ids=np.asarray([self.dictionary.get(tuple(b),int(n)) for b,n in zip(bins,nearest)],np.int32)
        fallback=np.asarray([tuple(b) not in self.dictionary for b in bins],bool)
        distances=np.linalg.norm(flat-self.nodes[ids],axis=1)
        return ids.reshape(shape),distances.reshape(shape),fallback.reshape(shape),nearest_distance.reshape(shape)

    def route(self,state,goal):
        sn,sd,sf,_=self.attach(np.asarray(state)[None]);gn,gd,gf,_=self.attach(np.asarray(goal)[None])
        path=recover_path(self.hops[int(gn[0])],int(sn[0]),int(gn[0]))
        if len(path):label,node,arc,_=read_route(state,goal,path,self.nodes,4.);reason=None
        else:label=np.asarray(goal).copy();node=int(gn[0]);arc=None;reason='unreachable_graph_pair_use_original_goal'
        return {'target':np.asarray(label,np.float32),'node_id':int(node),'path':path,
                'start_node':int(sn[0]),'goal_node':int(gn[0]),'readout_arc_m':arc,
                'start_attachment_distance':float(sd[0]),'goal_attachment_distance':float(gd[0]),
                'start_attachment_fallback':bool(sf[0]),'goal_attachment_fallback':bool(gf[0]),'route_fallback':reason}

    def candidates(self,state,goal):
        state=np.asarray(state);goal=np.asarray(goal);reference=self.route(state,goal)
        sn=reference['start_node'];local=self.distances[:,sn]
        available=np.flatnonzero((local>=2.)&(local<=6.)&(self.graph['node_counts']>=1))
        available=available[available!=reference['node_id']]
        heading=float(np.arctan2(goal[1]-state[1],goal[0]-state[0]));delta=self.nodes[available]-state
        angle=(np.arctan2(delta[:,1],delta[:,0])-heading+np.pi)%(2*np.pi)-np.pi
        sector=np.minimum(6,np.floor((angle+np.pi)/(2*np.pi/7)).astype(int))
        def order(ids):
            return ids[np.lexsort((ids,-self.graph['node_counts'][ids],np.abs(local[ids]-4.)))]
        selected=[]
        for k in range(7):
            ids=available[sector==k]
            if len(ids):selected.append(int(order(ids)[0]))
        if len(selected)<7:
            rest=available[~np.isin(available,selected)]
            selected.extend(map(int,order(rest)[:7-len(selected)]))
        selected=sorted(selected)
        path=reference['path']
        if len(path):path=path[:int(np.flatnonzero(path==reference['node_id'])[0])+1]
        rows=[{'candidate_id':0,'node_id':reference['node_id'],'target':reference['target'],
               'local_graph_distance':float(local[reference['node_id']]),'support':int(self.graph['node_counts'][reference['node_id']]),
               'path_node_ids':path.tolist(),'G4_reference':True,'route_fallback':reference['route_fallback']}]
        for node in selected:
            path=recover_path(self.hops[node],sn,node)
            rows.append({'candidate_id':node+1,'node_id':node,'target':self.nodes[node].copy(),
                'local_graph_distance':float(local[node]),'support':int(self.graph['node_counts'][node]),
                'path_node_ids':path.tolist(),'G4_reference':False,'route_fallback':None})
        if len({r['node_id'] for r in rows})!=len(rows):raise ValueError('Candidate node duplication')
        targets=np.asarray([r['target'] for r in rows])
        if len(targets)>1:
            d=np.linalg.norm(targets[:,None]-targets[None,:],axis=-1);np.fill_diagonal(d,np.inf)
            if d.min()<1e-6:raise ValueError('Distinct node candidates duplicate a physical target')
        return rows,reference

    def endpoint_distance(self,points,goal,reached=None):
        points=np.asarray(points);goal=np.asarray(goal)
        node,attachment,_,_=self.attach(points)
        goal_node,goal_attachment,_,_=self.attach(goal[None])
        distance=attachment+self.distances[int(goal_node[0]),node]+float(goal_attachment[0])
        distance=np.minimum(np.where(np.isfinite(distance),distance,self.D_max),self.D_max)
        arrived=np.linalg.norm(points-goal,axis=-1)<=1.
        if reached is not None:arrived|=np.asarray(reached,bool)
        return np.where(arrived,0.,distance)


def ranking_choices(geometric_scores,model_scores,reliable):
    """Inputs follow G4-first, then increasing candidate-ID order."""
    g=np.asarray(geometric_scores,float);m=np.asarray(model_scores,float);mask=np.asarray(reliable,bool)
    if not np.isfinite(g).all() or not np.isfinite(m).all():raise FloatingPointError('Nonfinite candidate scores')
    def choice(scores,allowed):
        ids=np.flatnonzero(allowed)
        if not len(ids):return 0,True
        best=np.max(scores[ids]);tie=ids[np.abs(scores[ids]-best)<=1e-9]
        return int(tie[0]),False
    return {name:{'index':i,'fallback_to_G4':fallback} for name,(i,fallback) in {
        'PG0':choice(g,np.ones(len(g),bool)),'PG1':choice(g,mask),
        'PM0':choice(m,np.ones(len(m),bool)),'PM1':choice(m,mask)}.items()}
