"""Empirical XY graph lookup and observed directed-edge construction."""
from pathlib import Path
import math
import numpy as np
from scipy.spatial import cKDTree
from impls.graphs.paths import map_observations
from impls.runtime.artifacts import read, sha

class EmpiricalGraph:
    def __init__(self,root, *, bin_width=.5, attach_limit=1.):
        if not math.isfinite(bin_width) or bin_width <= 0 or not math.isfinite(attach_limit) or attach_limit <= 0:
            raise ValueError('Graph width and attachment limit must be finite and positive')
        self.bin_width = float(bin_width)
        self.attach_limit = float(attach_limit)
        folder = Path(root)/'data_graph'
        with np.load(folder/'graph.npz') as data:
            self.nodes=data['nodes']; self.bins=data['node_bins']; self.max_edge=float(data['edge_cost'].max(initial=0))
        self.distance=np.load(folder/'distance_by_goal.npy',mmap_mode='r')
        self.hop=np.load(folder/'next_by_goal.npy',mmap_mode='r')
        self.tree=cKDTree(self.nodes)
        self.lower=self.bins.min(0); self.upper=self.bins.max(0); self.lookup=np.full(self.upper-self.lower+1,-1,np.int32)
        self.lookup[tuple((self.bins-self.lower).T)]=np.arange(len(self.nodes))


    def attach(self, xy, limit=None):
        limit = self.attach_limit if limit is None else limit
        xy=np.asarray(xy)
        bins=np.floor(xy/self.bin_width).astype(np.int64); inside=np.all((bins>=self.lower)&(bins<=self.upper),axis=1)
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



class RouteGraph:
    """Geometry and all-pairs distances stay in XY. Commands retain full observations."""

    def __init__(self, root, body, *, bin_width=.5, attach_limit=1.):
        self._load(Path(root) / 'inputs' / body,bin_width=bin_width,attach_limit=attach_limit)

    def _load(self, inputs, *, bin_width=.5, attach_limit=1.):
        self.graph = EmpiricalGraph(inputs,bin_width=bin_width,attach_limit=attach_limit)
        self.representatives = np.load(inputs / 'data_graph/representatives.npy', mmap_mode='r')
        if not np.array_equal(self.representatives[:, :2], self.graph.nodes):
            raise ValueError('XY and full observation representatives differ')

    def commands(self, states, goals, lookahead=4.):
        states, goals = np.asarray(states), np.asarray(goals)
        if states.ndim != 2 or states.shape != goals.shape or states.shape[1] != self.representatives.shape[1]:
            raise ValueError('Expect equal batches of full state and goal observations')
        graph = self.graph
        sxy, gxy = states[:, :2], goals[:, :2]
        start, ss = graph.attach(sxy)
        end, gs = graph.attach(gxy)
        _, selected, length, fallback = graph.global_labels(sxy, gxy, start, end, lookahead=lookahead)
        intermediate = (~fallback) & (selected != end)
        commands = goals.copy()
        commands[intermediate] = self.representatives[selected[intermediate]]
        return commands, {
            'start_node': start, 'goal_node': end, 'start_status': ss, 'goal_status': gs,
            'no_path': fallback & (start >= 0) & (end >= 0), 'fallback': fallback,
            'landmark_node': selected, 'route_span_m': length,
        }


def _build_edges(states, terminals, bin_width=.5):
    if not math.isfinite(bin_width) or bin_width <= 0:
        raise ValueError('Graph width must be finite and positive')
    xy = states[:, :2]
    boxes, inverse, counts = np.unique(np.floor(xy / bin_width).astype(np.int32), axis=0,
                                       return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    n = len(boxes)
    centers = np.stack([np.bincount(inverse, weights=x, minlength=n) / counts for x in xy.T], axis=1)
    error = np.sum((xy - centers[inverse]) ** 2, axis=1)
    order = np.lexsort((np.arange(len(xy)), error, inverse))
    representatives = order[np.r_[True, np.diff(inverse[order]) != 0]]
    nodes = xy[representatives]
    t = np.flatnonzero(~terminals)
    a, b = inverse[t], inverse[t + 1]
    cross = a != b
    packed, support = np.unique(a[cross] * np.int64(n) + b[cross], return_counts=True)
    a, b = np.divmod(packed, n)
    costs = np.maximum(np.linalg.norm(nodes[a] - nodes[b], axis=1), 1e-6)
    return dict(nodes=nodes, node_bins=boxes, node_counts=counts, representative_indices=representatives,
                edge_from=a, edge_to=b, edge_cost=costs, edge_observations=support)


def _verify_edges(graph, states, terminals, bin_width=.5):
    ids = map_observations(states[:, :2], graph['node_bins'], bin_width)
    n = len(graph['nodes'])
    adjacent = (~terminals[:-1]) & (ids[:-1] != ids[1:])
    witnesses = np.flatnonzero(adjacent)
    edges, counts = np.unique(ids[witnesses].astype(np.int64) * n + ids[witnesses+1],
                              return_counts=True)
    if (not np.array_equal(edges, graph['edge_from'] * np.int64(n) + graph['edge_to'])
            or not np.array_equal(counts, graph['edge_observations'])):
        raise ValueError('Observed nonterminal transitions do not reproduce edge identities and counts')
    if not np.array_equal(states[graph['representative_indices'], :2], graph['nodes']):
        raise ValueError('Representative rows differ from graph coordinates')


def load_variant(descriptor, condition):
    root=Path(descriptor['path'])
    if (sha(root/'summary.json')!=descriptor['summary_sha256']
            or sha(root/'construction.json')!=descriptor['construction_sha256']):
        raise ValueError('Graph metadata differs from the registered descriptor')
    summary=read(root/'summary.json')
    if summary['graph_bin_m'] != condition['graph_bin_m'] or any(
            sha(root/name)!=digest for name,digest in summary['files'].items()):
        raise ValueError('Graph resolution or arrays differ from the selected condition')
    route=RouteGraph.__new__(RouteGraph)
    route._load(root,bin_width=condition['graph_bin_m'],attach_limit=condition['attach_limit_m'])
    route.identity=descriptor['summary_sha256']
    return route
