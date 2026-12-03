"""Observed event chains, opportunity strata and record-supported graph reachability."""
from collections import Counter,defaultdict,deque
from itertools import product
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order


def velocity_cuts(events):
    values=np.asarray([e['speed'] for e in events if np.isfinite(e['speed'])])
    if not len(values):return []
    cuts=np.unique(np.quantile(values,[.25,.5,.75],method='linear'))
    return cuts[(cuts>values.min())&(cuts<values.max())].tolist()


def speed_layer(speed,cuts):
    return 'unknown' if not np.isfinite(speed) else str(int(np.searchsorted(cuts,speed,side='right')))


def opportunities(features,grid,cuts):
    groups=defaultdict(list)
    for visit in features['visits']:
        groups[visit['entry']['section']].append(visit)
    records=[]
    for section,(origin,cell) in enumerate(grid.sections):
        if not grid.junction(cell):continue
        items=groups[section]
        for layer in [None,*map(str,range(len(cuts)+1)),'unknown']:
            chosen=items if layer is None else [v for v in items if speed_layer(v['speed'],cuts)==layer]
            states=Counter(v['status'] for v in chosen)
            exits=Counter(str(v['exit_cell']) for v in chosen if v['exit_cell'] is not None)
            steps=[v['steps'] for v in chosen if v['status'] in ('completed','return')]
            records.append(dict(statistic=6 if layer is None else 8,instance_id=section,layer=layer,
                events=len(chosen),episodes=len({v['episode'] for v in chosen}),completed=states['completed'],
                returned=states['return'],censored=states['censored'],invalid=states['invalid'],
                exits=dict(exits),steps=steps,completed_steps_n=len(steps)))
    return records


def chain_support(features):
    outgoing=defaultdict(set);starts=defaultdict(list)
    edge_events=Counter();edge_ids=defaultdict(set)
    for episode in features['episodes']:
        events=episode['events']
        for index,event in enumerate(events):
            starts[event['section']].append((episode,index))
            if index+1<len(events) and events[index+1]['segment']==event['segment']:
                outgoing[event['section']].add(events[index+1]['section'])
                edge=(event['section'],events[index+1]['section'])
                edge_events[edge]+=1;edge_ids[edge].add(episode['episode'])
    def paths(prefix,remaining):
        if not remaining:
            yield prefix;return
        for following in sorted(outgoing[prefix[-1]]):yield from paths(prefix+[following],remaining-1)
    for first in sorted(outgoing):
        for hops in (2,3):
            for path in paths([first],hops):
                counts=Counter();support=defaultdict(set);prefix_counts=[0]*(hops+1);prefix_ids=[set() for _ in path]
                for episode,index in starts[first]:
                    events=episode['events'];segment=events[index]['segment'];status='matched'
                    for offset,expected in enumerate(path):
                        if index+offset>=len(events):
                            # A break after the last observed event is distinct from file truncation.
                            status='invalid' if any(q['episode']==episode['episode'] and q['row0']>=events[-1]['row0'] for q in features['quality']) else 'censored'
                            break
                        actual=events[index+offset]
                        if actual['segment']!=segment:status='invalid';break
                        if actual['section']!=expected:status='deviated';break
                        prefix_counts[offset]+=1;prefix_ids[offset].add(episode['episode'])
                    counts[status]+=1;support[status].add(episode['episode'])
                yield dict(statistic=7,instance_id='>'.join(map(str,path)),hops=hops,sections=path,
                    opportunities=len(starts[first]),opportunity_episodes=len({e['episode'] for e,_ in starts[first]}),
                    counts=dict(counts),episode_support={k:len(v) for k,v in support.items()},
                    independent_edges=[dict(events=edge_events[a,b],episodes=len(edge_ids[a,b])) for a,b in zip(path,path[1:])],
                    prefix_events=prefix_counts,prefix_episodes=list(map(len,prefix_ids)))


def base_edges(features,section_count):
    edges=defaultdict(set)
    for episode in features['episodes']:
        owner=episode['episode'];head=section_count+2*owner;tail=head+1
        events=episode['events']
        for a,b in zip(events,events[1:]):
            if a['segment']==b['segment']:edges[a['section'],b['section']].add(owner)
        if events:
            if events[0]['segment']==0:edges[head,events[0]['section']].add(owner)
            later_break=any(q['episode']==owner and q['row0']>=events[-1]['row0'] for q in features['quality'])
            if not later_break:edges[events[-1]['section'],tail].add(owner)
        elif not episode['broken']:
            edges[head,tail].add(owner)
    return edges


def graph_csr(edges,joins,section_count,episode_count,removed=()):
    removed=set(removed)
    pairs={edge for edge,support in edges.items() if support-removed}
    pairs.update((section_count+2*a+1,section_count+2*b) for a,b in joins if a not in removed and b not in removed)
    forbidden={section_count+2*e+i for e in removed for i in (0,1)}
    pairs=sorted((a,b) for a,b in pairs if a not in forbidden and b not in forbidden)
    n=section_count+2*episode_count
    if not pairs:return csr_matrix((n,n),dtype=np.int8)
    a,b=np.asarray(pairs).T
    return csr_matrix((np.ones(len(pairs),dtype=np.int8),(a,b)),shape=(n,n))


def reachability(graph,section_count):
    result=np.zeros((section_count,section_count),bool)
    for source in range(section_count):
        reached=breadth_first_order(graph,source,directed=True,return_predecessors=False)
        result[source,reached[reached<section_count]]=True
        result[source,source]=False
    return result


def canonical_paths(graph,source):
    predecessor={source:None};queue=deque([source])
    while queue:
        current=queue.popleft()
        for dest in graph.indices[graph.indptr[current]:graph.indptr[current+1]]:
            dest=int(dest)
            if dest not in predecessor:
                predecessor[dest]=current;queue.append(dest)
    return predecessor


def removal_order(graph,base,augmented,edges,section_count):
    participation=Counter();witnesses=[]
    for source in range(section_count):
        goals=np.flatnonzero(augmented[source]&~base[source])
        if not len(goals):continue
        predecessor=canonical_paths(graph,source)
        for dest in goals:
            path=[int(dest)]
            while path[-1]!=source:path.append(predecessor[path[-1]])
            path.reverse();owners=set();joins=[]
            for a,b in zip(path,path[1:]):
                if a>=section_count and b>=section_count and (a-section_count)%2==1 and (b-section_count)%2==0:
                    pair=((a-section_count)//2,(b-section_count)//2);owners.update(pair);joins.append(pair)
            participation.update(owners)
            witnesses.append(dict(source=source,destination=int(dest),path=path,joins=joins))
    exclusive=Counter(next(iter(support)) for (a,b),support in edges.items() if a<section_count and b<section_count and len(support)==1)
    owners=set(participation)|set(exclusive)
    ordered=sorted(owners,key=lambda e:(-participation[e],-exclusive[e],e))
    return ordered,witnesses,[dict(episode=e,new_pairs=participation[e],exclusive_edges=exclusive[e]) for e in ordered]
