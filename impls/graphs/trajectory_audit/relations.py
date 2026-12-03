"""Exact local relation predicates and original-row pairing witnesses."""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from impls.graphs.trajectory_audit.geometry import angle,EPS


def local_pairs(events,grid,actions,velocities,cfg,branch=False,visits=None,diagnostics=None,qpos=None):
    groups={}
    if branch:
        source=[v for v in visits if v['status']=='completed' and v['entry']['axis'] is not None]
        for v in source:groups.setdefault(v['entry']['section'],[]).append(v)
    else:
        for e in events:
            if e['axis'] is not None:groups.setdefault(e['section'],[]).append(e)
    count=round(cfg['local_window_m']/cfg['spacing_m'])
    strict=cfg.get('local_pair_rule','straight')=='straight'
    maximum=max(cfg['radius_cm'])/100
    for section,items in sorted(groups.items()):
        for left,right in combinations(items,2):
            a,b=(left['entry'],right['entry']) if branch else (left,right)
            if a['episode']==b['episode']:continue
            if branch and left['exit_cell']==right['exit_cell']:continue
            x,y=a['axis'],b['axis']
            ticks,ix,iy=np.intersect1d(x['ticks'],y['ticks'],return_indices=True)
            if not branch and cfg.get('statistics')==[1]:
                keep=np.abs(ticks)<=count;ticks,ix,iy=ticks[keep],ix[keep],iy[keep]
            if branch:
                keep=(ticks>=-count)&(ticks<=0);ticks,ix,iy=ticks[keep],ix[keep],iy[keep]
                if len(ticks)!=count+1 or ticks[0]!=-count or ticks[-1]!=0:continue
            if len(ticks)<count+1:continue
            distances=np.linalg.norm(x['xy'][ix]-y['xy'][iy],axis=1)
            if distances.min()>maximum+EPS:continue
            reasons=grid.pair_reasons(x['xy'][ix],y['xy'][iy])
            clear=np.array([reason is None for reason in reasons])
            if diagnostics is not None:
                unknown=~(np.isfinite(x['direction'][ix]).all(1)&np.isfinite(y['direction'][iy]).all(1))
                diagnostics['direction_unknown']=diagnostics.get('direction_unknown',0)+int((unknown&(distances<=maximum+EPS)).sum())
                for distance,reason in zip(distances,reasons):
                    if distance<=maximum+EPS:
                        key=reason or 'map_pass';diagnostics[key]=diagnostics.get(key,0)+1
            good=clear.copy()
            if not branch and strict:
                cosines=np.sum(x['direction'][ix]*y['direction'][iy],axis=1)
                good &= np.isfinite(cosines)&(cosines>=np.cos(np.deg2rad(cfg['angle_degrees']))-1e-12)
            windows=[]
            for begin in range(len(ticks)-count):
                stop=begin+count
                if ticks[stop]-ticks[begin]!=count or not good[begin:stop+1].all():continue
                if not branch and strict:
                    curves=[]
                    for window,index in [(x,ix),(y,iy)]:
                        direction=window['direction'][index[begin:stop+1]]
                        bearing=np.unwrap(np.arctan2(direction[:,1],direction[:,0]))
                        curves.append(float(np.degrees(np.abs(np.diff(bearing)).sum())))
                    if max(curves)>cfg['angle_degrees']+EPS:continue
                if not branch and not strict:
                    la=float(x['arc'][ix[stop]]-x['arc'][ix[begin]])
                    lb=float(y['arc'][iy[stop]]-y['arc'][iy[begin]])
                    if min(la,lb)<=EPS or max(la,lb)>cfg['local_length_ratio']*min(la,lb)+EPS:continue
                cost=float(distances[begin:stop+1].max())
                if cost<=maximum+EPS:
                    windows.append(dict(cost=cost,tick0=int(ticks[begin]),tick1=int(ticks[stop]),
                        a_arc=[float(x['arc'][ix[begin]]),float(x['arc'][ix[stop]])],
                        b_arc=[float(y['arc'][iy[begin]]),float(y['arc'][iy[stop]])],
                        a_rows=[int(x['rows'][ix[begin]]),int(x['rows'][ix[stop]])],
                        b_rows=[int(y['rows'][iy[begin]]),int(y['rows'][iy[stop]])]))
            if not windows:continue
            row=dict(statistic=2 if branch else 1,instance_id=section,episode_a=a['episode'],episode_b=b['episode'],
                order_a=a['order'],order_b=b['order'],distance=max(0.,min(w['cost'] for w in windows)),windows=windows)
            if not branch and cfg.get('statistics')==[1]:
                yield row
                continue
            ar,br=x['rows'][ix],y['rows'][iy]
            delta=np.asarray(actions[ar],float)-np.asarray(actions[br],float)
            row.update(ticks=ticks.tolist(),rows_a=ar.tolist(),rows_b=br.tolist(),
                action_rms=np.sqrt(np.mean(delta**2,axis=1)).tolist(),
                speed_difference=(np.linalg.norm(np.asarray(velocities[ar,:2],float),axis=1)-np.linalg.norm(np.asarray(velocities[br,:2],float),axis=1)).tolist(),
                path_angle=[angle(p,q) for p,q in zip(x['direction'][ix],y['direction'][iy])])
            if qpos is not None and qpos.shape[1]>=7:
                def yaw(rows):
                    q=np.asarray(qpos[rows,3:7],float);q/=np.linalg.norm(q,axis=1)[:,None]
                    w,x,y,z=q.T
                    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                difference=yaw(ar)-yaw(br)
                row['body_heading_difference_deg']=np.degrees(np.arctan2(np.sin(difference),np.cos(difference))).tolist()
                row['body_heading_definition']='free-root quaternion wxyz yaw'
            else:row['body_heading_definition']='unavailable for this body'
            if branch:
                ar,br=x['rows'][ix],y['rows'][iy]
                delta=np.asarray(actions[ar],float)-np.asarray(actions[br],float)
                row.update(exit_a=list(left['exit_cell']),exit_b=list(right['exit_cell']),
                    ticks=ticks.tolist(),rows_a=ar.tolist(),rows_b=br.tolist(),
                    speed_difference=(np.linalg.norm(velocities[ar,:2],axis=1)-np.linalg.norm(velocities[br,:2],axis=1)).tolist(),
                    action_rms=np.sqrt(np.mean(delta**2,axis=1)).tolist(),
                    path_angle=[angle(p,q) for p,q in zip(x['direction'][ix],y['direction'][iy])],
                    steps_a=int(ar[-1]-ar[0]),steps_b=int(br[-1]-br[0]),
                    exit_steps_a=left['steps'],exit_steps_b=right['steps'],exit_length_a=left['length'],exit_length_b=right['length'])
            yield row


def direction_class(tangent):
    if not np.isfinite(tangent).all():return 'unknown'
    axis=0 if abs(tangent[0])>=abs(tangent[1]) else 1
    return ('X' if axis==0 else 'Y')+('+' if tangent[axis]>=0 else '-')


def endpoint_samples(episode,tail,window):
    source=episode['endpoints'][tail]
    if source is None:return None
    indices=np.flatnonzero(source['inward']<=window+EPS)
    result={key:source[key][indices] for key in ('xy','rows','arc','direction')}
    if window==0:
        result['rows']=np.array([episode['end'] if tail else episode['start']])
    return result


def endpoint_pairs_reference(episodes,grid,cfg,window=0.,diagnostics=None,exhaustive=False,query_ids=None):
    """Retain the minimum at each filter layer and each immutable midpoint cell."""
    maximum=max(cfg['radius_cm'])/100
    heads=[(e,endpoint_samples(e,False,window)) for e in episodes]
    heads=[(e,h) for e,h in heads if h is not None]
    if not heads:return
    points=np.concatenate([h['xy'] for _,h in heads])
    owner=np.concatenate([np.full(len(h['xy']),i) for i,(_,h) in enumerate(heads)])
    tree=cKDTree(points)
    for episode in episodes:
        if query_ids is not None and episode['episode'] not in query_ids:continue
        tail=endpoint_samples(episode,True,window)
        if tail is None:continue
        nearby=tree.query_ball_point(tail['xy'],maximum+EPS)
        candidates=sorted(set(owner[np.concatenate([np.asarray(n,dtype=int) for n in nearby])])) if any(nearby) else []
        if exhaustive:candidates=list(range(len(heads)))
        for index in candidates:
            other,head=heads[index]
            if episode['episode']==other['episode']:continue
            distance=cdist(tail['xy'],head['xy'])
            best={}
            for i,j in zip(*np.where(distance<=maximum+EPS)):
                p,q=tail['xy'][i],head['xy'][j]
                cell=grid.cell((p+q)/2)
                before,after=tail['direction'][i],head['direction'][j]
                instance=f'{cell[0]},{cell[1]}:{direction_class(before)}>{direction_class(after)}'
                _,reason=grid.traverse(p,q)
                if diagnostics is not None:
                    key=reason or 'map_pass';diagnostics[key]=diagnostics.get(key,0)+1
                theta=angle(before,after)
                layers=['distance']+(['map'] if reason is None else [])+(['same_direction'] if reason is None and theta<=cfg['angle_degrees']+EPS else [])
                key=(float(distance[i,j]),int(tail['rows'][i]),int(head['rows'][j]),float(tail['arc'][i]),float(head['arc'][j]))
                for layer in layers:
                    if (instance,layer) not in best or key<best[instance,layer][0]:
                        best[instance,layer]=(key,dict(statistic=3,mode='endpoint' if window==0 else 'window',
                            instance_id=instance,cell=list(cell),episode_a=episode['episode'],episode_b=other['episode'],
                            layer=layer,distance=key[0],row_a=key[1],row_b=key[2],arc_a=key[3],arc_b=key[4],
                            xy_a=p.tolist(),xy_b=q.tolist(),angle=theta,map_rejection=reason))
            for _,record in best.values():yield record


def endpoint_pairs(episodes,grid,cfg,window=0.,diagnostics=None,query_ids=None):
    """Batch exact point filters and lexicographic minima; same rules as reference."""
    if not hasattr(grid,'cells_of'):
        yield from endpoint_pairs_reference(episodes,grid,cfg,window,diagnostics,query_ids=query_ids);return
    maximum=max(cfg['radius_cm'])/100
    names=('X+','X-','Y+','Y-','unknown')
    def classes(tangent):
        x,y=tangent.T
        return np.where(~np.isfinite(tangent).all(1),4,np.where(np.abs(x)>=np.abs(y),np.where(x>=0,0,1),np.where(y>=0,2,3)))
    heads=[]
    for e in episodes:
        h=endpoint_samples(e,False,window)
        if h is not None:h['classes']=classes(h['direction']);heads.append((e,h))
    if not heads:return
    points=np.concatenate([h['xy'] for _,h in heads])
    owner=np.concatenate([np.full(len(h['xy']),i) for i,(_,h) in enumerate(heads)])
    tree=cKDTree(points)
    for episode in episodes:
        if query_ids is not None and episode['episode'] not in query_ids:continue
        tail=endpoint_samples(episode,True,window)
        if tail is None:continue
        tail_classes=classes(tail['direction'])
        nearby=tree.query_ball_point(tail['xy'],maximum+EPS)
        candidates=sorted(set(owner[np.concatenate([np.asarray(n,dtype=int) for n in nearby])])) if any(nearby) else []
        for index in candidates:
            other,head=heads[index]
            if episode['episode']==other['episode']:continue
            distances=cdist(tail['xy'],head['xy']);ia,ib=np.where(distances<=maximum+EPS)
            if not len(ia):continue
            p,q=tail['xy'][ia],head['xy'][ib];distance=distances[ia,ib]
            cells=grid.cells_of((p+q)/2);ca,cb=tail_classes[ia],head['classes'][ib]
            codes=((cells[:,0]*grid.cells.shape[1]+cells[:,1])*5+ca)*5+cb
            reasons=grid.pair_reasons(p,q);valid=np.equal(reasons,None)
            cosines=np.sum(tail['direction'][ia]*head['direction'][ib],axis=1)
            theta=np.degrees(np.arccos(np.clip(cosines,-1,1)))
            if diagnostics is not None:
                for reason in ('wall','corner','nonfinite'):
                    diagnostics[reason]=diagnostics.get(reason,0)+int(np.sum(reasons==reason))
                diagnostics['map_pass']=diagnostics.get('map_pass',0)+int(valid.sum())
            for layer,mask in [('distance',np.ones(len(ia),bool)),('map',valid),
                               ('same_direction',valid&(theta<=cfg['angle_degrees']+EPS))]:
                ids=np.flatnonzero(mask)
                if not len(ids):continue
                order=np.lexsort((head['arc'][ib[ids]],tail['arc'][ia[ids]],head['rows'][ib[ids]],tail['rows'][ia[ids]],distance[ids],codes[ids]))
                ids=ids[order];first=np.r_[True,np.diff(codes[ids])!=0]
                for k in ids[first]:
                    i,j=ia[k],ib[k];cell=cells[k]
                    yield dict(statistic=3,mode='endpoint' if window==0 else 'window',
                        instance_id=f'{cell[0]},{cell[1]}:{names[ca[k]]}>{names[cb[k]]}',cell=cell.tolist(),
                        episode_a=episode['episode'],episode_b=other['episode'],layer=layer,distance=float(distance[k]),
                        row_a=int(tail['rows'][i]),row_b=int(head['rows'][j]),arc_a=float(tail['arc'][i]),arc_b=float(head['arc'][j]),
                        xy_a=p[k].tolist(),xy_b=q[k].tolist(),angle=angle(tail['direction'][i],head['direction'][j]),map_rejection=reasons[k])


def visit_path(episode,entry,exit,xy,start,spacing):
    from impls.graphs.trajectory_audit.geometry import resample,arc
    a=entry['row1'] if entry else start
    b=exit['row0'] if exit else start+len(xy)-1
    path=np.asarray(([entry['xy']] if entry else [])+xy[max(0,a-start):b-start+1].tolist()+([exit['xy']] if exit else []))
    if not len(path):return None
    sampled,progress=resample(path,spacing)
    source_rows=np.asarray(([entry['row0']+entry['alpha']] if entry else [])+
        list(range(max(start,a),b+1))+([exit['row0']+exit['alpha']] if exit else []),float)
    distances=arc(path);unique,index=np.unique(distances,return_index=True)
    fractional=np.interp(progress,unique,source_rows[index])
    return dict(xy=sampled,rows=np.floor(fractional+.5-1e-12).astype(int),fractional_row=fractional,arc=progress)


def duplicate_pairs(episodes,grid,cfg,diagnostics=None):
    from impls.graphs.trajectory_audit.alignment import bounded_frechet
    valid=[e for e in episodes if 'samples' in e]
    if not valid:return
    maximum=max(cfg['radius_cm'])/100
    for reverse in (False,True):
        tree=cKDTree([e['last'] if reverse else e['first'] for e in valid])
        for i,a in enumerate(valid):
            for j in sorted(tree.query_ball_point(a['first'],maximum+EPS)):
                if i>=j:continue
                b=valid[j]
                end=b['first'] if reverse else b['last']
                begin=b['last'] if reverse else b['first']
                if np.linalg.norm(a['last']-end)>maximum+EPS:continue
                reasons=[grid.traverse(a['first'],begin)[1],grid.traverse(a['last'],end)[1]]
                if diagnostics is not None:
                    for reason in reasons:
                        key=reason or 'map_pass';diagnostics[key]=diagnostics.get(key,0)+1
                if any(reason is not None for reason in reasons):continue
                cost=bounded_frechet(a['samples'],b['samples'][::-1] if reverse else b['samples'],grid,maximum+EPS)
                yield dict(statistic=4,mode='reverse' if reverse else 'forward',episode_a=a['episode'],episode_b=b['episode'],
                    distance=float(cost) if np.isfinite(cost) else None,qualified_at_max=bool(np.isfinite(cost)),
                    length_a=a['length'],length_b=b['length'],steps_a=a['end']-a['start'],steps_b=b['end']-b['start'])


def junction_pairs(features,grid,qpos,cfg,diagnostics=None):
    upstream={};downstream={}
    episodes={e['episode']:e for e in features['episodes']}
    for episode in features['episodes']:
        start,end=episode['start'],episode['end'];xy=np.asarray(qpos[start:end+1,:2],float)
        events=episode['events']
        breaks=[q for q in features['quality'] if q['episode']==episode['episode']]
        for index,event in enumerate(events):
            origin,cell=grid.sections[event['section']]
            following=events[index+1] if index+1<len(events) and events[index+1]['segment']==event['segment'] else None
            previous=events[index-1] if index and events[index-1]['segment']==event['segment'] else None
            if grid.junction(cell):
                last=next((q['row0'] for q in breaks if q['row0']>=event['row0']),end)
                clip=xy[:last-start+1]
                path=visit_path(episode,event,following,clip,start,cfg['spacing_m'])
                if path is not None:upstream.setdefault(cell,[]).append((episode,event,path))
            if grid.junction(origin):
                first=max([q['row1'] for q in breaks if q['row1']<=event['row0']]+[start])
                path=visit_path(episode,previous,event,xy[first-start:],first,cfg['spacing_m'])
                if path is not None:downstream.setdefault(origin,[]).append((episode,event,path))
    maximum=max(cfg['radius_cm'])/100
    for cell,heads in upstream.items():
        for a,enter,path_a in heads:
            for b,leave,path_b in downstream.get(cell,[]):
                if a['episode']==b['episode']:continue
                pa,pb=path_a['xy'],path_b['xy']
                d=cdist(pa,pb)
                ia,ib=np.indices(d.shape)
                def minimum_order(matrix):
                    ties=np.flatnonzero(matrix.ravel()==matrix.min())
                    aa,bb=np.unravel_index(ties,matrix.shape)
                    return ties[np.lexsort((path_b['arc'][bb],path_a['arc'][aa],path_b['rows'][bb],path_a['rows'][aa]))]
                order=minimum_order(d)
                flat=int(order[0]);i,j=np.unravel_index(flat,d.shape)
                if d[i,j]>maximum+EPS:continue
                if diagnostics is not None:
                    center=grid.center(cell)
                    assert np.all(np.abs(pa-center)<=grid.unit/2+EPS) and np.all(np.abs(pb-center)<=grid.unit/2+EPS)
                    va=np.asarray([grid.valid(grid.cell(p)) for p in pa]);vb=np.asarray([grid.valid(grid.cell(p)) for p in pb])
                    candidates=d<=maximum+EPS
                    passed=int((candidates&va[:,None]&vb[None,:]).sum());failed=int(candidates.sum())-passed
                    diagnostics['map_pass']=diagnostics.get('map_pass',0)+passed
                    diagnostics['wall']=diagnostics.get('wall',0)+failed
                    diagnostics.setdefault('corner',0)
                origin=grid.sections[enter['section']][0];dest=grid.sections[leave['section']][1]
                ident=f'{cell[0]},{cell[1]}:{origin[0]},{origin[1]}>{dest[0]},{dest[1]}'
                base=dict(statistic=5,instance_id=ident,cell=list(cell),origin=list(origin),destination=list(dest),
                    episode_a=a['episode'],episode_b=b['episode'],entry_order=enter['order'],exit_order=leave['order'])
                def witness(layer,i,j):
                    return dict(base,layer=layer,distance=float(d[i,j]),xy_a=pa[i].tolist(),xy_b=pb[j].tolist(),
                        row_a=int(path_a['rows'][i]),row_b=int(path_b['rows'][j]),
                        fractional_row_a=float(path_a['fractional_row'][i]),fractional_row_b=float(path_b['fractional_row'][j]),
                        arc_a=float(path_a['arc'][i]),arc_b=float(path_b['arc'][j]))
                yield witness('distance',i,j)
                valid_a=np.asarray([grid.valid(grid.cell(p)) for p in pa]);valid_b=np.asarray([grid.valid(grid.cell(p)) for p in pb])
                map_distances=np.where(valid_a[:,None]&valid_b[None,:],d,np.inf)
                for flat in minimum_order(map_distances):
                    i,j=np.unravel_index(flat,d.shape)
                    if d[i,j]>maximum+EPS:break
                    if grid.clear(pa[i],pb[j]):
                        yield witness('map',i,j);break
