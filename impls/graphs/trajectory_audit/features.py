"""Provenance-preserving crossings and visits extracted from recorded polylines."""
from pathlib import Path
import pickle
import numpy as np
from impls.graphs.trajectory_audit.geometry import Grid,events,arc,resample,interpolate,directions,clip_rectangle,EPS
from impls.runtime.artifacts import read,write,sha


def nearest_rows(distances, positions):
    right=np.clip(np.searchsorted(distances,positions),0,len(distances)-1)
    left=np.maximum(0,right-1)
    return np.where(np.abs(distances[left]-positions)<=np.abs(distances[right]-positions),left,right)


def axis_window(xy,event,start,grid,spacing=.05,extent=1.,direction_halfwidth=.2):
    origin,dest=grid.sections[event['section']]
    vector=(grid.center(dest)-grid.center(origin))/grid.unit
    anchor=np.asarray(event['xy'])
    position=(xy-anchor)@vector
    index=event['row0']-start
    lo,hi=index,index+1
    while lo>0 and position[lo]-position[lo-1]>=-EPS and grid.cell(xy[lo-1]) in (origin,dest):
        lo-=1
    while hi+1<len(xy) and position[hi+1]-position[hi]>=-EPS and grid.cell(xy[hi+1]) in (origin,dest):
        hi+=1
    valid=np.isfinite(xy[lo:hi+1]).all(1)
    if not valid.all():return None
    part=xy[lo:hi+1].copy();full_arc=arc(xy);source_arc=full_arc[lo:hi+1].copy()
    lower=np.minimum(grid.center(origin),grid.center(dest))-grid.unit/2
    upper=np.maximum(grid.center(origin),grid.center(dest))+grid.unit/2
    if np.any(part[0]<lower) or np.any(part[0]>upper) or np.any(part[-1]<lower) or np.any(part[-1]>upper):
        first=clip_rectangle(part[0],part[1],lower,upper);last=clip_rectangle(part[-2],part[-1],lower,upper)
        if first is None or last is None:return None
        p0=part[0]+first[0]*(part[1]-part[0]);p1=part[-2]+last[1]*(part[-1]-part[-2])
        s0=source_arc[0]+first[0]*(source_arc[1]-source_arc[0])
        s1=source_arc[-2]+last[1]*(source_arc[-1]-source_arc[-2])
        part[0],part[-1]=p0,p1;source_arc[0],source_arc[-1]=s0,s1
    p,unique=np.unique((part-anchor)@vector,return_index=True)
    if len(p)<2:return None
    lower=max(-extent,float(p[0]));upper=min(extent,float(p[-1]))
    first=int(np.ceil((lower-EPS)/spacing));last=int(np.floor((upper+EPS)/spacing))
    if first>last:return None
    ticks=np.arange(first,last+1)
    target=ticks*spacing
    selected=part[unique]
    points=np.column_stack([np.interp(target,p,selected[:,axis]) for axis in range(2)])
    distances=source_arc-source_arc[0];where=np.interp(target,p,distances[unique])
    rows=start+nearest_rows(full_arc,source_arc[0]+where)
    tangent=directions(part,distances,where,direction_halfwidth)
    cells=grid.cells_of(points)
    inside=(cells==origin).all(1)|(cells==dest).all(1)
    return dict(ticks=ticks[inside],xy=points[inside],rows=rows[inside],direction=tangent[inside],arc=(source_arc[0]+where)[inside],
                row0=start+lo,row1=start+hi)


def features(folder,grid,selected=None,spacing=.05,endpoint_window=.5,local_window=1.,direction_halfwidth=.2):
    folder=Path(folder)
    arrays={name:np.load(folder/(name+'.npy'),mmap_mode='r') for name in ('qpos','qvel','actions','starts','ends')}
    starts,ends=arrays['starts'],arrays['ends']
    episodes=[];all_events=[];visits=[];quality=[]
    for episode in (range(len(starts)) if selected is None else selected):
        start,end=int(starts[episode]),int(ends[episode])
        xy=np.asarray(arrays['qpos'][start:end+1,:2],float)
        crossings,bad=events(xy,start,grid)
        quality.extend(dict(episode=int(episode),**row) for row in bad)
        full_arc=arc(xy)
        for order,event in enumerate(crossings):
            event.update(episode=int(episode),order=order,arc=float(full_arc[event['row0']-start]+event['alpha']*
                np.linalg.norm(xy[event['row1']-start]-xy[event['row0']-start])),
                speed=float(np.linalg.norm(arrays['qvel'][event['row1'],:2])))
            event['axis']=axis_window(xy,event,start,grid,spacing=spacing,extent=local_window,direction_halfwidth=direction_halfwidth)
        all_events.extend(crossings)
        for order,entry in enumerate(crossings):
            origin,cell=grid.sections[entry['section']]
            if not grid.junction(cell):continue
            following=crossings[order+1] if order+1<len(crossings) else None
            broken=next((row for row in bad if row['row0']>=entry['row0']),None)
            if following is not None and following['segment']==entry['segment']:
                assert grid.sections[following['section']][0]==cell
                exit_cell=grid.sections[following['section']][1]
                status='return' if exit_cell==origin else 'completed'
                last=following['step'];length=following['arc']-entry['arc']
            else:
                following=None;exit_cell=None;status='invalid' if broken is not None else 'censored'
                last=broken['row0'] if broken else end;length=None
            visits.append(dict(episode=int(episode),segment=entry['segment'],entry_order=order,
                cell=cell,origin=origin,exit_cell=exit_cell,status=status,entry=entry,exit=following,
                last_row=last,steps=last-entry['step'],length=length,speed=entry['speed']))
        record=dict(episode=int(episode),start=start,end=end,broken=bool(bad),events=crossings,
                    length=float(full_arc[-1]),first=xy[0],last=xy[-1])
        record['endpoints']={}
        for tail in (False,True):
            lo=(bad[-1]['row1']-start) if tail and bad else 0
            hi=(bad[0]['row0']-start+1) if not tail and bad else len(xy)
            part=xy[lo:hi]
            endpoint=part[-1] if tail else part[0]
            if not np.isfinite(part).all() or not grid.valid(grid.cell(endpoint)):
                record['endpoints'][tail]=None;continue
            distance=arc(part)
            inward=np.unique(np.r_[np.arange(0,min(endpoint_window,distance[-1]),spacing),min(endpoint_window,distance[-1])])
            positions=distance[-1]-inward if tail else inward
            record['endpoints'][tail]=dict(xy=interpolate(part,distance,positions),
                rows=start+lo+nearest_rows(distance,positions),arc=positions,
                direction=directions(part,distance,positions,direction_halfwidth),inward=inward)
        if not bad and np.isfinite(xy).all():
            samples,distances=resample(xy,spacing)
            record.update(samples=samples,sample_arc=distances,
                sample_rows=start+nearest_rows(full_arc,distances),
                tangents=directions(xy,full_arc,distances,direction_halfwidth))
        episodes.append(record)
    return dict(episodes=episodes,events=all_events,visits=visits,quality=quality)


def save_features(root,body,split,selected=None,spacing=.05,output_root=None):
    root=Path(root);info=read(root/'map_instances.json')
    grid=Grid(info['cells'],info['unit'],info['offset'])
    folder=root/'inputs'/body/split
    cfg=read(root/'config.json')
    destination=(Path(output_root) if output_root is not None else root/('preflight' if selected is not None else 'features'))/body/split
    identity=dict(input_sha256=read(folder/'summary.json')['sha256'],spacing_m=spacing,
                  axis_extent_m=max(cfg['local_windows_m']) if cfg.get('statistics')==[1] else cfg['local_window_m'],
                  selected_episodes=selected,source_sha256=sha(__file__),geometry_sha256=sha(Path(__file__).with_name('geometry.py')))
    if (destination/'summary.json').exists():
        prior=read(destination/'summary.json')
        if any(prior.get(k)!=v for k,v in identity.items()) or sha(destination/'features.pkl')!=prior['features_sha256']:
            raise ValueError('Existing trajectory features differ from this registered computation')
        with (destination/'features.pkl').open('rb') as stream:return pickle.load(stream)
    result=features(folder,grid,selected,spacing,cfg['endpoint_window_m'],identity['axis_extent_m'],cfg['direction_halfwidth_m'])
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/'features.pkl'
    with path.with_suffix('.tmp').open('wb') as stream:pickle.dump(result,stream,protocol=5)
    path.with_suffix('.tmp').replace(path)
    write(destination/'summary.json',dict(episodes=len(result['episodes']),events=len(result['events']),
        visits=len(result['visits']),invalid_transitions=len(result['quality']),
        missing_axis_events=sum(e['axis'] is None for e in result['events']),
        unknown_direction_samples=sum(int((~np.isfinite(e['axis']['direction']).all(1)).sum()) for e in result['events'] if e['axis'] is not None),
        **identity,features_sha256=sha(path)))
    return result
