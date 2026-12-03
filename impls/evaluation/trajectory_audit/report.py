"""Streaming evidence ledgers and scale tables for logged trajectory relations."""
import csv
import json
from collections import defaultdict,Counter
from pathlib import Path
import pickle
import sqlite3
import numpy as np
from impls.runtime.artifacts import read,write,sha,stamp
from impls.graphs.trajectory_audit.geometry import Grid,complete_link_groups,EPS
from impls.graphs.trajectory_audit.support import (opportunities,velocity_cuts,speed_layer,chain_support,
    base_edges,graph_csr,reachability,removal_order)

BUCKETS=[(0,0),(1,1),(2,2),(3,5),(6,10),(11,30),(31,100),(101,None)]


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else clean(v) for k,v in row.items()})


def relation_ledger(path,generators,block_size=256):
    con=sqlite3.connect(path)
    con.execute('CREATE TABLE evidence (statistic INTEGER, mode TEXT, layer TEXT, instance TEXT, a INTEGER, b INTEGER, distance REAL, detail TEXT)')
    for statistic,generator in generators:
        count=0
        for row in generator:
            a,b=row['episode_a'],row['episode_b']
            if statistic in (1,2,4):a,b=sorted((a,b))
            con.execute('INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?)',(statistic,row.get('mode',''),row.get('layer','map'),
                str(row.get('instance_id','global')),a,b,row.get('distance'),json.dumps(clean(row),separators=(',',':'))))
            count+=1
            if count%block_size==0:con.commit()
            if count%(block_size*100)==0:print('ledger_progress',statistic,count,flush=True)
        con.commit();print('ledger',statistic,count,flush=True)
    con.execute('CREATE INDEX lookup ON evidence(statistic,mode,layer,distance)')
    con.execute('''CREATE VIEW pair_minima AS SELECT * FROM
        (SELECT *,row_number() OVER (PARTITION BY statistic,mode,layer,instance,a,b
        ORDER BY distance,json_extract(detail,'$.row_a'),json_extract(detail,'$.row_b'),
        json_extract(detail,'$.arc_a'),json_extract(detail,'$.arc_b')) AS rank FROM evidence WHERE distance IS NOT NULL)
        WHERE rank=1''')
    con.commit();con.close()


def instance_support(features,grid,statistic):
    counts=defaultdict(int);owners=defaultdict(set)
    if statistic in (1,2):
        instances=[str(i) for i,(_,cell) in enumerate(grid.sections) if statistic==1 or grid.junction(cell)]
        events=features['events'] if statistic==1 else [v['entry'] for v in features['visits']]
        for e in events:counts[str(e['section'])]+=1;owners[str(e['section'])].add(e['episode'])
    else:
        instances=[]
        for cell in grid.open:
            if not grid.junction(cell):continue
            for origin in grid.neighbors(cell):
                for dest in grid.neighbors(cell):instances.append(f'{cell[0]},{cell[1]}:{origin[0]},{origin[1]}>{dest[0]},{dest[1]}')
        for visit in features['visits']:
            if visit['exit_cell'] is None:continue
            c,a,b=visit['cell'],visit['origin'],visit['exit_cell'];key=f'{c[0]},{c[1]}:{a[0]},{a[1]}>{b[0]},{b[1]}'
            counts[key]+=1;owners[key].add(visit['episode'])
    return instances,counts,owners


def union_length(intervals):
    total=0.;end=-np.inf
    for a,b in sorted(intervals):
        if b>a:total+=max(0,b-max(a,end));end=max(end,b)
    return total


def scale_tables(destination,con,features,grid,cfg):
    details=[];buckets=[];summary=[];groups_by_scale={}
    episode_ids=[e['episode'] for e in features['episodes'] if not e['broken']]
    coordinate_tails=[e['episode'] for e in features['episodes'] if e['endpoints'][True] is not None]
    for cm in cfg['radius_cm']:
        radius=cm/100
        for stat in ([1] if cfg.get('statistics')==[1] else (1,2,5)):
            instances,raw_counts,raw_ids=instance_support(features,grid,stat)
            layers=['distance','map'] if stat==5 else ['map']
            for layer in layers:
                pairs=defaultdict(set);owners=defaultdict(set);global_pairs=set();arcs=defaultdict(lambda:defaultdict(set))
                for instance,a,b,detail in con.execute('SELECT instance,a,b,detail FROM evidence WHERE statistic=? AND layer=? AND distance<=?',(stat,layer,radius+EPS)):
                    pairs[instance].add((a,b));global_pairs.add((a,b));owners[instance].update((a,b))
                    if stat==1:
                        d=json.loads(detail)
                        for window in d['windows']:
                            if window['cost']<=radius+EPS:
                                arcs[instance][d['episode_a']].add(tuple(window['a_arc']));arcs[instance][d['episode_b']].add(tuple(window['b_arc']))
                rows=[]
                lengths={e['episode']:e['length'] for e in features['episodes']}
                for instance in instances:
                    covered={e:union_length(v) for e,v in arcs[instance].items()}
                    row=dict(statistic=stat,radius_cm=cm,radius_m=radius,layer=layer,instance_id=instance,
                        raw_events=raw_counts[instance],raw_episodes=len(raw_ids[instance]),pairs=len(pairs[instance]),
                        matched_episodes=len(owners[instance]),covered_length_m=sum(covered.values()) if stat==1 else None,
                        episode_coverage={e:dict(metres=l,total_metres=lengths[e],fraction=l/lengths[e] if lengths[e]>0 else None) for e,l in covered.items()} if stat==1 else None)
                    details.append(row);rows.append(row)
                for measure in ('raw_episodes','matched_episodes'):
                    for lo,hi in BUCKETS:
                        buckets.append(dict(statistic=stat,radius_cm=cm,radius_m=radius,layer=layer,measure=measure,
                            low=lo,high=hi,instances=sum(row[measure]>=lo and (hi is None or row[measure]<=hi) for row in rows),denominator=len(rows)))
                merged=defaultdict(set)
                for group in arcs.values():
                    for e,intervals in group.items():merged[e].update(intervals)
                summary.append(dict(statistic=stat,radius_cm=cm,radius_m=radius,layer=layer,instances=len(instances),pairs=len(global_pairs),
                    participating_episodes=len(set().union(*owners.values()) if owners else set()),
                    covered_metres=sum(union_length(v) for v in merged.values()) if stat==1 else None,
                    total_recorded_metres=sum(lengths.values()) if stat==1 else None))
        if cfg.get('statistics')==[1]:continue
        for mode in ('endpoint','window'):
            for layer in ('distance','map','same_direction'):
                pairs=set();by_tail=defaultdict(set);locations=defaultdict(set)
                for instance,a,b in con.execute('SELECT instance,a,b FROM evidence WHERE statistic=3 AND mode=? AND layer=? AND distance<=?',(mode,layer,radius+EPS)):
                    pairs.add((a,b));by_tail[a].add(b);locations[instance].add((a,b))
                for tail in coordinate_tails:
                    details.append(dict(statistic=3,radius_cm=cm,radius_m=radius,mode=mode,layer=layer,instance_id=f'tail:{tail}',
                        tail_episode=tail,downstream_episodes=len(by_tail[tail]),downstream_ids=sorted(by_tail[tail])))
                for instance,links in locations.items():
                    details.append(dict(statistic=3,radius_cm=cm,radius_m=radius,mode=mode,layer=layer,instance_id=instance,
                        pairs=len(links),tails=len({a for a,b in links}),heads=len({b for a,b in links})))
                summary.append(dict(statistic=3,radius_cm=cm,radius_m=radius,mode=mode,layer=layer,pairs=len(pairs),
                    tail_denominator=len(coordinate_tails),matched_tails=sum(bool(by_tail[t]) for t in coordinate_tails),zero_tails=sum(not by_tail[t] for t in coordinate_tails)))
                for lo,hi in BUCKETS:
                    buckets.append(dict(statistic=3,radius_cm=cm,radius_m=radius,mode=mode,layer=layer,measure='distinct_downstream_episodes',
                        low=lo,high=hi,instances=sum(len(by_tail[t])>=lo and (hi is None or len(by_tail[t])<=hi) for t in coordinate_tails),denominator=len(coordinate_tails)))
        for mode in ('forward','reverse'):
            qualified={tuple(row) for row in con.execute('SELECT DISTINCT a,b FROM evidence WHERE statistic=4 AND mode=? AND distance<=?',(mode,radius+EPS))}
            groups=complete_link_groups(episode_ids,qualified)
            if mode=='forward':groups_by_scale[cm]=groups
            for group_id,members in enumerate(groups):
                details.append(dict(statistic=4,radius_cm=cm,radius_m=radius,mode=mode,instance_id=group_id,members=members,episodes=len(members)))
            summary.append(dict(statistic=4,radius_cm=cm,radius_m=radius,mode=mode,pairs=len(qualified),
                groups=sum(len(g)>1 for g in groups),singletons=sum(len(g)==1 for g in groups),excluded_broken=len(features['episodes'])-len(episode_ids)))
            non_single=[g for g in groups if len(g)>1]
            for lo,hi in BUCKETS:
                buckets.append(dict(statistic=4,radius_cm=cm,radius_m=radius,mode=mode,measure='group_episodes',
                    low=lo,high=hi,instances=sum(len(g)>=lo and (hi is None or len(g)<=hi) for g in non_single),denominator=len(non_single)))
    table(destination/'position_details.csv',details);table(destination/'support_buckets.csv',buckets);table(destination/'scale_summary.csv',summary)
    return groups_by_scale,summary


def graph_tables(destination,con,features,grid,cfg,groups_by_scale):
    n=len(grid.sections);episode_count=max(e['episode'] for e in features['episodes'])+1
    edges=base_edges(features,n)
    base=reachability(graph_csr(edges,[],n,episode_count),n)
    # Denominator contains only section pairs in the same traversable map component.
    labels={};component=0
    for cell in grid.open:
        if cell in labels:continue
        stack=[cell];labels[cell]=component
        while stack:
            for other in grid.neighbors(stack.pop()):
                if other not in labels:labels[other]=component;stack.append(other)
        component+=1
    same=np.array([[labels[a[0]]==labels[b[0]] and i!=j for j,b in enumerate(grid.sections)] for i,a in enumerate(grid.sections)])
    base &= same;denominator=int(same.sum())
    joins={cm:{tuple(row) for row in con.execute("SELECT DISTINCT a,b FROM evidence WHERE statistic=3 AND mode='endpoint' AND layer='map' AND distance<=?",(cm/100+EPS,))} for cm in cfg['radius_cm']}
    largest=graph_csr(edges,joins[max(joins)],n,episode_count);largest_reach=reachability(largest,n)&same
    ordered,witnesses,ranks=removal_order(largest,base,largest_reach,edges,n)
    removals=[('episode',str(e),[e]) for e in ordered[:cfg['remove_episodes']]]
    selected_groups=[];membership={e:g for g in groups_by_scale[50] if len(g)>1 for e in g}
    for e in ordered:
        group=membership.get(e)
        if group is not None and group not in selected_groups:selected_groups.append(group)
        if len(selected_groups)==cfg['remove_groups']:break
    removals.extend(('group',str(i),members) for i,members in enumerate(selected_groups))
    write(destination/'graph_selection.json',dict(rank=ranks,removals=removals,new_path_witnesses=witnesses,
        new_reachable_pairs=int((largest_reach&~base).sum()),single_candidates=len(ordered),group_candidates=len({tuple(membership[e]) for e in ordered if e in membership})))
    table(destination/'base_edges.csv',[dict(source=a,destination=b,episodes=sorted(support)) for (a,b),support in sorted(edges.items())])
    rows=[]
    for cm in cfg['radius_cm']:
        graph=graph_csr(edges,joins[cm],n,episode_count);reach=reachability(graph,n)&same
        rows.append(dict(statistic=9,radius_cm=cm,radius_m=cm/100,condition='augmented',denominator=denominator,
            reachable=int(reach.sum()),base_reachable=int(base.sum()),added=int((reach&~base).sum()),joins=len(joins[cm])))
        for kind,ident,removed in removals:
            after=reachability(graph_csr(edges,joins[cm],n,episode_count,removed),n)&same
            lost=np.argwhere(reach&~after).tolist()
            rows.append(dict(statistic=9,radius_cm=cm,radius_m=cm/100,condition='removed',object_kind=kind,object_id=ident,
                removed_episodes=removed,denominator=denominator,reachable=int(after.sum()),lost=len(lost),lost_pairs=lost))
        np.savez_compressed(destination/f'reachability_{cm:03d}.npz',base=base,augmented=reach,denominator_mask=same)
    table(destination/'graph_reachability.csv',rows)
    return rows


def turn_costs(features,grid,cuts,tolerance):
    complete=[v for v in features['visits'] if v['status'] in ('completed','return')]
    straight=defaultdict(list)
    for v in complete:
        if np.array_equal(np.subtract(v['cell'],v['origin']),np.subtract(v['exit_cell'],v['cell'])):
            straight[v['cell'],v['origin'],speed_layer(v['speed'],cuts)].append(v)
    rows=[]
    for v in complete:
        direct=np.array_equal(np.subtract(v['cell'],v['origin']),np.subtract(v['exit_cell'],v['cell']))
        if direct:continue
        layer=speed_layer(v['speed'],cuts)
        candidates=[] if layer=='unknown' else [s for s in straight[v['cell'],v['origin'],layer] if abs(s['length']-v['length'])<=tolerance+EPS]
        best=min(candidates,key=lambda s:(abs(s['length']-v['length']),abs(s['speed']-v['speed']),s['episode'],s['entry']['step'])) if candidates else None
        rows.append(dict(episode=v['episode'],cell=v['cell'],origin=v['origin'],destination=v['exit_cell'],entry_order=v['entry_order'],
            steps=v['steps'],length=v['length'],speed=v['speed'],speed_layer=layer,
            reference_episode=best['episode'] if best else None,reference_entry_order=best['entry_order'] if best else None,
            step_difference=v['steps']-best['steps'] if best else None,reference_length=best['length'] if best else None,
            reason=None if best else 'speed_unknown' if layer=='unknown' else 'no_complete_straight_within_length_tolerance'))
    return rows


def analyze_file(root,body,split,features,output,cuts=None):
    from impls.graphs.trajectory_audit.relations import local_pairs,endpoint_pairs,duplicate_pairs,junction_pairs
    if read(Path(root)/'config.json').get('statistics')==[1]:
        return analyze_local_overlap(root,body,split,features,output)
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    cfg=read(root/'config.json');info=read(root/'map_instances.json');grid=Grid(info['cells'],info['unit'],info['offset'])
    inputs=root/'inputs'/body/split
    arrays={k:np.load(inputs/(k+'.npy'),mmap_mode='r') for k in ('qpos','qvel','actions')}
    if cuts is None:cuts=velocity_cuts([v['entry'] for v in features['visits']])
    diagnostics={str(i):dict(map_pass=0,wall=0,corner=0) for i in range(1,6)}
    write(output/'speed_cuts.json',dict(cuts=cuts,source_body=body,source_split='train',basis='all finite junction entrance speeds',method='linear quantiles',boundary='higher layer'))
    def endpoints():
        for window in (0.,cfg['endpoint_window_m']):
            for row in endpoint_pairs(features['episodes'],grid,cfg,window,diagnostics['3']):
                a,b=row['row_a'],row['row_b']
                row['speed_difference']=float(np.linalg.norm(arrays['qvel'][a,:2])-np.linalg.norm(arrays['qvel'][b,:2]))
                row['action_rms']=float(np.sqrt(np.mean((np.asarray(arrays['actions'][a],float)-arrays['actions'][b])**2)))
                yield row
    generators=[(1,local_pairs(features['events'],grid,arrays['actions'],arrays['qvel'],cfg,diagnostics=diagnostics['1'],qpos=arrays['qpos'])),
        (2,local_pairs(features['events'],grid,arrays['actions'],arrays['qvel'],cfg,True,features['visits'],diagnostics['2'],arrays['qpos'])),
        (3,endpoints()),(4,duplicate_pairs(features['episodes'],grid,cfg,diagnostics['4'])),(5,junction_pairs(features,grid,arrays['qpos'],cfg,diagnostics['5']))]
    relation_ledger(output/'relations.sqlite',generators,cfg['pair_block_size'])
    write(output/'candidate_quality.json',dict(unit='atomic position pairs at maximum radius; 04 uses endpoint-screen pairs',counts=diagnostics))
    table(output/'opportunities_and_state.csv',opportunities(features,grid,cuts))
    table(output/'continuous_chains.csv',chain_support(features))
    table(output/'turn_costs.csv',turn_costs(features,grid,cuts,cfg['turn_length_tolerance_m']))
    table(output/'quality.csv',features['quality'])
    with (output/'events.jsonl').open('w') as stream:
        for e in features['events']:stream.write(json.dumps(clean({k:v for k,v in e.items() if k!='axis'}))+'\n')
    with (output/'visits.jsonl').open('w') as stream:
        for v in features['visits']:
            row={k:value for k,value in v.items() if k not in ('entry','exit')}
            row.update(entry_row=v['entry']['row1'],entry_section=v['entry']['section'],
                exit_row=v['exit']['row1'] if v['exit'] else None,
                entry_prefix_complete=v['entry']['axis'] is not None and v['entry']['axis']['ticks'][0]<=-round(cfg['local_window_m']/cfg['spacing_m']))
            stream.write(json.dumps(clean(row))+'\n')
    initial=[]
    for e in features['episodes']:
        if e['endpoints'][False] is not None and grid.junction(grid.cell(e['first'])):
            initial.append(dict(episode=e['episode'],row=e['start'],cell=grid.cell(e['first']),reason='initial_cell_without_entrance'))
    table(output/'initial_junction_visits.csv',initial)
    with sqlite3.connect(output/'relations.sqlite') as con:
        groups,summary=scale_tables(output,con,features,grid,cfg)
        graph=graph_tables(output,con,features,grid,cfg,groups)
    receipt=dict(at=stamp(),body=body,split=split,episodes=len(features['episodes']),
        summary=summary,graph=graph,completed_statistics=list(range(1,10)),
        files={p.name:sha(p) for p in output.iterdir() if p.is_file()})
    write(output/'receipt.json',receipt)
    verify_file(output)
    return receipt


def verify_file(output, *, reuse_audit=False):
    """Read saved evidence, independently recount pair sets and check conservation."""
    output=Path(output)
    receipt=read(output/'receipt.json')
    if receipt.get('completed_statistics')==[1]:return verify_local_overlap(output,reuse_audit=reuse_audit)
    for name,digest in receipt['files'].items():
        if sha(output/name)!=digest:raise ValueError(f'Output hash changed: {name}')
    prior=output/'independent_audit.json'
    if reuse_audit and prior.exists():
        saved=read(prior)
        if saved.get('passed') and saved.get('receipt_sha256')==sha(output/'receipt.json'):
            return dict(saved,reused_after_full_hash_check=True)
    def rows(name):
        with (output/name).open() as f:return list(csv.DictReader(f))
    checked=0
    with sqlite3.connect(output/'relations.sqlite') as con:
        for row in rows('scale_summary.csv'):
            stat=int(row['statistic']);radius=int(row['radius_cm'])/100
            mode=row.get('mode') or '';layer=row.get('layer') or 'map'
            count=con.execute('SELECT count(*) FROM (SELECT a,b FROM evidence WHERE statistic=? AND mode=? AND layer=? AND distance<=? GROUP BY a,b)',(stat,mode,layer,radius+EPS)).fetchone()[0]
            if count!=int(row['pairs']):raise ValueError(f'Independent pair count mismatch: {row}')
            checked+=1
        if con.execute('SELECT count(*) FROM evidence WHERE a=b').fetchone()[0]:raise ValueError('Self-episode pair in ledger')
    grouped=defaultdict(list)
    for row in rows('support_buckets.csv'):
        key=tuple(row.get(k,'') for k in ('statistic','radius_cm','mode','layer','measure'))
        grouped[key].append(row)
    for key,bucket in grouped.items():
        if len({r['denominator'] for r in bucket})!=1 or sum(int(r['instances']) for r in bucket)!=int(bucket[0]['denominator']):
            raise ValueError(f'Bucket denominator mismatch: {key}')
    for row in rows('opportunities_and_state.csv'):
        if sum(int(row[k]) for k in ('completed','returned','censored','invalid'))!=int(row['events']):
            raise ValueError('Entrance classification does not conserve events')
    for row in rows('continuous_chains.csv'):
        if sum(json.loads(row['counts']).values())!=int(row['opportunities']):raise ValueError('Chain opportunities lost')
    for file in output.glob('reachability_*.npz'):
        with np.load(file) as z:
            if np.any(z['base']&~z['augmented']) or np.any(z['augmented']&~z['denominator_mask']):raise ValueError('Reachability invariant violated')
    result=dict(passed=True,at=stamp(),pair_tables=checked,bucket_groups=len(grouped),receipt_sha256=sha(output/'receipt.json'))
    write(output/'independent_audit.json',result)
    return result


def final_report(root,cfg):
    if cfg.get('statistics')==[1]:return local_overlap_report(Path(root),cfg)
    import matplotlib.pyplot as plt
    root=Path(root);campaign=Path(read(root/'request.json')['campaign_root'])
    results=read(root/'results.json')['results'];combined=[];manifest=[];shared=[]
    for item in results:
        body,split=item['body'],item['split']
        if item['status']!='completed':
            manifest.extend(dict(body=body,split=split,radius_cm=cm,statistic=s,status=item['status'],reason=item.get('reason')) for cm in cfg['radius_cm'] for s in range(1,10));continue
        output=Path(item['output']);readback=verify_file(output,reuse_audit=True)
        canonical=export_identified_tables(root,body,split,output,cfg['radius_cm'])
        dataset_figures(root,cfg,body,split,output,canonical)
        with (output/'scale_summary.csv').open() as f:
            combined.extend(dict(body=body,split=split,**row) for row in csv.DictReader(f))
        with (output/'graph_reachability.csv').open() as f:
            graph=list(csv.DictReader(f))
        with (output/'opportunities_and_state.csv').open() as f:
            opportunities=list(csv.DictReader(f))
        with (output/'continuous_chains.csv').open() as f:
            chains=list(csv.DictReader(f))
        shared.append(dict(body=body,split=split,independent_audit_reused_after_hash_check=readback.get('reused_after_full_hash_check',False),entrances=sum(int(r['events']) for r in opportunities if r['statistic']=='6'),
            censored=sum(int(r['censored']) for r in opportunities if r['statistic']=='6'),
            invalid=sum(int(r['invalid']) for r in opportunities if r['statistic']=='6'),
            two_hop_sequences=sum(r['hops']=='2' for r in chains),three_hop_sequences=sum(r['hops']=='3' for r in chains),
            zero_continuous_witness_sequences=sum(json.loads(r['counts']).get('matched',0)==0 for r in chains),
            speed_cuts=read(output/'speed_cuts.json')['cuts'],
            graph_base=next(int(r['base_reachable']) for r in graph if r['condition']=='augmented'),
            graph_augmented=next(int(r['reachable']) for r in graph if r['condition']=='augmented' and int(r['radius_cm'])==max(cfg['radius_cm'])),
            graph_denominator=int(graph[0]['denominator'])))
        files={1:['position_details.csv','relations.sqlite','support_buckets.csv','action_reference.csv'],2:['position_details.csv','relations.sqlite','visits.jsonl','action_reference.csv'],
            3:['position_details.csv','relations.sqlite','support_buckets.csv'],4:['position_details.csv','relations.sqlite','support_buckets.csv'],
            5:['position_details.csv','relations.sqlite','turn_costs.csv','turn_cost_summary.csv'],6:['continuation_opportunities.csv','initial_junction_visits.csv','position_details.csv'],
            7:['continuous_chains.csv','base_edges.csv'],8:['opportunities_and_state.csv','speed_cuts.json','entrance_state_outcomes.csv'],
            9:['graph_reachability.csv','graph_selection.json','base_edges.csv']}
        for cm in cfg['radius_cm']:
            for stat in range(1,10):
                manifest.append(dict(body=body,split=split,radius_cm=cm,radius_m=cm/100,statistic=stat,status='completed',
                    scale_dependent=stat in (1,2,3,4,5,6,9),shared_component=stat in (5,6,7,8,9),
                    files=[str(canonical/f) if (canonical/f).exists() else str(output/f) for f in files[stat]]+
                          ([str(canonical/'paired_evidence.csv.gz')] if stat<=5 else []),audit=str(output/'independent_audit.json')))
    analysis=root/'analysis';analysis.mkdir(exist_ok=True)
    table(analysis/'multiscale_summary.csv',combined);table(analysis/'shared_summary.csv',shared)
    combination_count=len(cfg['bodies'])*len(cfg['splits'])*len(cfg['radius_cm'])
    write(analysis/'completion_manifest.json',dict(combinations=combination_count,rows=manifest))
    figure,axes=plt.subplots(len(cfg['bodies']),len(cfg['splits']),figsize=(12,10),squeeze=False)
    for i,body in enumerate(cfg['bodies']):
        for j,split in enumerate(cfg['splits']):
            rows=[r for r in combined if r['body']==body and r['split']==split and r['statistic']=='3' and r.get('mode')=='endpoint' and r.get('layer')=='map']
            rows.sort(key=lambda r:int(r['radius_cm']))
            axes[i,j].plot([int(r['radius_cm'])/100 for r in rows],[int(r['matched_tails'])/int(r['tail_denominator']) for r in rows],marker='o')
            axes[i,j].set(title=f'{body} {split}',xlabel='XY tolerance (m)',ylabel='Tails with a map-valid downstream',ylim=(0,1));axes[i,j].grid(alpha=.2)
    figure.tight_layout();figure.savefig(analysis/'endpoint_coverage.png',dpi=160);plt.close(figure)
    lines=['# Giant-Stitch 多尺度轨迹关系统计','',
        '这是原始日志的离线统计。几何接近、图搜索可达和同一轨迹的连续见证分别报告；本轮没有策略训练或闭环执行。','',
        '| 身体 | 切分 | 半径 m | 同向直线配对 | 分叉配对 | 有地图合格下游的尾点 / 分母 | 正向近重复组 | 路口候选配对 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for body in cfg['bodies']:
        for split in cfg['splits']:
            for cm in [value for value in (10,50,100,400) if value in cfg['radius_cm']]:
                rows=[r for r in combined if r['body']==body and r['split']==split and int(r['radius_cm'])==cm]
                if not rows:continue
                def get(stat,mode='',layer='map'):
                    return next(r for r in rows if int(r['statistic'])==stat and (r.get('mode') or '')==mode and (r.get('layer') or 'map')==layer)
                a,b,c,d,e=get(1),get(2),get(3,'endpoint'),get(4,'forward'),get(5)
                lines.append(f"| {body} | {split} | {cm/100:g} | {a['pairs']} | {b['pairs']} | {c['matched_tails']} / {c['tail_denominator']} | {d['groups']} | {e['pairs']} |")
    lines.extend(['','## 连续记录与图连通','',
        f"| 身体 | 切分 | 进入次数 | 右截断 | 两跳 / 三跳序列数 | 完整见证为零的序列 | 基础 / {max(cfg['radius_cm'])/100:g} m 增边可达对 / 分母 |",
        '|---|---|---:|---:|---:|---:|---:|'])
    for row in shared:
        lines.append(f"| {row['body']} | {row['split']} | {row['entrances']} | {row['censored']} | {row['two_hop_sequences']} / {row['three_hop_sequences']} | {row['zero_continuous_witness_sequences']} | {row['graph_base']} / {row['graph_augmented']} / {row['graph_denominator']} |")
    lines.extend(['','## 复核与产物','',
        f'[全尺度主表](analysis/multiscale_summary.csv) · [共享统计](analysis/shared_summary.csv) · [{combination_count} 组合及九项清单](analysis/completion_manifest.json)',
        '[输入核验](input_preflight.json) · [固定小样本及敏感性](feature_preflight.json) · [运行结果索引](results.json)','',
        '每份结果目录的 relations.sqlite 保留原始配对证据和 pair_minima 去重视图；position_details.csv、support_buckets.csv 保留零支持实例及分母。events.jsonl、visits.jsonl 与输入行号对应。',
        'opportunities_and_state.csv、continuous_chains.csv、turn_costs.csv、graph_reachability.csv 和 graph_selection.json 分别保留观察机会、连续见证、转向参照、删记录后的连通和选择依据。','',
        '方向来自折线割线，累计转角为规定采样位置上割线方向的累计绝对角差。直线和分叉动作 RMS 对照保存在逐进度证据中。04 对最大 4 m 范围做精确有界对齐；未在该上限内找到完整对齐的代价留空，不把它解释为任意距离都不可对齐。','',
        '先完成 Point train 全量检查，再由公共队列按依赖使用最多两个 CPU 工作进程；库内单线程，计算核限定在 CPU 8–11。验证切分使用同身体训练切分的速度切点，训练 GPU 和补训所用 CPU 核未被该流程分配。','',
        '![首尾接续覆盖随容差变化](analysis/endpoint_coverage.png)',''])
    for item in results:
        if item['status']=='completed':
            body,split=item['body'],item['split']
            lines.append(f"- {body} {split}：[位置支持图](analysis/{body}/{split}/spatial_support.png) · [支持数分桶图](analysis/{body}/{split}/support_buckets.png) · [原始轨迹案例](analysis/{body}/{split}/examples.png) · [动作参照](analysis/{body}/{split}/action_reference.csv) · [逐配对 CSV](analysis/{body}/{split}/paired_evidence.csv.gz) · [几何质量](analysis/{body}/{split}/geometry_quality_summary.json) · [显式关联键与零步间隔](analysis/{body}/{split}/export_manifest.json)")
    complete=len(manifest)==len(cfg['bodies'])*len(cfg['splits'])*len(cfg['radius_cm'])*9 and all(r['status']=='completed' for r in manifest)
    lines.insert(2,f"当前状态：{'全部九项统计已完成并复算' if complete else '存在缺项，详见清单'}。")
    interpretation=root/'INTERPRETATION.md'
    if interpretation.exists():
        identity=read(root/'interpretation_identity.json')
        if sha(interpretation)!=identity['text_sha256'] or any(sha(root/name)!=digest for name,digest in identity['files'].items()):
            raise ValueError('Interpretation no longer matches its recorded result inputs')
        lines[3:3]=['',interpretation.read_text(),'']
    (root/'FINDINGS.md').write_text('\n'.join(lines))
    (campaign/'FINDINGS.md').write_text(f'# Giant-Stitch 多尺度轨迹审计\n\n[完整报告]({root}/FINDINGS.md)\n\n[逐文件结果]({root}/results.json)\n')
    if complete:audit_delivery(root,cfg)
    write(root/'status.json',dict(status='completed' if complete else 'incomplete',at=stamp(),completed_files=sum(r['status']=='completed' for r in results),planned_files=len(cfg['bodies'])*len(cfg['splits']),manifest_sha256=sha(analysis/'completion_manifest.json'),report_sha256=sha(root/'FINDINGS.md')))
    return complete


def audit_delivery(root,cfg):
    """Check full protocol coverage and the actual delivered artifacts."""
    import re
    from itertools import product
    from PIL import Image
    root=Path(root)
    expected=set(product(cfg['bodies'],cfg['splits'],cfg['radius_cm'],range(1,10)))
    manifest=read(root/'analysis/completion_manifest.json')
    actual=[(r['body'],r['split'],r['radius_cm'],r['statistic']) for r in manifest['rows']]
    if len(actual)!=len(expected) or set(actual)!=expected or any(r['status']!='completed' for r in manifest['rows']):
        raise ValueError('Delivery does not cover every registered body/split/radius/statistic')
    for row in manifest['rows']:
        for file in [*row['files'],row['audit']]:
            if not Path(file).is_file():raise ValueError(f'Missing delivered artifact: {file}')
    checked=[]
    for result in read(root/'results.json')['results']:
        source=Path(result['output']);receipt=source/'receipt.json';audit=read(source/'independent_audit.json')
        if sha(receipt)!=result['receipt_sha256'] or not audit['passed'] or audit['receipt_sha256']!=sha(receipt):
            raise ValueError('Final result and independent recount differ')
        body,split=result['body'],result['split'];dest=root/'analysis'/body/split
        exported=read(dest/'paired_export.json')
        if exported['database_sha256']!=read(receipt)['files']['relations.sqlite'] or sha(dest/'paired_evidence.csv.gz')!=exported['sha256']:
            raise ValueError('Complete CSV evidence differs from its signed database')
        visits=0
        with (dest/'visits.jsonl').open() as stream:
            for line in stream:
                row=json.loads(line);visits+=1
                if row['dataset']!=f'{body}maze-giant-stitch-v0' or row['split']!=split:
                    raise ValueError('Exported visit has an incorrect input identity')
                if row['observed_steps_after_entry']<0 or row['status'] in ('completed','return') and row['observed_steps_after_entry']<row['steps']:
                    raise ValueError('Observation exposure does not cover the observed crossing')
        for name in ('support_buckets.png','spatial_support.png','examples.png'):
            with Image.open(dest/name) as image:image.verify()
        directions=read(dest/'map_instances.json')['junction_direction_catalogue']
        applicable=sum(row['applicable'] for row in directions)
        with (dest/'support_buckets.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['statistic']=='5' and int(row['denominator'])!=applicable:
                    raise ValueError('Junction bucket denominator includes nonexistent arms')
        checked.append(dict(body=body,split=split,paired_evidence_rows=exported['rows'],visits=visits,
            applicable_junction_direction_pairs=applicable,source_receipt_sha256=sha(receipt),paired_csv_sha256=exported['sha256']))
    inputs=[]
    for entry in read(root/'inputs.json'):
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Original raw archive changed')
        folder=root/'inputs'/entry['body']/entry['split'];summary=read(folder/'summary.json')
        if any(sha(folder/name)!=digest for name,digest in summary['files'].items()):raise ValueError('Prepared input changed')
        inputs.append(dict(body=entry['body'],split=entry['split'],sha256=entry['sha256']))
    for target in re.findall(r'\]\(([^)]+)\)',(root/'FINDINGS.md').read_text()):
        if not target.startswith(('https://','http://','#')) and not (root/target.split('#')[0]).exists():
            raise ValueError(f'Broken final report link: {target}')
    result=dict(passed=True,at=stamp(),combinations=len(expected)//9,statistic_entries=len(expected),files=checked,inputs=inputs,
        manifest_sha256=sha(root/'analysis/completion_manifest.json'),report_sha256=sha(root/'FINDINGS.md'))
    write(root/'analysis/delivery_audit.json',result)
    return result


def export_identified_tables(root,body,split,source,radii,output_root=None):
    """Add explicit dataset/split keys without modifying signed producer artifacts."""
    destination=(Path(output_root) if output_root else Path(root)/'analysis')/body/split;destination.mkdir(parents=True,exist_ok=True)
    dataset=f'{body}maze-giant-stitch-v0';exports={}
    map_info=read(Path(root)/'map_instances.json')
    grid=Grid(map_info['cells'],map_info['unit'],map_info['offset'])
    section_ids={row['instance_id']:f"{row['origin'][0]},{row['origin'][1]}>{row['destination'][0]},{row['destination'][1]}" for row in map_info['sections']}
    def vertex_id(index):
        index=int(index)
        if index in section_ids:return 'section:'+section_ids[index]
        return ('head:' if (index-len(section_ids))%2==0 else 'tail:')+str((index-len(section_ids))//2)
    fixed={'turn_costs.csv':'5','initial_junction_visits.csv':'6','base_edges.csv':'7;9',
           'quality.csv':'shared','continuous_chains.csv':'7','graph_reachability.csv':'9'}
    for path in source.glob('*.csv'):
        target=destination/path.name
        with path.open() as inp,target.with_suffix('.tmp').open('w',newline='') as out:
            reader=csv.DictReader(inp);fields=list(dict.fromkeys(['dataset','split','statistic','instance_id','radius_cm','radius_m','section_index','source_id','destination_id','source_reason','return_direction',*(reader.fieldnames or [])]))
            writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
            count=0
            for row in reader:
                ident=row.get('instance_id')
                if not ident:
                    if path.name=='base_edges.csv':ident=f"{row['source']}>{row['destination']}"
                    elif path.name=='turn_costs.csv':ident=f"{row['cell']}:{row['origin']}>{row['destination']}"
                    elif path.name=='support_buckets.csv':ident=f"bucket:{row['measure']}:{row['low']}:{row['high']}"
                    elif path.name=='graph_reachability.csv':ident=row.get('object_id') or 'all_section_pairs'
                    else:ident='shared'
                stat=row.get('statistic') or fixed.get(path.name,'shared')
                if stat in ('1','2','6','8') and str(ident).isdigit():
                    row['section_index']=ident;ident=section_ids[int(ident)]
                if path.name=='continuous_chains.csv':ident=' | '.join(section_ids[i] for i in json.loads(row['sections']))
                if path.name=='base_edges.csv':
                    row['source_id']=vertex_id(row['source']);row['destination_id']=vertex_id(row['destination'])
                    ident=row['source_id']+' | '+row['destination_id']
                if path.name=='turn_costs.csv':
                    cell=np.asarray(json.loads(row['cell']));origin=np.asarray(json.loads(row['origin']))
                    row['return_direction']=json.loads(row['origin'])==json.loads(row['destination'])
                    row['source_reason']=row.get('reason','')
                    if not row.get('reference_episode') and not grid.valid(tuple(2*cell-origin)):
                        row['reason']='no_straight_exit'
                writer.writerow(dict(row,dataset=dataset,split=split,statistic=stat,instance_id=ident))
                count+=1
        target.with_suffix('.tmp').replace(target)
        exports[path.name]=dict(rows=count,source=str(path),source_sha256=sha(path),sha256=sha(target))
    event_order={};counters=Counter();zero_intervals=0;previous=None;state_groups={};exposure=defaultdict(list)
    input_folder=Path(root)/'inputs'/body/split
    episode_ends=np.load(input_folder/'ends.npy')
    breaks=defaultdict(list)
    with (source/'quality.csv').open() as f:
        for row in csv.DictReader(f):breaks[int(row['episode'])].append(int(row['row0']))
    for values in breaks.values():values.sort()
    cuts=read(source/'speed_cuts.json')['cuts']
    for name in ('events.jsonl','visits.jsonl'):
        path=source/name;target=destination/name;count=0
        with path.open() as inp,target.with_suffix('.tmp').open('w') as out:
            for line in inp:
                row=json.loads(line);episode=row['episode'];segment=row['segment']
                row.update(dataset=dataset,split=split,episode_id=episode,segment_id=segment,radius_cm=None,radius_m=None)
                if name=='events.jsonl':
                    row['global_event_order']=row['order'];row['segment_event_order']=counters[episode,segment]
                    counters[episode,segment]+=1;event_order[episode,row['order']]=row['segment_event_order']
                    if previous and (previous['episode'],previous['segment'],previous['step'])==(episode,segment,row['step']):zero_intervals+=1
                    previous=row
                    row.update(statistic='shared',instance_id=section_ids[row['section']],section_id=section_ids[row['section']])
                else:
                    row['entry_segment_event_order']=event_order[episode,row['entry_order']]
                    row.update(statistic='5;6;8',instance_id=section_ids[row['entry_section']])
                    layer=speed_layer(row['speed'] if row['speed'] is not None else float('nan'),cuts)
                    row['speed_layer']=layer
                    last_available=breaks[episode][segment] if segment<len(breaks[episode]) else int(episode_ends[episode])
                    row['last_available_record_row']=last_available
                    row['observed_steps_after_entry']=last_available-row['entry_row']
                    if row['observed_steps_after_entry']<0:raise ValueError('Negative observation exposure after an entrance')
                    exposure[row['instance_id']].append(row['observed_steps_after_entry'])
                    key=(row['instance_id'],layer,row['status'],str(row['exit_cell']))
                    group=state_groups.setdefault(key,dict(episodes=set(),steps=[]))
                    group['episodes'].add(episode);group['steps'].append(row['steps'])
                out.write(json.dumps(row,separators=(',',':'))+'\n');count+=1
        target.with_suffix('.tmp').replace(target)
        exports[name]=dict(rows=count,source=str(path),source_sha256=sha(path),sha256=sha(target))
    write(destination/'export_manifest.json',dict(dataset=dataset,split=split,files=exports,
        zero_control_step_intervals=zero_intervals,source_receipt_sha256=sha(source/'receipt.json'),
        source_database=str(source/'relations.sqlite'),database_identity=dict(dataset=dataset,split=split)))
    catalogue=[]
    for cell in grid.open:
        if not grid.junction(cell):continue
        arms=[(cell[0]+di,cell[1]+dj) for di,dj in [(-1,0),(0,-1),(0,1),(1,0)]]
        for origin in arms:
            for target in arms:
                applicable=grid.valid(origin) and grid.valid(target)
                catalogue.append(dict(instance_id=f'{cell[0]},{cell[1]}:{origin[0]},{origin[1]}>{target[0]},{target[1]}',
                    cell=cell,origin=origin,destination=target,return_direction=origin==target,
                    applicable=bool(applicable),reason=None if applicable else 'blocked_or_nonexistent_arm'))
    write(destination/'map_instances.json',dict(map_info,dataset=dataset,split=split,
        sections=[dict(row,section_index=row['instance_id'],instance_id=section_ids[row['instance_id']]) for row in map_info['sections']],
        junction_direction_catalogue=catalogue,
        graph_vertex_order='numeric section index, then alternating head/tail vertices in original episode order'))
    action_reference(destination,source,dataset,split,radii)
    state_rows=[]
    for (instance,layer,status,exit_cell),group in sorted(state_groups.items()):
        state_rows.append(dict(dataset=dataset,split=split,statistic=8,instance_id=instance,radius_cm=None,radius_m=None,
            speed_layer=layer,status=status,exit_cell=exit_cell,events=len(group['steps']),episodes=len(group['episodes']),
            control_steps=group['steps'],step_kind='complete crossing' if status in ('completed','return') else 'observed exposure',
            step_quantiles=np.quantile(group['steps'],[.1,.5,.9]).tolist()))
    table(destination/'entrance_state_outcomes.csv',state_rows)
    opportunities=[]
    with (destination/'opportunities_and_state.csv').open() as f:
        for row in csv.DictReader(f):
            if row['statistic']!='6':continue
            values=exposure[row['instance_id']]
            opportunities.append(dict(row,opportunity_kind='directed_entrance',observed_steps_after_entry=values,
                exposure_quantiles=np.quantile(values,[.1,.5,.9]).tolist() if values else []))
    with (source/'scale_summary.csv').open() as f:
        for row in csv.DictReader(f):
            if row['statistic']=='3' and row['mode']=='endpoint' and row['layer']=='map':
                opportunities.append(dict(dataset=dataset,split=split,statistic=6,instance_id='all_original_tails',
                    radius_cm=row['radius_cm'],radius_m=row['radius_m'],opportunity_kind='original_tail',
                    tail_denominator=row['tail_denominator'],no_downstream_tails=row['zero_tails'],matched_tails=row['matched_tails']))
    table(destination/'continuation_opportunities.csv',opportunities)
    with (destination/'turn_costs.csv').open() as stream:turns=list(csv.DictReader(stream))
    turn_summary=[]
    for returns in (False,True):
        chosen=[row for row in turns if row['return_direction']==str(returns)]
        matched=[row for row in chosen if row['reference_episode']!='']
        differences=[int(row['step_difference']) for row in matched]
        turn_summary.append(dict(dataset=dataset,split=split,statistic=5,instance_id='return' if returns else 'turn',radius_cm=None,radius_m=None,
            turns=len(chosen),matched_turns=len(matched),distinct_straight_records=len({(r['reference_episode'],r['reference_entry_order']) for r in matched}),
            reasons=dict(Counter(row['reason'] or 'matched' for row in chosen)),
            matched_step_difference_quantiles=np.quantile(differences,[.1,.5,.9]).tolist() if differences else [],
            absolute_steps_quantiles=np.quantile([int(r['steps']) for r in chosen],[.1,.5,.9]).tolist() if chosen else []))
    table(destination/'turn_cost_summary.csv',turn_summary)
    selection=read(source/'graph_selection.json')
    tested=Counter(item[0] for item in selection['removals'])
    total_episodes=read(source/'receipt.json')['episodes']
    write(destination/'graph_selection.json',dict(selection,dataset=dataset,split=split,statistic=9,
        selection_radius_cm=max(radii),duplicate_group_radius_cm=50,
        tested_objects=dict(tested),skipped_reasons=dict(
            zero_participation_and_zero_exclusive_support=total_episodes-selection['single_candidates'],
            single_record_budget_limit=selection['single_candidates']-tested['episode'],
            group_budget_limit=selection['group_candidates']-tested['group']),
        no_new_reachable_pairs=selection['new_reachable_pairs']==0,
        no_eligible_removal_object=not selection['removals']))
    paired_csv_export(root,body,split,source,destination,section_ids,radii)
    combined_quality=read(source/'candidate_quality.json')['counts']['3']
    with sqlite3.connect(f'file:{source / "relations.sqlite"}?mode=ro',uri=True) as con:
        strict=dict(con.execute("SELECT coalesce(json_extract(detail,'$.map_rejection'),'map_pass'),count(*) FROM evidence WHERE statistic=3 AND mode='endpoint' AND layer='distance' GROUP BY 1"))
    window={key:value-strict.get(key,0) for key,value in combined_quality.items()}
    if any(value<0 for value in window.values()):raise ValueError('Endpoint quality layer counts do not reconcile')
    write(destination/'endpoint_quality_by_mode.json',dict(dataset=dataset,split=split,statistic=3,
        candidate_radius_cm=max(radii),unit='atomic position pairs; window atoms are not independent episode pairs',
        endpoint={key:strict.get(key,0) for key in combined_quality},window=window))
    if read(source/'receipt.json')['episodes']==read(input_folder/'summary.json')['episodes']:
        episode_diagnostics(root,body,split,source,destination,breaks)
    return destination


def episode_diagnostics(root,body,split,source,destination,breaks):
    from impls.graphs.trajectory_audit.geometry import arc,directions
    root=Path(root);folder=root/'inputs'/body/split;cfg=read(root/'config.json')
    meta=read(folder/'summary.json');dt=meta['model']['step_seconds']
    qpos=np.load(folder/'qpos.npy',mmap_mode='r');starts=np.load(folder/'starts.npy');ends=np.load(folder/'ends.npy')
    rows=[]
    for episode,(start,end) in enumerate(zip(starts,ends)):
        xy=np.asarray(qpos[start:end+1,:2],float);increments=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        bad=sorted(set(i-int(start) for i in breaks[episode]));valid=increments.copy()
        if bad:valid[bad]=0.
        record=dict(dataset=f'{body}maze-giant-stitch-v0',split=split,statistic='shared',instance_id=f'episode:{episode}',
            radius_cm=None,radius_m=None,episode_id=episode,first_row=int(start),last_row=int(end),
            recorded_rows=int(end-start+1),recorded_control_steps=int(end-start),recorded_seconds=float((end-start)*dt),
            original_polyline_metres=float(np.sum(increments)),map_valid_polyline_metres=float(np.sum(valid)),
            rejected_transitions=len(bad),map_valid_transitions=int(end-start)-len(bad))
        for label,part in [('head',xy[:bad[0]+1] if bad else xy),('tail',xy[bad[-1]+1:] if bad else xy)]:
            distance=arc(part);length=min(cfg['endpoint_window_m'],distance[-1])
            inward=np.unique(np.r_[np.arange(0,length,cfg['spacing_m']),length])
            positions=distance[-1]-inward if label=='tail' else inward
            tangent=directions(part,distance,positions,cfg['direction_halfwidth_m'])
            record[label+'_window_metres']=float(length)
            record[label+'_window_short']=bool(length<cfg['endpoint_window_m']-EPS)
            record[label+'_unknown_direction_samples']=int((~np.isfinite(tangent).all(1)).sum())
        rows.append(record)
    table(destination/'episode_geometry.csv',rows)
    write(destination/'geometry_quality_summary.json',dict(dataset=f'{body}maze-giant-stitch-v0',split=split,
        episodes=len(rows),map_rejected_transitions=sum(r['rejected_transitions'] for r in rows),
        map_valid_transitions=sum(r['map_valid_transitions'] for r in rows),
        geometric_length_quantiles=np.quantile([r['original_polyline_metres'] for r in rows],[.1,.5,.9]).tolist(),
        short_head_windows=sum(r['head_window_short'] for r in rows),short_tail_windows=sum(r['tail_window_short'] for r in rows),
        unknown_head_direction_samples=sum(r['head_unknown_direction_samples'] for r in rows),
        unknown_tail_direction_samples=sum(r['tail_unknown_direction_samples'] for r in rows)))


def paired_csv_export(root,body,split,source,destination,section_ids,radii):
    """Complete compressed CSV evidence, with explicit input identity and frame ranges."""
    import gzip
    import io
    import hashlib
    import inspect
    path=destination/'paired_evidence.csv.gz';receipt_path=destination/'paired_export.json'
    database=source/'relations.sqlite';database_sha=sha(database)
    export_identity=dict(code_sha256=hashlib.sha256(inspect.getsource(paired_csv_export).encode()).hexdigest(),
        section_ids_sha256=hashlib.sha256(json.dumps(section_ids,sort_keys=True).encode()).hexdigest(),radii=radii)
    if receipt_path.exists():
        old=read(receipt_path)
        if old['database_sha256']==database_sha and old.get('export_identity')==export_identity and path.exists() and sha(path)==old['sha256']:return old
    folder=Path(root)/'inputs'/body/split
    starts=np.load(folder/'starts.npy');ends=np.load(folder/'ends.npy')
    fields=['dataset','split','statistic','mode','layer','instance_id','source_instance_id','evidence_row_id',
        'radius_cm','radius_m','episode_a','episode_b','episode_a_first_row','episode_a_last_row',
        'episode_b_first_row','episode_b_last_row','distance_m','evidence_json']
    count=0;temporary=path.with_suffix('.tmp.gz')
    with (sqlite3.connect(f'file:{database}?mode=ro',uri=True) as con,temporary.open('wb') as raw,
         gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=1,mtime=0,filename='') as compressed,
         io.TextIOWrapper(compressed,encoding='utf-8',newline='') as stream):
        writer=csv.writer(stream);writer.writerow(fields)
        expected=con.execute('SELECT count(*) FROM evidence').fetchone()[0]
        for row_id,stat,mode,layer,instance,a,b,distance,detail in con.execute('SELECT rowid,* FROM evidence ORDER BY rowid'):
            label=section_ids[int(instance)] if stat in (1,2) else instance
            writer.writerow([f'{body}maze-giant-stitch-v0',split,stat,mode,layer,label,instance,row_id,'','',a,b,
                int(starts[a]),int(ends[a]),int(starts[b]),int(ends[b]),distance,detail])
            count+=1
        if count!=expected:raise ValueError('CSV evidence row count differs from the database')
    temporary.replace(path)
    lines=0;digest=hashlib.sha256()
    with gzip.open(path,'rb') as stream:
        while chunk:=stream.read(8*1024*1024):lines+=chunk.count(b'\n');digest.update(chunk)
    if lines!=count+1:raise ValueError('Compressed evidence did not round-trip every row')
    result=dict(rows=count,dataset=f'{body}maze-giant-stitch-v0',split=split,
        database=str(database),database_sha256=database_sha,sha256=sha(path),uncompressed_sha256=digest.hexdigest(),
        candidate_max_radius_cm=max(radii),boundary_epsilon_m=1e-9,
        scale_rule='shared candidates: compare distance_m to radius_m + epsilon; 01 coverage uses each qualified window',
        fields=fields,export_identity=export_identity)
    write(receipt_path,result)
    return result


def action_reference(destination,source,dataset,split,radii):
    """Compare per-pair RMS on the best qualified complete window, at every radius."""
    import inspect
    import hashlib
    destination,source=Path(destination),Path(source)
    identity=dict(database_sha256=read(source/'receipt.json')['files']['relations.sqlite'],
        code_sha256=hashlib.sha256(inspect.getsource(action_reference).encode()).hexdigest())
    cache=destination/'action_pair_cache.npz';cache_receipt=destination/'action_pair_cache.json'
    arrays={}
    if cache_receipt.exists():
        prior=read(cache_receipt)
        if prior.get('identity')==identity and cache.exists() and sha(cache)==prior['sha256']:
            with np.load(cache,allow_pickle=False) as saved:arrays=dict(saved)
    if not arrays:
        with sqlite3.connect(f'file:{source / "relations.sqlite"}?mode=ro',uri=True) as con:
            for stat in (1,2):
                seen=set();records=[]
                query="SELECT instance,a,b,distance,detail FROM evidence WHERE statistic=? AND mode='' AND layer='map' ORDER BY distance,rowid"
                for instance,a,b,distance,text in con.execute(query,(stat,)):
                    key=(instance,a,b)
                    if key in seen:continue
                    seen.add(key);row=json.loads(text)
                    window=min(row['windows'],key=lambda w:(w['cost'],w['tick0']))
                    ix=[i for i,t in enumerate(row['ticks']) if window['tick0']<=t<=window['tick1']]
                    if not ix:continue
                    rms=float(np.mean(np.asarray(row['action_rms'])[ix]))
                    speed=float(np.mean(np.abs(np.asarray(row['speed_difference'])[ix])))
                    heading=float(np.mean(np.abs(np.asarray(row['body_heading_difference_deg'])[ix]))) if 'body_heading_difference_deg' in row else float('nan')
                    records.append((key,distance,rms,speed,heading,len(ix)))
                records.sort(key=lambda r:r[0])
                arrays[f's{stat}']=np.asarray([row[1:] for row in records],dtype=np.float64).reshape(-1,5)
                print('action-reference-cache',dataset,split,stat,len(records),flush=True)
        temporary=cache.with_suffix('.tmp.npz');np.savez(temporary,**arrays);temporary.replace(cache)
        write(cache_receipt,dict(identity=identity,sha256=sha(cache),selection='minimum distance then original insertion order; original window order breaks equal-cost window ties'))
    results=[]
    for stat in (1,2):
        for cm in radii:
                selected=arrays[f's{stat}'][arrays[f's{stat}'][:,0]<=cm/100+EPS]
                values,speed,heading=selected[:,1],selected[:,2],selected[:,3]
                heading=heading[np.isfinite(heading)];points=int(selected[:,4].sum())
                results.append(dict(dataset=dataset,split=split,statistic=stat,instance_id='all_matched_pairs',radius_cm=cm,radius_m=cm/100,
                    pair_count=len(values),progress_points=points,action_rms_mean=float(np.mean(values)) if len(values) else None,
                    action_rms_quantiles=np.quantile(values,[.1,.5,.9]).tolist() if len(values) else [],
                    absolute_speed_difference_mean=float(np.mean(speed)) if len(speed) else None,
                    absolute_body_heading_difference_mean=float(np.mean(heading)) if len(heading) else None,
                    selection='one minimum-cost complete window per instance and unordered episode pair'))
    table(destination/'action_reference.csv',results)


def dataset_figures(root,cfg,body,split,source,destination):
    import matplotlib.pyplot as plt
    with (source/'support_buckets.csv').open() as f:bucket_rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(5,1,figsize=(11,15))
    labels=['01 straight overlap','02 shared approach / fork','03 downstream tails','04 non-singleton groups','05 junction encounters']
    colors=plt.get_cmap('viridis')(np.linspace(.05,.95,len(BUCKETS)))
    for stat,ax in enumerate(axes,1):
        mode='endpoint' if stat==3 else 'forward' if stat==4 else ''
        measure='matched_episodes' if stat in (1,2,5) else 'distinct_downstream_episodes' if stat==3 else 'group_episodes'
        rows=[r for r in bucket_rows if int(r['statistic'])==stat and r.get('mode','')==mode and r['measure']==measure and (stat==4 or r.get('layer')=='map')]
        baseline=np.zeros(len(cfg['radius_cm']))
        for (lo,hi),color in zip(BUCKETS,colors):
            values=[sum(int(r['instances']) for r in rows if int(r['radius_cm'])==cm and int(r['low'])==lo) for cm in cfg['radius_cm']]
            ax.bar(np.arange(len(values)),values,bottom=baseline,color=color,label=f'{lo}+' if hi is None else str(lo) if lo==hi else f'{lo}–{hi}')
            baseline+=values
        ax.set(title=labels[stat-1],xticks=np.arange(len(cfg['radius_cm'])),xticklabels=[f'{cm/100:g}' for cm in cfg['radius_cm']],
               ylabel='tails' if stat==3 else 'groups' if stat==4 else 'instances',xlabel='XY tolerance (m)')
    axes[0].legend(ncol=4,title='Distinct episode support / downstream count / group size',fontsize=8)
    fig.suptitle(f'{body} {split}: matched-support distributions');fig.tight_layout();fig.savefig(destination/'support_buckets.png',dpi=140);plt.close(fig)
    info=read(Path(root)/'map_instances.json');grid=Grid(info['cells'],info['unit'],info['offset'])
    folder=Path(root)/'inputs'/body/split
    qpos=np.load(folder/'qpos.npy',mmap_mode='r');starts=np.load(folder/'starts.npy');ends=np.load(folder/'ends.npy')
    with (source/'events.jsonl').open() as f:
        event_index={(row['episode'],row['order']):row for row in map(json.loads,f)}
    with (source/'position_details.csv').open() as f:
        unsupported=sorted(((-int(row['matched_episodes']),row['instance_id']) for row in csv.DictReader(f)
            if row['statistic']=='5' and row['radius_cm']==str(max(cfg['radius_cm'])) and row.get('layer')=='map'
            and row['raw_events']=='0' and int(row['matched_episodes'])>0))
    fig,axes=plt.subplots(2,2,figsize=(12,10));examples=[]
    with sqlite3.connect(source/'relations.sqlite') as con:
        for stat,ax in zip((1,2,3,5),axes.flat):
            mode='endpoint' if stat==3 else ''
            found=con.execute("SELECT detail FROM evidence WHERE statistic=? AND mode=? AND layer='map' ORDER BY distance,a,b,instance,rowid LIMIT 1",(stat,mode)).fetchone()
            selection='minimum qualified distance; fixed episode tie order'
            if stat==5 and unsupported:
                found=con.execute("SELECT detail FROM evidence WHERE statistic=5 AND mode='' AND layer='map' AND instance=? ORDER BY distance,a,b,rowid LIMIT 1",(unsupported[0][1],)).fetchone()
                selection='highest supported candidate direction with zero observed complete turns; closest pair'
            if not found:
                ax.text(.5,.5,'No qualified pair within 4 m',ha='center',transform=ax.transAxes);ax.set_title(f'{stat:02d}');continue
            row=json.loads(found[0]);a,b=row['episode_a'],row['episode_b']
            ax.imshow(grid.cells,origin='lower',extent=(-6,grid.cells.shape[1]*4-6,-6,grid.cells.shape[0]*4-6),cmap='Greys',vmin=0,vmax=1,alpha=.45)
            for episode,color in [(a,'#1f77b4'),(b,'#d62728')]:
                xy=qpos[starts[episode]:ends[episode]+1,:2];ax.plot(xy[:,0],xy[:,1],color=color,label=f'episode {episode}',linewidth=1.1)
            if 'xy_a' in row:
                points=np.array([row['xy_a'],row['xy_b']])
            else:
                from impls.graphs.trajectory_audit.features import axis_window
                window=min(row['windows'],key=lambda w:(w['cost'],w['tick0']))
                tick=(window['tick0']+window['tick1'])//2;points=[]
                for ep,order_key,color in [(a,'order_a','#1f77b4'),(b,'order_b','#d62728')]:
                    axis=axis_window(np.asarray(qpos[starts[ep]:ends[ep]+1,:2],float),event_index[ep,row[order_key]],
                        int(starts[ep]),grid,cfg['spacing_m'],cfg['local_window_m'],cfg['direction_halfwidth_m'])
                    points.append(axis['xy'][np.flatnonzero(axis['ticks']==tick)[0]])
                    chosen=(axis['ticks']>=window['tick0'])&(axis['ticks']<=window['tick1'])
                    segment=axis['xy'][chosen]
                    ax.plot(segment[:,0],segment[:,1],color=color,linewidth=3)
                    if len(segment)>3:ax.annotate('',xy=segment[-1],xytext=segment[-4],arrowprops=dict(arrowstyle='->',color=color,lw=1.5))
                points=np.asarray(points)
            center=points.mean(0);ax.scatter(points[:,0],points[:,1],s=28,c=['#1f77b4','#d62728'])
            ax.set(xlim=(center[0]-5,center[0]+5),ylim=(center[1]-5,center[1]+5),xlabel='World X (m)',ylabel='World Y (m)',
                   title=f"{stat:02d}: selected pair, distance {row['distance']:.3f} m")
            ax.legend(fontsize=8);ax.set_aspect('equal');examples.append(dict(statistic=stat,selection=selection,evidence=row))
    fig.suptitle(f'{body} {split}: original logged trajectories (local views)');fig.tight_layout();fig.savefig(destination/'examples.png',dpi=150);plt.close(fig)
    write(destination/'examples.json',dict(dataset=f'{body}maze-giant-stitch-v0',split=split,examples=examples,
        note='Illustrative minimum-distance examples; full populations and negative cases remain in the ledgers.'))
    spatial_support_figure(source,destination,grid,qpos,ends,body,split)


def spatial_support_figure(source,destination,grid,qpos,ends,body,split):
    import matplotlib.pyplot as plt
    junctions=defaultdict(list);tails=defaultdict(list)
    with (source/'position_details.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['radius_cm']!='50' or row.get('layer')!='map':continue
            if row['statistic']=='5':
                cell,arms=row['instance_id'].split(':');origin,target=arms.split('>')
                if origin!=target:junctions[tuple(map(int,cell.split(',')))].append((int(row['raw_episodes']),int(row['matched_episodes'])))
            elif row['statistic']=='3' and row.get('mode')=='endpoint' and row.get('tail_episode'):
                episode=int(row['tail_episode']);cell=grid.cell(qpos[ends[episode],:2]);tails[cell].append(int(row['downstream_episodes'])>0)
    rows=[]
    for cell,values in sorted(junctions.items()):
        rows.append(dict(dataset=f'{body}maze-giant-stitch-v0',split=split,statistic=5,instance_id=f'{cell[0]},{cell[1]}',
            radius_cm=50,radius_m=.5,cell=cell,minimum_raw_episodes=min(v[0] for v in values),
            minimum_matched_episodes=min(v[1] for v in values),direction_pairs=len(values),aggregation='minimum over non-return direction pairs'))
    for cell,values in sorted(tails.items()):
        rows.append(dict(dataset=f'{body}maze-giant-stitch-v0',split=split,statistic=3,instance_id=f'{cell[0]},{cell[1]}',
            radius_cm=50,radius_m=.5,cell=cell,tail_denominator=len(values),matched_tails=sum(values),tail_coverage=sum(values)/len(values),aggregation='all original tails in this cell'))
    table(destination/'spatial_support.csv',rows)
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    extent=(-grid.offset[0]-grid.unit/2,grid.cells.shape[1]*grid.unit-grid.offset[0]-grid.unit/2,
            -grid.offset[1]-grid.unit/2,grid.cells.shape[0]*grid.unit-grid.offset[1]-grid.unit/2)
    for ax,key,title in zip(axes,['minimum_raw_episodes','minimum_matched_episodes','tail_coverage'],
            ['Minimum observed turn support','Minimum candidate direction support','Tails with a downstream match']):
        ax.imshow(grid.cells,origin='lower',extent=extent,cmap='Greys',vmin=0,vmax=1,alpha=.35)
        selected=[r for r in rows if key in r]
        if selected:
            xy=np.asarray([grid.center(r['cell']) for r in selected]);values=[r[key] for r in selected]
            dots=ax.scatter(xy[:,0],xy[:,1],c=values,s=45,cmap='viridis',vmin=0,vmax=1 if key=='tail_coverage' else max(1,max(values)))
            fig.colorbar(dots,ax=ax,shrink=.7,label='fraction' if key=='tail_coverage' else 'distinct episodes')
        ax.set(title=title,xlabel='World X (m)',ylabel='World Y (m)',aspect='equal')
    fig.suptitle(f'{body} {split}: 0.5 m tolerance; non-return junction directions / original tails')
    fig.tight_layout();fig.savefig(destination/'spatial_support.png',dpi=160);plt.close(fig)


def analyze_local_overlap(root,body,split,features,output):
    """Statistic 01 only, using the same geometry, ledger and coverage union."""
    from impls.graphs.trajectory_audit.relations import local_pairs
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    cfg=read(root/'config.json');info=read(root/'map_instances.json');grid=Grid(info['cells'],info['unit'],info['offset'])
    folder=root/'inputs'/body/split
    arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('actions','qvel')}
    for length in cfg['local_windows_m']:
        part=output/f'window_{length:g}m';part.mkdir()
        local=dict(cfg,local_window_m=length)
        relation_ledger(part/'relations.sqlite',[(1,local_pairs(features['events'],grid,arrays['actions'],arrays['qvel'],local))],cfg['pair_block_size'])
        with sqlite3.connect(part/'relations.sqlite') as con:scale_tables(part,con,features,grid,local)
    write(output/'speed_cuts.json',dict(cuts=[],applicable=False))
    receipt=dict(body=body,split=split,completed_statistics=[1],local_windows_m=cfg['local_windows_m'],
        local_pair_rule=cfg['local_pair_rule'],local_length_ratio=cfg['local_length_ratio'],
        radius_cm=cfg['radius_cm'],episodes=len(features['episodes']),
        files={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()})
    write(output/'receipt.json',receipt);verify_local_overlap(output)
    return receipt


def verify_local_overlap(output, *, reuse_audit=False):
    """Recount unique pairs, participants and merged coverage from saved windows."""
    output=Path(output);receipt=read(output/'receipt.json');checks=0
    for name,digest in receipt['files'].items():
        if sha(output/name)!=digest:raise ValueError(f'Local overlap artifact changed: {name}')
    prior=output/'independent_audit.json'
    if reuse_audit and prior.exists():
        saved=read(prior)
        if saved.get('passed') and saved.get('receipt_sha256')==sha(output/'receipt.json'):
            return dict(saved,reused_after_full_hash_check=True)
    for length in receipt['local_windows_m']:
        part=output/f'window_{length:g}m'
        with sqlite3.connect(part/'relations.sqlite') as con:
            if con.execute('SELECT count(*) FROM evidence WHERE a=b').fetchone()[0]:raise ValueError('Self pair')
            for row in csv.DictReader((part/'scale_summary.csv').open()):
                radius=float(row['radius_m']);pairs=set();intervals=defaultdict(list)
                for a,b,detail in con.execute('SELECT a,b,detail FROM evidence WHERE distance<=?',(radius+EPS,)):
                    pairs.add((a,b))
                    for w in json.loads(detail)['windows']:
                        if w['cost']>radius+EPS:continue
                        la=w['a_arc'][1]-w['a_arc'][0];lb=w['b_arc'][1]-w['b_arc'][0]
                        if receipt['local_pair_rule']=='length_ratio' and max(la,lb)>receipt['local_length_ratio']*min(la,lb)+EPS:raise ValueError('Length ratio violated')
                        intervals[a].append(w['a_arc']);intervals[b].append(w['b_arc'])
                covered=0.
                for segments in intervals.values():
                    # Endpoint sweep independent of union_length used in the report.
                    ends=sorted([(a,1) for a,b in segments]+[(b,-1) for a,b in segments]);active=0;last=0.
                    for x,delta in ends:
                        if active:covered+=x-last
                        active+=delta;last=x
                if len(pairs)!=int(row['pairs']) or len(intervals)!=int(row['participating_episodes']) or not np.isclose(covered,float(row['covered_metres']),atol=1e-7,rtol=1e-10):raise ValueError('Independent overlap recount differs')
                checks+=1
    audit=dict(passed=True,checks=checks,receipt_sha256=sha(output/'receipt.json'))
    write(output/'independent_audit.json',audit);return audit


def local_resolution_check(root,cfg,body,coarse,selected,output,grid):
    from impls.graphs.trajectory_audit.features import features
    from impls.graphs.trajectory_audit.relations import local_pairs
    folder=root/'inputs'/body/'train';fine_cfg=dict(cfg,spacing_m=cfg['sensitivity_spacing_m'])
    fine=features(folder,grid,selected,fine_cfg['spacing_m'],cfg['endpoint_window_m'],max(cfg['local_windows_m']),cfg['direction_halfwidth_m'])
    arrays={k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('actions','qvel')};rows=[]
    for length in cfg['local_windows_m']:
        sets=[];candidates=[]
        for data,config in ((coarse,cfg),(fine,fine_cfg)):
            rows_here=list(local_pairs(data['events'],grid,arrays['actions'],arrays['qvel'],dict(config,local_window_m=length,radius_cm=[max(10,max(config['radius_cm']))])))
            key=lambda r:(r['instance_id'],r['episode_a'],r['episode_b'])
            candidates.append({key(r) for r in rows_here})
            sets.append({key(r) for r in rows_here if r['distance']<=.1+EPS})
        rows.append(dict(window_m=length,compared_candidate_union=len(candidates[0]|candidates[1]),coarse_matches=len(sets[0]),fine_matches=len(sets[1]),changed=len(sets[0]^sets[1])))
    result=dict(radius_m=.1,candidate_max_radius_m=max(10,max(cfg['radius_cm']))/100,coarse_spacing=cfg['spacing_m'],fine_spacing=cfg['sensitivity_spacing_m'],windows=rows)
    write(output/'analysis'/body/'train'/'resolution_sensitivity.json',result);return result


def local_eligible_coverage(features,length,spacing):
    """Union of regions with a full axial window, before seeking any donor."""
    count=round(length/spacing);arcs=defaultdict(list)
    for event in features['events']:
        axis=event['axis']
        if axis is None:continue
        indices=np.flatnonzero(np.abs(axis['ticks'])<=count)
        if not len(indices):continue
        for run in np.split(indices,np.flatnonzero(np.diff(axis['ticks'][indices])!=1)+1):
            if len(run)>count:arcs[event['episode']].append((float(axis['arc'][run[0]]),float(axis['arc'][run[-1]])))
    return dict(eligible_metres=sum(union_length(v) for v in arcs.values()),eligible_episodes=len(arcs))


def local_overlap_report(root,cfg):
    results=read(root/'results.json')['results'];combined=[];audits=[];eligibility=[];evidence_links=[]
    expected={(b,s) for b in cfg['bodies'] for s in cfg['splits']}
    if len(results)!=len(expected) or {(r['body'],r['split']) for r in results}!=expected or any(r['status']!='completed' for r in results):raise ValueError('Incomplete local overlap results')
    rule=(f"不限制方向差和累计转角；实际路径长度满足较长≤较短×{cfg['local_length_ratio']:g}" if cfg['local_pair_rule']=='length_ratio' else f"方向差与各自累计转角均≤{cfg['angle_degrees']:g}°")
    lines=['# 同位置局部片段重合统计','',
        f'本轮只计算统计 01。保留同一有向截面、轴向非递减片段、地图检查和距离容差；{rule}。窗口长度是轴向前进距离；取截面两侧各窗口长度的范围，并限于相邻两格。',
        '主覆盖率分母为该身体、划分的全部记录路径长度。匹配弧段先取并集。另列具备完整轴向窗口的候选范围及其内部覆盖率，用于区分候选范围少与匹配少；这些是解释分母的补充诊断。train/val 各自在内部配对。此统计不能直接证明动力学可接续。','',
        '[完整主表及候选范围内覆盖率](analysis/local_overlap_summary.csv) · [各档候选范围](analysis/eligible_windows.csv)','',
        '| 身体 | 划分 | 窗口 m | 容差 m | 轨迹对数 | 参与轨迹数 | 覆盖 m | 全部 m | 覆盖率 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for item in results:
        output=Path(item['output']);receipt=read(output/'receipt.json')
        task=read(root/'task_results'/f"audit-file__{item['body']}__{item['split']}.json")
        if task['result']!=item or any(sha(path)!=digest for path,digest in task['files'].items()):raise ValueError('Task result or signed artifacts changed')
        if receipt['episodes']!=read(root/'inputs'/item['body']/item['split']/'summary.json')['episodes']:raise ValueError('Result does not cover all registered episodes')
        if sha(output/'receipt.json')!=item['receipt_sha256']:raise ValueError('Local overlap receipt changed')
        if (receipt['body'],receipt['split'])!=(item['body'],item['split']) or any(receipt[k]!=cfg[k] for k in ('local_windows_m','local_pair_rule','local_length_ratio','radius_cm')):raise ValueError('Local overlap result differs from registered configuration')
        audits.append(dict(body=item['body'],split=item['split'],**verify_local_overlap(output,reuse_audit=True)))
        feature_dir=Path(item['group'])/'features'/item['body']/item['split']
        if sha(feature_dir/'features.pkl')!=read(feature_dir/'summary.json')['features_sha256']:raise ValueError('Feature cache changed')
        with (feature_dir/'features.pkl').open('rb') as stream:features=pickle.load(stream)
        for length in cfg['local_windows_m']:
            eligible=local_eligible_coverage(features,length,cfg['spacing_m'])
            eligibility.append(dict(body=item['body'],split=item['split'],window_m=length,**eligible))
            for row in csv.DictReader((output/f'window_{length:g}m/scale_summary.csv').open()):
                covered=float(row['covered_metres'])
                if covered>eligible['eligible_metres']+1e-6 or int(row['participating_episodes'])>eligible['eligible_episodes']:raise ValueError('Matched region exceeds eligible region')
                row=dict(body=item['body'],split=item['split'],window_m=length,**eligible,coverage_fraction_of_eligible=covered/eligible['eligible_metres'] if eligible['eligible_metres'] else None,**row);combined.append(row)
                lines.append(f"| {row['body']} | {row['split']} | {length:g} | {row['radius_m']} | {row['pairs']} | {row['participating_episodes']} | {float(row['covered_metres']):.2f} | {float(row['total_recorded_metres']):.2f} | {100*float(row['covered_metres'])/float(row['total_recorded_metres']):.4f}% |")
        evidence_links.append(f"- {item['body']} {item['split']}：[逐窗口配对账本与位置表]({output})")
    expected_rows={(b,s,float(length),cm) for b,s in expected for length in cfg['local_windows_m'] for cm in cfg['radius_cm']}
    actual_rows={(r['body'],r['split'],float(r['window_m']),int(r['radius_cm'])) for r in combined}
    if actual_rows!=expected_rows or len(combined)!=len(expected_rows):raise ValueError('Missing or duplicate window/radius rows')
    table(root/'analysis/eligible_windows.csv',eligibility)
    table(root/'analysis/local_overlap_summary.csv',combined)
    write(root/'analysis/delivery_audit.json',dict(passed=True,files=audits,rows=len(combined),outputs={name:sha(root/name) for name in ('analysis/local_overlap_summary.csv','analysis/eligible_windows.csv')}))
    lines.extend(['','逐文件证据：','',*evidence_links])
    interpretation=root/'INTERPRETATION.md'
    if interpretation.exists():
        identity=read(root/'interpretation_identity.json')
        if sha(interpretation)!=identity['text_sha256'] or any(sha(root/name)!=digest for name,digest in identity['files'].items()):raise ValueError('Interpretation no longer matches its result inputs')
        lines[2:2]=[interpretation.read_text(),'']
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    write(root/'status.json',dict(status='completed',statistics=[1],combinations=len(combined),at=stamp(),
        report_sha256=sha(root/'FINDINGS.md'),summary_sha256=sha(root/'analysis/local_overlap_summary.csv'),audit_sha256=sha(root/'analysis/delivery_audit.json')))
    return audits
