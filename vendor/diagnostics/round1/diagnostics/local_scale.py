"""PointMaze radial goal-scale test, qualified by executable reaching witnesses."""
import numpy as np
from .common import read,write,status,sha256
from .local_witness import initialize


def run(policy,output,config,campaign):
    source=campaign/'local_witness_cpu'/policy.record['id']/'cases.json'
    cases=[x for x in read(source) if x['horizon']==25]
    data=policy.load_validation();env=policy.env;radii=(1.,2.,3.,4.,5.,7.);rows=[]
    write(output/'protocol.json',{'radii_m':radii,'case_source_sha256':sha256(source),
         'scope':'Scale endpoints along each real witness displacement ray; keep targets reached by clipped coordinate-seeking control, which may slide along obstacles. This certifies reachability, not straight-line optimality. No trained-policy outcomes are used in eligibility.',
         'budget':'4 times verified witness hitting time, at least8, at most160 steps.'})
    for c in cases:
        initial=np.asarray(c['initial']);delta=np.asarray(c['goal'])-initial;direction=delta/np.linalg.norm(delta)
        for radius in radii:
            goal=initial+radius*direction
            state=initialize(env,data,c['index'],c['seed'],goal);witness=None
            for t in range(1,int(np.ceil(radius/.2))+21):
                action=np.clip((goal-state)/.2,-1,1).astype(np.float32)
                state,_,_,_,info=env.step(action)
                if info['success']:witness=t;break
            row={'case':c['case'],'radius_m':radius,'witness_steps':witness,'eligible':witness is not None}
            if witness is None:rows.append(row);continue
            budget=min(160,max(8,4*witness));row['budget']=budget
            for variant in ('native','teacher') if policy.high is not None else ('native',):
                state=initialize(env,data,c['index'],c['seed'],goal);key=policy.jax.random.PRNGKey(c['seed']);hit=None
                minimum=radius;first=None
                for t in range(1,budget+1):
                    key,action_key=policy.jax.random.split(key)
                    targets=np.repeat(goal[None],policy.m,axis=0)[None] if variant=='teacher' else None
                    action=policy.actions(state[None],goal[None],np.asarray(action_key)[None],targets)[0]
                    if first is None:first=float(np.dot(action,direction))
                    state,_,terminated,truncated,info=env.step(action)
                    minimum=min(minimum,float(np.linalg.norm(state-goal)))
                    if info['success']:hit=t;break
                    if terminated or truncated:break
                row[variant]={'success':hit is not None,'first_hit':hit,'first_action_alignment':first,
                    'final_distance':float(np.linalg.norm(state-goal)),'minimum_distance':minimum}
            rows.append(row)
    write(output/'records.json',rows)
    summary={'job':policy.record['id'],'radii':{str(radius):{'eligible':sum(r['eligible'] and r['radius_m']==radius for r in rows),
       'variants':{v:{'successes':sum(r.get(v,{}).get('success',False) for r in rows if r['radius_m']==radius),
                     'away_initial_direction':sum(r.get(v,{}).get('first_action_alignment',0)<0 for r in rows if r['radius_m']==radius),
                     'median_final_distance':float(np.median([r[v]['final_distance'] for r in rows if r['radius_m']==radius and v in r]))}
                   for v in (('native','teacher') if policy.high is not None else ('native',))}}
       for radius in radii},'scope':'Executable reaching witnesses, same checkpoint and starts; radial action sign does not establish optimal direction; not official task scores.'}
    write(output/'summary.json',summary);status(output,'completed',stage='local_scale',job=policy.record['id'])
