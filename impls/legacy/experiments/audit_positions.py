#!/usr/bin/env python3
"""Post-hoc XY, generated-state geometry, and same-state Q-choice audit.

Reads frozen outputs; no model changes, training, or new policy rollouts.
Geometry probes use mj_forward only and retain real teacher-state controls.
"""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import sys,json,itertools
from collections import Counter,deque
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'impls')]
from impls.legacy.utils.goal_spec import errors,reached,GoalSpec
from impls.legacy.utils.trajectory_data import sha256
import ogbench
import mujoco

from impls.legacy.experiments import settings as settings
CAMPAIGN=settings.run('base_evaluation')
OUTPUT=settings.path('diagnostics')/'positions.json'
NAMES=['xy','height','orientation','joints','linear_velocity','angular_velocity','joint_velocity']


def load(path):return json.loads(Path(path).read_text())


def rate(values):
    a=np.asarray(values,bool)
    return {'count':int(a.sum()),'n':int(a.size),'rate':float(a.mean()) if a.size else None}


def stats(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    return {'n':len(a),'mean':float(a.mean()) if len(a) else None,
            'median':float(np.median(a)) if len(a) else None,
            'p90':float(np.quantile(a,.9)) if len(a) else None,
            'max':float(a.max()) if len(a) else None}


def physical_audit(states,qnorm,transform,model,maze):
    states=np.asarray(states);n=len(states)
    xy=states[:,:2];ij=np.floor((xy+6)/4).astype(int)
    in_map=(ij[:,0]>=0)&(ij[:,0]<maze.shape[1])&(ij[:,1]>=0)&(ij[:,1]<maze.shape[0])
    wall=np.ones(n,bool);wall[in_map]=maze[ij[in_map,1],ij[in_map,0]]!=0
    freeij=np.argwhere(maze==0);free_xy=freeij[:,::-1]*4-4
    delta=np.maximum(np.abs(xy[:,None]-free_xy[None])-2,0)
    free_distance=np.linalg.norm(delta,axis=-1).min(1)
    # This is 2D navigable-floor geometry, not a proof about jumping over walls.
    lo=np.asarray(transform['fit_min']);hi=np.asarray(transform['fit_max'])
    margin=np.maximum(.02,.01*(hi-lo))
    joint_lo=lo[7:15]-margin[7:15];joint_hi=hi[7:15]+margin[7:15]
    checks={
      'nonfinite':~np.isfinite(states).all(1),
      'quaternion_degenerate_before_projection':np.asarray(qnorm)<1e-6,
      'height_outside_original_support':(states[:,2]<max(0,float(lo[2]-.1)))|(states[:,2]>hi[2]+.1),
      'joints_outside_original_support':np.any((states[:,7:15]<joint_lo)|(states[:,7:15]>joint_hi),axis=1),
      'position_in_wall_cell_or_outside_map':wall,
      'position_outside_map':~in_map,
      'xy_goal_ball_disjoint_from_free_floor':free_distance>.5,
    }
    for name,a,b in [('linear_velocity',15,18),('angular_velocity',18,21),('joint_velocity',21,29)]:
        checks[name+'_outside_fit_component_range']=np.any((states[:,a:b]<lo[a:b])|(states[:,a:b]>hi[a:b]),axis=1)
    hinge=np.flatnonzero(np.asarray(model.jnt_type)==int(mujoco.mjtJoint.mjJNT_HINGE))
    qaddr=model.jnt_qposadr[hinge];jrange=model.jnt_range[hinge]
    checks['joints_outside_nominal_model_limits']=np.any((states[:,qaddr]<jrange[:,0])|(states[:,qaddr]>jrange[:,1]),axis=1)
    wallids={i for i in range(model.ngeom) if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '').startswith('block_')}
    floorids={i for i in range(model.ngeom) if int(model.geom_type[i])==int(mujoco.mjtGeom.mjGEOM_PLANE)}
    depths={name:np.zeros(n) for name in ['wall','floor','self']}
    data=mujoco.MjData(model)
    for i,state in enumerate(states):
        data.qpos[:]=state[:15];data.qvel[:]=state[15:]
        mujoco.mj_forward(model,data)
        for c in data.contact[:data.ncon]:
            a,b=int(c.geom1),int(c.geom2)
            bodya,bodyb=int(model.geom_bodyid[a])>0,int(model.geom_bodyid[b])>0
            category='wall' if (a in wallids and bodyb) or (b in wallids and bodya) else 'floor' if (a in floorids and bodyb) or (b in floorids and bodya) else 'self' if bodya and bodyb else None
            if category:depths[category][i]=max(depths[category][i],-float(c.dist),0.)
    for name,values in depths.items():
        for threshold in (.01,.05):checks[f'{name}_penetration_gt_{threshold}m']=values>threshold
    return {'n':n,'checks':{k:rate(v) for k,v in checks.items()},
            'free_floor_distance':stats(free_distance),'contact_depths':{k:stats(v) for k,v in depths.items()},
            'speed_norms':{'linear':stats(np.linalg.norm(states[:,15:18],axis=1)),
                           'angular':stats(np.linalg.norm(states[:,18:21],axis=1)),
                           'joint_max':stats(np.max(np.abs(states[:,21:29]),axis=1))}},checks


def graph_distances(maze):
    result={}
    for start in map(tuple,np.argwhere(maze==0)):
        d={start:0};q=deque([start])
        while q:
            y,x=q.popleft()
            for nxt in [(y+1,x),(y-1,x),(y,x+1),(y,x-1)]:
                if 0<=nxt[0]<maze.shape[0] and 0<=nxt[1]<maze.shape[1] and maze[nxt]==0 and nxt not in d:
                    d[nxt]=d[y,x]+1;q.append(nxt)
        result[start]=d
    return result


def grid_distance(graph,s,g):
    sx,sy=np.floor((np.asarray(s)[:2]+6)/4).astype(int)
    gx,gy=np.floor((np.asarray(g)[:2]+6)/4).astype(int)
    return graph.get((int(sy),int(sx)),{}).get((int(gy),int(gx)))


def q_summary(candidates,scores,allowed,rho,progress,low,remaining):
    valid=np.asarray(allowed,bool);nvalid=valid.sum(1);eligible=nvalid>=2
    choices=np.argmax(scores,axis=-1)
    allnegative=np.any(valid,1)&np.all((progress<0)|~valid,1)
    summaries={'queries':len(valid),'at_least_two_valid':int(eligible.sum()),
               'no_valid':int((nvalid==0).sum()),'one_valid':int((nvalid==1).sum()),
               'all_valid_progress_negative':rate(allnegative[nvalid>0]),'differences':{},'selected':{}}
    summaries['all_valid_progress_negative_with_choice']=rate(allnegative[eligible])
    for a,b in [(0,1),(0,2),(1,2)]:
        summaries['differences'][f'G{a}_G{b}']=rate((choices[:,a]!=choices[:,b])[eligible])
    summaries['G0_G2_disagreement_on_negative']=rate((choices[:,0]!=choices[:,2])[eligible&allnegative])
    summaries['G0_G2_disagreement_on_nonnegative']=rate((choices[:,0]!=choices[:,2])[eligible&~allnegative])
    chosen_rho=rho[np.arange(len(valid)),choices[:,2]][:,None]
    chosen_progress=progress[np.arange(len(valid)),choices[:,2]][:,None]
    dominates=valid&(rho>=chosen_rho)&(progress>=chosen_progress)&((rho>chosen_rho)|(progress>chosen_progress))
    dominated=np.any(dominates,axis=1)&eligible
    summaries['G2_choice_dominated_in_predicted_rho_and_progress']=rate(dominated[eligible])
    summaries['G2_dominated_with_all_negative_progress']=rate(dominated[eligible&allnegative])
    examples=[]
    for i in np.flatnonzero(dominated)[:3]:
        j=int(choices[i,2]);other=int(np.flatnonzero(dominates[i])[0])
        examples.append({'initial_query_index':int(i),'G2_selected':{'id':j,'rho':float(rho[i,j]),'progress':float(progress[i,j]),'Q2':float(scores[i,2,j])},
                         'dominating_alternative':{'id':other,'rho':float(rho[i,other]),'progress':float(progress[i,other]),'Q2':float(scores[i,2,other])}})
    summaries['dominated_examples']=examples
    for j in range(3):
        ids=np.arange(len(valid));selectedrho=rho[ids,choices[:,j]];selectedprogress=progress[ids,choices[:,j]]
        summaries['selected'][f'G{j}']={'rho':stats(selectedrho[nvalid>0]),'predicted_progress':stats(selectedprogress[nvalid>0]),
           'rho_on_all_negative':stats(selectedrho[allnegative])}
    dspan=np.array([np.ptp(remaining[i,valid[i]]) for i in np.flatnonzero(eligible)])
    penalty=np.log(.995)/np.log(.99)*np.log(np.maximum(rho,1e-30))
    pspan=np.array([np.ptp(penalty[i,valid[i]]) for i in np.flatnonzero(eligible)])
    summaries['high_distance_span']=stats(dspan);summaries['G1_local_penalty_span']=stats(pspan)
    return summaries


def plot_positions(maze):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/coghp-evaluation-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig,axes=plt.subplots(1,2,figsize=(12,6.4),sharey=True)
    for seed,ax in enumerate(axes):
        with np.load(CAMPAIGN/f'seed_{seed:03d}'/'trajectories.npz') as z:
            ids=np.flatnonzero(z['G0_K8__decision_env_step']==0)
            xy=z['G0_K8__decision_candidates'][ids,0,:2]
        ij=np.floor((xy+6)/4).astype(int)
        inmap=(ij[:,0]>=0)&(ij[:,0]<maze.shape[1])&(ij[:,1]>=0)&(ij[:,1]<maze.shape[0])
        wall=np.ones(len(xy),bool);wall[inmap]=maze[ij[inmap,1],ij[inmap,0]]!=0
        ax.imshow(maze,origin='lower',extent=(-6,maze.shape[1]*4-6,-6,maze.shape[0]*4-6),
                  cmap=ListedColormap(['#f5f8fa','#4e5967']),vmin=0,vmax=1)
        ax.scatter(xy[~wall,0],xy[~wall,1],s=23,c='#0077b6',alpha=.65,label='Mean in free cell',edgecolors='white',linewidth=.3)
        ax.scatter(xy[wall,0],xy[wall,1],s=30,c='#ff645e',alpha=.9,label='Mean in wall/outside',marker='x')
        ax.set_title(f'Seed {seed}: {wall.sum()}/200 means in wall/outside')
        ax.set_xlabel('World X (m)');ax.set_aspect('equal')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=9)
    axes[0].set_ylabel('World Y (m)')
    fig.suptitle('HRM mean output already has geometry errors before sampling noise',weight='bold')
    fig.text(.02,.025,'Same 200 evaluation starts. Point positions only; body geometry and dynamic reachability are separate checks.',fontsize=9,color='#555')
    fig.tight_layout(rect=(0,.14,1,.94))
    path=OUTPUT.with_suffix('.png')
    fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)
    return str(path)


def main():
    import argparse
    global CAMPAIGN, OUTPUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args=parser.parse_args()
    CAMPAIGN, OUTPUT=args.campaign, args.output
    if OUTPUT.exists() or OUTPUT.with_suffix('.png').exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    protocol=load(CAMPAIGN/'protocol.json');tasks=load(CAMPAIGN/'tasks.json')['tasks']
    probes=load(CAMPAIGN/'probes.json')['calibration_audit']
    env=ogbench.make_env_and_datasets('antmaze-giant-navigate-v0',env_only=True,terminate_at_goal=False,max_episode_steps=2000)
    model=env.unwrapped.model;maze=env.unwrapped.maze_map.copy();graph=graph_distances(maze)
    initial_hit=np.array([np.linalg.norm(np.array(t['initial'])[:2]-np.array(t['goal'])[:2])<=.5 for t in tasks])
    output={'purpose':'post-hoc diagnostics on frozen trajectories; NOT an XY-termination rerun',
       'campaign':str(CAMPAIGN),'protocol_sha256':sha256(CAMPAIGN/'protocol.json'),'script_sha256':sha256(__file__),
       'initial_position_success':rate(initial_hit),'seeds':{},
       'geometry_scope':'point/free-floor geometry and static MuJoCo contact penetration; these are diagnostics, not a complete dynamic reachability proof. Deep soft contacts also occur in real data.',
       'velocity_scope':'fit coordinate ranges are empirical support, not physical speed limits',
       'q_scope':'same-start Q choices and actual selected first-leg outcomes; unselected candidates lack counterfactual execution data'}
    try:
        for seed in (0,1):
            folder=CAMPAIGN/f'seed_{seed:03d}';rows=load(folder/'closed_loop_records.json');local=load(folder/'local_probe_records.json')
            flags=load(Path(protocol['checkpoint_paths'][str(seed)]).parent/'flags.json');transform=flags['normalization']
            result={'xy_rescoring':{},'geometry':{},'Q_initial':{},'Q_initial_xy_active':{},'first_leg_comparisons':{},'held_commands':{}}
            with np.load(folder/'trajectories.npz',allow_pickle=False) as trace:
                groups={name:[r for r in rows if r['condition']==name] for name in sorted({r['condition'] for r in rows})}
                for condition,rr in groups.items():
                    result['xy_rescoring'][condition]={
                        'all':rate([r['xy_success'] for r in rr]),
                        'initially_outside_goal':rate([r['xy_success'] for r in rr if not initial_hit[r['task_id']]]),
                        'by_band':{b:rate([r['xy_success'] for r in rr if r['band']==b]) for b in ['same','near','middle','far']}}
                # Shared initial K8 candidates: avoid counting the same states once per scorer.
                prefix='G0_K8__decision_';times=trace[prefix+'env_step'];initial=np.flatnonzero(times==0)
                c=trace[prefix+'candidates'][initial];qn=trace[prefix+'qnorm'][initial]
                if len(c)!=len(tasks):raise ValueError('Missing initial candidate set.')
                for name,states,norms in [('initial_all_K8',c.reshape(-1,29),qn.reshape(-1)),
                                          ('initial_mean_K1',c[:,0],qn[:,0]),
                                          ('initial_stochastic_7',c[:,1:].reshape(-1,29),qn[:,1:].reshape(-1))]:
                    result['geometry'][name],checks=physical_audit(states,norms,transform,model,maze)
                    if name=='initial_all_K8':initial_checks=checks
                initial_allowed=trace[prefix+'allowed'][initial].reshape(-1)
                result['geometry']['passed_original_gate_K8']={name:rate(mask[initial_allowed]) for name,mask in initial_checks.items()}
                result['geometry']['Q_selected_at_initial']={}
                for k in (4,8):
                    qp=f'G0_K{k}__decision_';qids=np.flatnonzero(trace[qp+'env_step']==0)
                    qvalid=trace[qp+'allowed'][qids,:k];ok=qvalid.any(1)
                    qchoices=np.argmax(trace[qp+'scores'][qids,:,:k],axis=-1)
                    for scorer in range(3):
                        selected=np.arange(len(qchoices))*8+qchoices[:,scorer]
                        result['geometry']['Q_selected_at_initial'][f'G{scorer}_K{k}']={name:rate(mask[selected[ok]]) for name,mask in initial_checks.items()}
                audit_generated=[r for r in local if r['split']=='calibration_audit' and r['kind']=='generated']
                states=np.asarray([r['command'] for r in audit_generated])
                phys,checks=physical_audit(states,np.linalg.norm(states[:,3:7],axis=1),transform,model,maze)
                result['geometry']['audit_generated']=phys
                result['geometry']['audit_generated']['outcomes_by_position']={}
                for name,mask in [('wall_cell',checks['position_in_wall_cell_or_outside_map']),('free_cell',~checks['position_in_wall_cell_or_outside_map']),('goal_ball_disjoint',checks['xy_goal_ball_disjoint_from_free_floor'])]:
                    selected=[r for i,r in enumerate(audit_generated) if mask[i] and r['steps']>0]
                    result['geometry']['audit_generated']['outcomes_by_position'][name]={'proposed':int(mask.sum()),'executed':len(selected),'xy_success':rate([r['xy_success'] for r in selected]),'full_success':rate([r['success'] for r in selected])}
                if seed==0:
                    teacher=np.asarray([p['teacher_goal'] for p in probes])
                    output['teacher_geometry'],_=physical_audit(teacher,np.linalg.norm(teacher[:,3:7],axis=1),transform,model,maze)
                firstlegs={}
                for condition,rr in groups.items():
                    if condition=='g_only':continue
                    p=condition+'__';cands=trace[p+'decision_candidates'];dscores=trace[p+'decision_scores'];valid=trace[p+'decision_allowed']
                    drho=trace[p+'decision_rho'];dprogress=trace[p+'decision_progress'];dlow=trace[p+'decision_low'];dremain=trace[p+'decision_remaining']
                    dtime=trace[p+'decision_env_step'];dk=trace[p+'decision_k'];ids=np.flatnonzero(dtime==0);k=int(dk[0])
                    result['Q_initial'][condition]=q_summary(cands[ids,:k],dscores[ids,:,:k],valid[ids,:k],drho[ids,:k],dprogress[ids,:k],dlow[ids,:k],dremain[ids,:k])
                    active_ids=ids[~initial_hit[trace[p+'decision_task_index'][ids]]]
                    result['Q_initial_xy_active'][condition]=q_summary(cands[active_ids,:k],dscores[active_ids,:,:k],valid[active_ids,:k],drho[active_ids,:k],dprogress[active_ids,:k],dlow[active_ids,:k],dremain[active_ids,:k])
                    observations=trace[p+'observations'];offsets=trace[p+'observation_offsets']
                    segment=[];firstlegs[condition]={}
                    for row in rr:
                        task=tasks[row['task_id']];index=row['trace_index'];obs=observations[offsets[index]:offsets[index+1]]
                        for decision in row['decisions']:
                            if decision['selected'] is None:continue
                            di=decision['trace_index'];ci=decision['selected'];command=cands[di,ci]
                            start=int(decision['env_step']);length=int(decision['local_steps']);path=obs[start:start+length+1]
                            xy=np.linalg.norm(path[:,:2]-command[:2],axis=1);hit=np.flatnonzero(xy<=.5)
                            item={'task_id':row['task_id'],'initial_xy_hit':bool(xy[0]<=.5),'xy_hit':bool(len(hit)),
                                'first_xy_step':int(hit[0]) if len(hit) else None,'steps_after_xy':length-int(hit[0]) if len(hit) else 0,
                                'full_hit':bool(decision['subgoal_hit']),'local_steps':length}
                            segment.append(item)
                            if decision['decision_index']==0:
                                a=grid_distance(graph,path[0],task['goal']);b=grid_distance(graph,path[-1],task['goal'])
                                firstlegs[condition][row['task_id']]={**item,'selected':ci,
                                    'global_xy_hit':bool(np.any(np.linalg.norm(path[:,:2]-np.asarray(task['goal'])[:2],axis=1)<=.5)),
                                    'euclidean_goal_progress':float(np.linalg.norm(path[0,:2]-np.asarray(task['goal'])[:2])-np.linalg.norm(path[-1,:2]-np.asarray(task['goal'])[:2])),
                                    'grid_progress':float(a-b) if a is not None and b is not None else None}
                    result['held_commands'][condition]={
                        'commands':len(segment),'initial_xy_hit':rate([r['initial_xy_hit'] for r in segment]),
                        'ever_xy_hit':rate([r['xy_hit'] for r in segment]),'full_hit':rate([r['full_hit'] for r in segment]),
                        'new_xy_hit_when_initially_outside':rate([r['xy_hit'] for r in segment if not r['initial_xy_hit']]),
                        'continued_steps_after_xy_hit':stats([r['steps_after_xy'] for r in segment if r['xy_hit']]),
                        'first_leg_grid_progress':stats([r['grid_progress'] for r in firstlegs[condition].values() if r['grid_progress'] is not None])}
                for k in (4,8):
                    for a,b in [(0,1),(0,2),(1,2)]:
                        aa=firstlegs[f'G{a}_K{k}'];bb=firstlegs[f'G{b}_K{k}']
                        common=sorted(set(aa)&set(bb));outside=[i for i in common if not initial_hit[i]]
                        differing=[i for i in outside if aa[i]['selected']!=bb[i]['selected']]
                        eligible=[i for i in differing if aa[i]['grid_progress'] is not None and bb[i]['grid_progress'] is not None]
                        delta=[aa[i]['grid_progress']-bb[i]['grid_progress'] for i in eligible]
                        result['first_leg_comparisons'][f'G{a}_minus_G{b}_K{k}']={
                            'both_execute':len(common),'initial_global_xy_outside':len(outside),'different_choice':len(differing),
                            'grid_comparable':len(eligible),'grid_progress_difference':stats(delta),
                            'a_better':sum(x>0 for x in delta),'b_better':sum(x<0 for x in delta),'tie':sum(x==0 for x in delta),
                            'a_local_xy_success':rate([aa[i]['xy_hit'] for i in differing]),
                            'b_local_xy_success':rate([bb[i]['xy_hit'] for i in differing]),
                            'a_global_xy_success':rate([aa[i]['global_xy_hit'] for i in differing]),
                            'b_global_xy_success':rate([bb[i]['global_xy_hit'] for i in differing])}
            output['seeds'][str(seed)]=result
    finally:env.close()
    output['position_plot']=plot_positions(maze)
    OUTPUT.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(OUTPUT)
    for seed,result in output['seeds'].items():
        print('SEED',seed,'PHYSICAL',result['geometry']['initial_all_K8']['checks'])
        print('Q_K4',result['Q_initial']['G0_K4'])
        print('HOLD_K4',result['held_commands']['G0_K4'])
        print('PAIR',result['first_leg_comparisons'])


if __name__=='__main__':main()
