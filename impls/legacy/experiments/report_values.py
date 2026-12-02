#!/usr/bin/env python3
"""Summarize completed critic validation; CPU-only post-execution information audit."""
import os
os.environ.update(JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
os.environ.setdefault('MPLCONFIGDIR','/tmp/coghp-evaluation-matplotlib')
from pathlib import Path
import sys,json,pickle
from html import escape
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'impls'),str(ROOT)]
from impls.legacy.evaluation.value_validation import pair_ranking,MapReference
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.goal_spec import StateTransform
STEPS=[20000,60000,100000,150000,200000]


def read(p):return json.loads(Path(p).read_text())


def cluster_interval(values,episodes,nboot=2000):
    values=np.asarray([np.nan if x is None else x for x in values],float);episodes=np.asarray(episodes)
    valid=np.isfinite(values);values=values[valid];episodes=episodes[valid]
    if not len(values):return {'mean':None,'low':None,'high':None,'n':0}
    unique=np.unique(episodes);sums=np.array([values[episodes==e].sum() for e in unique]);counts=np.array([(episodes==e).sum() for e in unique])
    rng=np.random.default_rng(2026111120);draw=rng.integers(len(unique),size=(nboot,len(unique)))
    sample=sums[draw].sum(1)/counts[draw].sum(1);low,high=np.quantile(sample,[.025,.975])
    return {'mean':float(values.mean()),'low':float(low),'high':float(high),'n':len(values),'source_episodes':len(unique),
            'scope':'episode-block bootstrap conditional on the two available trained seeds; not a training-seed population interval'}


def metric_interval(tables,episodes,metric):
    values=[];eps=[]
    for table in tables:
        values += [row[metric] for row in table['rows']];eps+=list(episodes)
    return cluster_interval(values,eps)


def endpoint_audit(root,protocol,tasks,seed,scores):
    """Post-hoc oracle-information comparison, never a deployed planner."""
    import jax
    from impls.legacy.networks.goal_planning import MQECritic
    folder=root/f'seed_{seed:03d}'
    outcomes=read(folder/'outcomes.json');end=np.asarray([r['first_endpoint'] for r in outcomes],np.float32)
    first_steps=np.asarray([r['first_steps'] for r in outcomes]).reshape(len(tasks),8)
    goals=np.repeat(np.asarray([t['goal'] for t in tasks],np.float32),8,0)
    cost=np.asarray([r['restricted_steps'] for r in outcomes]).reshape(len(tasks),8)
    success=np.asarray([r['success'] for r in outcomes]).reshape(len(tasks),8)
    initial=np.repeat(np.asarray([t['initial'] for t in tasks]),8,0)
    with np.load(folder/'candidates.npz') as z:candidates=z['states']
    active=np.linalg.norm(candidates[:,:,:2]-initial.reshape(len(tasks),8,29)[:,:,:2],axis=-1)>.5
    flags=read(Path(protocol['checkpoints'][str(seed)]).parent/'flags.json');transform=StateTransform.from_dict(flags['normalization'])
    model=MQECritic(tuple(flags['hidden_dims']),flags['mqe_latent'],flags['mqe_components'])
    @jax.jit
    def distance(params,s,g):return model.apply({'params':params},s,g,method=model.distance).mean(0)
    out={};s=transform.encode(end);g=transform.encode(goals)
    for step in (100000,200000):
        path=Path(protocol['checkpoints'][str(seed)]) if step==100000 else folder/f'critic_{step:07d}.pkl'
        if sha256(path)!=read(path.with_suffix('.json'))['sha256']:raise ValueError('Endpoint audit checkpoint digest mismatch.')
        with path.open('rb') as f:checkpoint=pickle.load(f)
        state=checkpoint['models']['mqe'] if step==100000 else checkpoint['critic']
        if state['model_state']:raise ValueError('Unexpected critic state collections.')
        chunks=[]
        for start in range(0,len(s),128):chunks.append(np.asarray(distance(state['params'],s[start:start+128],g[start:start+128])))
        remaining=np.concatenate(chunks).reshape(len(tasks),8)
        terminal=np.linalg.norm(end[:,:2]-goals[:,:2],axis=-1).reshape(len(tasks),8)<=.5
        with np.load(folder/f'predictions_{step:07d}.npz') as z:
            nominal=z['remaining'];rho=z['rho']
        predicted={
            'oracle_elapsed_plus_nominal':np.log(.995)*first_steps-np.where(terminal,0,nominal),
            'oracle_elapsed_plus_actual_endpoint':np.log(.995)*first_steps-np.where(terminal,0,remaining)}
        out[str(step)]={}
        for family,sl in [('teacher',slice(0,4)),('hrm',slice(4,8))]:
            eligible=active[:,sl]&(rho[:,sl]>0)
            out[str(step)][family]={name:pair_ranking(value[:,sl],cost[:,sl],eligible,successes=success[:,sl]) for name,value in predicted.items()}
    return out


def verify_outputs(root,protocol,tasks,seed,scorefiles):
    folder=root/f'seed_{seed:03d}';expected=set(t['task_id'] for t in tasks)
    outcomes=read(folder/'outcomes.json');nominal=read(folder/'nominal_outcomes.json');local=read(folder/'local_outcomes.json');base=read(folder/'baseline.json')
    if len(outcomes)!=len(tasks)*8 or len(nominal)!=len(tasks)*4 or len(local)!=len(outcomes) or len(base)!=len(tasks):raise ValueError('Incomplete outcome bank.')
    if {(r['task_id'],r['candidate_id']) for r in outcomes}!={(t,j) for t in expected for j in range(8)}:raise ValueError('Missing outcome slots.')
    with np.load(folder/'candidates.npz') as z:candidates=z['states']
    duplicates=0
    for i in range(len(tasks)):
        for a in range(8):
            for b in range(a+1,8):
                if np.array_equal(candidates[i,a],candidates[i,b]):
                    aa,bb=outcomes[i*8+a],outcomes[i*8+b]
                    if aa['steps']!=bb['steps'] or aa['success']!=bb['success']:raise ValueError('Identical candidates produced inconsistent outcomes.')
                    duplicates+=1
    with np.load(folder/'traces.npz') as z:
        for group,rows in [('baseline',base),('counterfactual',outcomes),('nominal',nominal)]:
            paths=z[group+'_xy'];offsets=z[group+'_xy_offsets'];actions=z[group+'_actions'];ao=z[group+'_action_offsets']
            if not np.isfinite(paths).all() or not np.isfinite(actions).all() or np.any(np.abs(actions)>1):raise ValueError('Invalid trajectory data.')
            for r in rows:
                ix=r['trace_index'];path=paths[offsets[ix]:offsets[ix+1]];goal=np.asarray(tasks[r['task_id']]['goal'])
                if len(path)!=r['steps']+1 or ao[ix+1]-ao[ix]!=r['steps']:raise ValueError('Outcome/trajectory length mismatch.')
                hits=np.flatnonzero(np.linalg.norm(path-goal[:2],axis=-1)<=.5)
                if bool(len(hits))!=r['success'] or (len(hits) and hits[0]!=r['steps']):raise ValueError('First XY terminal mismatch.')
                if r['first_steps']>25:raise ValueError('Counterfactual first-leg budget exceeded.')
    with np.load(folder/'predictions_0100000.npz') as z:low=z['low'].copy();rho=z['rho'].copy()
    for step in STEPS:
        with np.load(folder/f'predictions_{step:07d}.npz') as z:
            np.testing.assert_array_equal(low,z['low']);np.testing.assert_array_equal(rho,z['rho'])
    with (folder/'critic_0200000.pkl').open('rb') as f:state=pickle.load(f)
    if state['step']!=200000 or int(state['critic']['step'])!=200001:raise ValueError('Wrong continued critic step.')
    return {'trajectory_rollouts':len(base)+len(nominal)+len(outcomes),'local_probes':len(local),
            'duplicate_candidate_controls':duplicates,'first_hit_and_budget_checks_passed':True,
            'low_value_predictions_identical_across_all_checkpoints':True,'continued_model_step':200001}


def fmt(x):return '—' if x is None else f'{100*x:.1f}%'


def ci(x):return '—' if x['mean'] is None else f"{100*x['mean']:.1f}% [{100*x['low']:.1f}, {100*x['high']:.1f}]"


def table(headers,rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'


def main(root):
    root=Path(root);protocol=read(root/'protocol.json')
    if read(root/'campaign.json')['status']!='completed':raise ValueError('Study is not complete.')
    tasks=read(root/'tasks.json')['tasks'];episodes=[r['source_episode'] for r in tasks]
    with np.load(root/'banks.npz') as z:geom_episodes=z['geom_goal_episode'];map_cost=z['geom_map_cost'];euc=z['geom_euclidean']
    scores={s:{step:read(root/f'seed_{s:03d}'/f'scores_{step:07d}.json') for step in STEPS} for s in (0,1)}
    verification={str(s):verify_outputs(root,protocol,tasks,s,scores[s]) for s in (0,1)}
    endpoints={str(s):endpoint_audit(root,protocol,tasks,s,scores[s]) for s in (0,1)}
    random_regrets={}
    for seed in (0,1):
        folder=root/f'seed_{seed:03d}';outs=read(folder/'outcomes.json')
        costs=np.asarray([r['restricted_steps'] for r in outs]).reshape(len(tasks),8)
        with np.load(folder/'candidates.npz') as z:candidates=z['states']
        with np.load(folder/'predictions_0100000.npz') as z:
            active=np.linalg.norm(candidates[:,:,:2]-np.asarray([t['initial'] for t in tasks])[:,None,:2],axis=-1)>.5
            raw=active&(z['rho']>0)&np.isfinite(candidates).all(-1);gate=z['gate']
        random_regrets[str(seed)]={}
        for family,sl in [('teacher',slice(0,4)),('hrm',slice(4,8))]:
            random_regrets[str(seed)][family]={}
            for mode,valid in [('raw_active',raw[:,sl]),('common_gate',gate[:,sl])]:
                values=[float(c[v].mean()-c[v].min()) for c,v in zip(costs[:,sl],valid) if v.any()]
                random_regrets[str(seed)][family][mode]=float(np.mean(values)) if values else None
    trends={};geo_rows=[];nom_rows=[];q_rows=[];local_rows=[];base_rows=[];endpoint_rows=[];conflict_by_step={}
    for step in STEPS:
        geo=metric_interval([scores[s][step]['geometry']['mqe'] for s in (0,1)],geom_episodes,'pair_accuracy')
        nom=metric_interval([scores[s][step]['nominal_high_value']['mqe'] for s in (0,1)],episodes,'pair_accuracy')
        conflict=[];conflict_ep=[];conflict_vectors=[]
        for seed in (0,1):
            with np.load(root/f'seed_{seed:03d}'/f'predictions_{step:07d}.npz') as z:gd=z['geometry_high']
            query_vector=np.full(len(gd),np.nan)
            for i in range(len(gd)):
                values=[]
                for a in range(8):
                    for b in range(a+1,8):
                        md=map_cost[i,b]-map_cost[i,a];ed=euc[i,b]-euc[i,a]
                        if abs(md)>=2 and md*ed<0:
                            sd=gd[i,b]-gd[i,a];values.append(.5 if sd==0 else float(sd*md>0))
                if values:
                    query_vector[i]=np.mean(values);conflict.append(np.mean(values));conflict_ep.append(int(geom_episodes[i]))
            conflict_vectors.append(query_vector)
        conflict_by_step[step]=np.asarray(conflict_vectors)
        conflict_ci=cluster_interval(conflict,conflict_ep)
        trends[str(step)]={'geometry':geo,'conflict_query_mean':conflict_ci,'nominal_reference':nom,'Q':{}}
        geo_rows.append([step,ci(geo),ci(conflict_ci),*[fmt(scores[s][step]['geometry']['mqe']['pair_accuracy']) for s in (0,1)]])
        nom_rows.append([step,ci(nom),*[fmt(scores[s][step]['nominal_high_value']['mqe']['pair_accuracy']) for s in (0,1)]])
        for family in ('teacher','hrm'):
            trends[str(step)]['Q'][family]={}
            for mode in ('raw_active','common_gate'):
                trends[str(step)]['Q'][family][mode]={}
                for name in ('Q0','Q1','Q2','signed','rho_only','euclidean','grid_reference'):
                    tt=[scores[s][step]['Q'][family][mode][name] for s in (0,1)]
                    interval=metric_interval(tt,episodes,'pair_accuracy')
                    point={field:float(np.mean([t[field] for t in tt])) for field in ['decision_coverage','top1_success_all_queries','random_success_all_queries','oracle_success_all_queries','mean_cost_regret']}
                    trends[str(step)]['Q'][family][mode][name]={'pair_accuracy':interval,**point}
                    if step in (100000,200000):q_rows.append([step,family,mode,name,ci(interval),fmt(point['decision_coverage']),fmt(point['top1_success_all_queries']),fmt(point['random_success_all_queries']),fmt(point['oracle_success_all_queries']),f"{point['mean_cost_regret']:.1f}",f"{np.mean([random_regrets[str(s)][family][mode] for s in (0,1)]):.1f}"])
    for seed in (0,1):
        base=read(root/f'seed_{seed:03d}'/'baseline.json')
        base_rows.append([seed,f"{sum(r['success'] for r in base)}/{len(base)}",*[f"{sum(r['success'] for r in base if r['band']==b)}/20" for b in ['same','near','middle','far']]])
        for family,r in scores[seed][100000]['local_value'].items():
            local_rows.append([seed,family,r['n'],fmt(r['xy_rate_25']),fmt(r['xy_rate_100']),fmt(r['full_rate_100']),f"{r['rho_mean']:.3f}",f"{r['discounted_full_mean_upper']:.3f}",f"{r['rho_auc_xy25']:.3f}"])
    for step in (100000,200000):
        for family in ('teacher','hrm'):
            for name in ('oracle_elapsed_plus_nominal','oracle_elapsed_plus_actual_endpoint'):
                interval=metric_interval([endpoints[str(s)][str(step)][family][name] for s in (0,1)],episodes,'pair_accuracy')
                endpoint_rows.append([step,family,name,ci(interval)])
    # Paired budget changes keep the same episode draws and outcomes.
    changes={}
    for metric,eps in [('geometry',geom_episodes),('nominal_reference',episodes)]:
        differences=[];all_eps=[]
        for seed in (0,1):
            a=scores[seed][100000]['geometry']['mqe'] if metric=='geometry' else scores[seed][100000]['nominal_high_value']['mqe']
            b=scores[seed][200000]['geometry']['mqe'] if metric=='geometry' else scores[seed][200000]['nominal_high_value']['mqe']
            for x,y,e in zip(a['rows'],b['rows'],eps):
                if x['pair_accuracy'] is not None and y['pair_accuracy'] is not None:differences.append(y['pair_accuracy']-x['pair_accuracy']);all_eps.append(e)
        changes[metric]=cluster_interval(differences,all_eps)
    changes['euclidean_conflict']=cluster_interval((conflict_by_step[200000]-conflict_by_step[100000]).ravel(),np.tile(geom_episodes,2))
    by_band={};band_rows=[]
    for step in (100000,200000):
        by_band[str(step)]={}
        for band in ('same','near','middle','far'):
            ids=[i for i,t in enumerate(tasks) if t['band']==band];eps=[tasks[i]['source_episode'] for i in ids]*2
            hvals=[scores[s][step]['nominal_high_value']['mqe']['rows'][i]['pair_accuracy'] for s in (0,1) for i in ids]
            row={'high_nominal':cluster_interval(hvals,eps),'Q':{}}
            for family in ('teacher','hrm'):
                row['Q'][family]={}
                for name in ('Q0','Q1','Q2'):
                    vals=[scores[s][step]['Q'][family]['raw_active'][name]['rows'][i]['pair_accuracy'] for s in (0,1) for i in ids]
                    row['Q'][family][name]=cluster_interval(vals,eps)
            by_band[str(step)][band]=row
            band_rows.append([step,band,ci(row['high_nominal']),*[ci(row['Q']['teacher'][q]) for q in ('Q0','Q1','Q2')]])
    sensitivity={};sensitivity_rows=[]
    for step in (100000,200000):
        sensitivity[str(step)]={}
        for family,sl in [('teacher',slice(0,4)),('hrm',slice(4,8))]:
            sensitivity[str(step)][family]={}
            for name in ('Q0','Q1','Q2','signed'):
                tables=[]
                for seed in (0,1):
                    folder=root/f'seed_{seed:03d}';outcomes=read(folder/'outcomes.json')
                    costs=np.asarray([r['restricted_steps'] for r in outcomes]).reshape(len(tasks),8)
                    successes=np.asarray([r['success'] for r in outcomes]).reshape(len(tasks),8)
                    with np.load(folder/'candidates.npz') as z:candidates=z['states']
                    starts=np.asarray([t['initial'] for t in tasks]);active=np.linalg.norm(candidates[:,:,:2]-starts[:,None,:2],axis=-1)>.5
                    with np.load(folder/f'predictions_{step:07d}.npz') as z:
                        valid=active&(z['rho']>0)&np.isfinite(candidates).all(-1)
                        tables.append(pair_ranking(z['score_'+name][:,sl],costs[:,sl],valid[:,sl],min_gap=25,successes=successes[:,sl]))
                interval=metric_interval(tables,episodes,'pair_accuracy');sensitivity[str(step)][family][name]=interval
                sensitivity_rows.append([step,family,name,ci(interval),interval['n']])
    exit_result=None;exit_rows=[];exit_band_rows=[]
    if (root/'exit_status.json').exists():
        if read(root/'exit_status.json')['status']!='completed':raise ValueError('Exit supplement is incomplete.')
        exit_data={s:read(root/f'seed_{s:03d}'/'exit_diagnostic.json') for s in (0,1)}
        ids=exit_data[0]['task_ids'];eps=exit_data[0]['source_episodes']
        if exit_data[1]['task_ids']!=ids:raise ValueError('Exit tasks differ across seeds.')
        for s,d in exit_data.items():
            with np.load(root/f'seed_{s:03d}'/'exit_traces.npz') as z:
                for r in d['outcomes']:
                    ix=r['trace_index'];path=z['xy'][z['xy_offsets'][ix]:z['xy_offsets'][ix+1]]
                    hits=np.flatnonzero(np.linalg.norm(path-np.asarray(tasks[r['task_id']]['goal'])[:2],axis=1)<=.5)
                    if len(path)!=r['steps']+1 or bool(len(hits))!=r['success'] or (len(hits) and hits[0]!=r['steps']):raise ValueError('Exit trajectory failed validation.')
        exit_result={'scope':'post-hoc neighboring-exit real-state follow-up; near/middle/far only, candidate states from fit data; distinct from the primary future-state bank','steps':{},'paired_budget_changes':{}}
        for step in (100000,200000):
            exit_result['steps'][str(step)]={}
            for name in ('Q0','Q1','Q2','signed','rho_only','euclidean','grid_reference'):
                tt=[exit_data[s]['steps'][str(step)]['raw_active'][name] for s in (0,1)]
                interval=metric_interval(tt,eps,'pair_accuracy')
                exit_result['steps'][str(step)][name]={'pair_accuracy':interval,'top1_success':float(np.mean([t['top1_success_all_queries'] for t in tt])),
                    'mean_cost_regret':float(np.mean([t['mean_cost_regret'] for t in tt]))}
                exit_rows.append([step,name,ci(interval),fmt(exit_result['steps'][str(step)][name]['top1_success']),f"{exit_result['steps'][str(step)][name]['mean_cost_regret']:.1f}"])
            for band in ('near','middle','far'):
                keep=[i for i,tid in enumerate(ids) if tasks[tid]['band']==band]
                vals={name:cluster_interval([exit_data[s]['steps'][str(step)]['raw_active'][name]['rows'][i]['pair_accuracy'] for s in (0,1) for i in keep],[eps[i] for s in (0,1) for i in keep]) for name in ('Q0','Q1','Q2','euclidean','grid_reference')}
                exit_band_rows.append([step,band,*[ci(vals[name]) for name in ('Q0','Q1','Q2','euclidean','grid_reference')]])
        for name in ('Q0','Q1','Q2'):
            vals=[];ee=[]
            for s in (0,1):
                a=exit_data[s]['steps']['100000']['raw_active'][name]['rows'];b=exit_data[s]['steps']['200000']['raw_active'][name]['rows']
                for x,y,e in zip(a,b,eps):
                    if x['pair_accuracy'] is not None and y['pair_accuracy'] is not None:vals.append(y['pair_accuracy']-x['pair_accuracy']);ee.append(e)
            exit_result['paired_budget_changes'][name]=cluster_interval(vals,ee)
    output={'protocol':protocol,'report_script_sha256':sha256(__file__),'verification':verification,'trends':trends,'paired_200k_minus_100k':changes,'by_band':by_band,
            'random_cost_regrets':random_regrets,'exit_followup':exit_result,
            'posthoc_time_margin_25_sensitivity':sensitivity,'oracle_endpoint_diagnostic':endpoints,
            'bootstrap':'source-episode block bootstrap, shared across trained seeds; conditional on two trained models, not training-seed population uncertainty',
            'scope_notes':['Reference continuations use explicit map routing; their high success rates are NOT the learned planner success rate.',
            'Nominal-state reference cost is fixed-policy cost, not optimal full-state value. Map distance is only a position-topology proxy.',
            'All-failure/equal-time pairs remain uninformative; predictive ties score0.5. Primary time margin is5 steps.',
            'Low-value baseline has100k updates but different goals, discount and actor sharing; it is not an architecture-matched method comparison.',
            'Post-execution endpoint diagnostic has oracle information unavailable before action and cannot be deployed as-is.']}
    (root/'analysis.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(17,4.6));x=np.array(STEPS)/1000
    for key,label in [('geometry','Geometry order'),('conflict_query_mean','Euclidean conflict')]:axes[0].plot(x,[100*trends[str(s)][key]['mean'] for s in STEPS],marker='o',label=label)
    axes[0].axhline(100*scores[0][100000]['geometry']['euclidean']['pair_accuracy'],ls='--',color='gray',label='Euclidean: overall geometry')
    axes[0].axhline(50,ls=':',color='#aaa');axes[0].set(title='MQE topology ranking',xlabel='Critic updates (thousands)',ylabel='Pair ordering accuracy (%)');axes[0].legend(fontsize=8)
    axes[1].plot(x,[100*trends[str(s)]['nominal_reference']['mean'] for s in STEPS],marker='o',color='#24887e')
    axes[1].axhline(50,ls=':',color='#aaa');axes[1].set(title='Actual reference cost from real states',xlabel='Critic updates (thousands)',ylabel='Pair ordering accuracy (%)')
    names=['Q0','Q1','Q2','signed'];xx=np.arange(4)
    for offset,family,color in [(-.18,'teacher','#25887e'),(.18,'hrm','#ca9857')]:
        values=[trends['200000']['Q'][family]['raw_active'][n]['pair_accuracy'] for n in names]
        means=np.array([v['mean'] for v in values])*100
        err=np.array([[v['mean']-v['low'] for v in values],[v['high']-v['mean'] for v in values]])*100
        axes[2].bar(xx+offset,means,.34,label=family,color=color,yerr=err,capsize=3)
    axes[2].set_xticks(xx,names);axes[2].axhline(50,ls=':',color='#aaa');axes[2].set(title='200k Q vs executed candidate outcomes',ylabel='Pair ordering accuracy (%)');axes[2].legend(fontsize=8)
    for ax in axes:ax.set_ylim(30,100);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    axes[2].set_ylim(0,100)
    fig.tight_layout();fig.savefig(root/'overview.png',dpi=150);plt.close(fig)
    html=f'''<!doctype html><meta charset="utf-8"><title>High value/Q 独立验证</title><style>body{{font:16px/1.65 system-ui;color:#18384a;background:#f3f6f8;margin:28px}}main{{max-width:1500px;margin:auto}}.notice{{background:#fff2d6;padding:15px}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{border-bottom:1px solid #dce6eb;padding:7px 10px;text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow:auto}}img{{width:100%}}</style><main>
<h1>High value/Q 独立验证：100k → 200k</h1>
<p>两seed，冻结80任务（四个距离层各20，来自50个验证episode）、真实候选4个与HRM候选4个。只补训MQE，保留优化器及原采样随机流；所有actor和low value固定100k。另有1024组×8真实状态的拓扑排序测试。</p>
<p class="notice">这里的候选执行后接显式地图参考续程。其成功率是该参考流程的结果，不是学习planner的导航成绩。参考成本也不是最优价值真值；地图距离仅检验位置拓扑。排序比对排除相同失败或耗时差小于5步的并列样本。区间按来源episode成组重采样，不将候选对当独立样本，也不代表两个训练seed足以估计训练随机性。</p>
<img src="overview.png">
<h2>参考续程是否可用</h2>{table(['seed','总成功','同格','近','中','远'],base_rows)}
<p>参考控制器每25步查询拟合集重建的格子路径，目标command取真实拟合状态，使用冻结low actor执行。全部候选从相同初态和reset种子分别执行首段最多25步，再接同一参考策略，总预算2000步。真实候选还从名义状态u直接恢复，用于单独评价d_H(u,g)。所有这些交互都不进入训练。</p>
<h2>地图拓扑排序</h2>{table(['训练步','MQE整体排序及95%区间','直线距离与地图冲突子集','seed0整体','seed1整体'],geo_rows)}
<p>整体直线距离参照为 {fmt(scores[0][100000]['geometry']['euclidean']['pair_accuracy'])}。冲突子集专门选择“直线更近但地图路线更远”的候选对；区间统计按query平均，与原始score文件中的pair加权比例略有不同。</p>
<h2>真实名义状态的实际参考续程成本排序</h2>{table(['训练步','合并及95%区间','seed0','seed1'],nom_rows)}
<p>这是对真实状态候选的检验，排除了HRM生成非法状态的直接影响。它检验的是与当前冻结参考策略成本的一致性，不能把一次参考执行时间当成最优或完整状态到达时间。</p>
<h2>补充方向选择对照：真实相邻通道出口</h2>{table(['训练步','评分','实际执行排序及95%区间','参考续程成功','选中成本遗憾(步)'],exit_rows)}
<p>该对照在主测试之后单独登记。沿同一轨迹的不同未来点可能近似等价，因此额外在原近/中/远60个起点提供相邻自由格中的真实拟合状态作为候选，区分实际行进方向。候选来自拟合集，起点和最终goal来自验证集；地图用于构建诊断候选，不能当作学习planner成绩。每seed实际执行133个候选，轨迹与首次位置命中已核验。</p>
<details><summary>出口对照分距离结果</summary>{table(['训练步','距离','Q0','Q1','Q2','直线距离','地图参照'],exit_band_rows)}</details>
<h2>主测试：Q 是否选到了实际更好的候选</h2>{table(['训练步','候选来源','候选域','评分','实际成本排序及95%区间','可选择覆盖','选中后成功/全部query','随机期望成功','事后最佳候选成功','选中遗憾(步)','随机期望遗憾(步)'],q_rows)}
<p>raw_active保留数值有限、位置未到达且rho&gt;0的候选；common_gate再加原支持范围、经验局部域和rho≥0.1。空候选在全query成功率中计失败，不能通过删掉难样本虚增成功。遗憾为选中候选与同池最佳已观察候选的限制时间差，仅在有可选候选时定义。grid_reference属于额外地图信息参照。</p>
<details><summary>分距离层：真实候选上的排序</summary>{table(['训练步','距离层','high value名义续程','Q0实际首段+续程','Q1实际首段+续程','Q2实际首段+续程'],band_rows)}</details>
<details><summary>事后敏感性：仅比较成功不同或耗时至少差25步的候选</summary>{table(['训练步','来源','评分','排序及95%区间','有信息的模型-query数'],sensitivity_rows)}<p>主指标的5步阈值保持不变；25步是额外敏感性分析，不用于选择checkpoint或改变训练。</p></details>
<h2>Low value 的局部评分</h2>{table(['seed','候选来源','活跃候选数','25步位置命中','100步位置命中','100步完整命中','平均rho','完整折扣到达量删失上界均值','rho对25步位置命中的AUC'],local_rows)}
<p>rho不是成功概率。AUC只反映排序能力，平均rho与折扣到达量上界的差异反映刻度问题；上界并非置信区间。本次固定low value，因此其输出在全部MQE checkpoint之间逐元素一致。</p>
<h2>额外信息诊断：名义u与实际S_tau</h2>{table(['训练步','候选来源','额外信息评分','实际成本排序及95%区间'],endpoint_rows)}
<p>两者都使用已观察到的首段耗时tau和是否完成全局目标；区别是剩余MQE距离查询名义u还是实际S_tau。分数为log(0.995)·tau−d_H(·,g)，全局命中时续程距离置零。读取实际S_tau属于事后oracle信息，这不是已实现的可部署planner，只用于判断缺失执行后果是否限制了当前Q。</p>
<p>核验结果与完整数值：<a href="analysis.json">analysis.json</a>。本实验不宣称任何评分最优，也不以训练loss下降替代外部效果。</p></main>'''
    (root/'report.html').write_text(html)
    print(json.dumps({'report':str(root/'report.html'),'trends':{k:{a:b for a,b in v.items() if a!='Q'} for k,v in trends.items()},'paired_changes':changes,'verification':verification},ensure_ascii=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    main(args.campaign)
