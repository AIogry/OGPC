"""Closed-loop success, fixed-seed paired intervals and costs for the Navigate comparison."""
import csv
from pathlib import Path

import numpy as np

from impls.utils.baseline_support import baseline_artifact, read, sha, stamp, write


def score(flags):
    x=np.asarray(flags)
    return dict(successes=int(x.sum()),episodes=x.size,percent=float(x.mean()*100.))


def paired(left,right,draws):
    # Equal episode count in every seed × task stratum in this protocol.
    delta=left.astype(np.int8)-right.astype(np.int8)
    samples=np.zeros(draws.shape[2])
    for i in range(delta.shape[0]):
        for t in range(delta.shape[1]):
            samples+=np.mean(delta[i,t][draws[i,t]],axis=1)
    samples*=100./(delta.shape[0]*delta.shape[1])
    return dict(delta_pp=float(delta.mean()*100),ci95_pp=np.quantile(samples,[.025,.975]),
                rescued=int((delta>0).sum()),harmed=int((delta<0).sum()))


def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(root):
    root=Path(root)
    cfg=read(root/'config.json')
    alloc=read(root/'episode_allocation.json')
    arms=cfg['conditions']
    methods=cfg['methods']
    seeds=cfg['seeds']
    intervals=[('EXACT_G4','NATIVE'),('ACTION_G4','EXACT_G4'),('ACTION_G4','NATIVE')]
    result={}
    cells=[]
    resources=[]
    diagnostics=[]
    fits=[]
    doc=['# PointMaze 与 AntMaze Giant Navigate 的 ACTION_G4 配对实验','']
    actual=historical=updates=0
    for body,n in [('point',40),('ant',20)]:
        doc.extend([f'## {body.capitalize()}Maze-Giant-Navigate','',
                    '| 方法 | 原策略 | 精确 4 米 | 动作学生 | 图教师 − 原策略 | 学生 − 图教师 | 学生 − 原策略 |',
                    '|---|---:|---:|---:|---:|---:|---:|'])
        rng=np.random.default_rng(cfg['bootstrap_seed'])
        draws=rng.integers(n,size=(len(seeds),5,cfg['bootstrap_replicates'],n),dtype=np.int32)
        body_rows={}
        for method in methods:
            matrix={a:np.empty((len(seeds),5,n),bool) for a in arms}
            g2=None
            for i,seed in enumerate(seeds):
                jobs=alloc[body][str(seed)]
                if len(jobs)!=5*n or len(set((j['episode'],j['task']) for j in jobs))!=5*n:
                    raise ValueError('Invalid evaluation allocation')
                ids=[(j['task'],j['episode'],j['env_seed'],j['actor_seed']) for j in jobs]
                cohort_file=root/'cohorts'/body/f's{seed}.json'
                cohort_hash=sha(cohort_file)
                physical=read(cohort_file)
                for arm in arms+(['EXACT_G2'] if body=='ant' and seed==0 else []):
                    r=read(root/'evaluations'/body/method/f's{seed}'/arm/'result.json')
                    ledger=root/r['records']
                    if sha(ledger)!=r['records_sha256'] or cohort_hash!=r['cohort_sha256']:
                        raise ValueError(f'Changed records/cohort for {arm}/{body}/{method}/{seed}')
                    rows=read(ledger)
                    if ids!=[(x['task'],x['episode'],x['env_seed'],x['actor_seed']) for x in rows]:
                        raise ValueError('Wrong task or RNG stream')
                    for row,ref in zip(rows,physical):
                        if row['paired_physics_sha256']!=ref['integration_sha256'] or row['goal']!=ref['goal']:
                            raise ValueError('Paired physics or goal drift')
                    success=np.array([x['success'] for x in rows],bool).reshape(5,n)
                    if success.sum()!=r['successes'] or len(rows)!=r['episodes']:
                        raise ValueError('Saved successes or denominator mismatch')
                    if arm=='EXACT_G2':
                        g2=success[None]
                    else:
                        matrix[arm][i]=success
                    if r['reused'] is None:
                        actual+=len(rows)
                    else:
                        historical+=len(rows)
                    for t,values in enumerate(success,1):
                        cells.append(dict(body=body,method=method,seed=seed,condition=arm,task=t,**score(values)))
                    steps=r['physical_steps']
                    cost=r['interface_cost'] or {}
                    resources.append(dict(body=body,method=method,seed=seed,condition=arm,
                        archived=r['reused'] is not None,episodes=r['episodes'],steps=steps,
                        teacher_inputs=0 if arm=='ACTION_G4' else steps,student_inputs=steps if arm=='ACTION_G4' else 0,
                        graph_queries=steps if arm.startswith('EXACT') else 0,
                        batched_calls=cost.get('batch_calls'),batch_slots=cost.get('padded_slots'),
                        eval_worker_seconds=r['wall_seconds'],archived_eval_seconds=(r['reused'] or {}).get('original_wall_seconds'),
                        route_seconds=cost.get('route_seconds'),policy_seconds=cost.get('policy_seconds'),
                        interface_seconds_per_physical_step=(cost['policy_seconds']+cost['route_seconds'])/steps if cost else None))
                    if arm.startswith('EXACT'):
                        dd=[x['diagnostic'] for x in rows]
                        vals={k:sum(d[k] for d in dd) for k in ('initial_reachable','routed_steps','no_path_steps',
                              'fallback_steps','start_nearest','goal_nearest','start_unattached','goal_unattached',
                              'landmark_switches','route_span_sum_m')}
                        diagnostics.append(dict(body=body,method=method,seed=seed,condition=arm,
                            episodes=len(rows),steps=steps,**vals,initial_reachable_fraction=vals['initial_reachable']/len(rows),
                            fallback_step_fraction=vals['fallback_steps']/steps,
                            mean_routed_span_m=vals['route_span_sum_m']/vals['routed_steps'] if vals['routed_steps'] else None))
                if body=='point' and method in ('gcivl','coghp'):
                    old=baseline_artifact('impls/exp/baseline/supervision_decomposition_20261118')
                    ident=f'{method}__pointmaze-giant-navigate-v0__s{seed}'
                    train=read(old/'jobs'/f'action__{ident}'/'summary.json')
                    metrics=next(x for x in train['checkpoints'] if x['step']==30000)
                    label=read(old/'labels'/f'ACTION_G4__{ident}'/'metadata.json')
                    cost=dict(archived=True,new_updates=0,training_seconds=train['wall_seconds'],
                              label_seconds=label['wall_seconds'],logical_labels=label['queries'])
                else:
                    train=read(root/body/'students'/f'{method}__s{seed}'/'summary.json')
                    label=read(root/body/'labels'/f'{method}__s{seed}'/'summary.json')
                    metrics=train['metrics']
                    cost=dict(archived=False,new_updates=train['new_updates'],training_seconds=train['training_wall_seconds'],
                              label_seconds=label['wall_seconds'],logical_labels=label['row_count'])
                updates+=cost['new_updates']
                fits.append(dict(body=body,method=method,seed=seed,**cost,
                                 validation_action_l2=metrics['validation_action_l2'],
                                 validation_raw_mse=metrics['validation_raw_mse']))
            row={'conditions':{a:score(matrix[a]) for a in arms},
                 'by_seed':{a:[score(x) for x in matrix[a]] for a in arms},
                 'by_task':{a:[score(matrix[a][:,t]) for t in range(5)] for a in arms},
                 'contrasts':{f'{a}-{b}':paired(matrix[a],matrix[b],draws) for a,b in intervals}}
            if g2 is not None:
                row['ant_2m_seed0']=dict(score=score(g2),by_task=[score(x) for x in g2[0]],
                    paired_vs_4m=paired(g2,matrix['EXACT_G4'][:1],draws[:1]))
            body_rows[method]=row
            scores=[f"{x['successes']}/{x['episodes']} ({x['percent']:.1f}%)" for x in row['conditions'].values()]
            differences=[f"{x['delta_pp']:+.1f} [{x['ci95_pp'][0]:+.1f}, {x['ci95_pp'][1]:+.1f}]" for x in row['contrasts'].values()]
            doc.append('| '+' | '.join([method.upper(),*scores,*differences])+' |')
        result[body]=body_rows
        doc.append('')
    if actual+historical!=25200 or updates!=1440000:
        raise ValueError('Final score or training budget accounting differs from plan')
    doc.extend(['## Ant 两米路标诊断','',
                '| 方法 | 精确 2 米，seed 0 | 2 米 − 4 米，百分点与 95% 区间 |','|---|---:|---:|'])
    for method,row in result['ant'].items():
        dx=row['ant_2m_seed0'];c=dx['paired_vs_4m'];v=dx['score']
        doc.append(f"| {method.upper()} | {v['successes']}/{v['episodes']} ({v['percent']:.1f}%) | {c['delta_pp']:+.1f} [{c['ci95_pp'][0]:+.1f}, {c['ci95_pp'][1]:+.1f}] |")
    doc.extend(['','各臂使用同 seed、同任务的配对回合。区间按固定模型 seed 和任务分层重采样 10,000 次，仅描述这组已训练模型。',
                f'正式评估合计 {actual+historical:,} 回合，其中新执行 {actual:,} 回合，复用 {historical:,} 回合。新学生合计 {updates:,} 次更新。',
                '','[分种子与任务成绩](analysis/task_seed.csv) · [配对差与分组成功数](analysis/paired.json) · '
                '[图附着与回退](analysis/routes.csv) · [验证动作误差与训练成本](analysis/students.csv) · [控制开销](analysis/evaluation_cost.csv)',''])
    dest=root/'analysis'
    dest.mkdir(parents=True,exist_ok=True)
    for name,rows in [('task_seed',cells),('routes',diagnostics),('evaluation_cost',resources),('students',fits)]:
        write_csv(dest/f'{name}.csv',rows)
    summary=dict(completed_at=stamp(),new_episodes=actual,historical_episodes=historical,new_updates=updates,
                 bootstrap_seed=cfg['bootstrap_seed'],replicates=cfg['bootstrap_replicates'],by_body=result)
    write(dest/'paired.json',summary)
    tmp=root/'FINDINGS.md.tmp'
    tmp.write_text('\n'.join(doc))
    tmp.replace(root/'FINDINGS.md')
    return summary
