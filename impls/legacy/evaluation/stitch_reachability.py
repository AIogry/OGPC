"""Relate initial directed connectivity to outcomes on the fixed, paired stitch cohort."""
from pathlib import Path

import numpy as np

from impls.runtime.artifacts import read, sha, stamp, write
from impls.legacy.utils.stitch_routes import StitchGraph


def evaluate_initial_connectivity(root):
    root=Path(root);cfg=read(root/'config.json');analysis=root/'analysis';plan=read(analysis/'official_reset_support.json')
    c=read(root/'official_cohort.json')['rows'];g=StitchGraph(root)
    i,si=g.attach(np.array([x['initial_state'] for x in c]));j,sj=g.attach(np.array([x['goal'] for x in c]));assert not np.any(si) and not np.any(sj)
    connected=np.isfinite(g.distance[j,i]);assert int(connected.sum())==plan['reachable_at_reset']
    task=np.asarray([x['task'] for x in c]);y={}; exact_fallback=None;exact_steps=None
    for arm in cfg['references']+cfg['conditions']:
        seeds=[None] if arm in cfg['references'] else cfg['student_seeds'];out=[]
        for seed in seeds:
            name=arm if seed is None else f'{arm}__s{seed}';path=root/'evaluations'/name
            summary=read(path/'summary.json');assert sha(path/'records.json')==summary['records_sha256']
            rows=read(path/'records.json');assert len(rows)==len(c)
            for r,case in zip(rows,c):assert r['paired_physics_sha256']==case['integration_sha256'] and r['episode']==case['episode'] and r['task']==case['task']
            out.append([r['success'] for r in rows]);
            if arm=='exact_global':
                exact_fallback=np.array([r['diagnostic']['fallback_steps'] for r in rows]);exact_steps=np.array([r['steps'] for r in rows])
        y[arm]=np.array(out,dtype=int)
    def group(mask):
        if not mask.any():return None
        diff=(y['mixed_global']-y['exact_global'])[:,mask]
        return {'physical_initializations':int(mask.sum()),'success':{arm:{'count':int(a[:,mask].sum()),'episodes':int(a[:,mask].size),'pct':float(100*a[:,mask].mean())} for arm,a in y.items()},
                'full_minus_exact_pp':float(100*diff.mean()),'rescued':int((diff==1).sum()),'harmed':int((diff==-1).sum()),
                'teacher_fallback_steps':int(exact_fallback[mask].sum()),'teacher_total_steps':int(exact_steps[mask].sum()),
                'teacher_episodes_ever_falling_back':int((exact_fallback[mask]>0).sum()),'teacher_episodes_falling_back_every_step':int(np.sum(exact_fallback[mask]==exact_steps[mask]))}
    outcomes={name:{'pooled':group(mask),'by_task':{str(t):group(mask&(task==t)) for t in range(1,6)}} for name,mask in [('reachable',connected),('unreachable',~connected)]}
    write(analysis/'initial_reachability_outcomes.json',{'time':stamp(),'input_sha256':sha(analysis/'official_reset_support.json'),
          'analysis_code_sha256':sha(Path(__file__)),'groups':outcomes,'scope':'Descriptive strata. Initial reachability is not an independently randomized condition; static graph property at an official physical reset.'})
    lines=['# 官方起点的有向连通性与执行结果','','按正式回合开始时的经验图连通性分组，同一组内五个条件使用相同的物理任务。精确教师每步按新的位置重新规划。','',
           '| 初始图路 | 实例 | 原策略成功率 | 精确教师 | 同轨迹全图学生 | 跨轨迹局部学生 | 完整学生 | 完整学生比教师救回 / 损害 | 教师回退步数 / 物理步数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,name in [('reachable','有路'),('unreachable','无路')]:
        x=outcomes[key]['pooled'];rates=' | '.join(f"{x['success'][arm]['pct']:.1f}%" for arm in cfg['references']+cfg['conditions'])
        lines.append(f"| {name} | {x['physical_initializations']} | {rates} | {x['rescued']} / {x['harmed']} | {x['teacher_fallback_steps']:,} / {x['teacher_total_steps']:,} |")
    lines+=['','原策略与精确教师的分母为该组的实例数，学生的分母为实例数乘以 3 个训练种子。初始无路的任务主要来自任务 3 和 5，组间成功率也受任务构成影响。逐任务数值和整回合都回退的计数见[分组数据](initial_reachability_outcomes.json)。','', '[评分前的图支持诊断](official_reset_support.md) · [五条件主报告](FINDINGS.md)']
    (analysis/'initial_reachability_outcomes.md').write_text('\n'.join(lines)+'\n')
    return outcomes
