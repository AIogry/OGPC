"""Paired scientific comparisons, distinct from live worker accounting."""
from collections import defaultdict
from pathlib import Path
import math
from impls.utils.baseline_support import read,write,stamp


def analyze(root):
    root=Path(root);jobs=read(root/'jobs.json');models={r['id']:r for r in read(root/'inventory.json')['selected']}
    specs={j['id']:j for j in jobs};cache={};comparisons=[];grouped=defaultdict(list)
    def get(job_id):
        if job_id not in cache:
            p=root/'jobs'/job_id/'records.json'
            cache[job_id]={(r['task'],r['episode']):r for r in read(p)} if p.exists() else None
        return cache[job_id]
    def ident(model,condition,split):return f'eval__{model}__{condition}__{split}'
    def success(rows):return sum(r['success'] for r in rows.values())/len(rows)
    for j in jobs:
        if j['kind']!='eval':continue
        rows=get(j['id'])
        if not rows:continue
        condition=j['condition'];split=j['split'];reference='native';ref_split=j['evaluation_split'];union=None
        if j.get('trained_job'):
            ref_split=split
            if condition.startswith('scratch_'):
                if condition=='scratch_control':continue
                reference='scratch_control'
            elif condition in ('continuation','continuation_alias'):
                reference='goal_alias' if condition.endswith('_alias') else 'native';ref_split=j['evaluation_split']
            else:reference='continuation_alias' if condition.endswith('_alias') else 'continuation'
        elif condition=='native':continue
        elif condition in ('checkpoint_periodic','checkpoint_mean'):
            controls=[(c,get(ident(j['job'],c,ref_split))) for c in ('native','checkpoint_fixed800','checkpoint_fixed900')]
            if any(r is None for _,r in controls):continue
            reference=max(controls,key=lambda x:success(x[1]))[0]
            union={k:any(r[k]['success'] for _,r in controls) for k in rows}
        ref=get(ident(j['job'],reference,ref_split))
        if not ref:continue
        if ref.keys()!=rows.keys():raise ValueError('Comparison has different episodes')
        for k in rows:
            for field in ('initial_state','goal','env_seed','actor_seed'):
                if ref[k][field]!=rows[k][field]:raise ValueError('Unpaired comparison '+j['id'])
        model=models[j['job']]
        row={'job':j['id'],'method':model['method'],'environment':model['env'],'seed':model['seed'],
             'condition':condition,'split':j['evaluation_split'],'additional_updates':j.get('checkpoint_step'),
             'reference':reference,'episodes':len(rows),'reference_success':success(ref),'success':success(rows),
             'gain_pp':100*(success(rows)-success(ref)),
             'rescued':sum(rows[k]['success'] and not ref[k]['success'] for k in rows),
             'harmed':sum(ref[k]['success'] and not rows[k]['success'] for k in rows)}
        if union is not None:
            row.update(fixed_union=sum(union.values())/len(union),
                       solved_when_all_fixed_failed=sum(rows[k]['success'] and not union[k] for k in rows),
                       lost_from_fixed_union=sum(union[k] and not rows[k]['success'] for k in rows))
        if condition=='goal_invariance':
            a=get(ident(j['job'],'goal_invariance_alias',split));b=get(ident(j['job'],'continuation_alias',split))
            if a is not None and b is not None:
                row.update(joint_success=sum(rows[k]['success'] and a[k]['success'] for k in rows)/len(rows),
                           reference_joint_success=sum(ref[k]['success'] and b[k]['success'] for k in rows)/len(rows))
        comparisons.append(row)
        key=(model['env'],model['method'],condition,j['evaluation_split'],j.get('checkpoint_step'))
        grouped[key].append(row)
    groups=[]
    for key,rs in sorted(grouped.items(),key=lambda x:str(x[0])):
        n=len(rs);mean=sum(r['gain_pp'] for r in rs)/n
        g={'environment':key[0],'method':key[1],'condition':key[2],'split':key[3],'additional_updates':key[4],
           'trained_model_seeds':[r['seed'] for r in rs],'model_count':n,'episodes':sum(r['episodes'] for r in rs),
           'reference_mean':sum(r['reference_success'] for r in rs)/n,'success_mean':sum(r['success'] for r in rs)/n,
           'mean_gain_pp':mean,'seed_gain_sample_sd':math.sqrt(sum((r['gain_pp']-mean)**2 for r in rs)/(n-1)) if n>1 else None,
           'seeds_improved':sum(r['gain_pp']>0 for r in rs),'rescued':sum(r['rescued'] for r in rs),'harmed':sum(r['harmed'] for r in rs),
           'references':[r['reference'] for r in rs]}
        if all('joint_success' in r for r in rs):
            g.update(joint_success_mean=sum(r['joint_success'] for r in rs)/n,
                     reference_joint_success_mean=sum(r['reference_joint_success'] for r in rs)/n)
        groups.append(g)
    write(root/'analysis/paired_comparisons.json',{'created_at':stamp(),'comparisons':comparisons,'groups':groups,
          'scope':'Means over available trained seeds; single-seed pilot is labelled. Transfer pairs are shared across models, not independent training repetitions. Checkpoint portfolios compare with best fixed component and also report its hindsight union.'})
    lines=['# 第四轮：相同任务上的修复效果','',f'更新：{stamp()}。本表从实际回合逐例配对，不把失败任务、未完成任务或预检当作正式零分。',
        '', '训练修复主要对照同预算普通续训；普通续训本身再对照原 1M。跨检查点组合对照三个固定组件中的最好成绩。',
        '目标描述增强另列“原描述和替代描述都成功”的比例。统计的 seed 数是实际模型数；预留回合仍在同一地图。',
        '', '| 环境／方法 | 条件 | 阶段／追加更新 | 模型数 | 对照→干预 | 差值 pp | 救回／损害 |',
        '|---|---|---|---:|---|---:|---|']
    for g in groups:
        stage=g['split']+(f" / +{g['additional_updates']}" if g['additional_updates'] is not None else '')
        lines.append(f"| {g['environment'].split('-')[0]} / {g['method']} | {g['condition']} | {stage} | {g['model_count']} | {100*g['reference_mean']:.1f}%→{100*g['success_mean']:.1f}% | {g['mean_gain_pp']:+.1f} | {g['rescued']} / {g['harmed']} |")
        if 'joint_success_mean' in g:
            lines.append(f"| 同上：两种描述均成功 | goal_invariance | {stage} | {g['model_count']} | {100*g['reference_joint_success_mean']:.1f}%→{100*g['joint_success_mean']:.1f}% | {100*(g['joint_success_mean']-g['reference_joint_success_mean']):+.1f} | — |")
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    return {'paired_comparisons':len(comparisons),'groups':len(groups)}
