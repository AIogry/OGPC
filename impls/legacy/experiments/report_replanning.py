#!/usr/bin/env python3
"""Summarize and verify the completed periodic/Q experiment without inference."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/coghp-evaluation-matplotlib')
import json,sys
from pathlib import Path
from collections import Counter
from html import escape
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
from impls.legacy.experiments import settings as settings
OLD=settings.run('base_evaluation')


def read(p):return json.loads(Path(p).read_text())


def summarize(rows):
    n=len(rows);hits=sum(r['success'] for r in rows)
    return {'n':n,'successes':hits,'rate':hits/n if n else None,
            'restricted_steps':float(np.mean([r['steps'] if r['success'] else 2000 for r in rows])) if n else None,
            'mean_actual_steps':float(np.mean([r['steps'] for r in rows])) if n else None,
            'mean_decisions':float(np.mean([r['decision_count'] for r in rows])) if n else None,
            'planning_failures':sum(r['planning_failures'] for r in rows),
            'scheduled_replans':sum(r['scheduled_replans'] for r in rows),
            'reasons':dict(Counter(r['reason'] for r in rows))}


def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def run(root):
    root=Path(root);p=read(root/'protocol.json')
    if read(root/'campaign.json')['status']!='completed':raise ValueError('Study incomplete.')
    tasks=read(root/'tasks.json');taskmap={t['task_id']:t for t in tasks}
    combined=[];diagnostics={};verification={};sources={}
    for seed in (0,1):
        folder=root/f'seed_{seed:03d}';rows=read(folder/'records.json')
        if read(folder/'run.json')['status']!='completed':raise ValueError('Worker incomplete.')
        expected={(c['name'],t['task_id']) for c in p['conditions'] for t in tasks}
        if {(r['condition'],r['task_id']) for r in rows}!=expected or len(rows)!=len(expected):raise ValueError('Missing/duplicate evaluation result.')
        diagnostics[str(seed)]=read(folder/'proposal_diagnosis.json');combined+=rows
        mismatches=[];maximum=0.;prefix_exact=True;decisions=0
        with np.load(folder/'trajectories.npz') as z,np.load(OLD/f'seed_{seed:03d}'/'trajectories.npz') as old:
            orig_indices=np.flatnonzero(old['G0_K4__decision_env_step']==0)
            original={int(old['G0_K4__decision_task_index'][i]):old['G0_K4__decision_candidates'][i,:4] for i in orig_indices}
            for condition in p['conditions']:
                name=condition['name'];records=[r for r in rows if r['condition']==name]
                observations=z[name+'__observations'];offsets=z[name+'__observation_offsets'];action_offsets=z[name+'__action_offsets']
                candidates=z[name+'__decision_candidates'];ks=z[name+'__decision_k'];actions=z[name+'__actions']
                if not np.isfinite(actions).all() or np.any(np.abs(actions)>1):raise ValueError('Invalid action.')
                for r in records:
                    ix=r['trace_index'];traj=observations[offsets[ix]:offsets[ix+1]]
                    if len(traj)!=r['steps']+1 or action_offsets[ix+1]-action_offsets[ix]!=r['steps']:raise ValueError('Trajectory length mismatch.')
                    goal=np.asarray(taskmap[r['task_id']]['goal']);hits=np.flatnonzero(np.linalg.norm(traj[:,:2]-goal[:2],axis=1)<=.5)
                    if bool(len(hits))!=r['success'] or (len(hits) and hits[0]!=r['steps']):raise ValueError('First XY hit semantics failed.')
                    for dec in r['decisions']:
                        decisions+=1;di=dec['trace_index']
                        if int(ks[di])!=4:raise ValueError('Candidate budget changed.')
                        if dec['selected'] is not None and dec['local_steps']>min(100,condition['period']):raise ValueError('Periodic budget exceeded.')
                        if dec['selected'] is None and dec['env_step']!=r['steps']:raise ValueError('Invalid candidate batch did not terminate.')
                        if dec['decision_index']==0:
                            before=original[r['task_id']];after=candidates[di,:4]
                            delta=float(np.max(np.abs(before-after)));maximum=max(maximum,delta)
                            prefix_exact &= np.array_equal(before,after)
                            if delta>1e-5:mismatches.append([name,r['task_id'],delta])
        if mismatches:raise ValueError(f'Frozen proposal differs from original evaluation: {mismatches[:3]}')
        verification[str(seed)]={'rollouts':len(rows),'decisions':decisions,'first_xy_stop_verified':True,
            'periodic_budget_verified':True,'same_original_100k_initial_candidates_exact':bool(prefix_exact),
            'max_initial_candidate_difference':maximum,'scratch_weights_not_used_evidence':'Initial proposals agree with original 100k outputs across all study conditions.'}
    results={}
    for cond in p['conditions']:
        name=cond['name'];rr=[r for r in combined if r['condition']==name]
        results[name]={'combined':summarize(rr),'by_seed':{str(s):summarize([r for r in rr if r['seed']==s]) for s in (0,1)},
                      'by_band':{band:summarize([r for r in rr if r['band']==band]) for band in ['same','near','middle','far']}}
    flags=read(Path(p['checkpoint_paths']['0']).parent/'flags.json');scale=np.asarray(flags['normalization']['scale'])
    metrics={'x_std_m':float(scale[0]),'y_std_m':float(scale[1]),'loss_for_1m_x_error':float(.5/scale[0]**2),
             'loss_for_0_2rad_joint7_error':float(.5*(.2/scale[7])**2),
             'sampling_std_xy_m_at_temperature_point1':(.1*scale[:2]).tolist()}
    output={'scope':p['study_scope'],'protocol':p,'results':results,'proposal_diagnosis':diagnostics,'verification':verification,'loss_metric':metrics,
      'notes':['All scoring variants use the old full-state-trained values, unchanged empirical support gates, and the same uncalibrated rho threshold.',
               'Earlier replanning is forced, with no incumbent-retention fallback. Empty candidate sets still terminate the task; frequent calls increase exposure to this failure mechanism.',
               'The 512-example scratch fits are capacity diagnostics only. Their weights were discarded before navigation.',
               'Nearest-state and neighbor-mean controls show non-convex support effects, not a deployable planning solution or proof that the network computes that exact mean.',
               'There is no universal best rho transform. The signed repair changes only the negative-progress branch, using the same exponent 2 as Q2.',
               'The proper interrupted-option value depends on actual S_tau after partial execution; nominal u can differ from S_tau.']}
    (root/'analysis.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    period_names=['Q1_C100','Q1_C50','Q1_C25','Q1_C10'];score_names=['Q0_C25','Q1_C25','Q2_C25','signed_C25']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    for seed in (0,1):
        curve=diagnostics[str(seed)]['curves'];steps=[r['step']/1000 for r in curve]
        axes[0].plot(steps,[r['fit']['wall_or_outside_rate']*100 for r in curve],label=f'Seed {seed}: fit',linestyle='--')
        axes[0].plot(steps,[r['heldout']['wall_or_outside_rate']*100 for r in curve],label=f'Seed {seed}: held-out')
    axes[0].set(xlabel='Training updates (thousands)',ylabel='Mean proposal in wall/outside (%)',title='Geometry generalization gap');axes[0].legend(fontsize=8)
    for ax,names,title in [(axes[1],period_names,'Q1: XY success versus replanning interval'),(axes[2],score_names,'Fixed interval 25: score comparison')]:
        x=np.arange(len(names));ax.bar(x,[100*results[n]['combined']['rate'] for n in names],color='#278b83')
        for i,n in enumerate(names):
            ax.text(i,100*results[n]['combined']['rate']+.5,f"{results[n]['combined']['successes']}/334",ha='center',fontsize=9)
        ax.set_xticks(x,[n.replace('_C25','') if ax is axes[2] else n.replace('Q1_C','') for n in names]);ax.set_title(title);ax.set_ylabel('XY success (%)');ax.set_ylim(0,35)
    for ax in axes:ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(root/'overview.png',dpi=150);plt.close(fig)
    rt=[]
    for name,r in results.items():
        a=r['combined'];rt.append([name,f"{a['successes']}/{a['n']} ({100*a['rate']:.2f}%)",* [f"{r['by_seed'][str(s)]['successes']}/167" for s in (0,1)],f"{a['restricted_steps']:.1f}",f"{a['mean_decisions']:.2f}",a['planning_failures']])
    curves=[];memory=[];retrieval=[]
    for seed,d in diagnostics.items():
        for row in d['curves']:curves.append([seed,row['step'],f"{100*row['fit']['wall_or_outside_rate']:.1f}%",f"{100*row['heldout']['wall_or_outside_rate']:.1f}%",f"{row['fit']['xy_rmse_m']:.2f}",f"{row['heldout']['xy_rmse_m']:.2f}"])
        m=d['memorization_probe'];memory.append([seed,m['examples'],f"{100*m['before']['wall_or_outside_rate']:.1f}%",f"{100*m['after']['wall_or_outside_rate']:.1f}%",f"{100*m['heldout_after']['wall_or_outside_rate']:.1f}%"])
        rc=d['retrieval_control'];retrieval.append([seed,f"{100*rc['nearest_real_state']['wall_or_outside_rate']:.1f}%",f"{100*rc['five_neighbor_mean']['wall_or_outside_rate']:.1f}%"])
    html=f'''<!doctype html><meta charset="utf-8"><title>周期重规划与 Q 诊断</title><style>body{{font:16px/1.65 system-ui;color:#17374a;background:#f4f7f9;margin:30px}}main{{max-width:1400px;margin:auto}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:8px 12px;text-align:right;border-bottom:1px solid #dfe7ed}}th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto}}img{{width:100%}}.note{{background:#fff4d8;padding:15px}}code{{background:#e8eef1}}</style><main>
<h1>周期重规划、Q 函数与 HRM 生成原因诊断</h1>
<p>两套冻结100k模型，167个起点尚未XY成功的相同任务，7条件，共2338回合。目标和子目标均以0.5m位置命中判定；Q1比较C=10/25/50/100，评分比较固定C=25。K=4、温度0.1、rho门槛0.1及原筛选保持一致。每次生成一次，无重试；原33个零步位置成功任务已排除。</p>
<p class="note">这是对已经检查过的任务的探索性配对实验，只有两个训练seed。价值网络仍由原完整状态/名义状态目标训练，所有评分在新位置任务中均是未校准代理；没有声称新公式或某个周期理论最优。</p>
<img src="overview.png">
<h2>闭环结果</h2>{table(['条件','合并位置成功','seed0','seed1','限制步数均值','高层决策均值','空候选失败数'],rt)}
<p>C到期会中断未完成的计划并重规划；若目标提前XY命中也会触发。当前是强制定期重规划，空候选仍使整局失败，没有保留旧计划的回退。这会让更高的调用频率更频繁地暴露于生成/筛选失败。不同C未改变原low/high权重。</p>
<h2>生成原因：训练过程与未见样本</h2>{table(['seed','训练步','训练bank落墙','未见bank落墙','训练位置RMSE(m)','未见位置RMSE(m)'],curves)}
<p>两个固定bank各1024条真实高层标签，均未发现标签位置落墙，预处理往返误差约1.9e-6。原351301个不同输入(s,g)没有精确重复而目标冲突的条目；因此不能声称数据已证明条件多模态。相近上下文和不可预测步态导致的均值化仍是待对照的机制。</p>
<h2>容量/优化正对照</h2>{table(['seed','训练子集','拟合前落墙','1000次额外拟合后','拟合后未见bank落墙'],memory)}
<p>只在512条真实拟合样本上进行1000次scratch更新，同一HRM可把这些样本的落墙率降至0%，排除了“该架构完全无法表示合法位置”的强解释；它不是全分布表达能力证明。scratch权重没有用于导航，实际首轮候选与原100k输出核对一致。</p>
<h2>输出空间的非凸性对照</h2>{table(['seed','最近真实状态落墙','5邻居目标均值落墙'],retrieval)}
<p>检索使用8192条训练bank，选择真实目标与平均五个目标的几何结果不同；此对照说明合法状态的均值未必合法，不证明网络实际等于这个邻居均值。检索目标的相关性、局部可达性未验证，不能把它当作已经解决规划的算法。</p>
<h2>损失与采样尺度</h2><p>位置标准差为 {metrics['x_std_m']:.2f}/{metrics['y_std_m']:.2f} m。当前固定单位方差Gaussian BC在标准化空间等价MSE：单独1m的X误差贡献约 {metrics['loss_for_1m_x_error']:.5f}，单独0.2rad的第一个关节误差贡献约 {metrics['loss_for_0_2rad_joint7_error']:.5f}。它没有直接编码墙体或接触可行性。温度0.1的独立噪声对应XY标准差约 {metrics['sampling_std_xy_m_at_temperature_point1'][0]:.2f}/{metrics['sampling_std_xy_m_at_temperature_point1'][1]:.2f}m。</p>
<h2>Q 的理论筛选</h2><p>若Q=w(rho)·Delta，则对rho的导数为w'(rho)·Delta。任何非恒定单调递增的指数/幂/单调三角权重，都仍在负进展时反向偏好；直接log(rho)乘Delta还会因log(rho)≤0而反转进展排序。加性Delta+alpha·log(rho)与Q1只差状态常数，并不是新方案。</p>
<p>本次signed修正版：Delta≥0时rho²·Delta；Delta&lt;0时Delta/rho²。它在rho&gt;0上对rho和Delta都单调，并保持原Q2正分支不变；这只修复一个性质，不保证最短路或最优成功率。</p>
<p>提前重规划的正确价值应取决于实际S_tau：Q(s,u,g)=E[sum(t&lt;tau) gamma^t r_g(S_t)+gamma^tau V(S_tau,g)]，其中tau=min(C,子目标XY命中,全局结束)。名义u可能尚未到达，单靠旧rho和d_H(u,g)通常不足以重建这个量。</p>
<p>参考：<a href="https://people.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/sutton%2Bal-1999.pdf">Options/SMDP</a>；<a href="https://diffusion-policy.cs.columbia.edu/">Diffusion Policy</a>；<a href="https://implicitbc.github.io/">Implicit BC</a>；<a href="https://arxiv.org/abs/2511.07730">MQE</a>。这些工作提供相关机制或框架，不证明本项目的替代方案必然有效。</p>
<p>完整结果、协议与逐项核验：<a href="analysis.json">analysis.json</a>。</p></main>'''
    (root/'report.html').write_text(html)
    print(json.dumps({'report':str(root/'report.html'),'results':results,'verification':verification,'loss_metric':metrics},ensure_ascii=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    run(args.campaign)
