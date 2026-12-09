"""Build a portable research dossier from saved evidence.

This reader never starts simulations or writes inside a live campaign. Its case
ledger keeps episode identities so comparisons can be independently checked from
the exported folder, without access to the original experiment directories.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile

from impls.runtime.artifacts import read, write, sha, snapshot_file, stamp
from impls.runtime.sources import local_teacher_source

PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINE_ROOT = PROJECT/'impls/exp/baseline'
DEFAULT_OUTPUT = PROJECT/'docs/11-17'


def snapshot(root):
    """Read completed outcomes only; no scores for queued or failed conditions."""
    root = Path(root); started = stamp(); specs = read(root/'jobs.json')
    job_hash = sha(root/'jobs.json'); models = {r['id']: r for r in read(root/'inventory.json')['selected']}
    states = Counter(); training = []; planners = []; evaluations = []; cases = {}; job_states=[]
    for j in specs:
        out = root/'jobs'/j['id']; sf = out/'status.json'
        state = read(sf)['status'] if sf.exists() else 'queued'
        states[(j['kind'], state)] += 1
        job_states.append({'id':j['id'],'kind':j['kind'],'model':j['job'],'condition':j['condition'],'status':state})
        if state != 'completed': continue
        if j['kind'] == 'train':
            s = read(out/'summary.json')
            training.append({'id': j['id'], 'model': j['job'], 'arm': j['condition'], 'updates': s['updates'],
                'from_scratch': s['from_scratch'], 'recorded_training_seconds':s.get('seconds'),
                'state_indices_sha256': s['common_state_indices_sha256'],
                'summary_sha256': sha(out/'summary.json'), 'freeze_checks': s.get('freeze_checks'),
                'signal_diagnostics': read(out/'signals.json') if (out/'signals.json').exists() else None})
        if j['kind']=='planner':
            planners.append({'id':j['id'],'condition':j['condition'],'seed':j['seed'],'steps':j['steps'],
                'checkpoint_sha256':read(out/'planner.json')['sha256'],'protocol':read(out/'protocol.json'),
                'summary':read(out/'summary.json')})
        if j['kind'] != 'eval': continue
        s = read(out/'summary.json'); raw = read(out/'records.json'); compact = []
        for x in raw:
            identity = {k: x[k] for k in ('initial_state', 'goal', 'env_seed', 'actor_seed')}
            compact.append({'task': x['task'], 'episode': x['episode'], 'success': bool(x['success']),
                'steps': x['steps'], 'env_seed': x['env_seed'],
                'identity_sha256': hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()})
        rate = sum(x['success'] for x in compact)/len(compact)
        if len(compact) != s['episodes'] or abs(rate-s['success_rate']) > 1e-12:
            raise ValueError('Episode records and saved score disagree: '+j['id'])
        model = models[j['job']]
        evaluations.append({'id': j['id'], 'model': j['job'], 'method': model['method'], 'environment': model['env'],
            'seed': model['seed'], 'condition': j['condition'], 'split': j['evaluation_split'],
            'step': j.get('checkpoint_step'), 'trained': bool(j.get('trained_job')),
            'episodes': len(compact), 'success': rate, 'records_sha256': sha(out/'records.json')})
        cases[j['id']] = compact
    if sha(root/'jobs.json') != job_hash:
        raise RuntimeError('Job registry changed during snapshot; retry after phase transition')
    return {'snapshot_started_at': started, 'snapshot_finished_at': stamp(),
        'job_registry_sha256': job_hash, 'registered_jobs': len(specs),
        'launcher': read(root/'launcher.json'),
        'status_counts': {'/'.join(k): v for k, v in sorted(states.items())},
        'training': training, 'planners':planners,'evaluations': evaluations, 'cases': cases,'job_states':job_states,
        'scope': 'Completed records at collection time. Launcher refresh can lag individual worker files. These counts are executions, not independent model seeds.'}


def historical_reference(root, snap):
    """Match original1M CSV cases for every confirmed warm-start condition."""
    models = {r['id']: r for r in read(Path(root)/'inventory.json')['selected']}
    cache = {}; result = []
    for row in snap['evaluations']:
        if not row['trained'] or row['split'] != 'confirmation': continue
        if row['condition'].endswith('_alias'): continue
        model = models[row['model']]
        if row['model'] not in cache:
            path = Path(model['artifacts'])/'eval_episodes.csv'
            with path.open() as f:
                original = {(int(r['task_id']), int(r['episode'])): r for r in csv.DictReader(f) if int(r['step']) == 1000000}
            cache[row['model']] = (original, sha(path))
        original, digest = cache[row['model']]; pairs = []
        for x in snap['cases'][row['id']]:
            b = original[(x['task'], x['episode'])]
            if int(b['environment_seed']) != x['env_seed']:
                raise ValueError('Historical reference has another environment seed')
            pairs.append({**x, 'original_success': bool(float(b['success'])), 'original_steps': int(b['length'])})
        # Where a freshly reproduced original exists, cross-check CSV labels and lengths.
        native_id = f"eval__{row['model']}__native__confirmation"
        checked_native = False
        if native_id in snap['cases']:
            native = {(x['task'], x['episode']): x for x in snap['cases'][native_id]}
            for x in pairs:
                n = native[(x['task'], x['episode'])]
                if (n['success'], n['steps']) != (x['original_success'], x['original_steps']):
                    raise ValueError('Fresh native reproduction differs from original CSV')
            checked_native = True
        result.append({**row, 'original_success': sum(x['original_success'] for x in pairs)/len(pairs),
            'source_csv_sha256': digest, 'also_checked_against_native_rollouts': checked_native, 'pairs': pairs})
    return {'scope': 'Original1M CSV at matching task/episode/environment seed, checked against fresh native records where available. Historical CSV does not contain initial-state vectors or actor keys.', 'rows': result}


def groups(evaluations):
    grouped = defaultdict(list)
    for r in evaluations:
        grouped[(r['environment'], r['method'], r['condition'], r['split'], r['step'])].append(r)
    result = []
    for (env, method, condition, split, step), rows in sorted(grouped.items(), key=lambda x: str(x[0])):
        seeds = [r['seed'] for r in rows]
        if len(set(seeds)) != len(seeds): raise ValueError('Duplicate trained seed in a group')
        scores = [r['success'] for r in rows]
        result.append({'environment': env, 'method': method, 'condition': condition, 'split': split, 'step': step,
            'seeds': sorted(seeds), 'n_seeds': len(seeds), 'episodes': sum(r['episodes'] for r in rows),
            'mean_success': statistics.mean(scores), 'seed_sd': statistics.stdev(scores) if len(scores)>1 else None,
            'jobs': [r['id'] for r in rows]})
    return result


def paired(snap, row, condition, step):
    matches = [r for r in snap['evaluations'] if r['model']==row['model'] and r['split']==row['split']
               and r['condition']==condition and r['step']==step]
    if not matches: return None
    if len(matches) != 1: raise ValueError('Nonunique paired reference')
    b = matches[0]; left = {(x['task'], x['episode']): x for x in snap['cases'][row['id']]}
    right = {(x['task'], x['episode']): x for x in snap['cases'][b['id']]}
    if left.keys() != right.keys(): raise ValueError('Different paired case set')
    if any(left[k]['identity_sha256'] != right[k]['identity_sha256'] for k in left):
        raise ValueError('Different initial state, goal or RNG in paired comparison')
    return {'reference': b['id'], 'success': b['success'], 'gain_pp': 100*(row['success']-b['success']),
        'rescued': sum(left[k]['success'] and not right[k]['success'] for k in left),
        'harmed': sum(right[k]['success'] and not left[k]['success'] for k in left)}


def pct(x): return '—' if x is None else f'{100*x:.1f}%'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(map(str, r))+' |' for r in rows])


def supplementary_figure(output, snap, family):
    """Show complete three-seed comparisons; never impute unfinished outcomes."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    head = family == 'head_weight_isolation'
    pairs = ([('High actor', 'high_actor_only', 'high_actor_unit'),
              ('Low actor', 'low_actor_only', 'low_actor_unit')] if head else
             [('Trajectory\nregression', 'trajectory_regression', 'trajectory_regression_awr'),
              ('Trajectory\nclassification', 'trajectory_classification', 'trajectory_classification_awr'),
              ('Route\nregression', 'route_regression', 'route_regression_awr'),
              ('Route\nclassification', 'route_classification', 'route_classification_awr')])
    conditions = ['native'] + [x for _, a, b in pairs for x in (a, b)]
    values = {}
    for name in conditions:
        rows = [r for r in snap['evaluations'] if r['condition'] == name and
                (r['step'] == 50000 if head and name != 'native' else r['step'] is None)]
        if {r['seed'] for r in rows} != {0, 1, 2} or len(rows) != 3:
            return ''
        values[name] = np.array([r['success'] * 100 for r in sorted(rows, key=lambda r: r['seed'])])
    fig, ax = plt.subplots(figsize=(9.4, 4.6), constrained_layout=True)
    colors = ['#2d6c91', '#db8b35']
    labels = ['Native advantage weights', 'Unit weights'] if head else ['Unweighted', 'Value weighted']
    xs = np.arange(len(pairs)); width = .31
    for side in range(2):
        for i, (_, a, b) in enumerate(pairs):
            vals = values[(a, b)[side]]; x = i + (side - .5) * width
            ax.bar(x, vals.mean(), width=.28, color=colors[side], alpha=.85,
                   label=labels[side] if i == 0 else None)
            ax.scatter(x + np.array([-.065, 0, .065]), vals, color='#182b3a', s=19,
                       zorder=4, edgecolors='white', linewidths=.5)
            ax.annotate(f'{vals.mean():.1f}', (x, max(vals.max(), vals.mean()) + 3),
                        ha='center', va='bottom', fontsize=10)
    native = values['native'].mean()
    ax.axhline(native, color='#636b72', linestyle='--', linewidth=1.4,
               label=f'Original policy mean ({native:.1f}%)')
    ax.set_xticks(xs, [p[0] for p in pairs]); ax.set_ylim(0, 109)
    ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_ylabel('Task success (%)')
    ax.set_title('HIQL PointMaze: isolated actor updates' if head else
                 'CoGHP PointMaze: planner targets and value supervision', pad=15)
    ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncol=3, frameon=False, fontsize=9)
    name = 'head_weight_isolation.png' if head else 'planner_value_supervision.png'
    fig.savefig(output/'figures'/name, dpi=170, bbox_inches='tight'); plt.close(fig)
    rows = [[label.replace('\n', ' '), pct(values[a].mean()/100), pct(values[b].mean()/100),
             f'{(values[b]-values[a]).mean():+.1f} pp',
             f'{sum(values[b] > values[a])}/3'] for label, a, b in pairs]
    caption = ('4条件×3seed，均为50k终点；每条件600个配对回合。其余actor、value与表示固定。'
               '取消权重同时改变样本相对贡献和损失尺度，不能把差异全归于排序。' if head else
               '8条件×3seed，全部在新回合50..89重跑，每条件600回合；原执行器也在同一批回合重跑。'
               '两类标签内的分类／回归共享权重，但输出头参数量不同。')
    return (f'![补充实验的完整三种子结果](figures/{name})\n\n'
            '柱为三个模型的均值，黑点为各模型成功率，标注为均值；点不是置信区间。' + caption + '\n\n' +
            table(['更新模块' if head else '标签 / 输出', labels[0], labels[1], '后者减前者', '后者更好的seed数'], rows) + '\n')


def cohort_tables(snap, comparisons):
    """Compact cohort summaries keep partial screens distinct from confirmation."""
    cohorts=defaultdict(list)
    for row in snap['evaluations']:
        if row['split']=='pilot' and row['seed']==0:
            cohorts[(row['environment'],row['method'],row['model'])].append(row)
    pilot=[]
    for (env,method,model),rows in sorted(cohorts.items()):
        native=next((r for r in rows if r['condition']=='native'),None)
        joint=next((r for r in rows if r['condition']=='joint' and r['step']==50000),None)
        completed=[r for r in rows if r['step']==50000]
        expected=[j for j in snap['job_states'] if j['kind']=='train' and j['model']==model]
        variants=[r for r in completed if r['condition']!='joint']
        best=max((r['success'] for r in variants),default=None)
        tied=[r['condition'] for r in variants if abs(r['success']-best)<1e-12] if variants else []
        names='/'.join(tied) if len(tied)<=2 and tied else f'并列{len(tied)}项，见明细' if tied else '—'
        full=len(completed)==len(expected)
        qualifies=full and native is not None and joint is not None and best is not None and best-max(native['success'],joint['success'])>=.10-1e-12
        pilot.append([env.split('-')[0]+'/'+method.upper(),f"{len(completed)}/{len(expected)}",
            pct(native['success'] if native else None),pct(joint['success'] if joint else None),names,pct(best),
            '达到初筛阈值' if qualifies else '仅续训对照' if full and not variants else '未达阈值' if full else '尚未齐全'])
    confirmed=[]
    grouped=defaultdict(list)
    for r in comparisons:
        if r['split']=='confirmation' and r['step']==50000:
            grouped[(r['environment'],r['method'],r['condition'])].append(r)
    for (env,method,condition),rows in sorted(grouped.items()):
        complete_orig=all(r['vs_original'] is not None for r in rows)
        complete_joint=all(r['vs_joint'] is not None for r in rows)
        mean=statistics.mean(r['success'] for r in rows)
        orig=statistics.mean(r['vs_original']['success'] for r in rows) if complete_orig else None
        joint=statistics.mean(r['vs_joint']['success'] for r in rows) if complete_joint else None
        agreement=sum(r['success']>r['vs_original']['success'] for r in rows) if complete_orig else None
        confirmed.append([env.split('-')[0]+'/'+method.upper(),condition,len(rows),pct(orig),pct(joint),pct(mean),
            f"{agreement}/{len(rows)}" if agreement is not None else '—'])
    return pilot,confirmed


def render_html(output):
    from markdown_it import MarkdownIt
    md = MarkdownIt('commonmark', {'html': False}).enable('table')
    pages = {'README.md': 'index.html', 'brief.md': 'brief.html', 'results.md':'results.html',
             'glossary.md': 'glossary.html', 'evidence/README.md': 'evidence/index.html'}
    if (output/'conclusions.md').exists():
        pages['conclusions.md'] = 'conclusions.html'
    for src, dst in pages.items():
        prefix = '../' if '/' in dst else ''
        body = md.render((output/src).read_text())
        for a, b in pages.items():
            body = body.replace(f'href="{a}"', f'href="{b}"')
        title = (output/src).read_text().splitlines()[0].lstrip('# ')
        html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><link rel="stylesheet" href="{prefix}assets/report.css"></head><body><header><strong>CoGHP · Offline GCRL</strong><nav><a href="{prefix}index.html">报告</a><a href="{prefix}glossary.html">术语</a><a href="{prefix}evidence/index.html">证据</a></nav></header><main>{body}</main></body></html>'''
        (output/dst).write_text(html)


def weight_figure(output, analysis):
    """A descriptive scientific figure; no confidence intervals from minibatches."""
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'coghp-report-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    lookup = {(r['method'],r['environment'].split('-')[0]):r for r in analysis['rows']}
    order = [(method,body) for body in ('pointmaze','antmaze','humanoidmaze') for method in ('hiql','coghp','ota')]
    high=[];low=[];lo=[];hi=[];labels=[]
    for method,body in order:
        r=lookup[(method,body)];values=[v['weight_mean'] for k,v in r['aggregate'].items() if k.startswith('high')]
        mean=statistics.mean(values);high.append(mean);lo.append(mean-min(values));hi.append(max(values)-mean)
        low.append(r['aggregate']['low']['weight_mean']);labels.append(method.upper()+'\n'+body.replace('maze','').title())
    fig,axes=plt.subplots(1,2,figsize=(13,4.6),gridspec_kw={'width_ratios':[1.6,1]})
    x=np.arange(len(order));ax=axes[0]
    ax.bar(x-.18,high,.34,label='High (mean across heads)',color='#326d9a',yerr=np.array([lo,hi]),capsize=3)
    ax.bar(x+.18,low,.34,label='Low',color='#d2943c')
    ax.set_xticks(x,labels,fontsize=8);ax.set_ylim(0,105);ax.set_ylabel('Mean training weight')
    ax.axhline(100,ls=':',color='#666666',lw=.8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.legend(fontsize=8,loc='upper left');ax.set_title('Original seed 0 models | held-out offline data',fontsize=11)
    ax=axes[1];r=lookup[('hiql','pointmaze')]
    for i,module in enumerate(('modules_high_actor','modules_low_actor')):
        g=r['gradients'][module]
        ax.scatter([i-.13,i-.05],g['unit_cosines'],color='#bf5e39',label='Unit weights' if i==0 else None,zorder=4)
        ax.scatter([i+.05,i+.13],g['normalized_cosines'],color='#326d9a',label='Mean-normalized weights' if i==0 else None,zorder=4)
    ax.axhline(1,ls=':',color='#666666',lw=.8);ax.axhline(0,color='#999999',lw=.6)
    ax.set_xticks([0,1],['High actor','Low actor']);ax.set_ylim(-1.05,1.08);ax.set_xlim(-.5,1.5)
    ax.set_ylabel('Cosine to the native actor gradient');ax.set_title('HIQL Point | two fixed minibatches',fontsize=11)
    ax.legend(fontsize=8,loc='lower left');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.03,.02,'Left whiskers: range across CoGHP high heads, not uncertainty. Right: loss gradients, not Adam parameter updates.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.06,1,1));(output/'figures').mkdir(exist_ok=True)
    fig.savefig(output/'figures/actor_weight_signals.png',dpi=160);plt.close(fig)


def interface_figure(output, analysis):
    """Separate observed task outcomes from read-only parameter-swap queries."""
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'coghp-report-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    rows=[r for r in analysis['rows'] if r['method']=='coghp']
    order={'pointmaze':0,'antmaze':1,'humanoidmaze':2}
    rows.sort(key=lambda r:order[r['environment'].split('-')[0]])
    if not rows:return
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.9));colors=['#326d9a','#b85d3e','#4e805c']
    for row,color in zip(rows,colors):
        body=row['environment'].split('-')[0].replace('maze','').title()
        scores={r['condition']:100*r['success'] for r in row['paired_observed_outcomes']}
        y=[scores[k] for k in ('original','value_only_25k','actor_adapted_50k')]
        axes[0].plot(range(3),y,'o-',label=body,color=color,lw=2)
        for x,value in enumerate(y):
            offset=-17 if x==2 and body=='Ant' else 8
            axes[0].annotate(f'{value:.0f}%',(x,value),xytext=(0,offset),textcoords='offset points',ha='center',fontsize=9,color=color)
    ax=axes[0];ax.set_xticks(range(3),['Original 1M','Value only\n25k updates','Then actor only\n25k more updates'])
    ax.set_ylim(0,105);ax.set_xlim(-.25,2.25);ax.set_ylabel('Task success (%)');ax.grid(axis='y',alpha=.2)
    ax.set_title('CoGHP | seed 0 | 50 paired episodes per condition',fontsize=11);ax.legend(fontsize=9,loc='upper right')
    labels=[r['environment'].split('-')[0].replace('maze','').title() for r in rows];x=np.arange(len(rows))
    series=[('midpoint_vs_original','Midpoint vs original','#b85d3e'),
            ('restore_goal_rep_vs_original','Restore original encoder vs original','#326d9a'),
            ('transplant_goal_rep_vs_midpoint','Insert midpoint encoder vs midpoint','#4e805c')]
    ax=axes[1]
    for i,(key,label,color) in enumerate(series):
        y=[r['action_comparisons'][key]['rmse'] for r in rows];pos=x+(i-1)*.22
        ax.bar(pos,y,.2,color=color,label=label);ax.scatter(pos,y,s=22,color=color,zorder=3)
        for at,value in zip(pos,y):ax.annotate(f'{value:.3g}',(at,value),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(x,labels);ax.set_ylabel('Action RMSE');ax.set_ylim(0,max(.45,max(r['action_comparisons']['midpoint_vs_original']['rmse'] for r in rows)*1.45))
    ax.set_title('Same 512 saved-state queries per model',fontsize=11);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.legend(fontsize=8,loc='upper right')
    fig.text(.03,.025,'Left: existing closed-loop episodes. Right: action queries only; no new task outcomes for swapped models. All actor weights unchanged at25k.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.06,1,1));(output/'figures').mkdir(exist_ok=True)
    fig.savefig(output/'figures/value_policy_interface.png',dpi=160);plt.close(fig)


def confirmed_coghp_ant_figure(output,snap):
    """Show a complete paired mechanism comparison without choosing checkpoints."""
    import numpy as np
    rows={(r['seed'],r['condition'],r['step']):r for r in snap['evaluations']
          if r['method']=='coghp' and r['environment']=='antmaze-giant-navigate-v0' and r['split']=='confirmation'}
    arms=('joint','actor_only','value_then_actor')
    keys=[(seed,'native',None) for seed in range(3)]+[(seed,arm,step) for seed in range(3) for arm in arms for step in (25000,50000)]
    if any(key not in rows for key in keys):return ''
    if any(rows[key]['episodes']!=200 for key in keys):raise ValueError('Unexpected confirmed curve cohort')
    for seed,arm,step in keys:
        if arm!='native':paired(snap,rows[(seed,arm,step)],'native',None)
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'coghp-report-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9.5,4.8));native=np.array([rows[(s,'native',None)]['success'] for s in range(3)])
    colors=['#b88230','#326d9a','#b85d3e'];labels=['Joint','Actor only (fixed critic / encoder)','Value first, then actor']
    means={};curves={}
    for arm,label,color in zip(arms,labels,colors):
        values=np.array([[native[s],rows[(s,arm,25000)]['success'],rows[(s,arm,50000)]['success']] for s in range(3)])*100
        for values_seed in values:ax.plot([0,25,50],values_seed,ls=':',color=color,lw=1,alpha=.35)
        curves[arm]=values;mean=values.mean(axis=0);means[arm]=mean;ax.plot([0,25,50],mean,'o-',color=color,lw=2.2,label=label)
        offset=-15 if arm=='joint' else 7
        ax.annotate(f'{mean[-1]:.1f}%',(50,mean[-1]),xytext=(5,offset),textcoords='offset points',fontsize=10,color=color)
    ax.scatter([0],[native.mean()*100],color='#333333',s=45,zorder=5)
    ax.annotate(f'{native.mean()*100:.1f}%',(0,native.mean()*100),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
    ax.annotate(f"{means['value_then_actor'][1]:.1f}%\nactor parameters unchanged",(25,means['value_then_actor'][1]),xytext=(0,-34),textcoords='offset points',ha='center',fontsize=9,color=colors[-1])
    ax.set_xticks([0,25,50],['Original 1M','+25k','+50k']);ax.set_xlim(-3,56);ax.set_ylim(0,105)
    ax.set_ylabel('Task success (%)');ax.set_xlabel('Additional minibatch updates (not equal compute)')
    ax.set_title('CoGHP | AntMaze giant | confirmation | 3 seeds x 200 paired episodes',fontsize=11)
    ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9,loc='upper left')
    fig.text(.04,.02,'Thin dotted lines: individual model seeds. Thick lines: means. Staged50k has25k critic +25k actor updates.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.055,1,1));(output/'figures').mkdir(exist_ok=True)
    fig.savefig(output/'figures/coghp_ant_confirmed_learning.png',dpi=160);plt.close(fig)
    frozen=[]
    for seed in range(3):
        train=next(r for r in snap['training'] if r['model']==f'coghp__antmaze-giant-navigate-v0__s{seed}' and r['arm']=='value_then_actor')
        check=next(c for c in train['freeze_checks'] if c['step']==25000)
        frozen.append(check['module_max_change']['modules_actor_mixer']==0 and check['frozen_moment_error']==0
                      and check['module_max_change']['modules_goal_rep']>0)
    if not all(frozen):raise ValueError('Confirmed curve does not support frozen-actor/shared-encoder interpretation')
    better_original=int((curves['actor_only'][:,2]>native*100).sum())
    better_joint=int((curves['actor_only'][:,2]>curves['joint'][:,2]).sum())
    original_successes=rescued_total=0
    for seed in range(3):
        reference=rows[(seed,'native',None)]
        original_successes+=sum(c['success'] for c in snap['cases'][reference['id']])
        rescued_total+=paired(snap,rows[(seed,'actor_only',50000)],'native',None)['rescued']
    union_successes=original_successes+rescued_total
    return f'''### CoGHP-Ant：完整三种子确认

![CoGHP-Ant的三种子确认过程](figures/coghp_ant_confirmed_learning.png)

每个点对应3个模型、共600个配对回合；细虚线是各模型，粗线是均值，不是置信区间。50k终点：actor-only为{means['actor_only'][2]:.1f}%，原始模型{native.mean()*100:.1f}%，joint为{means['joint'][2]:.1f}%，分阶段为{means['value_then_actor'][2]:.1f}%。actor-only优于原始模型的种子数为{better_original}/3，优于joint50k的种子数为{better_joint}/3。joint25k均值为{means['joint'][1]:.1f}%，也一并保留，不把中点与终点事后择优混成主要结果。

分阶段的25k价值更新中点为{means['value_then_actor'][1]:.1f}%；三个模型的actor参数与被冻结动量均未改变，共享编码器均发生更新。后续25k actor更新后为{means['value_then_actor'][2]:.1f}%；具有相同actor更新次数的actor-only25k均值为{means['actor_only'][1]:.1f}%。这支持同时研究已有评价的策略提取和表示适配；它没有把评分、表示、批次顺序等因素完全拆开。参数置换的直接动作检查另见seed0审计，不能把三种子曲线误写成三种子置换实验。

原策略与actor-only的已运行结果还存在互补：原策略成功{original_successes}次，加上actor-only新增救回的{rescued_total}次，事后并集为{union_successes}/600，即{100*union_successes/600:.1f}%。这里先知道两个完整分支的真实结局再选择，只是这两个策略的事后选择参考，不是可部署成绩，也没有用这些确认回合训练选择器。它为“如何评价实际执行方案”提供了可量化的改进空间。
'''


def build(output=DEFAULT_OUTPUT, finalize=False, baseline_root=None):
    output = Path(output)
    if (output/'package_state.json').exists() and read(output/'package_state.json').get('kind') == 'research_discussion_context':
        raise ValueError('This destination is the lightweight discussion package. Edit its Markdown and use tools/build_html.py; select a separate --output to rebuild the detailed audit dossier.')
    output.mkdir(parents=True, exist_ok=True)
    def result_root(config):
        configured = PROJECT/read(config)['run_root']
        if baseline_root is None:
            return configured
        return Path(baseline_root).resolve()/configured.relative_to(DEFAULT_BASELINE_ROOT)

    round4 = result_root(PROJECT/'configs/legacy/baseline_mechanisms/baseline_mechanism_study.json')
    r5 = result_root(PROJECT/'configs/legacy/baseline_mechanisms/baseline_actor_value_study.json')
    s4, s5 = snapshot(round4), snapshot(r5)
    isolation_config = PROJECT/'configs/legacy/baseline_mechanisms/baseline_weight_isolation.json'
    isolation_root = result_root(isolation_config) if isolation_config.exists() else None
    isolated = snapshot(isolation_root) if isolation_root is not None and (isolation_root/'launcher.json').exists() else None
    planner_config = PROJECT/'configs/legacy/baseline_mechanisms/planner_value_supervision.json'
    planner_root = result_root(planner_config) if planner_config.exists() else None
    planner_followup = snapshot(planner_root) if planner_root is not None and (planner_root/'launcher.json').exists() else None
    context = r5.parent.parent/'analysis_context'
    final_sources = {
        'conclusions.md': PROJECT/'docs/experiments/offline_gcrl_conclusions_20261117.md',
        'brief.md': PROJECT/'docs/experiments/offline_gcrl_brief_20261117.md',
    }
    if finalize:
        completion = read(context/'experimental_completion_audit.json')
        if not completion['experiment_checks_all_passed'] or any(
                row['status'] != 'passed' for row in completion['checks']):
            raise ValueError('Cannot finalize while experimental acceptance checks remain pending')
        for current in (s4, s5, isolated, planner_followup):
            if current is None or current['launcher']['status'] != 'completed' or any(
                    row['status'] != 'completed' for row in current['job_states']):
                raise ValueError('Cannot finalize with unfinished experiment jobs')
        if any(not p.is_file() for p in final_sources.values()):
            raise ValueError('Reviewed conclusions and presentation brief are required for finalization')
        if any('REVIEW_PENDING' in p.read_text() for p in final_sources.values()):
            raise ValueError('Final narrative still has an explicit pending-review marker')
    verification4 = read(round4/'analysis/verification.json')
    if s4['launcher']['status'] != 'completed' or not verification4['passed'] or verification4['noncompleted_jobs']:
        raise ValueError('Round4 evidence is not complete and verified')
    h4 = historical_reference(round4, s4); g4, g5 = groups(s4['evaluations']), groups(s5['evaluations'])
    comparisons5 = []
    for r in s5['evaluations']:
        if not r['trained']: continue
        comparisons5.append({**r, 'vs_original': paired(s5, r, 'native', None),
            'vs_joint': paired(s5, r, 'joint', r['step']),
            'vs_actor_only': paired(s5, r, 'actor_only', r['step']),
            'vs_actor_same_update_count': paired(s5, r, 'actor_only', r['step']//2)
                if r['condition']=='value_then_actor' and r['step']==50000 else None,
            'vs_joint_same_component_update_counts': paired(s5, r, 'joint', r['step']//2)
                if r['condition']=='value_then_actor' and r['step']==50000 else None})
    manifest = []
    def copy(src, rel, recorded_source=None):
        dst = output/rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dst)
        manifest.append({'file': rel, 'sha256': sha(dst), 'source': str(recorded_source or src), 'bytes': dst.stat().st_size})
    def copy_frozen(campaign, rel, destination):
        copy(snapshot_file(campaign, rel), destination, recorded_source=campaign/'source'/rel)
    if finalize:
        copy(final_sources['conclusions.md'], 'conclusions.md')
    # Prior package is kept intact, including its own checksums and offline HTML.
    prior = PROJECT/'docs/legacy/11-16'
    for src in sorted(prior.rglob('*')):
        if src.is_file() and '__pycache__' not in src.parts:
            copy(src, 'prior_rounds/'+src.relative_to(prior).as_posix())
    roots = [(round4,'round4'),(r5,'round5')]
    if isolated is not None: roots.append((isolation_root,'head_weight_isolation'))
    if planner_followup is not None: roots.append((planner_root,'planner_value_supervision'))
    for root, name in roots:
        for rel in ('config.json', 'campaign.json', 'source_manifest.json', 'promotion_decisions.json',
                    'analysis/verification.json', 'analysis/final_verification.json',
                    'analysis/input_data_verification.json','analysis/original_input_audit.json',
                    'reused_jobs_manifest.json', 'retry_lineage.json', 'compact_boundary_repair.json',
                    'analysis/transfer_bank_scope.json','control_reuse.json',
                    'preparation_checks/cpu_hiql_seed0/summary.json',
                    'preparation_checks/native_trace_equivalence.json','analysis/query_pairing.json'):
            if (root/rel).exists(): copy(root/rel, f'evidence/{name}/{rel}')
    for rel in ('impls/legacy/agents/baseline_actor_value.py', 'impls/legacy/utils/baseline_actor_value_training.py',
                'tests/legacy/test_baseline_actor_value.py'):
        copy_frozen(r5, rel, 'evidence/round5/code/'+rel)
    if isolated is not None:
        for rel in ('impls/legacy/utils/baseline_weight_isolation.py','tests/legacy/test_baseline_weight_isolation.py'):
            copy_frozen(isolation_root, rel, 'evidence/head_weight_isolation/code/'+rel)
    if planner_followup is not None:
        for rel in ('impls/legacy/networks/baseline_planner.py','impls/legacy/utils/planner_value_supervision.py',
                    'tests/legacy/test_planner_value_supervision.py'):
            copy_frozen(planner_root, rel, 'evidence/planner_value_supervision/code/'+rel)
        copy(planner_root/'planner_data/metadata.json', 'evidence/planner_value_supervision/query_metadata.json')
        for path in sorted((planner_root/'weights').glob('seed*.json')):
            copy(path, 'evidence/planner_value_supervision/weights/'+path.name)
    for root, name in ((isolation_root, 'head_weight_isolation'), (planner_root, 'planner_value_supervision')):
        if root is None or not (root/'jobs.json').exists():
            continue
        for job in read(root/'jobs.json'):
            if job['kind'] != 'preflight':
                continue
            for rel in ('summary.json', 'protocol.json'):
                path = root/'jobs'/job['id']/rel
                if path.exists():
                    copy(path, f'evidence/{name}/preflights/{job["id"]}/{rel}')
    for name in ('baseline_mechanism_study_20261116.md', 'baseline_method_directions_20261116.md',
                 'baseline_actor_value_study_20261116.md', 'offline_gcrl_research_goal_20261117.md',
                 'baseline_weight_isolation_20261117.md', 'offline_gcrl_related_work_20261117.md',
                 'planner_value_supervision_20261117.md','research_goal_completion_checklist_20261117.md',
                 'baseline_interface_audit_20261117.md'):
        copy(PROJECT/'docs/experiments'/name, 'protocols/'+name)
    copy(PROJECT/'impls/legacy/evaluation/research_package.py', 'tools/verify_package.py')
    context = r5.parent.parent/'analysis_context'
    legacy=context/'legacy_hrm_interface_review'
    if (legacy/'review.json').exists():
        copy(legacy/'review.json', 'evidence/legacy_hrm_framework/review.json')
        for entry in read(legacy/'review.json')['files']:
            rel = entry['file']
            recorded = legacy/rel
            source = PROJECT/'vendor/diagnostics/history/legacy_hrm_interface_review'/rel if rel.endswith('.py') else recorded
            if sha(source) != entry['sha256']:
                raise ValueError(f'Historical HRM review evidence changed: {rel}')
            copy(source, 'evidence/legacy_hrm_framework/'+rel, recorded_source=recorded)
    for name in ('round4','round5','head_weight_isolation','planner_value_supervision'):
        boundary=context/(name+'_boundary_replay')
        if not (boundary/'summary.json').exists():continue
        if not read(boundary/'summary.json')['passed']:raise ValueError('Goal-boundary replay failed: '+name)
        for rel in ('protocol.json','source_manifest.json','summary.json'):
            copy(boundary/rel,f'evidence/{name}/boundary_replay/{rel}')
        for path in sorted((boundary/'cases').glob('*.json')):
            copy(path,f'evidence/{name}/boundary_replay/cases/'+path.name)
        for rel in read(boundary/'source_manifest.json'):
            copy_frozen(boundary, rel, f'evidence/{name}/boundary_replay/source/'+rel)
    interface_root=context/'value_interface_audit';interface_section=''
    if (interface_root/'summary.json').exists():
        interface=read(interface_root/'summary.json');interface_rows=[]
        for rel in ('protocol.json','source_manifest.json','summary.json'):
            copy(interface_root/rel,'evidence/value_interface_audit/'+rel)
        for rel in read(interface_root/'source_manifest.json'):
            copy_frozen(interface_root, rel, 'evidence/value_interface_audit/source/'+rel)
        for row in interface['rows']:
            for rel in ('summary.json','queries.json'):
                copy(interface_root/'jobs'/row['model']/rel,'evidence/value_interface_audit/models/'+row['model']+'/'+rel)
            rates={x['condition']:x['success'] for x in row['paired_observed_outcomes']};actions=row['action_comparisons']
            delta=actions['midpoint_vs_original'];restored=actions['restore_goal_rep_vs_original']
            interface_rows.append([row['environment'].split('-')[0]+'/'+row['method'].upper(),
                pct(rates['original']),pct(rates['value_only_25k']),pct(rates['actor_adapted_50k']),
                f"{delta['queries']-delta['bitwise_equal_rows']}/{delta['queries']}",f"{restored['max_abs']:.3g}"])
        teacher=next(r for r in read(r5/'inventory.json')['selected'] if r['method']=='coghp')
        original_source=local_teacher_source(teacher)
        for rel in ('impls/agents/coghp.py','impls/legacy/utils/coghp_network.py','impls/agents/hiql.py','impls/agents/ota.py'):
            copy(original_source/rel,'evidence/value_interface_audit/original_code/'+rel, recorded_source=Path(teacher['source'])/rel)
        interface_figure(output,interface)
        interface_remaining_note='剩余模型等待原训练检查点齐备。' if interface['remaining_models'] else ''
        interface_section=f'''### 只读补充：actor权重固定，策略输入仍可能改变

已完成{interface['completed_models']}/9个原seed0模型的[参数置换审计](protocols/baseline_interface_audit_20261117.md)。{interface_remaining_note}每个模型仅使用已有轨迹进行512次状态查询，物理状态可以重复，没有增加训练或新环境回合。原始模型与25k模型均先逐位重现了各自抽取的已保存动作，actor参数最大改变量均为0。

![价值更新与策略输入接口](figures/value_policy_interface.png)

左图只画已有CoGHP配对闭环回合；右图只比较同一批保存状态上的动作。零误差表示该组查询逐位恢复相应参考动作，不能读成已经测得置换模型的新任务成功率。不同身体的动作维度不同，RMSE不用于比较哪种身体更难。

| 环境 / 方法 | 原始成功率 | 25k只学价值 | 50k再学actor后 | 25k动作变化的查询数 | 仅恢复原编码器后的动作最大误差 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join('| '+' | '.join(map(str,row))+' |' for row in interface_rows)+'''

**冻结actor权重并不一定冻结完整策略函数。** 本批CoGHP使用共享目标编码器，把当前状态和最终目标转换成mixer的输入；它会随价值损失更新。CoGHP-Ant从74%降到10%的中点，actor权重未变，但共享编码器已改变。在512个固定查询上，只换回原编码器便逐位恢复原动作；只把新编码器换入原模型，也逐位复现中点动作。已完成的HIQL/OTA样本在该阶段保持原动作。

CoGHP-Point中点成功率仍为66%，但512个查询的动作都发生变化，成功回合也有1个救回、1个损害。这说明总成功率相同不能证明策略函数没有改变。表中成功率来自已有配对闭环回合；参数置换只验证固定查询上的动作，不把它宣称为新的置换策略闭环成绩。

这项证据明确了分阶段训练的含义：在CoGHP上，前半段同时改变价值评分与策略输入；后半段的actor还需适应这个输入。后续方法应区分两种作用，而不能把该条件的好坏全部归因于value是否学得更准确。此处识别的是这项干预的接口效应，原算法所有失败的根因仍需结合确认结果判断。

HIQL/OTA中点动作不变，也不表示后续训练的编码标签不变。它们的高层拟合编码后的数据子目标，低层训练输入也使用goal_rep。因此需要把推理输入变化、训练标签变化和价值权重变化分别理解；当前审计直接检验的是第一项。
'''
    if (context/'experimental_completion_audit.json').exists():
        copy(context/'experimental_completion_audit.json','evidence/completion/experimental_completion_audit.json')
        copy(PROJECT/'impls/legacy/experiments/baseline_completion_audit.py','evidence/completion/code/baseline_completion_audit.py')
        if (context/'completion_audit_fault_checks.json').exists():
            copy(context/'completion_audit_fault_checks.json','evidence/completion/completion_audit_fault_checks.json')
    integrity_rows=[]
    for path in sorted(context.glob('*_trace_verification.json')):
        certificate=read(path)
        if not certificate['passed']:raise ValueError('Record audit failed: '+str(path))
        copy(path,'evidence/record_audits/'+path.name)
        label='/'.join(certificate.get('selected_environments') or ['全部'])
        if certificate.get('selected_evaluation_split'):label+='/'+certificate['selected_evaluation_split']
        integrity_rows.append([label,
            '全量已保存记录',certificate['physical_episodes_verified'],certificate['environment_steps_verified'],
            f"{certificate['experimental_checkpoints_verified']}个实验检查点；未完成任务{len(certificate['noncompleted_jobs'])}项"])
    for replay in sorted((context/'replay_audits').glob('*')):
        if not (replay/'summary.json').exists():continue
        certificate=read(replay/'summary.json')
        if not certificate['passed']:raise ValueError('Replay audit failed: '+str(replay))
        protocol=read(replay/'protocol.json'); rows=[]
        for rel in ('protocol.json','source_manifest.json','summary.json','coverage_verification.json'):
            if (replay/rel).exists():copy(replay/rel,f'evidence/replay_audits/{replay.name}/{rel}')
        for model in protocol['groups']:
            path=replay/'jobs'/model/'summary.json';rows.extend(read(path)['rows'])
            copy(path,f'evidence/replay_audits/{replay.name}/models/{model}.json')
        for rel in sorted(read(replay/'source_manifest.json')):
            if rel.endswith('.py'):
                copy_frozen(replay, rel, f'evidence/replay_audits/{replay.name}/code/'+rel)
        integrity_rows.append([protocol['environment']+'/'+protocol['split'],'抽样动作重算＋模拟器重放',
            certificate['cases'],certificate['steps'],
            f"{protocol['conditions']}个条件；动作逐位相同{sum(r['actions_bitwise_equal'] for r in rows)}回合，观测逐位相同{sum(r['simulator_observations_bitwise_equal'] for r in rows)}回合"])
    if integrity_rows:
        copy(PROJECT/'impls/legacy/evaluation/baseline_verify.py','evidence/record_audits/code/baseline_verify.py')
    integrity_section='''### 记录核验与独立重放

全量记录检查核对成功半径、环境预算、配对初态/目标/随机种子、数组边界和检查点哈希。独立重放按每个原始或50k条件的首个成功、首个失败回合选取样本，从对应模型重算动作，并从环境reset/step重放观测。两项覆盖范围分别列出；抽样用于查记录链条，不能估计成功率，也不替代尚未完成环境的核验。

'''+table(['环境 / 阶段','核验方式','回合数','环境步数','检查范围'],integrity_rows) if integrity_rows else ''
    final_audit_rows = []
    for root, name in roots:
        path = root/'analysis/final_verification.json'
        if not path.exists():
            continue
        result = read(path); count = result['float32_goal_boundary_cases']
        proof = context/(name+'_boundary_replay')/'summary.json'
        boundary_status = ('0' if not count else f'{count}（已逐动作重放）' if
                           proof.exists() and read(proof)['passed'] else f'{count}（待精度重放）')
        final_audit_rows.append([name, result['jobs_in_scope'], result['physical_episodes_verified'],
                                 result['environment_steps_verified'], result['experimental_checkpoints_verified'], boundary_status])
    if final_audit_rows:
        integrity_section += ('\n\n#### 各研究的最终完整记录核验\n\n' +
            table(['研究','全部任务','记录回合','环境步','实验检查点','成功半径精度边界'],final_audit_rows) +
            '\n\n上表是保存记录的覆盖范围，包含协议允许的对照复用，不相加宣称新增独立回合。'
            '成功半径附近的精度边界使用原模拟器重放保存动作，核对实际判定与结束步数；它与前面的抽样策略动作重算是两项不同检查。\n')
    weights_root = r5.parent.parent/'analysis_context/actor_weight_audit'
    weight_section = ''
    if (weights_root/'verification.json').exists() and read(weights_root/'verification.json')['passed']:
        wa = read(weights_root/'analysis.json')
        for rel in ('protocol.json','source_manifest.json','analysis.json','verification.json'):
            copy(weights_root/rel,'evidence/actor_weight_audit/'+rel)
        for row in wa['rows']:
            copy(weights_root/'jobs'/row['job']/'summary.json','evidence/actor_weight_audit/models/'+row['job']+'.json')
        for rel in ('impls/legacy/agents/baseline_actor_weights.py','impls/legacy/evaluation/baseline_weight_audit.py'):
            copy_frozen(weights_root, rel, 'evidence/actor_weight_audit/code/'+rel)
        weight_figure(output,wa)
        weight_section = '''### 只读补充：优势权重改变了什么

在HIQL、OTA、CoGHP的三类环境原始seed0模型上，完成9模型、110,592次验证样本抽样的分析。原损失拆分后的actor梯度最大误差为0，模型参数未改变。这些是数据抽样次数，不是独立模型种子数。

![原模型的权重与梯度诊断](figures/actor_weight_signals.png)

左图的数值是训练权重，不是任务成功率；CoGHP高层有多个预测头，误差线表示这些头的范围。不同模型的目标跨度不同，例如本批CoGHP-Point的三个高层标签跨度中位数为150、100、50个数据步，HIQL-Point为25步。

右图比较两个固定验证批次。对HIQL-Point高层，把权重全设为1后，梯度与原梯度的余弦分别约0.09、−0.19；低层约0.29、0.40。均值归一化仍保留各自的原梯度方向。余弦1表示同向、0表示垂直、−1表示反向。这里比较的是损失梯度；Adam的实际更新还受历史动量影响。

冻结评价器时，每个预测头可写成以下分解，其中g_i是样本i对actor参数的损失梯度，w_i是优势权重：

```text
原加权梯度 = 平均权重 × 普通BC梯度 + 权重与样本梯度的协方差项
```

同均值的均匀权重保留第一项，去掉样本间区分；均值归一化则保留相对权重、改变尺度。它们匹配的是权重均值，不保证梯度范数相同。CoGHP共享mixer还会受到高低层相对系数变化影响。

这些结果支持“去权重不只是把损失整体缩小”，尚不能把0成功的原因归到某一层。因此已登记[高低层隔离对照](protocols/baseline_weight_isolation_20261117.md)，其训练结果需单独等待与核验。
'''
    write(output/'evidence/round4/snapshot.json', s4)
    write(output/'evidence/round4/original_reference.json', h4)
    write(output/'evidence/round5/snapshot.json', s5)
    write(output/'evidence/round5/paired_comparisons.json', comparisons5)
    grouped = {'round4':g4,'round5':g5}
    isolation_section = ''
    if isolated is not None:
        write(output/'evidence/head_weight_isolation/snapshot.json',isolated)
        grouped['head_weight_isolation']=groups(isolated['evaluations'])
        isolated_pairs=[];isolated_rows=[]
        for r in isolated['evaluations']:
            if not r['trained']:continue
            weighted='high_actor_only' if r['condition'].startswith('high') else 'low_actor_only'
            original=paired(isolated,r,'native',None)
            control=paired(isolated,r,weighted,r['step']) if r['condition'].endswith('_unit') else None
            isolated_pairs.append({**r,'vs_original':original,'vs_weighted':control})
            if r['step']==50000:
                isolated_rows.append([r['condition'],r['seed'],pct(original['success'] if original else None),
                    pct(control['success'] if control else None),pct(r['success'])])
        write(output/'evidence/head_weight_isolation/paired_comparisons.json',isolated_pairs)
        isolation_figure = supplementary_figure(output, isolated, 'head_weight_isolation')
        isolation_section=f'''### 已登记的高低层隔离对照

当前状态：`{isolated['launcher']['status']}`。固定4条件×3seed，最多600k更新；完整矩阵含3项GPU预检、12个训练条件、27项评估。主队列有GPU1优先权。已有完全匹配的对照按哈希与协议核验后复用，复用模型不当作新的独立重复。

CPU真实模型检查已验证四条件只改变指定actor，冻结模块和动量不变，非加权损失等于该层BC。正式实验仍以GPU预检和闭环结果为准。

{isolation_figure}

{table(['条件','模型seed','原始1M','同层加权','当前条件'],isolated_rows) if isolated_rows else '尚无完成的补充训练检查点评估；等待不计零成功。'}
'''
    planner_section=''
    if planner_followup is not None:
        write(output/'evidence/planner_value_supervision/snapshot.json',planner_followup)
        grouped['planner_value_supervision']=groups(planner_followup['evaluations'])
        planner_pairs=[];planner_rows=[]
        for r in planner_followup['evaluations']:
            if r['condition']=='native':continue
            orig=paired(planner_followup,r,'native',None)
            base=r['condition'][:-4] if r['condition'].endswith('_awr') else r['condition']
            ctrl=paired(planner_followup,r,base,None) if r['condition'].endswith('_awr') else None
            planner_pairs.append({**r,'vs_original':orig,'vs_unweighted':ctrl})
            planner_rows.append([r['condition'],r['seed'],pct(orig['success'] if orig else None),
                pct(ctrl['success'] if ctrl else None),pct(r['success'])])
        write(output/'evidence/planner_value_supervision/paired_comparisons.json',planner_pairs)
        planner_figure = supplementary_figure(output, planner_followup, 'planner_value_supervision')
        planner_section=f'''### 已登记的预测器value监督对照

第4轮的四种预测器均使用普通监督，未用value加权。其轨迹标签分支的失败，不能单独证明轨迹目标在RL加权后仍无用。因此登记[第二项配对检验](protocols/planner_value_supervision_20261117.md)：复用原查询、标签、初始化／抽样配方、网络和执行器，只新增同一冻结CoGHP value的优势权重。

当前状态：`{planner_followup['launcher']['status']}`。12个旧预测网络已核验复用，最多新增12个网络×30k更新，共360k；等待前两条队列完成后使用GPU1。权重用训练查询的全局均值归一化，分类与回归共享量化前目标的权重。

评估固定为新的回合50..89，旧、新预测器及原始执行器全部重跑，共5400回合。它们仍属于原地图与原任务。15个旧原始策略回合的完整动作、观测已精确复现，用于确认新评估配置没有改变策略行为。

{planner_figure}

{table(['预测器条件','模型seed','原始执行器','同标签／输出的非加权','当前条件'],planner_rows) if planner_rows else '尚无本补充的新评估结果。复用的网络不代表已有这些新回合的成绩。'}
'''
    write(output/'evidence/grouped_results.json',grouped)
    write(output/'evidence/source_manifest.json', {'created_at': stamp(), 'copied': manifest,
        'scope': 'Absolute source paths record provenance only. Reading and auditing exported case tables needs no original filesystem.'})
    selected = [g for g in g4 if g['split']=='confirmation' and g['condition'] in ('route_regression', 'route_classification')]
    route_rows = []
    for g in selected:
        original = [paired(s4, r, 'native', None)['success'] for r in s4['evaluations'] if r['id'] in g['jobs']]
        route_rows.append([g['method'].upper(), '路线回归' if g['condition']=='route_regression' else '路线分类',
                           pct(statistics.mean(original)), pct(g['mean_success']), f"{g['n_seeds']} / {g['episodes']}"])
    transfer_rows=[]
    for g in g4:
        if g['split']!='transfer' or g['condition'] not in ('route_regression','route_classification'):continue
        original=[paired(s4,r,'native',None)['success'] for r in s4['evaluations'] if r['id'] in g['jobs']]
        transfer_rows.append([g['method'].upper(),'路线回归' if g['condition']=='route_regression' else '路线分类',
            pct(statistics.mean(original)),pct(g['mean_success']),g['episodes']])
    hist = defaultdict(list)
    for r in h4['rows']:
        if r['step']==50000: hist[(r['environment'], r['method'], r['condition'])].append(r)
    repair_rows = []
    for (env, method, arm), rows in sorted(hist.items()):
        if arm=='continuation': continue
        control = hist[(env, method, 'continuation')]
        repair_rows.append([env.split('-')[0]+'/'+method.upper(), arm,
            pct(statistics.mean(r['original_success'] for r in rows)),
            pct(statistics.mean(r['success'] for r in control)), pct(statistics.mean(r['success'] for r in rows))])
    current_rows = []
    for r in comparisons5:
        if r['step'] != 50000: continue
        current_rows.append([r['environment'].split('-')[0]+'/'+r['method'].upper(), r['condition'],
            r['split']+f" / seed{r['seed']}", pct(r['vs_original']['success'] if r['vs_original'] else None),
            pct(r['vs_joint']['success'] if r['vs_joint'] else None), pct(r['success'])])
    pilot_rows,confirmation_rows=cohort_tables(s5,comparisons5)
    finished_pilot=[row for row in pilot_rows if row[-1]!='尚未齐全']
    qualified_pilot=[row for row in finished_pilot if row[-1]=='达到初筛阈值']
    pilot_note=(f"已有{len(finished_pilot)}组方法／环境完成初筛，其中{len(qualified_pilot)}组出现同时超过原始模型和同预算joint至少10个百分点的改动。"
        "这是固定50k终点、单个训练seed的筛选结果；没有达到阈值不等于没有任何收益，也不能替代后续三seed确认。")
    promotion_rows=[]
    if (r5/'promotion_decisions.json').exists():
        inventory={r['id']:r for r in read(r5/'inventory.json')['selected']}
        for decision in read(r5/'promotion_decisions.json')['decisions']:
            if not decision['selected']:continue
            _,arm,pilot_score=decision['selected'][0];model=inventory[decision['model']]
            rows=[r for r in comparisons5 if r['method']==model['method'] and r['environment']==model['env']
                  and r['condition']==arm and r['split']=='confirmation' and r['step']==50000]
            ready=len(rows)==3 and all(r['vs_original'] is not None and r['vs_joint'] is not None for r in rows)
            if ready:
                observed=statistics.mean(r['success'] for r in rows)
                original=statistics.mean(r['vs_original']['success'] for r in rows)
                joint=statistics.mean(r['vs_joint']['success'] for r in rows)
                confirmation=' / '.join(pct(x) for x in (original,joint,observed))
                gain=f'{100*(observed-joint):+.1f} pp';agreement=f"{sum(r['success']>r['vs_joint']['success'] for r in rows)}/3"
            else:confirmation=gain=agreement='待3个种子及对照齐备'
            promotion_rows.append([model['env'].split('-')[0]+'/'+model['method'].upper(),arm,
                ' / '.join(pct(x) for x in (decision['original'],decision['joint'],pilot_score)),
                f'{len(rows)}/3',confirmation,gain,agreement])
    promotion_section=('''### 初筛入选项是否在确认中保留收益

两组三项成绩都按“原始模型／普通续训／当前改动”排列。确认结果只在三个模型及对照齐备后填写，不把部分种子的平均值当作最终结论。表中是对已登记入选项的跟踪，没有新增确认筛选规则，也没有重新选择检查点。

'''+table(['环境 / 方法','改动','初筛三项成绩','确认模型','确认三项成绩','确认对续训增益','优于续训的种子数'],promotion_rows)) if promotion_rows else ''
    confirmed_curve_section=confirmed_coghp_ant_figure(output,s5)
    (output/'results.md').write_text('# 第5轮逐条件、逐种子明细\n\n更新：'+stamp()+'。此页保留所有已完成50k检查点结果。初筛与确认不能混合平均；缺少的对照不计0。\n\n'+
        table(['环境 / 方法','条件','阶段 / 模型','原始1M','同预算joint','当前条件'],current_rows)+'\n')
    staged_rows=[]
    for r in comparisons5:
        if r['condition']!='value_then_actor' or r['step']!=50000:continue
        refs=[r[k] for k in ('vs_original','vs_joint_same_component_update_counts','vs_joint','vs_actor_same_update_count','vs_actor_only')]
        staged_rows.append([r['environment'].split('-')[0]+'/'+r['method'].upper(),r['split']+f" / seed{r['seed']}",
            *[pct(ref['success'] if ref else None) for ref in refs],pct(r['success'])])
    with (output/'results.md').open('a') as stream:
        stream.write('\n## 分阶段训练的更新次数对照\n\n'
            '这是使用既有25k/50k检查点的解释性比较，晋级仍按预先固定的50k终点。分阶段50k先更新critic25k、再更新actor25k；joint25k同时对两者各更新25k，joint50k则各更新50k。actor-only两组始终固定critic。模块更新次数相同时，批次和先后顺序仍不同；共享编码器所接收的梯度也依方法而异。不能把它们视为只改变一个因素的纯因果对照。\n\n'+
            table(['环境 / 方法','阶段 / 模型','原始','joint25k','joint50k','actor-only25k','actor-only50k','分阶段50k'],staged_rows)+'\n')
    complete5 = s5['launcher']['status'] in ('completed', 'completed_with_failures')
    supplements_done=all(s is not None and s['launcher']['status']=='completed' for s in (isolated,planner_followup))
    stage = ('实验队列均已结束；整体研究仍待最终审核' if supplements_done else
             '第5轮主队列已结束；补充实验与整体验收尚未完成') if complete5 else '第5轮仍在运行，本文为持续更新的证据稿'
    if finalize:
        stage = '第5轮主实验、两项有界补充与独立核验均已完成'
    text = f'''# 从局部能力到长程决策：Offline GCRL 第1–5轮研究进展

更新时间：{stamp()}。**{stage}。Goal尚未完成。**

可用浏览器打开[离线阅读版](index.html)。本文件夹自带阅读所需表格、证据和前三轮完整报告；复制到另一台主机后不需要原训练目录。模型权重和原始轨迹数据未打包。术语见[解释页](glossary.md)，证据口径见[证据说明](evidence/README.md)。

## 1. 研究要回答什么

我们希望从普通离线经验中学习稳定的长程目标行为，并明确HRM适合处理哪一种困难。一个有用的研究链条需要同时说明：原方法在哪里失败，哪种干预能可靠改善它，拟议方法为何能够做到，以及额外计算如何转化为实际任务收益。

目前证据支持的基础是：一些已有策略具有可被路线指令或持续策略组合释放的能力。第4轮进一步说明路线信息可以被一个预测网络学到。第5轮正在检验，原RL内部的价值学习与策略提取为何没有取得同样效果。

这些轮次尚不能证明HRM本身有效。HRM的后续输入、输出、监督和推理评价标准，需要由具体瓶颈决定；最终方法方向将在第5轮确认后定稿。

## 2. 前三轮建立了哪些事实

前三轮冻结已有网络，覆盖8种方法、60个不同giant检查点；50,150次完整任务格式执行复用了模型与任务，独立模型seed仍通常只有3个。完整过程、14张图和负结果均保存在[前三轮报告](prior_rounds/index.html)。

| 现象 | 已核验的代表证据 | 可以支持什么 |
|---|---|---|
| 局部能力与原完整任务成绩分离 | Point的GCIQL、GCIVL加训练数据图后，预留回合成功率分别从0%到74.5%、77.3% | 数据组织与目标接口值得研究；新增了数据记忆和搜索资源 |
| 持续组合能产生单一固定策略没有的成功 | CoGHP三策略每100步轮换，最好固定组件73%到99%，11/200回合所有固定组件失败而组合成功 | 执行过程中的行为组织有潜力；这不是单模型分数 |
| 当前评分不保证选出好行为 | CRL局部／全局最大Q并未稳定改善，部分条件明显退步 | 增加搜索量前，需要验证评价对象和排序可靠性 |
| 离线训练指标与闭环能力可分离 | CRL Point-medium历史上100k为69.2%、1M为30.7%，验证指标略改善 | 训练过程与模型选择本身值得分析 |

不同干预获得的信息、推理预算和测试集合不同，这些数值不能合成一张新算法排行榜。数据图的收益也不能全部解释为跨轨迹拼接：此前位置对中84.7%已有单条训练轨迹的有序覆盖。

### 把几轮证据连成一个研究问题

下面把“数据里有什么”“网络会做什么”“训练信号能教会什么”分开。它们是长程决策的不同环节，不能用同一个成功率代替。

| 需要完成的环节 | 当前最直接的证据 | 下一步需要解释什么 |
|---|---|---|
| 从离线记录组织可行连接 | 第3轮训练数据图提供有效路线；许多起终点已有单条有序记录覆盖 | 怎样把连接信息学进模型，降低测试时对整张图检索的依赖 |
| 调用已学到的局部行为 | 同一GCIQL/GCIVL网络接收路线局部目标后，在Point确认集上完成大量原先失败的任务 | 目标的跨度、内容与当前执行器应如何配合；身体更复杂时能否保持 |
| 将路线信息变成可执行的预测 | 第4轮普通预测网络获得较强的Point确认成绩，详见下节 | 收益中有多少来自更好的监督，原value能提供多少同类信息 |
| 由原RL监督提取长程策略 | 第5轮及两项补充分别改变训练配合与优势权重 | 单纯改变更新方式、权重或传播尺度，能否可靠改善闭环结果 |
| 让增加推理计算产生收益 | 当前已证明部分持续策略组合有效；尚未在这些诊断中验证HRM | HRM能否在同信息、同资源下修正更多失败，而不只是生成更多候选 |

因此，当前有证据支撑的研究入口是：**将离线记录中可利用的连接与局部行为，转化为原策略能够稳定执行的长程决策。** 路线监督给出了一个可实现的参照，第5轮则检验原RL监督与这个参照之间的差距。梯度或损失探针用于解释差距；真正的方法收益仍以闭环任务和独立确认结果判定。

## 3. 第4轮：路线监督怎样进入网络

第4轮903个任务全部完成，68,450个评估回合、62,409,962个环境步通过独立检查。原81个检查点未改变。该轮新增了训练实验，范围扩大为9种baseline，包括GCBC。

本次完整复核还对5个接近成功半径的float32坐标边界回合逐动作重放，实际成功标记、结束步数和保存观测均一致，无需改动结果。它们是精度核验，不是新增性能评测；证据见`evidence/round4/boundary_replay`。

路线回归／分类都新增了一个子目标预测网络。输入当前状态与最终目标，输出近期目标，再把它交给原完整策略执行。CoGHP原有high actor仍在这个完整策略里面。训练数据图用原训练记录构造，路线标签选择图上约4m前方的状态；测试时预测网络不再搜索整张图。

回归直接预测二维坐标；分类预测数据节点编号，再查表还原状态。分类头的参数量更大，不能把两者的差异单纯归因于连续／离散表达。两类标签都与“同一轨迹未来25步”标签对照过；完整三seed初筛中后者几乎不能改善任务。额外的图结构、标签计算与预测网络都是增强系统的资源。

这里同时改变了路线内容与目标跨度：未来25个数据步和沿图约4m不是严格匹配的执行距离。因此其差异还不能单独归因于最短路线结构。外层预测器在每个环境步重新给出目标，并调用原完整策略；它与下一阶段拟研究的固定C步执行协议也要分开。

下面是通过初筛后，在每任务预留回合10..49上的确认结果；每行3个模型、600回合。仍在原PointMaze地图，条件经过筛选，未晋级项没有被填成0。

这里的轨迹／路线回归和分类都是普通监督网络，未使用value加权。下文另行登记配对补充，不把普通监督分支的失败当作所有轨迹监督都无效的证明。

{table(['方法','新增子目标网络','原始策略','增强后','模型seed / 回合'], route_rows)}

这说明较强路线监督确实能转化为可用的网络指令。它没有证明同样信息已被原价值函数掌握，也没有给出HRM相对普通网络的优势。

### 同一地图上的新起终点组合

另有100组验证状态起终点，每个模型运行一遍；3seed合计300回合。它们不是新地图。短距离组合使原策略分数也明显变高，因此须在这组相同回合上重新比较。

{table(['方法','新增网络','原始策略','增强后','回合'],transfer_rows)}

100个精确状态对覆盖81个不同cell对；最长距离档的20个状态对只覆盖2个cell对。因此不能把300次执行解释为300种独立拓扑路线。这个结果支持同地图起终点组合变化下仍有收益，不证明跨地图或跨身体迁移。

## 4. 第4轮训练修复：同时看原始模型与普通续训

原始1M分数取自同一任务、同一回合、同一环境seed的历史逐回合记录；有新原始策略复现的地方还核对了成功与长度。旧CSV没有初始状态向量和actor key，其复现依据与限制在[原始对照证据](evidence/round4/original_reference.json)中单列。

下表均为3seed、追加50k更新后的确认均值。`actor_short`改变actor目标抽样，使近期目标更常见；`value_uniform`把价值目标的未来抽样改成均匀；`goal_region_reward`按实际XY目标区域定义训练成功；`goal_invariance`只改变任务等价目标描述中的非XY分量。

{table(['环境 / 方法','改动','原始1M','普通续训','改动后'], repair_rows)}

两个结论需要同时保留：部分改动超过了原始模型；部分改动主要缓解了普通续训的退步。例如CoGHP-Point短目标采样高于普通续训，却低于原始1M。HIQL-Ant目标区域奖励为72.5%，相对普通续训增加5.3个百分点，相对原始1M增加3.5个百分点。

初筛也存在未复现的收益：CoGHP-Ant目标描述增强在seed0初筛提高，但3seed确认均值没有改善。后续方法选择应以确认结果及逐回合得失为依据。

## 5. 第5轮：原RL的value与actor到底缺什么

这轮使用原网络和原离线数据，不加入路线教师、专家筛选或在线训练数据。所有训练仅使用物理GPU1，闭环评估在CPU。三类任务为PointMaze、AntMaze、HumanoidMaze giant；预算分别为1000、1000、4000环境步，目标容差分别为1m、0.5m、0.5m。

| 条件 | 真实改动 | 要分辨的问题 |
|---|---|---|
| joint | 原损失联合续训50k | 普通续训自身是否稳定 |
| actor_only | 固定价值、目标网络与共享表示，只训练actor | 现有评价是否能支持更好的策略提取 |
| value_then_actor | 25k按价值损失更新（含共享目标编码器），再25k固定价值和编码器学actor | 分阶段配合是否有效；同时比较25k actor-only控制 |
| joint_fixed_rep | 固定共享子目标表示，其余按原损失学习 | 高低层接口的表示变化是否妨碍配合 |
| high_actor_only | HIQL/OTA只更新独立高层actor | 高层策略提取是否是可改进环节 |
| actor_unweighted | 优势权重设为1，价值仍固定 | 原价值给样本的相对权重是否有用 |
| actor_bc_tenth / tenfold | 固定价值，模仿项系数变成0.1倍／10倍 | Q引导与模仿原动作的相对力量 |
| joint_td5 / td25 | 一半原一步价值损失，一半真实轨迹5／25步回报损失 | 更快传播价值与行为轨迹偏差之间的取舍 |

多步目标中的后续动作来自原行为轨迹，因此仍可能包含绕路。它不是最优路线回报。轨迹记录边界只缩短片段，不把下一条轨迹拼进来；奖励保持原索引定义。n=1必须还原原一步目标。

本轮“同预算续训”具体指相同50k更新次数和配对采样流，并不表示计算量或运行时间相同。混合多步损失有额外价值网络计算；证据快照保留各条件记录的训练耗时。它们在并行队列中运行，耗时也受同时运行任务影响，不能直接当作严格的独占设备速度比较。

actor-only连同目标网络和共享表示一起固定，并恢复被冻结参数的Adam动量，避免“梯度为0但历史动量仍推动参数”的假冻结。分阶段训练仍有更新次数与批次顺序的区别；去掉优势权重也改变了梯度规模。这些是解释结果时必须保留的替代解释。

[结果明细](results.md)另列分阶段50k与joint25k、actor-only25k的配对比较，帮助区分相同总批次数与相同模块更新次数。该解释性比较使用已有检查点，不改变预定50k晋级规则，也不在25k/50k之间事后挑选主要成绩。

## 6. 第5轮当前证据快照

采集区间：{s5['snapshot_started_at']} 至 {s5['snapshot_finished_at']}。当前运行器状态：`{s5['launcher']['status']}`。完成训练条件：{len(s5['training'])}；保存评估回合：{sum(r['episodes'] for r in s5['evaluations'])}。这些是执行数量，不是独立模型种子数；复用的健康任务也计入完成数量。

下面只比较预先指定的50k终点，不从25k和50k中事后挑较好检查点。完整逐条件、逐种子结果保留在[结果明细](results.md)。空白对照用“—”表示尚未完成，不计零分。

**确认阶段。** 仅在相同训练seed的原始模型／joint对照齐备时填写对应均值；模型数未到3时仍是部分结果。

{table(['环境 / 方法','条件','模型数','原始1M','joint','当前条件','优于原始的seed数'],confirmation_rows) if confirmation_rows else '确认阶段尚未产生已完成50k结果。'}

{promotion_section}

{confirmed_curve_section}

**单种子初筛。** 每条件50回合。“最高改动”仅是该轮已完成条件中的描述性最大值；阶段未齐时仍可能变化，不是跨seed结论。

{table(['环境 / 方法','完成条件','原始1M','joint','最高已完成改动','成绩','初筛状态'],pilot_rows)}

{pilot_note}

初筛结束后按预先规则选择至多每方法／环境1个改动：须同时超过原始1M和joint至少10个百分点。HIQL、CoGHP、GCIQL的joint、actor-only、分阶段三组无论初筛好坏，均做三类环境、三模型seed确认。确认回合与初筛分开，结果不用于回头调参。

{weight_section}

{isolation_section}

{planner_section}

{interface_section}

{integrity_section}

## 7. 怎样从结果收敛到方法

最终1–2条方法方向尚待第5轮确认，此处记录判断规则。若固定价值后策略明显改善，应优先研究策略如何利用已有评分；若改变价值传播跨度才能改善，应检查价值学习的时间尺度和行为偏差；若固定表示改善，应检验高低层接口的共同适配。

即使某个诊断有效，也不能仅把“冻结网络”或“增加n-step”当作新贡献。后续需要明确可重复的失败机制，设计针对它的训练或推理方法，再与同信息、同计算预算的简单方法比较。

HRM的候选职责是迭代提出、检查、修正可解释子目标或持续行为片段。要验证它，至少需要可操作的候选质量标准、与普通网络和简单搜索的对照，以及增加推理次数时真实任务成功率／修正质量／计算量的关系。没有这些证据时，不把任务上的复杂性直接称为已证明的reasoning优势。

已另行核对11/11独立全状态框架及1M HRM/MLP对照的冻结代码。low、MQE、proposal具有独立参数／优化器；proposal仍按完整状态Gaussian BC训练，评分没有进入其训练损失。K=1/4/8是在同一HRM均值周围增加高斯候选，H8/L4内部循环没有因此加深。这些代码事实保留了明确的后续问题：真正给proposal接入有效的价值／规划监督，再分别检验内部迭代与候选采样的收益。它们不支持用本轮CoGHP共享编码器现象直接解释所有旧HRM失败，详见[代码关系与方法定位](protocols/offline_gcrl_related_work_20261117.md)。

已核对的直接相关工作及方法边界见[方法定位说明](protocols/offline_gcrl_related_work_20261117.md)。已有组件可以成为方法基础；最终贡献需要说明它们如何解决明确困难，并获得同资源对照下的证据。

该说明也给出了计划评分的具体工作定义：固定执行器追求候选子目标C步，再交给固定后续策略，在任务剩余N步内完成最终目标的概率。它区分“候选有没有好方案”“评分能否选对”“连续重规划是否成功”，并列出可推翻HRM迭代收益假设的结果。后续生成器对照应包含多模态模型；相关文献定位不扩张本轮训练矩阵。

## 8. 实现修复与结果来源

首次MQE预检因16条测试样本与原配置256条内部掩码不匹配停止，当时没有正式训练结果。修复后按每个模型的原始batch size预检。随后，多步实现把compact数据的最后有效转移误当作最终观测，造成片段长度0；修复后用valids=0识别真实最终观测，保留所有训练样本。

边界修复核验了三类数据600万条有效一步转移以及每条轨迹末尾25步。当前执行保留旧错误记录，核验后复用11组未受影响训练和47项评估；失败的多步条件从原1M重新运行。实现错误没有被当作算法的零成功结果。预检证明实现约束，最终闭环证据还需要完整轨迹校验。

## 9. 阅读与复核

- [前三轮完整离线报告](prior_rounds/index.html)保存既有详细分析与图像。
- [第五轮协议](protocols/baseline_actor_value_study_20261116.md)解释每个改动、预算和确认规则。
- [研究goal推进计划](protocols/offline_gcrl_research_goal_20261117.md)给出完成标准。
- [证据说明](evidence/README.md)列出表格对应的数据快照和复核范围。

报告文件夹可以独立阅读；完整重跑模拟实验仍需要原始数据、权重和对应运行环境。该区别不影响这里的表格、术语和结论在其它主机上展示。

直接打开`index.html`即可离线阅读，不需要Python或原项目。若要复核导出的回合统计、配对关系、证据哈希和文件完整性，可在本文件夹运行`python3 tools/verify_package.py`，需要Python 3.11或以上及标准库。该校验不重新运行训练或模拟器。
'''
    if finalize:
        text = text.replace('。Goal尚未完成。', '。本文件夹为本次分析研究的最终阅读包。')
        text = text.replace('## 1. 研究要回答什么', '''先读[汇报提纲](brief.md)可快速了解进展；[结论与后续方案](conclusions.md)解释两条具体研究路线。最关键的结果是：

- CoGHP-Ant固定value及表示继续学actor，三种子确认由72.7%到80.2%，优于普通续训76.2%；其它环境并未普遍复现这种收益。
- HIQL-Point仅去掉高层优势权重，三种子均降到0%；保留权重为45.3%。高层需要有效监督。
- CoGHP-Point路线预测器加入原value权重，回归94.8%降至70.3%、分类80.5%降至45.5%，三个种子均下降。现有value加权不自动等于合适的规划监督。

因此，下一步收敛到**学习可执行的状态子目标**和**评价实际执行方案**。下文完整保留初筛、确认、负结果、资源差异与核验范围。

## 1. 研究要回答什么''', 1)
        text = text.replace('第5轮正在检验，原RL内部的价值学习与策略提取为何没有取得同样效果。',
                            '第5轮进一步检验了原RL内部的价值学习、策略提取与接口配合，并完成两项有界补充。')
        text = text.replace('最终方法方向将在第5轮确认后定稿。',
                            '最终研究判断、两个方法方向及可证伪计划见[结论与后续方案](conclusions.md)。')
        start = text.index('## 7. 怎样从结果收敛到方法')
        end = text.index('## 8. 实现修复与结果来源', start)
        text = text[:start] + '''## 7. 研究判断与后续方法

本次分析收敛为两个相连的问题：如何从普通离线数据学习可执行的长程子目标，以及如何评价与修正实际执行方案。完整判断、证据边界、HRM的具体职责、简单方法对照与停止条件见[结论与后续方案](conclusions.md)；向导师介绍时可先读[汇报提纲](brief.md)。

''' + text[end:]
        text = text.replace('其训练结果需单独等待与核验。', '其结果与独立核验见下文。')
        text = text.replace('## 6. 第5轮当前证据快照', '## 6. 第5轮结果与核验')
        text = text.replace('空白对照用“—”表示尚未完成，不计零分。', '未适用的对照不计零分。')
        text = text.replace('阶段未齐时仍可能变化，不是跨seed结论。', '这些初筛最大值不是跨seed结论。')
        text = text.replace('也不替代尚未完成环境的核验。', '其覆盖范围与全量记录核验分别列示。')
        text = text.replace('### 已登记的高低层隔离对照', '### 高低层隔离对照结果')
        text = text.replace('### 已登记的预测器value监督对照', '### 预测器value监督对照结果')
        text = text.replace('主队列有GPU1优先权。', '该队列在主实验结束后使用GPU1。')
        text = text.replace('正式实验仍以GPU预检和闭环结果为准。', '正式GPU预检、冻结检查与闭环记录已核验。')
        text = text.replace('等待前两条队列完成后使用GPU1。', '在前两条队列完成后使用GPU1。')
        text = text.replace('最终闭环证据还需要完整轨迹校验。', '最终闭环证据已通过全部保存记录的核验，并有预定范围的模拟器重放检查。')
    (output/'README.md').write_text(text)
    (output/'brief.md').write_text(f'''# 研究进展汇报提纲（持续更新）

更新：{stamp()}。{stage}；本提纲随[完整报告](README.md)更新。

## 1. 研究问题

普通离线经验中存在的局部行为能力，怎样被学习成稳定长程决策？HRM若参与，应明确解决哪一种困难，以及用什么评价推理输出。

## 2. 已有强证据

前三轮发现训练数据图和持续策略组合可以释放原策略没有稳定表现出的能力。第4轮把路线标签训练进普通预测网络：CoGHP-Point在三seed、600个预留回合上从63.2%到94.8%。这包含额外路线监督和网络资源，还不是RL自身学出了同样能力。

## 3. 为什么需要第5轮

第4轮若干训练修复主要缓解续训退步。例如CoGHP-Point短目标采样59.3%，优于普通续训52.7%，仍低于原始1M的63.2%。HIQL-Ant目标区域奖励72.5%，相对原始69.0%提高3.5个百分点。需要同时保留这两类结论。

## 4. 正在检验的机制

固定value学actor、先学value再学actor、固定共享表示、改变优势权重／Q与模仿的力量、混合真实轨迹多步回报。三类giant任务、9种方法；已有结果只是初筛时，不能直接推广为跨seed规律。

## 5. 后续方法的选择条件

根据确认结果判断：困难主要在评价本身、策略利用评价的方式，还是高低层共同适配。对HRM，需要给出可解释的候选输出、可检验的质量标准，以及同信息／同计算预算的普通网络和搜索对照。

详细数值、术语、负结果和运行修复记录见[完整报告](README.md)、[术语页](glossary.md)与[证据说明](evidence/README.md)。
''')
    if finalize:
        shutil.copyfile(final_sources['brief.md'], output/'brief.md')
    glossary = (prior/'glossary.md').read_text()
    glossary += '\n\n## 第四、五轮新增术语\n\n- **普通续训**：从同一原始检查点保留优化器继续原损失；它本身也可能退步。\n- **策略提取**：把价值对行为的评价变成actor能实际执行的动作或子目标。\n- **多步回报／自举**：展开若干真实数据转移的回报，再用网络估计后面的价值；展开部分仍属于原行为轨迹。\n- **Adam动量**：优化器保存的历史梯度信息；冻结参数时也要防止历史动量继续推动它。\n- **有效权重比例**：衡量训练权重是否由少数样本主导；接近1较平均、接近0较集中，不能独立判断好坏。\n- **梯度夹角余弦**：两个损失的更新方向是否一致；负值表示该批次上相互冲突，不说明哪一项更正确。\n- **确认集**：预先留出的回合与额外模型seed，仍在相同地图；不是新地图泛化。\n'
    (output/'glossary.md').write_text(glossary)
    with (output/'glossary.md').open('a') as stream:
        stream.write('\n- **HRM内部H/L与RL高低层的区别**：HRM的H/L是网络内部不同计算时间尺度；RL的high/low actor是环境决策层级。整个HRM可以放进一个high actor，它内部的L模块不会因此成为机器人low actor。本轮隔离对照训练的是HIQL的actor模块，没有训练HRM。\n')
        stream.write('- **共享目标编码器（goal_rep）**：把当前状态与目标变成向量、供多个网络使用的同一组参数。若它参与策略推理，价值训练更新它时，actor即使权重固定，也可能收到含义变化的输入。\n- **参数置换检查**：在其它参数和查询都相同时，只替换一个已有模块，观察输出如何改变；本报告的置换只作用于内存中的模型，不代表重新训练或测得了新的闭环成功率。\n')
    (output/'evidence/README.md').write_text('''# 证据与迁移说明

主报告是研究过程的持续证据稿。Goal完成前，它不应被称为第5轮最终结论。

- `round4/snapshot.json`与`round5/snapshot.json`保存已完成任务的逐回合精简记录、成功率、训练seed、阶段及来源哈希。
- 每个回合保留初始状态、最终目标、环境seed与actor key的联合哈希，用于检查配对；原始完整状态与动作轨迹未打包。
- `round4/original_reference.json`保存历史1M逐回合参考，与任务、回合和环境seed匹配；有新原始复现时同时检查成功与长度。
- `round5/paired_comparisons.json`保存相对原始策略、joint与actor-only的逐回合得失；缺少的对照不填0。
- `grouped_results.json`按真实训练seed等权汇总；回合数量不能当作独立模型数量。
- 第5轮快照中的training字段保留固定验证批次的信号诊断和冻结检查。`round5/code`保存当前执行的干预、训练和数值契约源码；复用结果的来源另外记录。
- `head_weight_isolation`独立保存有界补充实验，不把复用的主实验对照当作新增独立模型；其等待状态不计为零成功。
- `planner_value_supervision`独立保存预测器加权配对实验。旧网络复用，新回合全部重跑；不能把第4轮的已知分数填入新回合。
- `value_interface_audit`保存只读的共享目标编码器置换检查，包括固定查询索引、模块参数差异、动作复现和既有闭环结果；没有新增训练或模拟器回合。
- `legacy_hrm_framework`保存11/11独立框架和1M对照的相关冻结代码、协议与哈希核对记录，仅用于厘清模块和训练目标，不混用其历史成绩。归档代码中的`round1`是旧目录名，与baseline分析第1轮不同。
- `source_manifest.json`列出复制证据及其哈希。里面的原机器路径仅记录来源，不是阅读依赖。
- 第4轮完整轨迹核验在`round4/analysis/verification.json`。第5轮同名文件仅在对应核验已经产生时存在；没有这个文件不能据本报告声称全部轨迹已核验。
- 各轮的`analysis/final_verification.json`如已产生，会绑定完整任务表、评估记录与校验源码。接近成功半径的float32精度边界另见该轮`boundary_replay`，按保存动作重放原模拟器核对精确判定，不重新选择模型或修改原成绩。
- `record_audits`保存分环境的全量已保存记录检查；`replay_audits`保存抽样动作重算与模拟器重放协议、逐回合结果和审计代码。二者覆盖范围不同，便携校验器只重算已导出的统计和覆盖关系，不在其它主机上重新运行模拟器。
- `completion/experimental_completion_audit.json`记录实验范围验收的通过／待完成／失败项目。它独立重算确认选择并检查矩阵覆盖；不自动判定研究结论或整个goal完成。
- 部分旧rollout摘要沿用`generalization`及图／控制器资源的通用模板措辞。实验身份以任务配置、condition和实际调用路径为准：第5轮原RL干预没有使用图路线教师；地图仅用于已有的事后几何指标。保留原摘要，避免更改历史记录。
- 首次批次修复、随后轨迹边界修复与未受影响结果的复用均保留来源记录。

整个文件夹可脱离原目录阅读。完整重跑训练、模拟或重新检查全部动作轨迹，需要原始输入，不包含在这个阅读包中。
''')
    if finalize:
        evidence_path = output/'evidence/README.md'
        evidence_path.write_text(evidence_path.read_text().replace(
            '主报告是研究过程的持续证据稿。Goal完成前，它不应被称为第5轮最终结论。',
            '本包记录本次研究的最终结果与核验范围。所有已登记实验完成；结论同时保留负结果、资源差异及未识别的机制。'))
    (output/'assets').mkdir(exist_ok=True)
    (output/'assets/report.css').write_text('''*{box-sizing:border-box}body{margin:0;background:#f6f7f8;color:#202b36;font:16px/1.8 system-ui,sans-serif}header{background:#17283b;color:white;padding:22px max(24px,calc((100vw - 1100px)/2));display:flex;gap:40px;align-items:center}nav{display:flex;gap:20px}header a{color:#dbeafe}main{max-width:1160px;margin:32px auto;padding:32px 44px;background:white;border:1px solid #dfe4e9;border-radius:8px}h1{font-size:30px;line-height:1.4}h2{font-size:23px;border-top:1px solid #dfe4e9;padding-top:25px;margin-top:40px}a{color:#1b618e}table{border-collapse:collapse;font-size:14px;width:100%;display:block;overflow:auto}th,td{padding:10px 13px;border:1px solid #d7e0e8;text-align:left}th{background:#eef3f7;white-space:nowrap}code{font:13px ui-monospace,monospace;background:#eef1f4;padding:2px 5px;border-radius:3px}img{max-width:100%}@media(max-width:700px){main{margin:0;padding:22px}header{padding:18px;display:block}h1{font-size:25px}}@media print{body{background:white}header nav{display:none}main{margin:0;padding:0;border:0}table{display:table;font-size:10px}h2{break-after:avoid}}''')
    render_html(output)
    write(output/'package_state.json', {'updated_at': stamp(), 'status': 'final' if finalize else 'provisional', 'goal_complete': finalize,
        'round5_execution_terminal': complete5, 'round4_evaluations': len(s4['evaluations']),
        'round5_training_conditions_completed': len(s5['training']), 'round5_evaluations': len(s5['evaluations']),
        'head_weight_isolation_status': isolated['launcher']['status'] if isolated is not None else 'not_dispatched',
        'planner_value_supervision_status': planner_followup['launcher']['status'] if planner_followup is not None else 'not_dispatched',
        'source_roots_are_provenance': {'round4': str(round4), 'round5': str(r5)}})
    from impls.legacy.evaluation.research_package import verify
    validation = verify(output, seal=True)
    return {'output': str(output), 'status': 'final' if finalize else 'provisional', 'round5_training': len(s5['training']),
            'round5_evaluations': len(s5['evaluations']), 'package_checks_passed': validation['passed']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--baseline-root', type=Path, help='Directory containing the saved baseline campaign results (default: impls/exp/baseline in OGPC).')
    parser.add_argument('--finalize', action='store_true', help='Require complete experiment acceptance and reviewed final narrative')
    args = parser.parse_args()
    print(json.dumps(build(args.output, finalize=args.finalize, baseline_root=args.baseline_root), ensure_ascii=False))


if __name__ == '__main__': main()
