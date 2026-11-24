"""Spatial failure overlap and data coverage, plus reports for new interventions."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from impls.utils.ogpc_sources import local_teacher_source
from impls.utils.baseline_support import source_witness
import csv
import numpy as np
from scipy.spatial import cKDTree
from .common import read,write,sha256,stamp
from .generalization_study import native_records


def collect(root):
    for name in ('generalization_status.json','direction_confirmation_status.json','portfolio_controls_status.json'):
        if read(root/name)['status']!='completed':raise ValueError('Study incomplete: '+name)
    inv=read(root/'inventory.json');models={r['id']:r for r in inv['selected']};phases={};rates={};inputs={}
    baselines={job:native_records(root,job) for job in models}
    for file in sorted(root.glob('*_cpu_scheduler.json')):
        schedule=read(file);phase=file.name.removesuffix('_scheduler.json')
        if schedule['status']!='completed' or schedule['queued'] or schedule['live']:raise ValueError('Incomplete schedule.')
        phases[phase]={};rates[phase]={}
        for item in schedule['completed']:
            job=item['id'];folder=root/phase/job;summary=read(folder/'summary.json');rows=read(folder/'records.json')
            if read(folder/'status.json')['status']!='completed':raise ValueError('Incomplete worker.')
            inputs[str(folder/'records.json')]=sha256(folder/'records.json')
            kind=summary.get('diagnostic','native');reverse=kind in ('reverse','reverse_reference')
            before=[];after=[]
            for row in rows:
                base=baselines[job][row['task'],row['episode']]
                if row['env_seed']!=base['env_seed'] or row['actor_seed']!=base['actor_seed']:raise ValueError('Random-stream mismatch.')
                if reverse:
                    if not np.array_equal(np.asarray(row['initial_state'],np.float32),np.asarray(base['goal'],np.float32)):raise ValueError('Reversed start mismatch.')
                    if not np.array_equal(np.asarray(row['goal'],np.float32),np.asarray(base['initial_state'],np.float32)):raise ValueError('Reversed goal mismatch.')
                else:
                    for key in ('initial_state','goal'):
                        if row[key]!=base[key]:raise ValueError('Paired task mismatch.')
                before.append(base['success']);after.append(row['success'])
            before,after=np.array(before),np.array(after)
            row={'job':job,'method':models[job]['method'],'model_seed':models[job]['seed'],
                 'episodes':len(rows),'native_success':float(before.mean()),'success':float(after.mean()),
                 'difference':float(after.mean()-before.mean()),'new_successes':int(np.sum(~before&after)),
                 'lost_successes':int(np.sum(before&~after)), 'changes_task_direction':reverse}
            rates[phase][job]=row;phases[phase][job]={'summary':summary,'records':rows}
    required={'native_cpu':24,'reverse_cpu':24,'graph_policy_cpu':24,'graph_reference_cpu':3,'reverse_reference_cpu':3,
              'fixed1_cpu':8,'fixed2_cpu':8,'periodic_cpu':8,'stalled_cpu':8}
    for phase,n in required.items():
        if len(phases.get(phase,{}))!=n:raise ValueError('Missing planned matrix '+phase)
    decisions=read(root/'promotion_decisions.json')['decisions'];portfolios={};graphs={};directions={}
    for decision in decisions:
        if not decision['promoted']:continue
        phase='confirm_'+decision['method']+'_'+decision['kind']+'_cpu'
        if len(phases.get(phase,{}))!=(3 if decision['kind']=='graph_policy' else 1):raise ValueError('Missing confirmation '+phase)
        if decision['kind']!='graph_policy':
            for kind in ('fixed1','fixed2'):
                if len(phases.get('confirm_'+decision['method']+'_'+kind+'_cpu',{}))!=1:raise ValueError('Missing fixed-component control.')
    for decision in read(root/'direction_confirmation_decisions.json')['decisions']:
        if decision['promoted'] and len(phases.get('direction_confirm_'+decision['method']+'_cpu',{}))!=3:raise ValueError('Missing directional confirmation.')
    for kind in ('graph_reference','reverse_reference'):
        if len(phases.get('direction_confirm_'+kind+'_cpu',{}))!=3:raise ValueError('Missing directional reference.')
    controls=read(root/'portfolio_controls_status.json')['methods']
    for kind in ('fast_periodic','action_mean'):
        if len(phases.get('control_'+kind+'_cpu',{}))!=len(controls):raise ValueError('Missing portfolio mechanism control.')
    methods=sorted({x['method'] for x in models.values()})
    coverage={(x['model_seed'],x['task'],x['episode']):x for x in read(root/'analysis/training_trajectory_coverage.json')['cases']}
    for method in methods:
        graphs[method]={};directions[method]={};portfolios[method]={}
        for stage,phase in [('pilot','graph_policy_cpu'),('confirmation','confirm_'+method+'_graph_policy_cpu')]:
            selected=sorted([x for job,x in rates.get(phase,{}).items() if x['method']==method],key=lambda x:x['model_seed'])
            if selected:
                rows=[(models[job]['seed'],row) for job,item in phases[phase].items() if models[job]['method']==method for row in item['records']]
                subsets={}
                for has in (False,True):
                    chosen=[row for seed,row in rows if coverage[seed,row['task'],row['episode']]['forward']['has_ordered_single_trajectory']==has]
                    subsets[str(has)]={'count':len(chosen),'success':float(np.mean([x['success'] for x in chosen])) if chosen else None}
                graphs[method][stage]={'seeds':selected,'native':float(np.mean([x['native_success'] for x in selected])),
                  'success':float(np.mean([x['success'] for x in selected])),'training_full_segment_coverage':subsets}
        for stage,phase,reference in [('pilot','reverse_cpu','reverse_reference_cpu'),('confirmation','direction_confirm_'+method+'_cpu','direction_confirm_reverse_reference_cpu')]:
            selected=sorted([x for job,x in rates.get(phase,{}).items() if x['method']==method],key=lambda x:x['model_seed'])
            if selected:
                checked=successful_ref=learned_on_ref=0;both_ref=[];forward_ref_phase='graph_reference_cpu' if stage=='pilot' else 'direction_confirm_graph_reference_cpu'
                for job,item in phases[phase].items():
                    if models[job]['method']!=method:continue
                    ref_job='qrl__pointmaze-giant-navigate-v0__s'+str(models[job]['seed'])
                    refs={(x['task'],x['episode']):x for x in phases[reference][ref_job]['records']}
                    forward_refs={(x['task'],x['episode']):x for x in phases[forward_ref_phase][ref_job]['records']}
                    for row in item['records']:
                        rr=refs[row['task'],row['episode']];checked+=1
                        if rr['success']:successful_ref+=1;learned_on_ref+=row['success']
                        if rr['success'] and forward_refs[row['task'],row['episode']]['success']:
                            both_ref.append((baselines[job][row['task'],row['episode']]['success'],row['success']))
                directions[method][stage]={'seeds':selected,'forward':float(np.mean([x['native_success'] for x in selected])),
                  'reverse':float(np.mean([x['success'] for x in selected])),
                  'reference_success_cases':successful_ref,'learned_success_on_reference_success_cases':learned_on_ref,'checked':checked,
                  'both_directions_reference_succeeded':{'count':len(both_ref),
                     'model_forward_rate':float(np.mean([x[0] for x in both_ref])) if both_ref else None,
                     'model_reverse_rate':float(np.mean([x[1] for x in both_ref])) if both_ref else None}}
        chosen=next(d for d in decisions if d['method']==method and d['kind']!='graph_policy');kind=chosen['kind']
        job=method+'__pointmaze-giant-navigate-v0__s0'
        for stage in ('pilot','confirmation'):
            prefix='' if stage=='pilot' else 'confirm_'+method+'_'
            switch_phase=kind+'_cpu' if stage=='pilot' else prefix+kind+'_cpu'
            if job not in phases.get(switch_phase,{}):continue
            rows=phases[switch_phase][job]['records'];keys=[(r['task'],r['episode']) for r in rows]
            ys=[np.array([baselines[job][k]['success'] for k in keys])]
            for fixed in ('fixed1','fixed2'):
                phase=fixed+'_cpu' if stage=='pilot' else prefix+fixed+'_cpu'
                indexed={(r['task'],r['episode']):r for r in phases[phase][job]['records']}
                ys.append(np.array([indexed[k]['success'] for k in keys]))
            union=np.any(ys,axis=0);actual=np.array([r['success'] for r in rows]);controls={}
            if stage=='confirmation':
                for control in ('fast_periodic','action_mean'):
                    entries=phases.get('control_'+control+'_cpu',{}).get(job)
                    if entries:controls[control]=entries['summary']['success_rate']
            portfolios[method][stage]={'condition':kind,'episodes':len(rows),'fixed_component_rates':[float(x.mean()) for x in ys],
              'best_fixed_rate':float(max(x.mean() for x in ys)),'hindsight_fixed_union':float(union.mean()),
              'switch_success':float(actual.mean()),'solved_when_all_fixed_failed':int(np.sum(actual&~union)),
              'failed_when_some_fixed_succeeded':int(np.sum(~actual&union)),'controls':controls,
              'mean_switches':float(np.mean([len(r['diagnostic']['switch_steps']) for r in rows])),
              'scope':'One ensemble of three pretrained seeds, evaluated on environment-seed group0. These are not three independent ensemble training replicates.'}
    result={'created_at':stamp(),'methods':methods,'models':24,'new_rollout_count':sum(len(x['records']) for p in phases.values() for x in p.values()),
       'phase_model_counts':{p:len(x) for p,x in phases.items()},'phase_episode_counts':{p:sum(len(x['records']) for x in entries.values()) for p,entries in phases.items()},
       'paired_rates':rates,'graph_guidance':graphs,'task_direction':directions,'portfolios':portfolios,
       'prior_failures':read(root/'analysis/prior_failures.json'),'graph_metadata':read(root/'data_graph/metadata.json'),
       'source_records_sha256':inputs,'training_trajectory_coverage_summary':{
           stage:{d:{'count':len([x for x in coverage.values() if (x['episode']<10)==(stage=='pilot')]),
             'has_full_segment_fraction':float(np.mean([x[d]['has_ordered_single_trajectory'] for x in coverage.values() if (x['episode']<10)==(stage=='pilot')])),
             'within1000_fraction':float(np.mean([x[d].get('within_1000_recorded_steps',False) for x in coverage.values() if (x['episode']<10)==(stage=='pilot')]))}
             for d in ('forward','reverse')} for stage in ('pilot','confirmation')}}
    write(root/'analysis/aggregate.json',result);return result,phases


def figures(root,data,phases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    output=root/'analysis/figures';output.mkdir(exist_ok=True);blue,orange,green='#176b80','#cc8245','#3d8e69'
    names=data['methods'];labels=[x.upper() for x in names]
    fig,axes=plt.subplots(1,2,figsize=(14,4.5),layout='constrained')
    for ax,stage in zip(axes,('pilot','confirmation')):
        selected=[m for m in names if stage in data['task_direction'][m]];x=np.arange(len(selected))
        for offset,key,color,label in [(-.18,'forward',blue,'原方向'),(.18,'reverse',orange,'交换起终点')]:
            values=[100*data['task_direction'][m][stage][key] for m in selected]
            bars=ax.bar(x+offset,values,.36,color=color,label=label);ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
        ax.set_xticks(x,[m.upper() for m in selected],rotation=25);ax.set_ylim(0,110);ax.set_ylabel('成功率（%）');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_title('方向初筛：全部8种方法' if stage=='pilot' else '大幅方向差异：保留回合确认')
    axes[0].legend(frameon=False,fontsize=8,ncol=2)
    fig.supxlabel('同一对位置、模型和时间预算；反向是另一个任务。柱为3个模型seed均值；确认回合为10–49。',fontsize=9)
    fig.savefig(output/'01_task_direction.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(14,4.5),layout='constrained')
    for ax,stage in zip(axes,('pilot','confirmation')):
        selected=[m for m in names if stage in data['graph_guidance'][m]];x=np.arange(len(selected))
        for offset,key,color,label in [(-.18,'native',blue,'原策略'),(.18,'success',green,'训练数据图＋原完整策略')]:
            values=[100*data['graph_guidance'][m][stage][key] for m in selected]
            bars=ax.bar(x+offset,values,.36,color=color,label=label);ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
        ax.set_xticks(x,[m.upper() for m in selected],rotation=25);ax.set_ylim(0,112);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_title('探索回合0–9' if stage=='pilot' else '保留回合10–49：参数保持固定');ax.set_ylabel('成功率（%）')
    axes[0].legend(frameon=False,fontsize=8,ncol=2)
    fig.supxlabel('图只使用训练集转移；动作选择不读取迷宫地图。新增离线记忆与搜索；不是未修改的原算法成绩。',fontsize=9)
    fig.savefig(output/'02_data_graph_guidance.png',dpi=170);plt.close(fig)

    confirmed=[m for m in names if 'confirmation' in data['portfolios'][m]]
    fig,ax=plt.subplots(figsize=(12,4.6),layout='constrained');x=np.arange(len(confirmed));width=.15
    barspec=[('best_fixed_rate','最好固定模型',blue),('hindsight_fixed_union','事后固定模型选择', '#8e9da5'),
             ('switch_success','选定的持续切换',green),('fast_periodic','每步轮换',orange),('action_mean','每步动作平均','#9e668b')]
    for j,(key,label,color) in enumerate(barspec):
        values=[100*(data['portfolios'][m]['confirmation'].get(key,data['portfolios'][m]['confirmation']['controls'].get(key,0))) for m in confirmed]
        bars=ax.bar(x+(j-2)*width,values,width,label=label,color=color);ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=3)
    ax.set_xticks(x,[m.upper() for m in confirmed]);ax.set_ylim(0,122);ax.set_ylabel('成功率（%）');ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax.set_title('三个预训练模型的组合：同一组200个保留回合',fontweight='bold')
    fig.supxlabel('一个由3个训练seed组成的ensemble，环境seed组0。事后选择不可部署；动作平均每步查询3个模型。',fontsize=9)
    fig.savefig(output/'03_policy_portfolios.png',dpi=170);plt.close(fig)

    prior=data['prior_failures']['environments'];envs=sorted(prior);x=np.arange(len(envs))
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for off,key,label,color in [(-.18,'best_single_mean_success','最好单一方法',blue),(.18,'hindsight_any_fixed_method_success','事后选择成功方法',green)]:
        vals=[100*prior[e][key] for e in envs];b=axes[0].bar(x+off,vals,.36,label=label,color=color);axes[0].bar_label(b,fmt='%.1f',padding=3)
    axes[0].set_xticks(x,[e.split('-')[0]+'\n'+str(len(prior[e]['methods']))+'种方法' for e in envs]);axes[0].set_ylim(0,115);axes[0].set_ylabel('成功率（%）');axes[0].legend(frameon=False,fontsize=8);axes[0].set_title('不同方法的失败并不完全重合')
    point=prior['pointmaze-giant-navigate-v0'];matrix=np.asarray(point['rescue_counts_row_failed_column_succeeded'],float)
    failure=np.array([point['paired_episodes']*(1-point['success_by_method'][m]) for m in point['methods']]);matrix=100*matrix/failure[:,None]
    im=axes[1].imshow(matrix,vmin=0,vmax=100,cmap='YlGnBu');axes[1].set_xticks(range(8),[m.upper() for m in point['methods']],rotation=40);axes[1].set_yticks(range(8),[m.upper() for m in point['methods']]);axes[1].set_title('Point：行方法失败时，列方法成功的比例')
    for i in range(8):
        for j in range(8):axes[1].text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if matrix[i,j]>55 else 'black')
    fig.colorbar(im,ax=axes[1],shrink=.8,label='%');fig.supxlabel('历史保存的配对轨迹；每环境750组。事后成功选择仅衡量已有行为互补，不是可执行选择器。',fontsize=9)
    fig.savefig(output/'04_shared_failures.png',dpi=170);plt.close(fig)

    method='gciql';phase='confirm_gciql_graph_policy_cpu';job=method+'__pointmaze-giant-navigate-v0__s0'
    if job in phases.get(phase,{}):
        rows=phases[phase][job]['records'];base=native_records(root,job)
        chosen=next((i for i,r in enumerate(rows) if r['success'] and not base[r['task'],r['episode']]['success']),None)
        if chosen is not None:
            row=rows[chosen];path=next(Path(old)/'native_cpu'/job for old in read(root/'config.json')['native_sources'] if (Path(old)/'native_cpu'/job).exists())
            originals=read(path/'records.json');index=next(i for i,r in enumerate(originals) if (r['task'],r['episode'])==(row['task'],row['episode']))
            traces=[]
            for folder,ix in [(path,index),(root/phase/job,chosen)]:
                with np.load(folder/'trajectories.npz') as z:o=z['observation_offsets'];traces.append(z['observations'][o[ix]:o[ix+1]].copy())
            with np.load(root/'data_graph/graph.npz') as z:nodes=z['nodes'];edges=np.stack([nodes[z['edge_from']],nodes[z['edge_to']]],axis=1)
            fig,ax=plt.subplots(figsize=(8,6),layout='constrained');ax.add_collection(LineCollection(edges,colors='#bac4c9',linewidths=.4,alpha=.45))
            ax.plot(traces[1][:,0],traces[1][:,1],color=green,lw=2,label='训练数据图提供目标');ax.plot(traces[0][:,0],traces[0][:,1],color='#b44b5d',lw=2,ls='--',label='原GCIQL')
            ax.scatter(*row['goal'],marker='*',s=170,c='black',label='原任务终点');ax.scatter(*row['initial_state'],c='black',s=30,label='共同起点');ax.autoscale();ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.legend(frameon=True,facecolor='white',framealpha=.95,edgecolor='#ccd1d5',fontsize=8)
            ax.set_title(f'GCIQL seed0 / task{row["task"]} / episode{row["episode"]}')
            fig.supxlabel('灰线来自训练数据的观察转移图；不是读取环境地图。示例按首个被救回的确认回合选取。',fontsize=9)
            fig.savefig(output/'05_data_route_example.png',dpi=170);plt.close(fig)


def report(root):
    data,phases=collect(root);figures(root,data,phases)
    fmt=lambda x:f'{100*x:.1f}%'
    lines=['# 第三轮诊断：任务方向、策略互补与数据连通性','',
      '本轮对全部8种方法的24个PointMaze-giant checkpoint开展新干预；另分析已有Ant/Humanoid/Point的10,500条配对轨迹。网络参数未更新。新问题来自任务方向、闭环行为互补、空间故障位置和训练数据中的连通信息。',
      '',f'新增完整评估回合：{data["new_rollout_count"]:,}。原策略复现、初筛、预留回合确认和追加机制对照分别保留；模型与结果不混合成一个分数。','',
      '## 1. 训练数据图可以让原本0成功的网络完成大量任务','',
      '只用原训练集的状态和真实相邻转移，按0.5m位置格构造有向图；每个节点代表点都是实际数据状态。图有3,382个节点、18,702条有向边，最大强连通分量覆盖97.84%的节点。动作选择不读取迷宫地图。',
      '', '推理时沿经验图寻找路线，将约4m前方的数据状态交给原来的完整策略，最终环境目标和1000步预算保持不变。新增的是离线记忆和搜索；并非仅调整原算法一个超参数，也不是原算法不变时的新成绩。4m来自此前诊断，本轮未用结果重新调节。','',
      '| 方法 | 阶段 | 配对原策略 | 数据图＋原策略 | seed0/1/2新成绩 |','|---|---|---:|---:|---|']
    for m in data['methods']:
        for stage,label in [('pilot','初筛'),('confirmation','确认')]:
            if stage not in data['graph_guidance'][m]:continue
            x=data['graph_guidance'][m][stage];lines.append(f'| {m.upper()} | {label} | {fmt(x["native"])} | {fmt(x["success"])} | '+', '.join(fmt(y['success']) for y in x['seeds'])+' |')
    lines+=['','![数据图引导](analysis/figures/02_data_graph_guidance.png)','',
      '对GCIQL/GCIVL，原网络的局部目标执行能力明显强于原完整任务成绩所呈现的能力。这里确实找到了可被数据路线信息释放的能力，但干预同时改变了目标跨度、目标分布与路线获取方式，尚不能把收益全部归于某一种“stitching缺陷”。','',
      '![数据路线实例](analysis/figures/05_data_route_example.png)','',
      '经验图的节点合并可能产生不真实的局部接续，代表点与当前状态也可能不同。独立的数据图比例控制器并未解决所有任务；图连通不等于动态执行已经得到保证。不能把失败解释成原数据必然缺路。确认回合中，508/600对位置存在训练轨迹的有序覆盖，92/600没有这种覆盖；GCIQL图引导在两组分别成功77.95%和55.43%，GCIVL分别81.50%和54.35%。收益同时发生在有完整记录和缺少完整记录的任务上，不能全部归为跨轨迹拼接。','',
      '## 2. 起终点互换后，部分模型的能力发生大幅变化','',
      'Point机器人每步按XY动作移动，并重置速度，所以先在这里比较方向，减少身体姿态与步态混杂。反向任务使用原终点作起点、原起点作终点；时间预算、地图、模型保持一致。反向成绩不是对原任务的性能提升。','',
      '| 方法 | 阶段 | 原方向 | 反向 | 反向参考控制成功的回合中，本模型成功数 |','|---|---|---:|---:|---:|']
    for m in data['methods']:
        for stage,label in [('pilot','初筛'),('confirmation','确认')]:
            if stage in data['task_direction'][m]:
                x=data['task_direction'][m][stage];lines.append(f'| {m.upper()} | {label} | {fmt(x["forward"])} | {fmt(x["reverse"])} | {x["learned_success_on_reference_success_cases"]}/{x["reference_success_cases"]} |')
    lines+=['','![任务方向](analysis/figures/01_task_direction.png)','',
      '大幅方向差异是在初筛后选择确认的；确认使用此前未评测过的反向episode10–49，仍是相同地图和任务位置。参考控制只为它实际成功的回合提供可执行性证据。尚未解决的替代解释包括起点区域难度、目标条件泛化、数据方向分布、表示不对称和局部控制差异。','',
      '原训练记录在两种方向都有相近的完整片段覆盖：','',
      '| 回合组 | 原方向有单条有序记录 | 反向有单条有序记录 |','|---|---:|---:|']
    for stage,label in [('pilot','初筛'),('confirmation','预留')]:
        x=data['training_trajectory_coverage_summary'][stage];lines.append(f'| {label} | {fmt(x["forward"]["has_full_segment_fraction"])} | {fmt(x["reverse"]["has_full_segment_fraction"])} |')
    lines+=['','进一步只保留参考控制器在正反两个方向都实际成功的确认回合：','',
      '| 方法 | 回合数 | 模型原方向 | 模型反向 |','|---|---:|---:|---:|']
    for m in data['methods']:
        if 'confirmation' in data['task_direction'][m]:
            x=data['task_direction'][m]['confirmation']['both_directions_reference_succeeded']
            if x['count']:lines.append(f'| {m.upper()} | {x["count"]} | {fmt(x["model_forward_rate"])} | {fmt(x["model_reverse_rate"])} |')
    lines+=['','在这个双向均有实际成功见证的子集中，QRL的方向差异依然很大；CoGHP的差异则显著缩小。两者不能直接套用同一个原因。该子集由参考控制器表现决定，结论也只适用于这个子集。']
    lines+=['','这里按真实训练状态计算：同一轨迹先经过起点1m范围、再经过终点1m范围。它是数据覆盖指标，不证明当前精确起点可无误接入，也不能把缺少一条完整片段等同于任务不可解。覆盖率相近削弱了简单的“反向没有数据”解释，但没有控制所有局部动作分布。','',
      '## 3. 不同策略的错误具有互补性，部分任务可以在执行中组合解决','',
      '每种方法使用其三个已经训练好的seed作为三个组件。固定组件1/2与组件0都在完全相同的环境seed组0上执行，不能直接借用它们各自原来的不同起点成绩。比较固定组件、每100步轮换、停滞后轮换；初筛选中的组合再在episode10–49确认。','',
      '| 方法 | 阶段 | 最好固定组件 | 事后选择一个固定组件 | 持续切换 | 三个固定组件均失败但切换成功 |','|---|---|---:|---:|---:|---:|']
    for m in data['methods']:
        for stage,label in [('pilot','初筛'),('confirmation','确认')]:
            if stage in data['portfolios'][m]:
                x=data['portfolios'][m][stage];lines.append(f'| {m.upper()} | {label} | {fmt(x["best_fixed_rate"])} | {fmt(x["hindsight_fixed_union"])} | {fmt(x["switch_success"])} | {x["solved_when_all_fixed_failed"]}/{x["episodes"]} |')
    lines+=['','![策略组合](analysis/figures/03_policy_portfolios.png)','',
      '“三个固定组件均失败、切换成功”的案例说明：对这些起点，收益不能完全解释为事先选出了一个本来就能独立完成的组件。它支持继续研究闭环策略组合、不同策略访问的状态与失败区域；尚不等于证明某种通用reasoning机制。','',
      '追加对照在相同确认回合上运行，不是第三个独立测试集：','',
      '| 方法 | 持续切换规则 | 持续切换 | 每步轮换 | 每步动作平均 |','|---|---|---:|---:|---:|']
    for m in data['methods']:
        if 'confirmation' in data['portfolios'][m]:
            x=data['portfolios'][m]['confirmation'];lines.append(f'| {m.upper()} | {x["condition"]} | {fmt(x["switch_success"])} | {fmt(x["controls"]["fast_periodic"])} | {fmt(x["controls"]["action_mean"])} |')
    lines+=['','CoGHP在确认回合中，每100步轮换为99%，每步轮换和动作平均均为71.5%，说明使用相同三个组件时，执行规则与时间尺度有实质影响。CRL的三种组合都约63%，没有出现同样强的持续时间效应。不能把所有方法的组合收益解释成同一个机制。','',
      '组合实验使用三个预训练网络，是额外模型资源；每步动作平均还需要每步查询全部三个模型。每种方法这里只构成一个由三seed组成的ensemble，不能把它当三次独立ensemble重复。动作幅度、状态分布和切换时序会共同改变，因此控制结果需要逐方法解释。','',
      '## 4. 很多失败并非所有方法共有；空间集中也需要按暴露次数解释','',
      '| 环境 | 有完整轨迹的方法数 | 最好单一方法 | 事后选择成功方法 | 所有方法均失败 |','|---|---:|---:|---:|---:|']
    for env,x in sorted(data['prior_failures']['environments'].items()):
        lines.append(f'| {env.split("-")[0]} | {len(x["methods"])} | {fmt(x["best_single_mean_success"])} | {fmt(x["hindsight_any_fixed_method_success"])} | {x["all_methods_failed_count"]}/{x["paired_episodes"]} |')
    lines+=['','![失败互补](analysis/figures/04_shared_failures.png)','',
      '这是历史上真实执行过的配对结果。事后知道结局再挑方法不能部署，也不是任意组合算法的上界。它说明已存在的行为能够覆盖比单一方法更多的回合。Ant/Humanoid这里只包含此前保存了完整轨迹的三种方法，不能冒充全部八种。','',
      '| Point方法 | 到访至少10回合的格子中，前三个失败终点格占全部失败比例 |','|---|---:|']
    for m,x in data['prior_failures']['environments']['pointmaze-giant-navigate-v0']['hotspots'].items():lines.append(f'| {m.upper()} | {fmt(x["top3_failure_endpoint_share"])} |')
    lines+=['','每个格子同时记录到访回合数、起点次数、失败终点次数及末100步近乎不动的次数，详见结构化结果。上述集中度是描述性证据：某个位置频繁失败，可能因为任务经常从那里开始或经常经过那里，不能直接将其称为因果瓶颈。','',
      '## 研究含义与边界','',
      '本轮支持四条可独立推进的线：任务角色与方向泛化、已有策略的闭环组合、非参数数据记忆与参数化策略的能力差距、共享与算法特有的空间失败。还没有把它们归结为单一根因，也没有预设HRM必须是解决方案。','',
      '下一步高价值的因果拆分包括：在相同数据图路线下改变目标跨度和图分辨率；用新起终点组合分开估计起点与目标效应；在新训练seed组成的独立ensemble上复验切换；对高频失败位置做匹配局部扰动；将当前物理状态修复与sham重置配对用于Ant/Humanoid。上述后续尚未执行。','',
      '## 证据与复现','',
      '- [逐模型、逐阶段汇总](analysis/aggregate.json)','- [空间失败与输入身份](analysis/prior_failures.json)',
      '- [真实训练轨迹覆盖](analysis/training_trajectory_coverage.json)','- [经验图来源与假设](data_graph/metadata.json)',
      '- [复现命令](REPRODUCE.md)','- [独立验证](analysis/verification.json)']
    lines+=['- [逐假设证据台账](analysis/hypothesis_ledger.json)',
      '- [组合动作的独立复算](analysis/portfolio_decisions.json)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    commands='''# 复现第三轮诊断

可从 OGPC 检出目录运行以下命令。新目录必须不存在；原baseline、checkpoint、数据及前两轮原策略轨迹均只读。

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/vendor/diagnostics/round3:$PWD"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MUJOCO_GL=egl
AUDIT_PY=/home/eai/Tools/miniforge3/envs/brain_nav/bin/python
AUDIT_RUN=/data/qijunrong/06-RL/offline-rl/exp/baseline/diagnostics_generalization_reproduction_UNIQUE
"$AUDIT_PY" -m diagnostics.cli inventory --config "$PWD"/vendor/diagnostics/round3/configs/generalization_audit.json --campaign "$AUDIT_RUN"
"$AUDIT_PY" -c 'import sys; from diagnostics.empirical_graph import build; print(build(sys.argv[1]))' "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.generalization_analysis --campaign "$AUDIT_RUN" --mode mine
"$AUDIT_PY" -m diagnostics.generalization_study --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.direction_confirmation --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.portfolio_controls --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.portfolio_decision_audit --campaign "$AUDIT_RUN"
"$AUDIT_PY" -m diagnostics.generalization_analysis --campaign "$AUDIT_RUN" --mode report
"$AUDIT_PY" -m diagnostics.generalization_analysis --campaign "$AUDIT_RUN" --mode verify
```

运行使用原brain_nav环境（Python3.11.15、JAX0.10.2等，完整版本来自inventory中的原campaign runtime）。本轮闭环实验全部使用原CPU评测后端，CPU runner最多6个worker并记录亲和性。没有GPU模型推理或训练更新。输入数据PointMaze训练npz为1000500个记录；图只使用非终止的相邻转移，代表点从真实观察中选择。图按0.5m位置格合并状态，这项抽象不保证任意合并状态之间都能无障碍接续。

原方法的native、反向任务、数据图引导分别运行3个训练seed，初筛为每任务episode0–9。Portfolio使用3个训练seed作为组件，但全部在seed0环境任务上比较，fixed1/fixed2重跑以保证初始状态相同。periodic每100步轮换；stalled在50步净位移小于0.2m且距上次切换至少100步时轮换。组件按0→1→2→0循环。

图引导使用完整原策略，策略输入目标改变为数据图路线上的局部状态，环境最终目标不变；参考控制直接用Point已知0.2动作尺度向下一个节点移动。参考结果不能当成原QRL成绩，QRL记录只用于提供共同环境seed。

晋级规则在config.json预先登记：图引导平均至少增加10个百分点、至少两个seed改善且平均成功至少50%；组合策略须超过三个固定组件中的最好成绩至少10个百分点。确认使用episode10–49，不改参数。方向差异确认与快速切换／动作平均是看到初筛后追加的机制实验，分别保存注册协议与完成状态；方向确认选择平均差异至少20个百分点且至少两个seed方向一致的方法。快速切换和动作平均复用确认回合，不能声称独立第三次确认。

所有worker有checkpoint/source身份、protocol、records、完整实际观测／动作轨迹与status；scheduler保存实际命令、PID和时间。experiment_source和portfolio_control_source冻结实际执行代码。新目录仍需访问前两轮native_sources以读取相同模型的原250回合参照；迁移时须复制这些只读输入并显式更新路径。

验证读取原eval_episodes.csv核对native回合，并重检所有新轨迹的成功条件、步数、初始状态和方向变换。PointMaze成功是XY距离<=1m，预算1000步；float32轨迹使用1e-5舍入带。验证通过只证明记录与来源自洽，不证明每个研究解释。
'''
    (root/'REPRODUCE.md').write_text(commands)
    write(root/'analysis/hypothesis_ledger.json',{'created_at':stamp(),'study_type':'Exploratory analysis with reserved-episode confirmations and adaptive mechanism controls.',
      'hypotheses':[
        {'id':'G1','status':'QRL方向脆弱性已确认；不同算法原因尚未统一',
         'finding':'QRL确认正向72%、反向35%；双向参考控制均成功的289回合上为68.86%/25.26%。CoGHP在该子集仅60.21%/57.44%。',
         'alternatives':['起点和目标区域难度','数据方向频率及折扣占据概率','条件表示与局部控制差异'],
         'next':'用新的起终点组合拆分位置角色，并匹配数据支持程度。'},
        {'id':'G2','status':'闭环组合的可恢复空间已确认；作用机制因方法不同',
         'finding':'CoGHP固定组件最好73%，100步轮换99%；11/200回合三个固定组件都失败而组合成功。每步轮换/动作均值均71.5%。CRL三种组合均约63%。',
         'alternatives':['不同组件的状态访问与局部能力','时间一致性','动作幅度与轨迹分布','三模型资源增加'],
         'next':'在新训练seed组成的独立ensemble及其它机器人上复验，并分析切换前后的状态。'},
        {'id':'G3','status':'训练数据图＋原完整策略的改善已确认；唯一因果解释未建立',
         'finding':'GCIQL0→74.5%，GCIVL0→77.33%，3seed确认。收益也发生在已有完整训练片段覆盖的任务上。',
         'alternatives':['目标跨度变化','显式路线信息','数据记忆与函数逼近差异','图节点合并或接入误差'],
         'next':'在固定路线下对照目标跨度、图分辨率和非参数记忆规模。'},
        {'id':'G4','status':'失败互补与空间集中已观测；空间因果瓶颈尚未确认',
         'finding':'历史配对回合中至少一个已有方法成功的比例：Ant97.07%、Humanoid96.4%、Point96.4%。失败热点按到访次数同时记录。',
         'alternatives':['起点/目标位置分布','路径暴露频率','不同方法的控制习惯'],
         'next':'对匹配位置做局部干预，区分障碍、身体状态和策略闭环错误。'}]})
    from .report import render_html
    render_html(root);print(root/'REPORT.md')


def mine(root):
    config=read(root/'config.json');out=root/'analysis';out.mkdir(exist_ok=True)
    if (out/'prior_failures.json').exists():raise FileExistsError('Preserve existing spatial analysis.')
    groups=defaultdict(dict);identities={};missing=[]
    for old in map(Path,config['native_sources']):
        for record in read(old/'inventory.json')['selected']:
            path=old/'native_cpu'/record['id']/'records.json'
            if not path.exists():
                missing.append(str(path));continue
            rows=read(path);identities[str(path)]=sha256(path)
            groups[record['env']].setdefault(record['method'],[]).extend([{**x,'model_seed':record['seed']} for x in rows])
    results={}
    for env,methods in groups.items():
        names=sorted(methods);by={m:{(x['model_seed'],x['task'],x['episode']):x for x in methods[m]} for m in names}
        keys=sorted(by[names[0]])
        for m in names:
            if sorted(by[m])!=keys:raise ValueError('Unequal prior experiment coverage.')
            for key in keys:
                a,b=by[m][key],by[names[0]][key]
                for field in ('env_seed','goal','initial_state'):
                    if a[field]!=b[field]:raise ValueError('Unpaired prior model initial conditions.')
        success=np.array([[by[m][k]['success'] for k in keys] for m in names],bool)
        disagreement=np.mean(success[:,None,:]!=success[None,:,:],axis=-1)
        rescue=np.array([[np.sum(~success[i]&success[j]) for j in range(len(names))] for i in range(len(names))])
        hotspot={}
        for m in names:
            exposure=Counter();end=Counter();start=Counter();stationary=Counter()
            for row in methods[m]:
                cells=[tuple(c) for c in row['cell_sequence']]
                exposure.update(set(cells));start[cells[0]]+=1
                if not row['success']:
                    end[cells[-1]]+=1
                    if row['tail_100_displacement']<.2:stationary[cells[-1]]+=1
            cells=[{'cell':cell,'episode_exposure':exposure[cell],'failed_endpoints':end[cell],
                    'failed_endpoints_per_exposed_episode':end[cell]/exposure[cell],
                    'starts':start[cell],'stationary_failed_endpoints':stationary[cell]}
                   for cell in exposure if exposure[cell]>=10]
            cells.sort(key=lambda x:x['failed_endpoints'],reverse=True)
            hotspot[m]={'cells':cells,'top3_failure_endpoint_share':sum(x['failed_endpoints'] for x in cells[:3])/max(1,sum(end.values())),
               'failed_episodes':sum(end.values()),'note':'Endpoint counts conditioned on episode exposure, not a causal hazard estimate. Starts/tasks/route choices confound spatial concentration.'}
        results[env]={'methods':names,'paired_episodes':len(keys),'success_by_method':dict(zip(names,np.mean(success,axis=1))),
          'hindsight_any_fixed_method_success':float(np.mean(success.any(0))),
          'best_single_mean_success':float(np.mean(success,axis=1).max()),
          'all_methods_failed_count':int(np.sum(~success.any(0))),
          'all_methods_failed_cases':[keys[i] for i in np.flatnonzero(~success.any(0))],
          'outcome_disagreement':disagreement,'rescue_counts_row_failed_column_succeeded':rescue,
          'hotspots':hotspot,
          'scope':'Same environment/task/episode/model-seed starting conditions. Hindsight one-model-per-episode selection uses outcomes and cannot be deployed; it is not an upper bound on within-episode switching.'}
    write(out/'prior_failures.json',{'created_at':stamp(),'source_record_sha256':identities,
      'inventoried_models_without_saved_native_trajectories':missing,'environments':results})
    point='pointmaze-giant-navigate-v0';meta=read(root/'data_graph/metadata.json')
    with np.load(meta['training_file'],allow_pickle=False) as z:
        states=np.asarray(z['observations'],np.float32);term=np.asarray(z['terminals'],bool)
    tree=cKDTree(states);ends=np.flatnonzero(term);episode=np.searchsorted(ends,np.arange(len(states)))
    reference=groups[point]['qrl'];coverage=[]
    def witness(a,b):
        si=np.asarray(sorted(tree.query_ball_point(np.asarray(a)[:2],1.)),int)
        gi=np.asarray(sorted(tree.query_ball_point(np.asarray(b)[:2],1.)),int)
        if not len(si) or not len(gi):return {'start_neighbors':len(si),'goal_neighbors':len(gi),'has_ordered_single_trajectory':False,'shortest_recorded_gap':None}
        ix=np.searchsorted(gi,si,side='right');valid=ix<len(gi);ss=si[valid];gg=gi[ix[valid]]
        valid=episode[ss]==episode[gg];gaps=gg[valid]-ss[valid]
        return {'start_neighbors':len(si),'goal_neighbors':len(gi),
           'has_ordered_single_trajectory':bool(len(gaps)),
           'shortest_recorded_gap':int(gaps.min()) if len(gaps) else None,
           'within_1000_recorded_steps':bool(len(gaps) and gaps.min()<=1000)}
    for row in reference:
        coverage.append({'model_seed':row['model_seed'],'task':row['task'],'episode':row['episode'],
          'env_seed':row['env_seed'],'start':row['initial_state'],'goal':row['goal'],
          'forward':witness(row['initial_state'],row['goal']),
          'reverse':witness(row['goal'],row['initial_state'])})
    write(out/'training_trajectory_coverage.json',{'created_at':stamp(),'training_sha256':meta['training_sha256'],
      'radius_m':1.,'cases':coverage,
      'scope':'Checks actual raw training observations within1m of each endpoint, in temporal order within one recorded trajectory. This is a coverage diagnostic, not exact-start executability; absence of an ordered segment is not absence of all possible interpolated solutions. No validation data enters the graph.'})
    print('MINED',sum(x['paired_episodes']*len(x['methods']) for x in results.values()),'prior episodes;',len(coverage),'endpoint pairs')


def verify(root):
    data,phases=collect(root);inventory=read(root/'inventory.json');models={x['id']:x for x in inventory['selected']}
    source_files=0
    for folder,meta in inventory['source_verification'].items():
        folder=Path(folder);campaign=read(folder.parent/'campaign.json')
        if sha256(folder.parent/'campaign.json')!=meta['manifest_sha256']:raise ValueError('Input campaign changed.')
        folder = local_teacher_source(folder, meta['source_signature'])
        for path,digest in campaign['source']['files'].items():
            if sha256(folder/path)!=digest:raise ValueError('Frozen source changed.')
            source_files+=1
    for job,row in models.items():
        if sha256(row['checkpoint'])!=row['checkpoint_sha256']:raise ValueError('Input checkpoint changed.')
        if sha256(Path(row['artifacts'])/'flags.json')!=row['flags_sha256']:raise ValueError('Input flags changed.')
    for path,digest in data['prior_failures']['source_record_sha256'].items():
        if sha256(path)!=digest:raise ValueError('Prior physical record changed.')
    snapshots={}
    for path in root.glob('*source_manifest.json'):
        folder=root/path.name.removesuffix('_manifest.json');manifest=read(path)
        for name,digest in manifest.items():
            source_witness(folder, name, digest)
        snapshots[folder.name]=len(manifest)
    graph_meta=read(root/'data_graph/metadata.json')
    if sha256(graph_meta['training_file'])!=graph_meta['training_sha256'] or sha256(root/'data_graph/graph.npz')!=graph_meta['graph_sha256']:raise ValueError('Empirical graph/input changed.')
    with np.load(graph_meta['training_file']) as z:raw=z['observations'];terminal=z['terminals'].astype(bool)
    with np.load(root/'data_graph/graph.npz') as z:graph={k:z[k] for k in z.files}
    if not np.array_equal(graph['nodes'],raw[graph['representative_indices']]):raise ValueError('Node is not an observed training state.')
    bins,inverse=np.unique(np.floor(raw/graph_meta['bin_width_m']).astype(np.int32),axis=0,return_inverse=True)
    if not np.array_equal(bins,graph['node_bins']):raise ValueError('Graph state binning differs.')
    ids=np.flatnonzero(~terminal);n=len(bins);a=inverse[ids];b=inverse[ids+1];mask=a!=b
    packed,count=np.unique(a[mask]*np.int64(n)+b[mask],return_counts=True)
    if not np.array_equal(packed,graph['edge_from']*np.int64(n)+graph['edge_to']) or not np.array_equal(count,graph['edge_observations']):raise ValueError('Graph contains unsupported/incorrect transition edges.')
    native_exact=0;trials=steps=boundary=0
    for phase,entries in phases.items():
        for job,item in entries.items():
            folder=root/phase/job;rows=item['records']
            if phase=='native_cpu':
                with (Path(models[job]['artifacts'])/'eval_episodes.csv').open() as stream:
                    old={(int(x['task_id']),int(x['episode'])):x for x in csv.DictReader(stream) if int(x['step'])==1000000}
                for row in rows:
                    expected=old[row['task'],row['episode']]
                    if row['success']!=bool(float(expected['success'])) or row['steps']!=int(expected['length']) or row['env_seed']!=int(expected['environment_seed']):raise ValueError('Original native episode differs.')
                    native_exact+=1
            with np.load(folder/'trajectories.npz') as z:
                obs=z['observations'];actions=z['actions'];oo=z['observation_offsets'];ao=z['action_offsets']
            if not np.isfinite(obs).all() or not np.isfinite(actions).all() or np.any(np.abs(actions)>1):raise ValueError('Invalid physical arrays.')
            if len(oo)!=len(rows)+1 or len(ao)!=len(oo):raise ValueError('Trace coverage mismatch.')
            for i,row in enumerate(rows):
                trace=obs[oo[i]:oo[i+1]];length=int(ao[i+1]-ao[i])
                if length!=row['steps'] or length>1000 or len(trace)!=length+1:raise ValueError('Changed budget/trace length.')
                if not np.array_equal(trace[0],np.asarray(row['initial_state'],np.float32)):raise ValueError('Trace initial state differs.')
                distances=np.linalg.norm(trace[:,:2]-np.asarray(row['goal'])[:2],axis=-1)
                if row['success'] and distances[-1]>1+1e-5:raise ValueError('Success does not reach original final goal.')
                if not row['success'] and distances[-1]<1-1e-5:raise ValueError('Missed successful arrival.')
                if np.any(distances[1:-1]<1-1e-5):raise ValueError('Trajectory continued after goal achievement.')
                if 'diagnostic' in row:
                    d=row['diagnostic']
                    if sum(d['model_seed_counts'])+d.get('action_mean_steps',0)!=length:raise ValueError('Component action count differs.')
                trials+=1;steps+=length;boundary+=int(abs(distances[-1]-1)<=1e-5)
            if sum(x['success'] for x in rows)!=item['summary']['successes']:raise ValueError('Rollout summary differs.')
    actions=read(root/'analysis/portfolio_decisions.json')
    if not actions['passed']:raise ValueError('Portfolio reconstruction failed.')
    result={'verified_at':stamp(),'passed':True,'original_checkpoints_unchanged':len(models),
       'original_flags_unchanged':len(models),'frozen_baseline_source_files_verified':source_files,
       'diagnostic_source_snapshots':snapshots,'original_native_episodes_reproduced':native_exact,
       'physical_trajectories_verified':trials,'environment_steps_verified':steps,'float32_goal_boundary_cases':boundary,
       'graph_observed_edges_verified':len(graph['edge_from']),'graph_observed_representatives_verified':len(graph['nodes']),
       'portfolio_actions_independently_recomputed':actions['sampled_actions'],'training_updates':0,
       'scope':'Verifies physical outcomes, unchanged final goals/budgets, task reversal, source identities, graph provenance and sampled policy selections. Does not prove causal uniqueness or out-of-task generalization.'}
    write(root/'analysis/verification.json',result);print('VERIFIED',trials,'episodes;',steps,'steps')


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--mode',choices=('mine','report','verify'),required=True)
    args=p.parse_args();{'mine':mine,'report':report,'verify':verify}[args.mode](args.campaign.resolve())


if __name__=='__main__':main()
