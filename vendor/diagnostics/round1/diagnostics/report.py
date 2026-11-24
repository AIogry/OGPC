"""Rebuild figures, evidence ledger and a concise Chinese mechanism report."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from impls.utils.ogpc_sources import local_teacher_source
from .common import read,write,stamp,sha256
from .analysis import aggregate


def pct(x):return f'{100*x:.1f}%'
def mean_native(group):return np.mean([x['success'] for x in group['native']])
def mean_phase(group,phase):return np.mean([x['intervention_success_rate'] for x in group[phase]])


def environment_geometry(root):
    inventory=read(root/'inventory.json');source=local_teacher_source(inventory['selected'][0])
    sys.path[:0]=[str(source),str(source/'impls')]
    import ogbench
    if not Path(ogbench.__file__).resolve().is_relative_to(source):raise ValueError('Wrong environment import.')
    result={}
    for name in sorted({x['env'] for x in inventory['selected']}):
        env=ogbench.make_env_and_datasets(name,env_only=True);e=env.unwrapped
        result[name]={'maze':np.asarray(e.maze_map),'unit':e._maze_unit,'offset':[e._offset_x,e._offset_y],
             'goal_tolerance':e._goal_tol,'max_episode_steps':env.spec.max_episode_steps,'tasks':e.task_infos}
        env.close()
    write(root/'analysis/environment_geometry.json',result)
    return read(root/'analysis/environment_geometry.json')


def figures(root,d,geometry):
    out=root/'analysis/figures';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':10,
       'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white'})
    blue,orange,green='#176B80','#D18B49','#4B9271'
    fig,axes=plt.subplots(1,3,figsize=(15.8,5.2),layout='constrained')
    for ax,env in zip(axes,('antmaze','humanoidmaze','pointmaze')):
        entries=sorted((k,v) for k,v in d['groups'].items() if k.startswith(env+'-'))
        x=np.arange(len(entries));w=.25 if env=='pointmaze' else .34
        for pos,(label,color,phase) in enumerate([('原策略',blue,None),('格心路线 oracle',orange,'oracle_route_cpu')]+([('4m 前视 oracle',green,'oracle_matched_scale_cpu')] if env=='pointmaze' else [])):
            vals=[100*(mean_native(g) if phase is None else mean_phase(g,phase)) for k,g in entries]
            offset=(pos-(1 if env=='pointmaze' else .5))*w
            bars=ax.bar(x+offset,vals,w,label=label,color=color)
            ax.bar_label(bars,labels=[f'{v:.1f}' for v in vals],padding=3,fontsize=8)
        ax.set_xticks(x,[k.split('::')[1].upper() for k,g in entries],rotation=20)
        ax.set_ylim(0,113);ax.set_title(env.replace('maze','Maze').capitalize()+'-Giant',fontweight='bold')
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('成功率（%）');axes[2].legend(frameon=False,fontsize=7.5,loc='upper left',ncol=3,handlelength=1.1,columnspacing=.8)
    fig.suptitle('相同 checkpoint / 控制器，提供路线信息后的配对变化',fontweight='bold',fontsize=15)
    fig.supxlabel('1M checkpoint；3 个训练 seed 的均值；每 seed 5 任务 × 50 回合。Oracle 为特权诊断，不是新的正式 baseline。',fontsize=9,color='#56616B')
    fig.savefig(out/'01_route_interventions.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(13.8,4.5),layout='constrained')
    for ax,method in zip(axes,('hiql','ota','coghp')):
        jobs=[x for job,x in d['local_scale'].items() if job.startswith(method+'__')]
        radii=sorted(map(float,jobs[0]['radii']))
        for variant,color in (('native',blue),('teacher',orange)):
            values=[]
            for radius in radii:
                parts=[j['radii'][str(radius)] for j in jobs]
                values.append(100*sum(p['variants'][variant]['successes'] for p in parts)/sum(p['eligible'] for p in parts))
            ax.plot(radii,values,'o-',color=color,label='完整策略' if variant=='native' else '真实目标直接交给 low')
        ax.set_ylim(0,105);ax.set_xticks(radii);ax.set_title(method.upper(),fontweight='bold');ax.grid(alpha=.15)
        ax.set_xlabel('目标距离（m）')
    axes[0].set_ylabel('局部目标到达率（%）');axes[1].legend(frameon=False,fontsize=9,loc='lower left')
    fig.suptitle('PointMaze：目标可达，不代表 low actor 对所有跨度都同样可靠',fontweight='bold',fontsize=14)
    fig.supxlabel('每半径使用共同起点，3 seed；参考控制动作逐例证明可达。预算为参考到达步数的4倍（8–160步）。\n半径目标有真实可达见证，但不宣称参考路线是最短或严格直线。方法训练跨度不同，不能据此单独归因于架构。',fontsize=9,color='#56616B')
    fig.savefig(out/'02_local_goal_scale.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12.8,4.9),layout='constrained')
    conds=['model_q','true_transition_value','bfs_prefix','gain2_prefix','random']
    labels=['模型 Q 贪心','真实一步转移\n＋学习 V 贪心','地图方向','动作 ×2','随机扰动\n3次均值']
    for ax,method in zip(axes,('qrl','mqe')):
        x=np.arange(5)
        for j,(phase,color,label) in enumerate([('point_counterfactual_cpu',blue,'前缀25步'),('point_counterfactual_long_cpu',orange,'前缀100步')]):
            c=d['counterfactuals'][phase][method]['conditions'];values=[]
            for condition in conds:
                if condition=='random':
                    values.append(100*np.mean([c[f'random_nudge_{i}']['rescued']/c[f'random_nudge_{i}']['selected_failures'] for i in range(3)]))
                else:values.append(100*c[condition]['rescued']/c[condition]['selected_failures'])
            bars=ax.bar(x+(j-.5)*.34,values,.34,color=color,label=label)
            ax.bar_label(bars,labels=[f'{v:.1f}' for v in values],padding=3,fontsize=8)
        n=c['native']['selected_failures'];ax.set_title(f'{method.upper()}：{n} 个选定失败',fontweight='bold')
        ax.set_ylim(0,100);ax.set_xticks(x,labels,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('选定失败的救回比例（%）');axes[1].legend(frameon=False)
    fig.suptitle('只干预短前缀，再恢复原策略：地图定向前缀救回更多选定失败',fontweight='bold',fontsize=14)
    fig.supxlabel('目标、初始物理状态和总 episode 预算一致；不是总体成功率。真实转移臂仍使用学习到的 V。\n随机扰动与定向干预匹配步数及动作边界，未匹配净位移；原成功案例受损数另列于证据表。',fontsize=9,color='#56616B')
    fig.savefig(out/'03_prefix_counterfactuals.png',dpi=180);plt.close(fig)

    entries=sorted((k,v) for k,v in d['groups'].items() if 'goal_alias_cpu' in v)
    fig,ax=plt.subplots(figsize=(10.8,4.7),layout='constrained');y=np.arange(len(entries))
    rescued=[sum(x['rescued'] for x in v['goal_alias_cpu']) for k,v in entries]
    harmed=[sum(x['harmed'] for x in v['goal_alias_cpu']) for k,v in entries]
    ax.barh(y-.17,rescued,.34,color=green,label='原失败→成功');ax.barh(y+.17,harmed,.34,color=orange,label='原成功→失败')
    ax.set_yticks(y,[k.split('-')[0]+' / '+k.split('::')[1].upper() for k,v in entries]);ax.invert_yaxis()
    ax.set_xlabel('回合数（每组750回合，3个训练seed）');ax.legend(frameon=False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    ax.set_title('仅改变非 XY 的 goal 分量，就会交换一批成功与失败',loc='left',fontweight='bold',fontsize=14)
    fig.supxlabel('任务目标位置、初始状态和环境随机流均保持一致。该敏感性已被观测；固定 canonical goal 并未带来一致的净收益。',fontsize=9,color='#56616B')
    fig.savefig(out/'04_goal_alias.png',dpi=180);plt.close(fig)

    job='qrl__pointmaze-giant-navigate-v0__s0';base=root/'native_cpu'/job
    records=read(base/'records.json');index=next(i for i,r in enumerate(records) if r['task']==5 and r['episode']==0)
    with np.load(base/'trajectories.npz') as z:
        off=z['observation_offsets'];native=z['observations'][off[index]:off[index+1]].copy()
    protocol=read(root/'point_counterfactual_cpu'/job/'interventions/protocol.json')
    ci=next(i for i,c in enumerate(protocol['cases']) if c['task']==5 and c['episode']==0)
    t=protocol['cases'][ci]['intervention_step'];paths={'原策略':native}
    for phase,label in [('point_counterfactual_cpu','地图前缀25步'),('point_counterfactual_long_cpu','地图前缀100步')]:
        with np.load(root/phase/job/'interventions'/f'case_{ci:03d}_bfs_prefix.npz') as z:
            paths[label]=np.concatenate([native[:t],z['observations']])
    g=geometry['pointmaze-giant-navigate-v0'];maze=np.asarray(g['maze']);unit=g['unit'];offset=np.asarray(g['offset'])
    fig,ax=plt.subplots(figsize=(8.6,6.2),layout='constrained')
    extent=[-offset[0]-unit/2, (maze.shape[1]-.5)*unit-offset[0],-offset[1]-unit/2,(maze.shape[0]-.5)*unit-offset[1]]
    ax.imshow(maze,origin='lower',extent=extent,cmap='Greys',vmin=0,vmax=2,alpha=.4)
    for i,((label,path),color) in enumerate(zip(paths.items(),('#BA5367','#DDA048','#176B80'))):
        ax.plot(path[:,0],path[:,1],lw=2.1,color=color,label=label,zorder=5-i,
                linestyle='--' if i<2 else '-')
        if i<2:ax.scatter(*path[-1,:2],marker='x',s=45,color=color,zorder=6)
    goal=np.asarray(records[index]['goal']);ax.scatter(*goal[:2],marker='*',s=180,c='#111111',label='最终目标')
    ax.scatter(*native[0,:2],s=45,c='#111111',label='起点');ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    ax.legend(frameon=False,loc='upper left',fontsize=9);ax.set_title('QRL PointMaze / seed0 / task5 / episode0',fontweight='bold')
    fig.supxlabel('同一失败案例：25步地图引导后仍失败；100步引导后，恢复原策略也能完成。\n叉号为失败分支的结束位置；重合段覆盖了相同路径。本例不代表全部失败；配对计数见上图。',fontsize=9,color='#56616B')
    fig.savefig(out/'05_selected_trajectory.png',dpi=180);plt.close(fig)


def ledger(d):
    return [
      {'id':'H0','hypothesis':'恢复或评测实现不一致造成表面失败。','prediction':'原始逐回合成绩或参数身份无法复现。',
       'result':'33模型、8250回合CPU成功与长度逐项一致；原checkpoint与源码身份已核验。初期GPU结果另存为后端对照。',
       'status':'已否定（对最终CPU复现路径）','interpretation':'最终配对诊断具有可核验的原策略参照。',
       'alternatives':['不排除原算法自身设计局限；未声称GPU/CPU闭环数值等价。'],
       'next':'继续严格保留原后端与相同初始状态。','evidence':['native_cpu/*/summary.json','protocol_correction.json']},
      {'id':'H1','hypothesis':'任务无关goal分量影响策略的实际表现。','prediction':'相同XY任务仅改变其他goal分量，会改变动作及成功结果。',
       'result':'Ant/Humanoid六组方法均有成功/失败交换；MQE Humanoid各救回181、损害181/750。',
       'status':'已证实（敏感性）；尚未确定（平均失败的主要原因）','interpretation':'不能把固定一种goal姿态当通用修复。',
       'alternatives':['长轨迹对小动作扰动敏感；多个成功策略允许不同动作；单个canonical别名未覆盖全部表述。'],
       'next':'匹配扰动尺度的控制、多个等价goal别名及任务等价类训练。','evidence':['goal_alias_cpu/*/records.json','goal_alias_scores/*/summary.json']},
      {'id':'H2','hypothesis':'长程高层选择限制了有能力的局部控制器。','prediction':'同一controller得到正确路线后，闭环改善。',
       'result':'CoGHP Point 63.33→98.93%；HIQL Humanoid 15.07→94.93%；Ant三个方法均提升约16pp。',
       'status':'部分支持','interpretation':'明确存在可由高层/目标接口干预解除的失败，但oracle不是无偏的模块上界。',
       'alternatives':['同时改变了子目标分布和执行跨度；特权地图无法直接部署；部分剩余失败来自控制或接口。'],
       'next':'同状态可执行候选的生成与评价分开消融，避免直接声称HRM必要。','evidence':['oracle_route_cpu/*/summary.json','analysis/aggregate.json']},
      {'id':'H3','hypothesis':'准度量结构失效，或全局value排序就能解释失败。','prediction':'硬不变量违反，或全局几何排序差与失败一致。',
       'result':'本轮准度量非负/三角检查无违反；Point QRL/MQE粗粒度几何排序接近100%，仍有明显失败。',
       'status':'已否定（本轮硬不变量故障）；部分支持（局部评价/策略提取问题）',
       'interpretation':'结构正确与粗排序准确，均不保证局部决策正确。',
       'alternatives':['BFS是几何代理；粗距离间隔>=4格，未覆盖最难局部判别；身体状态差异可影响动力学。'],
       'next':'使用相同失败状态和实际执行后果检验局部排序、多步一致性。','evidence':['screen/*/summary.json','point_field/*/summary.json']},
      {'id':'H4','hypothesis':'停滞可由统一加速或短时随机扰动消除。','prediction':'两倍动作或随机前缀应稳定救回多数失败。',
       'result':'两倍动作无跨seed一致收益；QRL选定14失败，地图100步救回12，模型Q救回4，真实一步+学习V救回1，随机三次平均约3.7。',
       'status':'已否定（通用倍速修复）；部分支持（方向与持续性）',
       'interpretation':'短期单步偏好与长期任务完成存在缺口；没有证明所有失败都是同一类陷阱。',
       'alternatives':['地图前缀有特权信息；随机扰动未匹配净位移；选择的是失败案例而非独立总体。'],
       'next':'学习模型下的多步候选评价，与更强无模型逃逸控制比较。','evidence':['point_counterfactual_cpu/*/interventions/records.json','point_counterfactual_long_cpu/*/interventions/records.json','action_gain2_cpu/*/summary.json']},
      {'id':'H5','hypothesis':'不完美的一步动力学或演员未提取好动作是主要缺陷。','prediction':'自己的Q贪心或替换为真实一步转移应普遍恢复。',
       'result':'存在演员对自身Q的选择差距；修复方式在QRL和MQE、不同seed上效果不同，真实转移替换并未普遍恢复。',
       'status':'部分支持；单一根因尚未确定','interpretation':'不能单凭critic全局准确就归咎actor，也不能把模型误差视为唯一解释。',
       'alternatives':['学习V本身的局部误差；离线支持/BC正则；候选动作集有限；一步目标不足以跨越错误偏好。'],
       'next':'分离模型、value和actor，用可执行多步见证检查一致性。','evidence':['point_field/*/records.json','point_counterfactual_long_cpu/*/interventions/action_audits.json']},
      {'id':'H6-adaptive','hypothesis':'地图oracle的负结果可能来自目标跨度/控制接口不匹配。','prediction':'真实可达局部目标与不同空间前视表现不同；校准跨度可恢复部分效果。',
       'result':'Point HIQL/OTA low在25步见证目标上可靠，对50步目标明显下降；格心oracle几乎0，连续4m前视提高至61.6%/70.3%。',
       'status':'部分支持','interpretation':'oracle需要匹配已训controller的输入域，不能把地图正确等同于指令适配。',
       'alternatives':['空间位置和转弯上下文也随前视改变；半径不是时间；方法训练跨度不同；4m不是经证明最优。'],
       'next':'在相同路线与起点上学习/标定条件可达域，显式考虑目标时间尺度。','evidence':['local_witness_cpu/*/summary.json','local_scale_cpu/*/summary.json','oracle_near_cpu/*/summary.json','oracle_matched_scale_cpu/*/summary.json']}
    ]


def render(root,d):
    rows=[]
    for key,group in sorted(d['groups'].items()):
        env,method=key.split('::');matched=pct(mean_phase(group,'oracle_matched_scale_cpu')) if 'oracle_matched_scale_cpu' in group else '—'
        rows.append(f"| {env.split('-')[0]} | {method.upper()} | {pct(mean_native(group))} | {pct(mean_phase(group,'oracle_route_cpu'))} | {matched} |")
    table='\n'.join(rows)
    alias_rows=[]
    for key,group in sorted(d['groups'].items()):
        if 'goal_alias_cpu' not in group:continue
        rs=group['goal_alias_cpu'];alias_rows.append(f"| {key.split('-')[0]} / {key.split('::')[1].upper()} | {sum(x['rescued'] for x in rs)} | {sum(x['harmed'] for x in rs)} | {np.mean([x['delta_pp'] for x in rs]):+.2f} pp |")
    alias_table='\n'.join(alias_rows)
    score_rows=[]
    score_groups=defaultdict(list)
    for job,x in d['goal_alias_scores'].items():
        method,env,_=job.split('__');score_groups[(env,method)].append(x)
    for (env,method),xs in sorted(score_groups.items()):
        n=sum(x['n'] for x in xs);disc=sum(x['discordant_nontie_pairs'] for x in xs)
        score_rows.append(f"| {env.split('-')[0]} / {method.upper()} | {pct(sum(x['native_successes'] for x in xs)/n)} | {pct(sum(x['value_selected_successes'] for x in xs)/n)} | {pct(sum(x['two_branch_oracle_successes'] for x in xs)/n)} | {pct(sum(x['correct_on_discordant_nonties'] for x in xs)/disc) if disc else '无可比对'} |")
    score_table='\n'.join(score_rows)
    text=f'''# Offline GCRL 强基线：checkpoint 失败机制诊断

日期：2026-11-15。范围：AntMaze、HumanoidMaze、PointMaze 的 giant-navigate；5种方法，33个已完成1M checkpoint，训练seed0/1/2。所有结论来自本轮模型查询或模拟器实验，未进行训练更新。

## 1. 最重要的发现

1. **高层/长程决策存在可被干预解除的缺口。** 保持同一已训控制器，地图路线指令把 CoGHP PointMaze 从63.3%提高到98.9%，HIQL Humanoid从15.1%提高到94.9%。这证明这些具体失败不是单凭“机器人不会动”可以解释的。
2. **地图正确不等于oracle接口正确。** PointMaze HIQL/OTA的格心指令几乎失败，但局部动作见证说明它们能完成许多近目标；改变前视尺度后明显恢复。必须区分规划、条件控制域和接口失配。
3. **结构正确、全局value排序好，仍可能在闭环中停滞。** QRL/MQE准度量检查通过，PointMaze粗粒度几何排序接近100%；在选定失败状态上，一步Q贪心、真实转移+学习V贪心和较长地图前缀却产生不同结果。
4. **任务等价的goal描述会交换一批成功与失败。** 非XY分量不改变环境目标，却能大幅改变某些模型的轨迹；固定一个canonical goal并非通用修复。
5. **尚未发现一个统一解释或“HRM必然有效”的证据。** 已找到值得研究的具体接口与闭环失效；剩余原因和替代解释在各节及假设台账中明确保留。

## 2. 范围、可靠性与协议

先清点了81个giant模型（9方法×3环境×3seed），排除GCBC等近零表现的方法专门分析。Ant选OTA/CoGHP/HIQL，Humanoid选OTA/MQE及HIQL配对参照，Point选MQE/QRL/OTA/CoGHP/HIQL。CoGHP Humanoid为原campaign中未调优迁移、成绩很低，未作为本轮主分析对象。

**原实验的训练后端是GPU，正式评测后端是CPU。** 初期漏读这一配置，生成了GPU闭环结果；发现差异后停止该批次，将其保留为后端敏感性对照。最终33个模型的 **8,250个回合，成功标记和回合长度均与原始eval_episodes.csv逐项一致**，关键结论使用CPU配对执行。另用GPU进行批量critic查询，按每卡最多两个进程调度。GPU/CPU差异不被当成方法的科学缺陷。[更正记录](protocol_correction.json)

本轮累计 **{d['benchmark_format_rollouts']:,} 个原任务格式的评估回合**（包括原策略和多组诊断条件），另有局部可达见证、动作反事实和静态查询。主比较使用1M单个checkpoint，不混用原campaign的80/90/100万步均值；3个训练seed分别保留。Oracle结果是特权诊断，不能作为新方法的正式分数或95%上界。

所有原checkpoint与冻结源码只读；参数/配置/源码哈希均记录。实验记录、完整观测/动作轨迹、配置与冻结诊断源码位于本目录；代码入口和重现命令见 [REPRODUCE.md](REPRODUCE.md)。独立验证覆盖30,000条完整任务轨迹与36,839,458个环境步；2个结束位置处于float32记录的目标边界容差内，验证保留了这一舍入限制。

## 3. 同一控制器获得路线信息后发生什么

| 环境 | 方法 | 原策略 | 格心路线oracle | 4m连续前视oracle（Point） |
|---|---|---:|---:|---:|
{table}

数值为3个训练seed均值，每seed5任务×50回合。每对回合的初始观测、最终目标、环境seed、policy随机流均逐项核对相同。路线oracle只改变指令：HIQL/OTA使用同一个low actor，CoGHP注入编码后的参考chain，QRL/MQE改用局部目标查询同一个actor。

![路线干预](analysis/figures/01_route_interventions.png)

**已证实的事实：** 多个模型在无需重新训练控制器的情况下，有显著可恢复空间。Ant三方法约提升16个百分点；Humanoid的OTA从90.0%到94.9%，其余约5%的失败仍未全部定位；HIQL Humanoid的改善更大。CoGHP Point接近99%的正例尤其适合继续做高层输出的因果分析。

**解释边界：** oracle同时带来地图知识与不同子目标分布；它不隔离“缺拓扑知识”与“high actor训练/泛化差”。负oracle结果也可能来自命令跨度或表示接口，不能直接判low actor无能。Point QRL的4m结果为三个seed **100%/100%/74.4%**，不能用两个成功seed声称已普遍解决。

## 4. 用真实动作见证校验局部控制，排除无效oracle解释

每个环境取共同的48个heldout起点，分别执行25/50个原数据动作，在**当前冻结模拟器**中构造真实端点；再重新初始化、重放动作，逐例确认目标确实可达。然后比较完整策略和“真实目标直接交给同一low actor”。控制预算为见证长度的4倍，并记录H/2H/4H内成功。

PointMaze结果很有辨识力：HIQL的low在25步目标上67/72次成功，50步目标上31/72；OTA分别69/72、25/72。完整层次策略在这两组却约96%–97%成功。CoGHP两组均72/72。分母是共同24个目标×3个模型seed，不能当72个独立训练重复。

![目标尺度](analysis/figures/02_local_goal_scale.png)

进一步沿相同目标方向改变距离，目标先由实际参考动作验证可达。HIQL/OTA直接low在较远目标上下降，而完整策略更稳；因此low不是对任意物理目标都等价可靠的接口。Point两者训练subgoal_steps=25，而CoGHP配方不同，不能将差异单独归因于网络结构。

格心oracle的目标距离会随位置变化；2m连续前视未普遍恢复，按本轮25步见证位移中位数约3.81m启发设置4m前视后，HIQL/OTA提升到61.6%/70.3%。**这是目标跨度与闭环接口耦合的证据，并未证明“只要匹配距离就全部解决”。** 位置、转弯上下文也随前视改变。Low接口已独立核验：显式goal_rep+goal_encoded与物理目标路径输出一致，排除了该实现接口误读。[接口核验](preflight/low_interface_verification.json)

尺度实验的参考控制可能沿障碍物滑动；它证明目标可达，不证明最短路或严格直线。原记录中的wrong_initial_direction仅表示动作初始投影背离目标方向，不作为“动作必然错误”的证据。

## 5. PointMaze：为什么全局value看起来好，策略仍失败

准度量的非负性、自距离和三角关系在本轮检查中没有发现违反。QRL/MQE的PointMaze粗几何排序约99.8%/100%，但该探针比较的是相差至少4格的真实状态，不能保证局部边界或当前策略访问状态上的排序准确。

我们先对6个QRL/MQE模型分别执行2,560个真实状态—目标查询，比较演员动作、模型Q排序、真实模拟器一步后继上的学习V排序；随后从原回合中按固定规则选取 **QRL 14个失败、MQE 21个失败**，另保留成功案例作控制。只改变前25或100步，再恢复原策略，总episode预算不变，原策略重放全部核对一致。

![短前缀反事实](analysis/figures/03_prefix_counterfactuals.png)

QRL的14个失败中，100步地图前缀救回12个；自己的模型Q贪心救回4个；真实一步转移+学习V贪心救回1个；三次随机扰动分别救回4/4/3个；倍速前缀救回0个。地图25步前缀只救回8个。MQE对应21个失败中，地图100步救回7个，而模型Q贪心为0个，说明两个方法的失效并不相同。

这些是**选定失败的救回率，不是总体成功率**。还记录了原成功案例被损害的情况：MQE地图100步干预损害1/14个原成功案例；QRL模型Q与真实转移V的100步干预各损害1/13。随机控制匹配步数和动作边界，没有匹配净位移；尚未排除更强的无模型逃逸策略。

![代表路径](analysis/figures/05_selected_trajectory.png)

本轮支持“局部偏好/策略提取与持续路线纠正存在缺口”，但不支持把全部问题归结为一步动力学模型错误。真实一步转移臂仍使用学习V，它不是true-value oracle。选定案例没有通过完整物理状态的精确非目标固定点判定，因此只称观察到停滞/徘徊，不声称已经证明无限期吸收陷阱。

统一将Point动作乘2也没有跨seed一致收益：QRL的平均成功率略降，MQE仅小幅变化。因此“只是走得不够快”不能作为通用解释；它不排除某些回合受时间预算影响。

## 6. 一个有环境真值支持的敏感性：任务等价goal描述

冻结环境的成功判据只依赖XY位置。我们保持实际目标XY、初始物理状态和随机流不变，仅用预先固定的另一个有效goal observation替换非XY分量。Point的观测只有XY，静态对照变化为零。

| 环境 / 方法 | 救回原失败 | 损害原成功 | 净变化（每组750回合） |
|---|---:|---:|---:|
{alias_table}

![目标描述敏感性](analysis/figures/04_goal_alias.png)

MQE Humanoid有181个原失败被救回，同时181个原成功变为失败，净均值不变。这是“只换任务无关输入即可交换结果”的直接证据；也说明固定一个goal姿态不是可靠修复。不同动作可以同样最优，故动作变化本身不构成缺陷；这里进一步观察的是相同任务的实际结果变化。

利用已执行的双分支结果，再检验当前value能否在episode开始时选出更可靠分支（近似并列时保留原分支）：

| 环境 / 方法 | 原策略 | value选择双分支 | 双分支事后oracle | 不同结局且非并列时选对率 |
|---|---:|---:|---:|---:|
{score_table}

这是预定义max-value规则的事后反事实核算，不增加环境rollout；评分在GPU上查询，两个实际分支均按原CPU协议执行。现有value不一定是该分支策略的on-policy value，选择不佳不能直接解释成Bellman实现错误。事后oracle使用实际结局，只表示两个分支的恢复空间，不能部署。

## 7. 对研究方向的含义

**最值得优先研究的是高层决策与执行接口之间的可验证改进。** CoGHP Point、HIQL Humanoid的oracle差距给出了具体可恢复对象；Point的局部贪心与较长定向干预差异提示，单个即时评分并不自动形成持续有效的方案。HRM可以作为递归方案修正的候选，但本轮没有训练HRM，也没有证明必须用HRM才能解决。

下一轮高价值实验：

1. 在同一失败状态上提供经执行验证的候选，分开测“候选生成缺失”“评分选错”和“选对却执行失败”。优先CoGHP Point和HIQL Humanoid，保持low不变。
2. 在Point上比较相同信息预算的多步搜索、反馈式迭代网络和更强的无模型逃逸控制；检验提升是否来自跨步组合，而不是更大候选池或额外oracle。
3. 标定high/low接口的条件可达域和时间尺度；训练期变量时间跨度、goal表示与动作监督的对齐属于后续设计，正式训练前另行审批。
4. 检验任务等价goal的一致性正则或表示选择，并与相同大小随机扰动比较。先验证是否提升平均表现与稳健性，避免把敏感性直接包装成算法改进。

本轮没有证明某个数学原理整体错误，也没有完全解释所有剩余失败。Oracle中的特权信息、有限候选动作、探索性自适应选择、只有3个训练seed，以及几何代理与真实动力学回报的差别，都是结论边界。[逐假设台账](analysis/hypothesis_ledger.json)

进一步的研究问题与评价定义见 [HRM 如何承担可检验的规划任务](RESEARCH_DIRECTION.md)。该文件是根据本轮证据提出的设计建议，未将公式或HRM假设作为已经验证的新方法。

## 8. 证据与复现入口

- [机器可读汇总与全部seed配对结果](analysis/aggregate.json)
- [实验清点与输入身份](inventory.json)
- [初始竞争假设/配置](config.json)；[CPU协议更正](config.cpu.json)
- [独立验证结果](analysis/verification.json)
- [复现说明](REPRODUCE.md)
- [研究问题与评价定义](RESEARCH_DIRECTION.md)

本报告是分析结果；原始baseline目录、checkpoint、正式配置与历史分数均保留。原数据Ant单步重放仍有小偏差，原因未完全隔离；本轮局部见证在当前模拟器重新构造端点并复验，避免把原数据端点误当必达真值。
'''
    (root/'REPORT.md').write_text(text)
    write(root/'analysis/hypothesis_ledger.json',{'created_at':stamp(),'initial_hypotheses':'config.json',
        'study_type':'Exploratory checkpoint diagnosis with evidence-driven follow-ups, not independent confirmatory testing.',
        'experiments':ledger(d)})


def render_html(root):
    from markdown_it import MarkdownIt
    from html import escape
    markdown=MarkdownIt('commonmark').enable('table')
    for name in ('REPORT','REPRODUCE','RESEARCH_DIRECTION'):
        source=root/(name+'.md')
        if not source.exists():continue
        body=markdown.render(source.read_text())
        for target in ('REPORT','REPRODUCE','RESEARCH_DIRECTION'):
            body=body.replace('href="'+target+'.md"','href="'+target+'.html"')
        html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>'''+escape(name)+'''</title>
<style>body{max-width:1120px;margin:40px auto;padding:0 24px 60px;font:16px/1.85 system-ui,"Noto Sans CJK SC",sans-serif;color:#20313b;background:#fff}h1{font-size:30px;line-height:1.4}h2{margin-top:2em;font-size:23px}img{max-width:100%;height:auto}table{border-collapse:collapse;display:block;overflow:auto;font-size:14px}th,td{padding:8px 12px;border-bottom:1px solid #dbe2e6;white-space:nowrap}th{background:#eff5f6}a{color:#146b82}pre{overflow:auto;background:#eff3f5;padding:18px;font-size:13px;line-height:1.6}code{font-family:monospace}li{margin:.35em 0}@media print{body{max-width:none;margin:0;font-size:11pt}img,table{break-inside:avoid}}</style>
<body>'''+body+'</body></html>'
        (root/(name+'.html')).write_text(html)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);args=p.parse_args();root=args.campaign.resolve()
    d=aggregate(root);geometry=environment_geometry(root);figures(root,d,geometry);render(root,d);render_html(root)
    print(root/'REPORT.md')


if __name__=='__main__':main()
