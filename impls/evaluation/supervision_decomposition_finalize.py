"""Final source/resource ledger, readable findings and requirement completion audit."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from impls.utils.baseline_support import read,write,sha,stamp
from impls.utils.ogpc_sources import ogpc_root
from impls.utils.supervision_sources import verify_snapshot

STUDIES=['A','SPOOL4','C_reuse','C_action','C_bank','C_bank_action']
EXPECTED={'A':12000,'SPOOL4':4500,'C_reuse':11250,'C_action':4500,'C_bank':3528,'C_bank_action':1176}


def source_audit(root):
    root=Path(root);rows=[]
    for manifest in sorted(root.rglob('*source*manifest.json')):
        if 'resource_replay' in manifest.parts:continue
        source=manifest.parent/manifest.name.removesuffix('_manifest.json')
        data=read(manifest)
        evidence=verify_snapshot(source,manifest)
        rows.append({'manifest':str(manifest.relative_to(root)),'sha256':sha(manifest),'files':len(data),'verified_using':evidence})
    campaign=read(root/'campaign.json')
    for name,key in [('config.json','config_sha256'),('protocol.json','protocol_sha256'),('jobs.json','job_registry_sha256'),('source_manifest.json','source_manifest_sha256')]:
        if sha(root/name)!=campaign[key]:raise ValueError('Core registration changed:'+name)
    for ext in (root/'extensions').iterdir():
        for name in ['registration.json','bank_registration.json']:
            path=ext/name
            if path.exists():
                for relative,digest in read(path).items():
                    if sha(ext/relative)!=digest:raise ValueError('Extension registration changed:'+str(ext/relative))
    cfg=read(root/'config.json')
    for name,key in [('queries.npz','query_sha256'),('graph.npz','graph_sha256')]:
        if sha(root/'inputs'/name)!=cfg[key]:raise ValueError('Shared input changed')
    if sha(ogpc_root()/read(root/'protocol.json')['design'])!=read(root/'protocol.json')['design_sha256']:
        raise ValueError('Original requested design changed')
    result={'passed':True,'verified_at':stamp(),'source_snapshots':rows,'shared_input_hashes_match':True,
            'core_and_extension_registrations_match':True,'original_requested_design_unchanged':True}
    write(root/'analysis/final_source_audit.json',result);return result


def resource_ledger(root):
    root=Path(root);entries=[];evaluation_rows=[];training=[];old_reproductions=0
    for study in STUDIES:
        base=root if study=='A' else root/'extensions'/study
        if read(base/'launcher.json')['status']!='completed':raise ValueError('Study launcher unfinished:'+study)
        for job in read(base/'jobs.json'):
            out=root/job['output']
            if read(out/'status.json')['status']!='completed':raise ValueError('Required job unfinished:'+job['id'])
            if job['kind']=='eval':
                s=read(out/'summary.json');evaluation_rows.append({'study':study,'job':job['id'],'episodes':s['episodes'],
                    'steps':s['physical_policy_queries'],'wall_seconds':s['wall_seconds'],
                    'user_cpu_seconds':s.get('process_user_cpu_seconds'),'system_cpu_seconds':s.get('process_system_cpu_seconds'),
                    'peak_rss_kib':s.get('process_peak_rss_kib'),'scope':'Original timed evaluation region; excludes some model-loading setup.'})
            elif job['kind'] in ['train','action_train']:
                s=read(out/'summary.json');training.append({'study':study,'job':job['id'],'updates':s['updates'],
                    'gpu_uuid':s['visible_gpu_uuid'],'timed_region_seconds':s['wall_seconds'],
                    'peak_rss_kib':s.get('process_peak_rss_kib',s.get('peak_rss_kib')),
                    'JAX_allocator_peak_bytes':s.get('device_memory_stats',{}).get('peak_bytes_in_use'),
                    'minibatch_examples':s['query_examples_seen']})
            elif job['kind']=='cpu_preflight':old_reproductions+=read(out/'summary.json')['cases']
    for member in range(3):
        s=read(root/'jobs'/f'dynamics__member{member}'/'summary.json')
        training.append({'study':'B','job':f'dynamics__member{member}','updates':s['updates'],'gpu_uuid':s['visible_gpu_uuid'],
            'timed_region_seconds':s['wall_seconds'],'peak_rss_kib':s['peak_rss_kib'],
            'JAX_allocator_peak_bytes':s['device_memory_stats'].get('peak_bytes_in_use'),'minibatch_examples':s['query_examples_seen']})
    for p in sorted((root/'labels').glob('ACTION_G4__*/metadata.json')):
        s=read(p);entries.append({'category':'action_teacher_generation','model':s['model'],'wall_seconds':s['wall_seconds'],
            'user_cpu_seconds':s['process_user_cpu_seconds'],'system_cpu_seconds':s['process_system_cpu_seconds'],
            'peak_rss_kib':s['peak_rss_kib'],'executor_queries_including_padding_and_probes':s['executor_queries_including_padding_and_probes']})
    for condition in ['TA4','W4','LE4','S4','G4','SPOOL4']:
        s=read(root/'labels'/condition/'metadata.json');entries.append({'category':'label_preprocessing','condition':condition,
            'original_timed_seconds':s['seconds'],'queries':s['queries'],'original_peak_rss_kib':s.get('extra',{}).get('peak_rss_kib')})
    entries.append({'category':'graph_cache','original_timed_seconds':read(root/'labels/graph/summary.json')['seconds']})
    entries.append({'category':'new_task_bank','original_timed_seconds':read(root/'extensions/C_bank/bank.json')['seconds'],
                    'peak_rss_kib':read(root/'extensions/C_bank/bank.json')['peak_rss_kib']})
    replay=read(root/'analysis/resource_replay/verification.json')
    if not replay['passed']:raise ValueError('Resource replay not verified')
    reproduced=[x['profile'] for x in replay['checked']]
    by_gpu=defaultdict(float)
    for row in training:by_gpu[row['gpu_uuid']]+=row['timed_region_seconds']
    official={s:sum(r['episodes'] for r in evaluation_rows if r['study']==s) for s in STUDIES}
    if official!=EXPECTED:raise ValueError('Scientific evaluation count differs from registered/fixed-bank scope')
    b_source=[read(p) for p in (root/'evaluations').glob('snapshots__*/summary.json')]
    b_branches=[read(p) for p in (root/'evaluations').glob('counterfactuals__*/summary.json')]
    bytes_main=sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and not p.is_symlink() and 'resource_replay' not in p.parts)
    bytes_replay=sum(p.stat().st_size for p in (root/'analysis/resource_replay').rglob('*') if p.is_file() and not p.is_symlink())
    result={'created_at':stamp(),'training_networks':len(training),'training_updates':sum(x['updates'] for x in training),
        'additional_numerical_parity_updates':512,'training':training,'training_GPU_assigned_timed_seconds':dict(by_gpu),
        'GPU_time_scope':'Measured update/fit regions while bound to the listed GPU, not CUDA active-kernel profiling or equal-FLOP comparisons; some loading/startup is excluded. JAX allocator peaks exclude driver/graphics context.',
        'official_task_episodes_by_study':official,'official_task_episodes':sum(official.values()),
        'official_environment_steps':sum(x['steps'] for x in evaluation_rows),'official_evaluation_regions':evaluation_rows,
        'old_full_episode_reproduction_cases':old_reproductions,'preprocessing_and_teacher_generation':entries,
        'B_original_diagnostics':{'source_episodes':sum(x['source_episodes'] for x in b_source),'snapshots':sum(x['snapshots'] for x in b_source),
            'source_environment_steps':sum(x['environment_steps_source'] for x in b_source),
            'source_same_action_replay_steps':sum(x['environment_steps_replay'] for x in b_source),
            'candidate_branches':sum(x['candidate_branches'] for x in b_branches),'full_continuation_branches':sum(x['full_continuation_branches'] for x in b_branches),
            'branch_environment_steps':sum(x['physical_resources']['physical_environment_steps'] for x in b_branches),
            'branch_model_transition_calls_including_padding':sum(x['prediction_resources']['model_transition_calls_including_padding_and_absorbed_rows'] for x in b_branches)},
        'B_recorded_action_model_diagnostics':[{'implementation':folder,
            **{k:read(root/'extensions/B'/folder/'summary.json')[k] for k in ['backend','wall_seconds','model_transition_predictions']}}
            for folder in ['recorded_action_diagnostics','recorded_action_diagnostics_cpu16']],
        'resource_replay_profiles':reproduced,'resource_replay_total_wall_worker_seconds':sum(x['wall_seconds'] for x in reproduced),
        'resource_replay_total_CPU_seconds':sum(x['user_cpu_seconds']+x['system_cpu_seconds'] for x in reproduced),
        'maximum_recorded_or_replayed_RSS_kib':max([x['peak_rss_kib'] for x in reproduced]+[x['peak_rss_kib'] or 0 for x in training]+[x['peak_rss_kib'] or 0 for x in evaluation_rows]),
        'storage_bytes_excluding_resource_replay':bytes_main,'resource_replay_storage_bytes':bytes_replay,
        'verification_scope':'Resource replays repeat the same labels/source snapshots/branches; exact scientific outputs were checked, and they do not increase sample counts. Read-only audits and report rendering are verification overhead, not an independent method score. Existing1M baseline training is reused and not included as new updates.'}
    write(root/'analysis/resource_ledger.json',result);return result


def figures(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);out=root/'analysis/figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    colors=['#64748b','#d48a37','#2d7f83','#a25178']
    def bars(ax,names,means,seeds):
        x=np.arange(len(names));ax.bar(x,np.asarray(means)*100,color=[colors[i%len(colors)] for i in x],alpha=.8)
        for i,values in enumerate(seeds):ax.scatter(i+np.linspace(-.12,.12,len(values)),np.asarray(values)*100,s=14,color='#162432',zorder=3)
        ax.set_xticks(x,names,rotation=35,ha='right');ax.set_ylim(0,106);ax.set_ylabel('Success (%)');ax.grid(axis='y',alpha=.15)
    a=read(root/'analysis/paired_statistics_confirmation.json');s=read(root/'analysis/paired_statistics_SPOOL4_confirmation.json')
    fig,axes=plt.subplots(2,2,figsize=(12,7),gridspec_kw={'width_ratios':[2.2,1]})
    for row,m in enumerate(['coghp','gcivl']):
        for col,data in enumerate([a,s]):
            d=data['executors'][m];names=list(d['mean_success']);bars(axes[row,col],names,[d['mean_success'][c] for c in names],[list(d['seed_success'][c].values()) for c in names])
            axes[row,col].set_title(m.upper()+(' | A: episodes100-139' if col==0 else ' | single-record:150-189'))
    fig.suptitle('Supervision decomposition | each bar:3 models,600 episodes; dots:model means');fig.tight_layout();fig.savefig(out/'supervision_decomposition.png');plt.close(fig)
    a=read(root/'analysis/paired_statistics_C_action_confirmation.json');fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,m in zip(axes,['coghp','gcivl']):
        d=a['executors'][m];names=['NATIVE','G4','ACTION_G4'];bars(ax,['Native','Outer G4','Direct action'],[d['mean_success'][c] for c in names],[list(d['seed_success'][c].values()) for c in names]);ax.set_title(m.upper())
    fig.suptitle('Interface comparison | episodes310-349;600 episodes/bar');fig.tight_layout();fig.savefig(out/'direct_action_interface.png');plt.close(fig)
    bank=read(root/'analysis/paired_statistics_C_bank_with_action.json');fig,axes=plt.subplots(1,2,figsize=(10,4))
    names=['NATIVE','SPOOL4','G4','ACTION_G4'];x=np.arange(4)
    for ax,m in zip(axes,['coghp','gcivl']):
        for offset,label,color in [(-.18,'covered_1m','#2d7f83'),(.18,'uncovered_1m','#d48a37')]:
            rates=[bank['executors'][m][label]['mean_success'][c]*100 for c in names]
            ax.bar(x+offset,rates,width=.35,color=color,label='Ordered record' if label=='covered_1m' else 'No ordered record')
        ax.set_xticks(x,['Native','SPOOL4','G4','Direct*']);ax.set_ylim(0,106);ax.set_ylabel('Success (%)');ax.set_title(m.upper());ax.grid(axis='y',alpha=.15)
    axes[0].legend(fontsize=8);fig.suptitle('Fixed new bank |98 directed pairs/class x3 models;*additional direct arm');fig.tight_layout();fig.savefig(out/'new_task_bank.png');plt.close(fig)
    return [str(p.relative_to(root)) for p in sorted(out.glob('*.png'))]


def report(root):
    root=Path(root);a=read(root/'analysis/paired_statistics_confirmation.json');sp=read(root/'analysis/paired_statistics_SPOOL4_confirmation.json')
    reuse=read(root/'analysis/paired_statistics_C_reuse_confirmation.json');direct=read(root/'analysis/paired_statistics_C_action_confirmation.json')
    bank=read(root/'analysis/paired_statistics_C_bank_with_action.json');b=read(root/'analysis/B_counterfactual_results.json');res=read(root/'analysis/resource_ledger.json')
    figures(root)
    text=['# 从路线监督到直接动作策略：第4轮监督拆分实验', '', '日期：2026年11月18日。范围：OGBench PointMaze-Giant，同一地图、原始1M执行器。本文汇总固定阶段A、SPOOL4、执行后果诊断和阶段C；不把不同回合集合拼成一条学习曲线。', '',
        '**本轮最强结果来自把规划监督转成动作监督。** 图路线给出子目标，冻结的完整策略把它转换成动作，再让普通MLP从当前状态和最终目标直接预测动作。GCIVL来源的直接学生在官方任务达到99.8%，在新的196对任务bank达到98.5%。这不是只更换网络结构：训练目标已经由原始行为动作变成了规划诱导的教师动作。', '',
        'CoGHP来源的直接学生对应为97.2%和95.1%。相对外层G4，CoGHP的均值提高，但并非每个seed都提高；GCIVL的三个seed均提高。以下逐项说明证据及尚未识别的机制。', '',
        '## 1. 做了什么', '',
        '所有路线学生共用500000训练查询和20000验证查询，输入为归一化的位置s、最终目标g及g−s。路线回归和直接动作学生都使用三层256单元GELU MLP、133890参数、Adam学习率0.0003、batch256、30000次更新，保存10000与30000步，主比较固定后者。相同seed共享初始化和逐批查询序列。', '',
        'NATIVE是原完整策略。T25模仿原记录未来25步的位置；TA4沿原记录走到累计4米；W4把记录转换成0.5米节点路线并保留循环；LE4消除同片段中的抽象循环；S4在查询所属完整记录的边集合里搜索；G4在全部500条记录的边集合里搜索。GLEGACY复用上一轮的最近节点附着版本。新臂共享实际分箱附着、边代价、等价路径规则和4米读出。', '',
        'SPOOL4穷举全部500条记录，各自只能在一条记录的边集合中构造完整路线，然后选代价最小者。它比只看查询所属记录的S4更强，但仍不允许一次教师路线混用不同记录的边。每步重规划和学生泛化仍可能组合不同记录的信息，不能把SPOOL4叫作“整段执行只来自一条原始轨迹”。', '',
        '这些外层网络调用的是原完整策略，层次方法内部的高层仍在工作。地图只用于诊断和新任务分层；图、标签及教师动作均从原训练数据和冻结策略产生。评估保持原始成功半径1米和1000步预算。', '',
        '## 2. 目标尺度与简单轨迹整理没有解释主要收益', '',
        '阶段A确认：每格3个模型seed、600回合，回合100–139。', '', '| 条件 | CoGHP | GCIVL |','|---|---:|---:|']
    for c in a['executors']['coghp']['mean_success']:
        text.append(f'| {c} | {a["executors"]["coghp"]["mean_success"][c]*100:.1f}% | {a["executors"]["gcivl"]["mean_success"][c]*100:.1f}% |')
    text+=['', 'TA4仍为零，说明本组失败不能只靠把25步换成4米来解决。循环消除和单记录搜索有局部收益，但都没有保留G4的大部分收益。按预设recovery公式，S4在CoGHP中甚至低于NATIVE；GCIVL的S4仅恢复约32.3%的G4增量。', '',
        'G4与GLEGACY只差共同附着规则等已登记细节；CoGHP确认相差−1.8个百分点，GCIVL基本相同。旧标签、训练更新和旧回合均先通过复现，再执行全部固定条件；没有根据初筛删除低分臂。', '',
        '## 3. 选择更好的单记录贡献很大，跨记录组合的增量依赖执行器', '',
        'SPOOL4确认：每格3seed、600回合，回合150–189，须与阶段A分开比较。', '',
        '| 执行器 | S4 | SPOOL4 | G4 | G4−SPOOL4：配对95%区间 |','|---|---:|---:|---:|---|']
    for m,d in sp['executors'].items():
        v=d['mean_success'];c=d['primary_contrasts'][1];ci=c['conditional_paired_ci95_pp']
        text.append(f'| {m} | {100*v["S4"]:.1f}% | {100*v["SPOOL4"]:.1f}% | {100*v["G4"]:.1f}% | {c["difference_pp"]:+.1f}pp [{ci[0]:+.1f}, {ci[1]:+.1f}] |')
    text+=['', 'SPOOL4相对S4提高70.5／62.3个百分点。原先G4相对S4的巨大差距，大部分不能直接叫作“跨轨迹拼接”。CoGHP中G4仍有约12个百分点的额外收益，三个seed均提高；GCIVL反而由SPOOL4取得更高均值，且seed表现有异质性。这是在固定抽象、学生和执行器下的系统对照，包含标签拟合与闭环适配。', '',
        '![监督拆分](analysis/figures/supervision_decomposition.png)', '',
        '## 4. 监督更一致、更容易拟合；错误机制仍需区别', '',
        'G4相对S4的平均标签变化约1.84米，在两者都离当前状态超过1米的查询中约16.2%方向相差超过90度。变化主要不在近最终目标处：当前状态距最终目标≤1米时平均变化仅0.032米，其他查询约1.98米。它也没有只集中在高循环删除率或地图岔口。', '',
        '对各自标签的平均拟合误差，TA4约2.42米、W4约2.28米、LE4约1.78米、S4约1.68米、G4约0.46米；训练和验证误差接近。相近(s,g)下G4更一致，但路径质量、目标模式和可学习性同时变化；没有用匹配候选的多模式训练对照证明“一致性本身”是唯一原因。', '',
        '轨迹诊断显示，G4失败回合中的外层命令有较高比例落入地图墙格或越界：CoGHP约57.4%、GCIVL约74.5%；成功回合约3.5%、2.7%。这是按每25步加末步抽样、再按回合平均的关联，不是对失败起因的因果定位，也不是完整动力学合法性检验。NATIVE记录的是最终goal输入，不能据此分析其内部高层指令。', '',
        '将在线状态与训练查询的1米联合分箱关联时，匹配覆盖很低，例如G4约5%–9%的采样点；因此不能凭少量匹配把训练标签分歧直接解释为全部闭环失败。命令变化、重复访问、岔口与弱支持分层均保存在[区域诊断](analysis/label_and_rollout_regions.json)。', '',
        '## 5. 执行后果模型可排序，但当前候选空间没有带来大的任务收益', '',
        '三成员动力学模型各训练50000次更新。按完整episode划分400/50/50用于拟合、校准、测试；模型输入当前XY与动作，预测下一XY。1、5、10、25步均自由展开。记录动作上的25步平均误差约1.6厘米；当前策略动作分布下的候选端点误差明显更大，二者没有混用。', '',
        '按预定规则采集1200个完整物理快照，开发/确认各600；全部经原动作重放核验。每个快照使用相同8候选，完成9600个短前缀分支，并从预定快照完成1920个完整剩余任务续接。前缀保持物理目标25步、策略每步重新出动作；未到达子目标本身不算失败。原最终目标和剩余预算不变。', '',
        'PG0按候选位置的几何距离排序，PM0按预测的执行终点排序；PG1与PM1共用模型可靠性筛选。确认集120个完整续接快照中，G4、PG0、PG1、PM0、PM1均成功95次，同候选事后最优为96次。这是特定候选、前缀、剩余预算和G4续接条件的诊断空间，不是所有规划方法的上限。完整续接的预定子集还将任务与执行阶段部分关联，不能据此单独识别阶段效应。', '',
        '不筛选时，几何选择距短程oracle的平均代价差约0.030米，预测选择约0.013米；预测top1与oracle并列最优约98.5%，但任务收益空间很小。筛选后约28.7%的确认快照没有候选通过，PG1／PM1的平均代价差反而约1.10／0.91米。当前筛选会删去有用候选。', '',
        'PM1相对PG1的真实终点改善，开发集0.0026米、确认集0.191米，未达到两集均≥0.25米的预定门槛；完整续接均值也没提高。因此没有进行默认12个学生和大规模模型标签传播。失败记录、四种评分/筛选条件和所有oracle结果均保留。', '',
        'CPU与GPU展开在25步后最大约1.5毫米的差异曾触发数值预检。在尚未产生候选分支结局时，保留失败输出并用相同模型、数据和分位数规则重算CPU16批次校准；随后的250窗口检查逐位一致。该修订没有放宽收益门槛。', '',
        '## 6. 可复用到多种算法，但并不普遍提高', '',
        '每格3seed、600确认回合，260–299。全部五种方法和三个条件均执行。', '',
        '| 执行器 | NATIVE | SPOOL4 | G4 |','|---|---:|---:|---:|']
    for m,d in reuse['executors'].items():
        v=d['mean_success'];text.append(f'| {m} | {100*v["NATIVE"]:.1f}% | {100*v["SPOOL4"]:.1f}% | {100*v["G4"]:.1f}% |')
    text+=['', 'CRL两种路线回归都退步，说明“监督生成器可复用”与“任何固定执行器都会从同一种目标转换中受益”是不同结论。该负结果未被删除。', '',
        '## 7. 直接动作蒸馏是本轮最强成果', '',
        '训练时，用真实数据状态s与精确G4教师子目标u*查询冻结完整策略，得到a*=π(s,u*)；学生从(s,原最终g)预测a*。原数据动作单独保存，不作为学生目标。推断时直接输出动作，不调用原执行器。统一评估适配器仍会加载原模型作环境/元数据参照，因此没有把当前进程RSS宣称为精简部署的内存。', '',
        '官方确认：每格3seed、600回合，310–349。', '',
        '| 来源执行器 | NATIVE | 外层G4 | 直接动作 | 直接动作的三个seed |','|---|---:|---:|---:|---|']
    for m,d in direct['executors'].items():
        v=d['mean_success'];seeds='/'.join(f'{100*x:.1f}' for x in d['seed_success']['ACTION_G4'].values())
        text.append(f'| {m} | {100*v["NATIVE"]:.1f}% | {100*v["G4"]:.1f}% | {100*v["ACTION_G4"]:.1f}% | {seeds}% |')
    text+=['', 'GCIVL相对外层G4提高13.8个百分点，三个seed均提高，配对救回83回合、损害0回合。CoGHP平均提高2.0个百分点，但逐seed差异为+11、−1、−4个百分点，不能称为各seed都优于外层。', '',
        '![直接动作接口](analysis/figures/direct_action_interface.png)', '',
        '**更高成功率不是因为静态教师动作误差更小。** 在18566个仍未满足目标的留出查询上，CoGHP外层G4的动作误差约0.086、直接学生约0.134；GCIVL约0.056与0.158。误差采用同一教师动作、同一输入及随机键的动作L2，避免把米与动作单位比较。直接学生拟合更不精确却闭环更好，提示需要继续研究连续决策稳定性和访问分布；当前实验没有唯一分离这些原因。', '',
        '## 8. 新任务组合仍保留收益', '',
        '在7224个新有向拓扑位置对中，99对没有1米单记录有序覆盖，其中98对能满足预定图距离、起终点密度和路径弱边支持的匹配条件。因此使用196对——有覆盖/无覆盖各98。两个独立最大匹配实现确认不足100，未放宽条件补齐。每个有向拓扑对只取一次，排除旧100对和官方任务的拓扑对，以及训练/验证中的精确索引对；0.5米、0.25米敏感性另行报告。', '',
        '下表每格3seed×196对＝588回合。直接动作列是由官方结果触发的追加检验，固定原模型和bank，不作为最初预登记bank条件。', '',
        '| 来源执行器 | NATIVE | SPOOL4 | G4 | 直接动作（追加） |','|---|---:|---:|---:|---:|']
    for m,d in bank['executors'].items():
        v=d['all']['mean_success'];text.append(f'| {m} | {100*v["NATIVE"]:.1f}% | {100*v["SPOOL4"]:.1f}% | {100*v["G4"]:.1f}% | {100*v["ACTION_G4"]:.1f}% |')
    text+=['', '无单记录有序覆盖的98对上，直接学生分别为95.6%和98.3%。无覆盖组并未普遍更难；覆盖是位置邻域见证标准，不等于任务难度，也不等于必须跨记录边组合。模型看过完整训练数据，这些是新的目标组合，不是从未见过的状态或地图。', '',
        '![新任务bank](analysis/figures/new_task_bank.png)', '',
        '## 9. H1–H6判定与下一步', '',
        '| 假设 | 当前结论 |','|---|---|',
        '| H1 固定路程解释大部分收益 | 本组不支持；TA4未提高闭环成功。 |',
        '| H2 循环整理有效 | 有有限收益，远不足以解释G4。 |',
        '| H3 跨记录连接有额外价值 | CoGHP在最强单记录参照上仍有增量；不是所有执行器的通用结论。 |',
        '| H4 标签一致性影响学习 | 有描述性证据；没有因果隔离，多模式扩展未追加。 |',
        '| H5 执行预测改进监督 | 当前局部候选诊断未通过扩大学生训练的门槛。 |',
        '| H6 改进监督能进入不同接口 | 支持。直接动作策略在官方和新组合任务上均保留强收益。 |', '',
        '优先保留“数据连接结构→规划子目标→匹配的教师动作→直接策略”这条链。外层G4与SPOOL4继续作为可解释参照；不优先扩大当前局部执行预测标签。下一步有价值的问题是跨身体、数据不足和变化地图时哪些部分仍成立，以及闭环稳定性为何与静态误差分离。本轮没有新增HRM实验，也没有证明actor–critic原则上无法规划。', '',
        '## 10. 数量、统计与完整性', '',
        f'新增24个路线/动作学生和3个动力学成员，共{res["training_updates"]:,}次正式minibatch更新；另外512次是数值复现。六个旧回归模型复用。新官方及任务bank评估共{res["official_task_episodes"]:,}回合；B快照、候选分支、旧回合重放和资源复现分别记账，不叠加成算法样本数。', '',
        '官方区间在每个固定模型seed与任务内重采样配对回合10000次；新bank按有向位置对聚类，共享同一抽样于三个模型及所有条件。区间条件于已有模型，不能当作跨训练seed的总体区间；没有用“不显著”替代等效。recovery仅在G4相对NATIVE提高至少10个百分点时解释。', '',
        '21个原模型、其源码与配置、两个Point数据文件和8项运行库版本通过完整性检查。完整结果检查覆盖全部注册回合的配对、轨迹、原目标、动作界限、预算、成功判定和命令；浮点边界用原模拟器重放。B所有1200个源快照均通过完整状态重放；资源复现又逐项比较了标签、缓存、快照、预测及物理轨迹。', '',
        'GPU时间是绑定设备的已计时训练/拟合区间，包含部分编译与校验、排除部分加载，不是CUDA有效kernel时间。JAX峰值只代表其分配器；CPU峰值缺失的早期流程通过冻结代码复现补测，重放成本单列。这里没有声称同更新数等于同计算量，也没有把既有1M教师训练成本算作零成本的新方法。', '',
        '最终审计校正了统计实现：普通回合bootstrap原先使用analysis_seed，现统一使用冻结配置中的bootstrap_seed；点估计、模型和原始回合没有改变。派生报告会随最终复算更新，历史注册里的派生SHA保留为当时版本标识；其用于进入下一阶段的点估计已重新核验，版本关系见[派生证据说明](analysis/derived_report_lineage.json)。失败输出和所有原始实验输出均保留。', '',
        '详细账本：[资源](analysis/resource_ledger.json)、[完整性审计](analysis/final_source_audit.json)、[原输入](analysis/original_input_audit.json)、[逐项完成审计](analysis/completion_audit.json)。完整配对数值见analysis/paired_statistics_*.json；方法定义与阅读索引见[条件目录](CONDITIONS.md)。']
    (root/'FINDINGS.md').write_text('\n'.join(text)+'\n')
    (root/'NEXT_DECISION.md').write_text('''# 本轮后的研究选择

1. 保留G4和SPOOL4作为固定监督参照，优先推进规划诱导的动作蒸馏；它在当前Point任务与新目标组合上最强，且训练目标与所执行动作一致。
2. 不把S4→G4全部差距称为跨轨迹拼接。更好的整条记录选择贡献很大；跨记录边组合的剩余增量依赖执行器。
3. 不扩大本轮PG1/PM1学生网格：预登记诊断门槛未通过。无筛选的预测排序较准，但当前候选/前缀/续接下的实际选择空间很小，可靠性筛选还会删掉有用候选。
4. 直接学生的静态动作误差更大而闭环更好。若继续研究，应独立检验动作平滑、状态访问分布、关键决策区域和接口误差传播，不能先选一个解释当作结论。
5. 跨身体、稀疏数据、变化地图及HRM需要新的独立协议。本轮完成的是Point机制拆解与复用，不把它扩写成所有offline GCRL或某个网络架构的普遍结论。

完成状态以analysis/completion_audit.json及goal状态为准；本文件不替代证据审计。
''')
    catalog=read(root/'conditions.json')+[
        {'id':'SPOOL4','source':'Best full route from exhaustive500 single-episode edge graphs; same representations/readout','trained':True},
        {'id':'ACTION_G4','source':'Teacher pi_frozen(s,exactG4goal), student(s,finalgoal)->action; actor-specific targets','trained':True},
        *[{'id':c,'source':s,'trained':False,'scope':'B snapshot diagnostic ranking only; no students trained'} for c,s in
          [('PG0','Geometric endpoint ranking, no model filter'),('PG1','Geometric ranking with shared model mask'),
           ('PM0','Predicted execution endpoint ranking, no filter'),('PM1','Predicted endpoint ranking with the same mask')]]]
    write(root/'conditions_complete.json',catalog)
    lines=['# 条件与证据目录','','conditions.json保留阶段A原注册；conditions_complete.json补齐后续条件。扩展的实际矩阵与数据划分在extensions/*/protocol.json中冻结。','','| ID | 定义 |','|---|---|']
    lines += [f'| {x["id"]} | {x["source"]} |' for x in catalog]
    lines += ['','读取顺序：FINDINGS.md → 对应阶段的配对统计 → 对应trace/model/label audit。checkpoint和完整轨迹用于复核，不是阅读结论的前提。']
    (root/'CONDITIONS.md').write_text('\n'.join(lines)+'\n')
    return {'report':'FINDINGS.md','figures':3}


def completion(root):
    root=Path(root);evidence={}
    required=['original_input_audit.json','final_source_audit.json','training_audit_full.json','training_audit_SPOOL4.json',
        'SPOOL4_label_audit.json','B_model_training_audit.json','B_snapshot_replay_preflight.json','B_counterfactual_audit.json',
        'C_reuse_preflight_audit.json','C_bank_construction_audit.json','C_action_training_audit.json']
    for name in required:
        data=read(root/'analysis'/name)
        if not data.get('passed'):raise ValueError('Required audit did not pass:'+name)
        evidence[name]=sha(root/'analysis'/name)
    if read(root/'readonly_analysis.json')['status']!='completed' or read(root/'readonly_analysis.json')['pending']:raise ValueError('Phase0 incomplete')
    for study in STUDIES:
        splits=['confirmation'] if study.startswith('C_bank') else ['pilot','confirmation']
        total=0
        for split in splits:
            suffix=split if study=='A' else study+'_'+split;name='trace_audit_'+suffix+'.json';audit=read(root/'analysis'/name)
            if not audit['passed']:raise ValueError('Trace audit failed:'+name)
            total+=audit['episodes'];evidence[name]=sha(root/'analysis'/name)
        if total!=EXPECTED[study]:raise ValueError('Audit does not cover full matrix:'+study)
    b=read(root/'analysis/B_counterfactual_results.json')
    if b['gate']['student_label_expansion_accepted']:raise ValueError('B students required but not audited by this finalizer')
    replay=read(root/'analysis/resource_replay/verification.json')
    if not replay['passed'] or replay['jobs']!=18:raise ValueError('Missing resource verification')
    resources=read(root/'analysis/resource_ledger.json')
    if resources['official_task_episodes']!=36954 or resources['training_updates']!=870000:raise ValueError('Final scope totals differ')
    for name in ['FINDINGS.md','NEXT_DECISION.md','CONDITIONS.md','conditions_complete.json','input_manifest.json','protocol.json','readonly_analysis.json']:
        if not (root/name).is_file():raise ValueError('Required deliverable missing:'+name)
    for name in ['label_and_rollout_regions.json','C_action_teacher_fidelity.json','paired_statistics_C_bank_with_action.json']:
        if not (root/'analysis'/name).is_file():raise ValueError('Required explanatory analysis missing:'+name)
        evidence[name]=sha(root/'analysis'/name)
    if not read(root/'analysis/contract_tests.json')['passed']:raise ValueError('Scientific contract tests not recorded')
    if not read(root/'analysis/derived_report_lineage.json')['decision_values_reverified']:raise ValueError('Historical decision values not reconciled')
    req=read(root/'requirements.json')
    for item in req['items']:
        if item['id'].startswith('C.') or item['id'].startswith('final.'):
            item.update(status='completed',evidence='analysis/completion_audit.json and the named underlying audits')
    if any(x['status'] not in ['completed','not_applicable'] for x in req['items']):raise ValueError('Unfinished requirement remains')
    req['status']='completed';write(root/'requirements.json',req)
    result={'passed':True,'completed_at':stamp(),'objective_design_sha256':read(root/'protocol.json')['design_sha256'],
        'requirements':req['items'],'evidence_sha256':evidence,'official_episodes':36954,'new_networks':27,'formal_updates':870000,
        'conditional_scope':{'SPOOL4':'Executed and verified','H4_multimode_pair':'Optional, explicitly not added; causal conclusion remains uncertain',
            'SSEG4':'Optional, not added; experience-scope confound retained','B_students':'Not applicable: frozen development/confirmation gate failed',
            'C_direct_bank':'Additional exploratory fixed-model condition,1176episodes, explicitly registered after official interface results',
            'other_bodies_maps_HRM':'Optional independent extensions, no claims made'},
        'limitations':['Single-map Point experiments','Fixed-model episode/pair uncertainty, not population training-seed intervals',
            'Direct-policy improvement not explained by lower static teacher action error','CPU/GPU timing is scoped; no equal-compute claim'],
        'scope':'Completion of the requested registered experiment program and conditional decisions; not proof of all research hypotheses or a publication-novelty claim.'}
    write(root/'analysis/completion_audit.json',result)
    write(root/'progress.json',{'status':'completed','updated_at':stamp(),'phase':'all_required_work_verified','last_goal_turn_classification':'progress',
          'completion_audit_sha256':sha(root/'analysis/completion_audit.json'),'official_episodes':36954,'formal_updates':870000})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['sources','resources','report','complete']);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();result={'sources':source_audit,'resources':resource_ledger,'report':report,'complete':completion}[args.action](args.root)
    print({k:result[k] for k in result if k in ['passed','official_task_episodes','training_networks','training_updates','report','figures','official_episodes','new_networks','formal_updates']})
