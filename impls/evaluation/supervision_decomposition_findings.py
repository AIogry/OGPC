"""Evidence-bound intermediate findings; never substitutes for final B/C scope."""
from pathlib import Path
import argparse
import numpy as np

from impls.utils.baseline_support import read, write, sha, stamp


def phase_a(root):
    root = Path(root)
    cfg = read(root/'config.json')
    stats = read(root/'analysis/paired_statistics_confirmation.json')
    pilot = read(root/'analysis/trace_audit_pilot.json')
    confirmation = read(root/'analysis/trace_audit_confirmation.json')
    training = read(root/'analysis/training_audit_full.json')
    if not (pilot['passed'] and confirmation['passed'] and training['passed']): raise ValueError('Required audits incomplete')
    if pilot['episodes']+confirmation['episodes'] != 12000: raise ValueError('Fixed A scope incomplete')
    fits = {}
    for c in cfg['new_label_conditions']:
        rows = []
        for seed in cfg['seeds']:
            s = read(root/'jobs'/f'train__{c}__s{seed}'/'summary.json')
            rows.append({'seed':seed, **s['checkpoints'][-1]})
        meta = read(root/'labels'/c/'metadata.json')
        fits[c] = {'seed_fits':rows,
                   'mean_train_xy_error_m':float(np.mean([x['training_xy_error_m'] for x in rows])),
                   'mean_validation_xy_error_m':float(np.mean([x['validation_xy_error_m'] for x in rows])),
                   'joint_query_consistency':meta['nearby_query_consistency']}
    with np.load(root/'labels/G4/labels.npz') as z: g4 = z['label_state']
    with np.load(root/'labels/S4/labels.npz') as z: s4 = z['label_state']
    with np.load(root/'analysis/query_features.npz') as z: query_feature_names = z.files
    difference = np.linalg.norm(g4-s4,axis=1)
    errors = {}
    for c in ['S4','G4']:
        values=[]
        for seed in cfg['seeds']:
            with np.load(root/'jobs'/f'train__{c}__s{seed}'/'fit_error_30000.npz') as z: values.append(z['xy_error'])
        errors[c]=np.mean(values,axis=0)
    strata=[]
    for name,mask in [('unchanged',difference<=1e-6),('changed_up_to1m',(difference>1e-6)&(difference<=1)),
                      ('changed1to3m',(difference>1)&(difference<=3)),('changed_over3m',difference>3)]:
        strata.append({'label_difference_stratum':name,'queries':int(mask.sum()),
                       'mean_difference_m':float(difference[mask].mean()) if mask.any() else None,
                       'mean_own_label_fitting_error_m':{c:float(v[mask].mean()) if mask.any() else None for c,v in errors.items()}})
    descriptive={'created_at':stamp(),'fits':fits,'S4_G4_disagreement_strata':strata,
                 'scope':'Descriptive own-label fitting errors and coarse joint(s,g) grouping. Neither establishes a causal role of consistency or a Bayes noise floor. All520k queries; training/validation means are separately retained.',
                 'query_feature_names_available_for_followup':query_feature_names}
    write(root/'analysis/phase_A_mechanisms.json',descriptive)
    gains={m:d['mean_success']['G4']-d['mean_success']['S4'] for m,d in stats['executors'].items()}
    decisions={'decided_at':stamp(),'phase_A_complete':True,'SPOOL4_required':any(x>0 for x in gains.values()),
               'G4_minus_S4':gains,'cross_record_claim_status':'Not established. Exhaustive best-single-record comparison required before attributing the gain to cross-record edge composition.',
               'H4_extra_training':'Deferred until SPOOL4 distinguishes better-record selection from multi-record path composition. Existing variance/error relations are descriptive and do not isolate multimodal training.',
               'SSEG4':'Not yet expanded. S4/LE4 contrast is explicitly full-episode experience plus search, not pure search.',
               'B_status':'Entry diagnosis and numerical acceptance gates remain required; no execution-prediction student labels authorized by these outcome differences alone.',
               'C_status':'All five extra executors, new coverage-matched bank and one direct-action interface remain required.',
               'evidence':{f:sha(root/'analysis'/f) for f in ['paired_statistics_confirmation.json','trace_audit_confirmation.json','training_audit_full.json']}}
    write(root/'analysis/phase_A_decisions.json',decisions)
    lines=['# 阶段A：目标尺度、轨迹整理与全数据路线监督', '',
           '本页仅总结已完成的固定核心实验。SPOOL4、执行后果预测的阶段决定、跨执行器/新任务/接口实验与最终H1–H6审计尚未完成。', '',
           '15个新MLP各训练30000次更新；初筛2400回合，独立确认9600回合。下表只用确认集，每格3个训练种子、600回合，最大1000步。原完整执行器和环境目标不变，每步重新生成子目标。', '',
           '| 条件 | 含义 | CoGHP成功率 | GCIVL成功率 |', '|---|---|---:|---:|']
    meanings={'NATIVE':'原策略','T25':'真实未来25步','GLEGACY':'旧图路线','TA4':'原记录累计4米',
              'W4':'节点化记录，保留循环','LE4':'同片段循环消除','S4':'所属完整记录内搜索','G4':'全部记录边池搜索'}
    for c in cfg['conditions']:
        rates=[100*stats['executors'][m]['mean_success'][c] for m in cfg['core_executors']]
        lines.append(f'| {c} | {meanings[c]} | {rates[0]:.1f}% | {rates[1]:.1f}% |')
    lines += ['', '原始回合和全部配对差异、救回/损害、逐seed/逐任务成绩保存在paired_statistics_confirmation.json。置信区间是在固定3个模型内按seed和任务重采样回合，不是跨训练种子的总体区间。', '',
              '| 执行器 | 对比 | 成功率差（百分点） | 配对95%区间 | 各seed差异 |', '|---|---|---:|---|---|']
    for method,d in stats['executors'].items():
        for x in d['primary_contrasts']:
            ci=x['conditional_paired_ci95_pp']; seeds=', '.join(f'{v:.1f}' for v in x['seed_differences_pp'].values())
            lines.append(f'| {method} | {x["new"]} − {x["reference"]} | {x["difference_pp"]:.1f} | [{ci[0]:.1f}, {ci[1]:.1f}] | {seeds} |')
    lines += ['', '## 学习难度与监督分歧', '', '| 标签 | 训练误差（米） | 验证误差（米） |', '|---|---:|---:|']
    for c,v in fits.items(): lines.append(f'| {c} | {v["mean_train_xy_error_m"]:.3f} | {v["mean_validation_xy_error_m"]:.3f} |')
    lines += ['', '这里每个网络都在拟合自己的标签；误差下降不能单独证明标签更优。训练与验证误差接近，说明困难并不只是留出集泛化。相近起终点的标签一致性与拟合存在关联，但尚未用匹配候选的多模式对照识别因果。', '',
              '## 对研究判断的影响', '',
              '全数据路线监督与简单固定尺度、节点化、循环消除、所属记录内搜索之间的差距，需要用更强的单记录参照继续拆解。S4只看查询所属记录；SPOOL4会穷举全部500条记录，在能独自连接起终点的记录中选最短路线。只有这一比较之后，才能讨论跨记录边组合的额外贡献。', '',
              '阶段A的全部负结果保留，没有根据初筛删除条件。最终目标交还次数、失败描述和精度边界重放见trace_audit_confirmation.json；停滞、近目标等标签是描述性指标，不能自动当作失败原因。', '',
              '本页不是整个研究goal的完成报告。阶段B、阶段C以及最终交付仍在需求清单中。']
    (root/'analysis/PHASE_A_FINDINGS.md').write_text('\n'.join(lines)+'\n')
    req=read(root/'requirements.json')
    for row in req['items']:
        if row['id'] in ['A.15_networks','A.12000_episodes','A.paired_statistics','A.SPOOL4_decision']:
            row.update(status='completed',evidence='analysis/phase_A_decisions.json / training_audit_full.json / trace_audit_{pilot,confirmation}.json')
    if decisions['SPOOL4_required'] and not any(x['id']=='A.SPOOL4_confirmation' for x in req['items']):
        req['items'].append({'id':'A.SPOOL4_confirmation','status':'pending','reason':'G4 improves on query-episode S4; cross-record explanation must pass strongest-single-record control.'})
    write(root/'requirements.json',req)
    return decisions


def single_record(root):
    root=Path(root)
    stats=read(root/'analysis/paired_statistics_SPOOL4_confirmation.json')
    for name,n in [('pilot',900),('confirmation',3600)]:
        audit=read(root/f'analysis/trace_audit_SPOOL4_{name}.json')
        if not audit['passed'] or audit['episodes']!=n:raise ValueError('Single-record physical scope incomplete')
    for name in ['training_audit_SPOOL4.json','SPOOL4_label_audit.json']:
        if not read(root/'analysis'/name)['passed']:raise ValueError('Single-record provenance/training audit missing')
    lines=['# 最佳单记录对照 SPOOL4', '',
           'S4只使用查询所属记录；SPOOL4穷举全部500条记录，各自在单条记录边集合内搜索，再选出整条路线最短者；G4允许一条路线使用不同记录的边。三者共享节点、边代价、起终点附着、4米读出、MLP和执行接口。', '',
           '新增3个MLP、90000次更新；900回合初筛，3600回合独立确认。下表仅用确认集，每格3个模型seed、600回合；回合150–189，与阶段A不同。', '',
           '| 执行器 | S4 | SPOOL4 | G4 | G4−SPOOL4（百分点，配对95%区间） |', '|---|---:|---:|---:|---|']
    for method,d in stats['executors'].items():
        values=d['mean_success'];contrast=d['primary_contrasts'][1];ci=contrast['conditional_paired_ci95_pp']
        lines.append(f'| {method} | {100*values["S4"]:.1f}% | {100*values["SPOOL4"]:.1f}% | {100*values["G4"]:.1f}% | {contrast["difference_pp"]:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] |')
    lines += ['', '最重要的新判断是：**从全数据中选择更好的单条记录，已经贡献了很大的收益；允许跨记录组合的额外收益依赖执行器。** CoGHP在G4下仍有约12个百分点增量，三个seed均提高；GCIVL则是SPOOL4平均更好，但三个seed的G4−SPOOL4分别约−6.5、−10.5、+6.0个百分点，存在训练随机性差异。', '',
              '因此不能把原来G4相对S4的全部差距叫作跨轨迹拼接，也不能宣称最短几何路线对每个执行器都更好。这里的对照仍包含学生拟合和闭环适配；没有证明精确物理状态可以直接接续。', '',
              '区间条件于已有3个训练模型；每个seed和任务内对配对回合重采样10000次。此窗口未重跑NATIVE，故不把阶段A的原策略分数代入recovery比例。', '',
              '标签核验覆盖全部52万查询、500个episode图和388963条真实边来源见证。每个查询均满足全图最短路代价≤最佳单记录代价≤查询所属记录代价；所有选中标签独立重建一致。', '',
              '下一步保留G4作为共同强参照，并把SPOOL4作为更受限但强的监督候选。跨执行器阶段同时包含二者和NATIVE，覆盖GCIQL、HIQL、CRL、QRL、GCBC；不按当前两个执行器分别挑选赢家。直接动作接口先使用G4教师，以固定这个对照的监督身份。', '',
              'H4的多模式训练扩展本阶段不追加：当前一致性与误差只作为描述性证据，先完成执行后果诊断和复用/接口检验。S4相对LE4仍解释为完整记录的经验范围与搜索共同变化，不把它写成纯搜索作用。']
    (root/'analysis/SPOOL4_FINDINGS.md').write_text('\n'.join(lines)+'\n')
    decision={'decided_at':stamp(),'SPOOL4_complete':True,
              'cross_record_increment':'Positive and seed-consistent for CoGHP in this comparison; not a universal gain across executors. GCIVL favors SPOOL4 on mean with heterogeneous seed effects.',
              'C_reuse_conditions':['NATIVE','SPOOL4','G4'],'C_additional_executors':['gciql','hiql','crl','qrl','gcbc'],
              'C_action_teacher':'G4, fixed across both core executors before C outcomes.',
              'H4_extra_pair':'Not added; causal consistency/multimodality claim remains unestablished.',
              'SSEG4':'Not added; full-episode search versus LE4 retains the explicitly stated experience-scope confound.',
              'remaining':['B model/branch diagnosis and conditional students','C all-five-executor reuse','C new coverage bank','C direct teacher-action interface','Final resource/input/result audit and H1-H6 report']}
    write(root/'analysis/post_SPOOL4_decision.json',decision)
    req=read(root/'requirements.json')
    for item in req['items']:
        if item['id'] in ['A.SPOOL4_confirmation','A.H4_decision']:
            item.update(status='completed',evidence='analysis/SPOOL4_FINDINGS.md / post_SPOOL4_decision.json / SPOOL4_label_audit.json')
    write(root/'requirements.json',req)
    write(root/'progress.json',{'updated_at':stamp(),'status':'active','phase':'B_protocol_and_model_preparation',
          'last_goal_turn_classification':'progress','core_and_single_record_audited_episodes':16500,
          'trained_new_planners':18,'next_required':decision['remaining']})
    return decision


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',choices=['A','SPOOL4'],default='A')
    args=parser.parse_args();print(phase_a(args.root) if args.stage=='A' else single_record(args.root))
