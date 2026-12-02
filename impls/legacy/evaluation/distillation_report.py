"""Assemble the A–C mechanism report with auditable source and outcome tables."""
from pathlib import Path

import numpy as np

from impls.legacy.evaluation.distillation_outcomes import official,snapshot_outcomes
from impls.legacy.evaluation.distillation_statistics import diagnostics
from impls.runtime.artifacts import read,sha,stamp,write


DOMAIN_NAMES = {'validation':'原离线验证', 'start':'官方共同起点', 'F':'教师访问', 'D':'直接学生访问'}
ARM_NAMES = {'F':'精确图教师 F','D':'直接学生 D','L':'真图加路标学生 L','N':'原生 CoGHP N','B':'原策略克隆 B'}
BRANCH_NAMES = {'teacher':'全程教师','student_1':'换一步学生动作','student_10':'最多换十步'}


def fmt(value,digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def pct(value):
    return '—' if value is None else f'{100*value:.1f}%'


def mean(rows,key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def interval(row):
    if row['delta_pp'] is None:
        return '—'
    return f"{row['delta_pp']:+.2f} [{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}]"


def render(root,cfg,a,b,c):
    domains = {k:[r for r in a['domains'] if r['domain']==k] for k in DOMAIN_NAMES}
    pair_rows = a['pairs']
    a_summary = {k:mean(v,'action_l2') for k,v in domains.items()}
    official_scores = {(r['group'],r['arm']):r for r in b['scores']}
    official_diffs = {(r['group'],r['left'],r['right']):r for r in b['contrasts']}
    branch_scores = {(r['group'],r['branch']):r for r in c['scores']}
    branch_diffs = {(r['group'],r['left']):r for r in c['contrasts']}
    primary = official_diffs['all','L','D']
    gap = official_diffs['all','F','L']
    native = official_diffs['all','N','B']
    one,ten = [branch_diffs['all',k] for k in ('student_1','student_10')]
    doc = ['# AntMaze-Giant-Navigate 的 CoGHP 蒸馏失败诊断','',
           f"1. **学生在哪些状态上偏离教师？** 离线验证动作 L2 为 {a_summary['validation']:.3f}，"
           f"共同起点为 {a_summary['start']:.3f}，教师访问状态为 {a_summary['F']:.3f}，"
           f"直接学生自身访问状态为 {a_summary['D']:.3f}。起点差异先于轨迹分开。大跨度官方查询在训练库的格对覆盖稀少。 ",
           f"2. **给正确路标追回多少？** L 相对 D 的成功率差为 **{primary['delta_pp']:+.2f} 个百分点**，"
           f"95% 区间 [{primary['ci95_low_pp']:+.2f}, {primary['ci95_high_pp']:+.2f}]。"
           f"配对救回 {primary['rescued']} 次，损害 {primary['harmed']} 次。"
           f"精确图教师相对 L 的剩余差为 **{gap['delta_pp']:+.2f} 个百分点**。"]
    if one['pairs']:
        doc.append(f"3. **只换一步动作有多大终局影响？** 在 {one['pairs']} 个复演成功的快照上，"
                   f"全程教师成功 {one['right_success']}/{one['pairs']}，换一步后交回教师成功 "
                   f"{one['left_success']}/{one['pairs']}，变化 **{one['delta_pp']:+.2f} 个百分点**"
                   f"（95% 区间 [{one['ci95_low_pp']:+.2f}, {one['ci95_high_pp']:+.2f}]）。"
                   f"救回 {one['rescued']} 次，损害 {one['harmed']} 次。最多换十步的差为 {ten['delta_pp']:+.2f} 个百分点。")
    else:
        doc.append('3. **只换一步动作的终局影响无法估计。** 本次复演没有形成通过核验的配对快照，账本保留具体原因。')
    doc.extend(['','## A · 同帧误差、覆盖与分支响应','',
              '| 数据域 | 帧数 | 动作 L2 | 帧 P90 | 图路程 > 训练 P95 | 训练图格对出现过 | 姿态与速度在参考 P95 内 | 回退率 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name,rows in domains.items():
        doc.append(f"| {DOMAIN_NAMES[name]} | {sum(r['frames'] for r in rows):,} | {fmt(mean(rows,'action_l2'))} | "
                   f"{fmt(mean(rows,'p90_row_l2'))} | {pct(mean(rows,'far_fraction'))} | "
                   f"{pct(mean(rows,'covered_state_goal_bin_pair'))} | {pct(mean(rows,'body_supported_fraction'))} | "
                   f"{pct(mean(rows,'fallback_fraction'))} |")
    cov = read(root/'analysis/A/coverage_reference.json')
    d = cov['training_graph_distance_cutpoints_m']
    key_checks = [read(root/'analysis/A'/f's{s}'/'frames.json')['sources'] for s in cfg['seeds']]
    key_max = max(r['teacher_changed_key_max_abs'] for row in key_checks for r in row.values())
    student_key_max = max(r['student_changed_key_max_abs'] for row in key_checks for r in row.values())
    action_max = max(r['history_action_max_abs'] for row in key_checks for r in row.values())
    doc.extend(['',f'训练查询的有向图路程 Q1、中位数、Q3、P95 分别为 {d[0]:.2f}、{d[1]:.2f}、{d[2]:.2f}、{d[3]:.2f} 米。'
              '旧回合以相同种子和动作前缀复演，用原始物理精度取每 25 步的决策前观测。'
              '轨迹误差先按回合、再按任务和 seed 等权。帧 P90 先逐 seed 计算再取均值。'
              '身体距离对训练起点做联合近邻搜索，保留非 XY 姿态和速度，用训练尺度归一化，并合并四元数正负等价。'
              f'复算旧标签及在其访问状态上的原动作，最大绝对差 {action_max:.2g}。固定输入换键的最大绝对差，'
              f'教师为 {key_max:.2g}，学生为 {student_key_max:.2g}。',
              '', '| 访问轨迹 | 路标未切换 L2（帧数） | 路标切换 L2（帧数） | 无回退 L2（帧数） | 回退 L2（帧数） |',
              '|---|---:|---:|---:|---:|'])
    for name in ('F','D'):
        cells = []
        for factor,level in (('waypoint_switch','no'),('waypoint_switch','yes'),('fallback','no'),('fallback','yes')):
            values = [x for x in a['strata'] if x['domain']==name and x['factor']==factor and x['level']==level]
            cells.append(f"{fmt(mean(values,'action_l2'))}（{sum(x['frames'] for x in values):,}）")
        doc.append('| '+' | '.join([DOMAIN_NAMES[name],*cells])+' |')
    doc.extend(['', '| 支持度对照 | 原始 L2 差 | 同层匹配 L2 差 | 左组在共同支持内 | 右组在共同支持内 |',
              '|---|---:|---:|---:|---:|'])
    for name in DOMAIN_NAMES:
        candidates = [r for r in a['comparisons'] if r['domain']==name]
        for part in ('route','domain'):
            rows = [r for r in candidates if r['contrast'].startswith(part)]
            if not rows:
                continue
            label = (DOMAIN_NAMES[name]+'内的 P95 以上相对 Q3–P95') if part=='route' else DOMAIN_NAMES[name]+'相对离线验证'
            nl,nr = sum(r['left_rows'] for r in rows),sum(r['right_rows'] for r in rows)
            support_l = sum(r['left_rows_in_common'] for r in rows)/nl if nl else None
            support_r = sum(r['right_rows_in_common'] for r in rows)/nr if nr else None
            doc.append(f"| {label} | {fmt(mean(rows,'unmatched_delta'))} | {fmt(mean(rows,'matched_delta'))} | "
                       f"{pct(support_l)} | {pct(support_r)} |")
    doc.extend(['','匹配按固定 seed 在姿态和速度分位格内比较，跨数据域另配平图路程格。格内先算回合与任务均值，再按两臂较少的帧数加权。'
              '匹配差适用于共同支持内的样本。起点与验证域的共同支持占验证域的比例较小。'
              '图路程、姿态、速度、两帧间是否换路标、回退的分层计数和误差，以及匹配前后的样本分母均随账本交付。',
              '', '| 起点的离线近邻条件 | 有近邻的起点 | 近邻教师与官方起点教师的 L2 | 近邻上的师生 L2 |',
              '|---|---:|---:|---:|'])
    for tier,name in [('XY','1 米内，按 XY'),('XY+body','1 米内，按完整姿态和速度'),('XY+body+waypoint','1 米内，身体达参考阈值且路标节点相同')]:
        r = [s for s in a['neighbors'] if s['tier']==tier]
        doc.append(f"| {name} | {sum(x['with_neighbors'] for x in r)}/{sum(x['official_starts'] for x in r)} | "
                   f"{fmt(mean(r,'teacher_gap'))} | {fmt(mean(r,'student_l2'))} |")
    doc.extend(['','近邻对照保留同一官方目标，每种条件最多取每起点 16 个训练起点。样本更少的紧邻域保留其实际分母。',
                '','### 固定身体状态改变目标','',
                '| 诊断复核集 | 对数 | 教师两动作 L2 | 学生两动作 L2 | 两预测投影都在教师线段内部且动作间距缩短 |',
                '|---|---:|---:|---:|---:|'])
    for condition in ('same','middle','divergent'):
        names = {'same':'同向 ≤30°','middle':'中间角度','divergent':'分向 ≥90°'}
        for subset in ('all','strong','near_and_strong'):
            r = [x for x in pair_rows if x['split']=='confirm' and x['direction']==condition and x['subset']==subset]
            count = sum(x['pairs'] for x in r)
            contraction = sum(x['interior_and_contract'] for x in r)
            title = {'all':'全部','strong':'教师分离超过探索中位数','near_and_strong':'完整输入较近且教师分离超过探索中位数'}[subset]
            doc.append(f"| {names[condition]}，{title} | {count} | {fmt(mean(r,'teacher_delta'))} | "
                       f"{fmt(mean(r,'student_delta'))} | {contraction}/{count} |")
    design = read(root/'analysis/A/goal_pair_design.json')
    doc.extend(['','原始轨迹预分成 250 条探索和 250 条复核。每对的起点与两个终点来自同一划分。两个图距的差须同时不超过 4 米和均值的 20%。'
                 '匹配共同支持由目标 XY 间距、目标非 XY 差、平均图路程和图路程差的容差定义。每个 seed 在同一对输入上恢复自己的教师。'
                 '表中对数是模型与配对的组合次数。',
                 f"完整输入较近组沿用探索组的 25% 分位阈值 {design['near_full_input_max']:.3f}，"
                 '距离在归一化学生输入空间计算。强分离阈值按 seed 取探索组教师动作差中位数。','',
                 '| 划分 | 匹配同向 / 分向 | 中间角度另计 | 共同支持外同向 / 分向 | 限额前匹配率同向 / 分向 |',
                 '|---|---:|---:|---:|---:|'])
    for name,v in design['splits'].items():
        doc.append(f"| {name} | {v['matched_blocks']} / {v['matched_blocks']} | {v['middle_selected']} | "
                   f"{pct(v['same_outside_support_fraction'])} / {pct(v['divergent_outside_support_fraction'])} | "
                   f"{pct(v['same_match_rate_before_cap'])} / {pct(v['divergent_match_rate_before_cap'])} |")
    high = [r for r in pair_rows if r['split']=='confirm' and r['direction']=='divergent' and r['subset']=='strong']
    max_pair_key = max(s['teacher_changed_key_max_abs'] for seed in cfg['seeds']
        for s in read(root/'analysis/A'/f's{seed}'/'goal_pairs.json')['splits'].values())
    n_high = sum(r['pairs'] for r in high)
    contracted_high = sum(r['interior_and_contract'] for r in high)
    expanded_high = sum(r['separation_at_least_teacher'] for r in high)
    doc.extend(['',f'分向且教师分离较大的 {n_high} 对中，{contracted_high} 对满足投影内部收缩，'
                 f'{expanded_high} 对的学生动作间距达到或超过教师。两端预测到教师动作直线的平均垂直 L2 '
                 f'分别为 {fmt(mean(high,"perpendicular1"))} 和 {fmt(mean(high,"perpendicular2"))}。'
                 '分向样本中可见部分收缩，也有明显偏离两个教师动作连线的反例。',
                 f'换键后完整输入上的教师动作最大绝对差为 {max_pair_key:.2g}。遮住两目标身份时，同一预测的阳性对照使用实际两教师动作的中点，'
                 f'复核组强分离分向配对上的平均平方 L2 为 {fmt(mean(high,"masked_squared_l2"))}，逐对复核等于 Δ²/4。'
                 '恢复原目标时教师分别给出对应动作。两目标的动作差直接度量目标响应，收缩与垂直误差提供额外信息。',
                 '', '[分域误差](analysis/A/frame_domains.csv) · [分层误差](analysis/A/frame_strata.csv) · '
                 '[匹配后误差和覆盖](analysis/A/matched_coverage.csv) · [起点近邻](analysis/A/start_neighborhoods.csv) · '
                 '[配对记录与匹配设计](analysis/A/goal_pair_design.json) · [动作投影统计](analysis/A/pair_statistics.csv) · '
                 '[匹配变量平衡](analysis/A/pair_covariates.csv)',
                 '', '## B · 五条件正式闭环比较','',
                 '| 条件 | 成功数 / 回合 | 成功率 | 平均净推进（格） | 首步相对各自教师的 L2 |',
                 '|---|---:|---:|---:|---:|'])
    for arm,name in ARM_NAMES.items():
        row = official_scores['all',arm]
        doc.append(f"| {name} | {row['successes']}/{row['episodes']} | {row['percent']:.2f}% | "
                   f"{fmt(row['mean_progress_cells'],2)} | {fmt(row['first_action_l2_mean'],4)} |")
    episode_ids = read(root/'protocol.json')['episode_ids']
    doc.extend(['',f'{episode_ids[0]}–{episode_ids[-1]} 号新回合按三个 seed 和五个任务分层，每层 20 个。'
                '五臂共享完整物理初态、最终目标和随机流。0.5 米、1,000 步沿用官方规则。'
                '首步以 F 为 D/L 的参照，N 为 B 的参照。净推进按初末迷宫最短路格数之差计算。'
                '每 25 步在相同原始精度观察上重算五个控制器动作。',
                '', '| 配对比较 | 差与 95% 区间（百分点） | 救回 | 损害 | 配对数 |',
                '|---|---:|---:|---:|---:|'])
    for label,row in [('真图加 L − D',primary),('F − 真图加 L',gap),('N − B',native)]:
        doc.append(f"| {label} | {interval(row)} | {row['rescued']} | {row['harmed']} | {row['pairs']} |")
    doc.extend(['','区间在固定 seed × 任务内对配对回合有放回重抽 10,000 次。全零配对的退化区间描述本批案例。',
                '', '| 分组 | F | D | L | N | B | L − D（百分点，95% 区间） |',
                '|---|---:|---:|---:|---:|---:|---:|'])
    for group in [*(f'seed {s}' for s in cfg['seeds']),*(f'task {t}' for t in range(1,6))]:
        vals = [official_scores[group,arm] for arm in ARM_NAMES]
        cells = [f"{v['successes']}/{v['episodes']}" for v in vals]
        doc.append('| '+' | '.join([group,*cells,interval(official_diffs[group,'L','D'])])+' |')
    doc.extend(['','L 与 D 使用同一行图教师动作。L 的差值衡量完整路标接口，包含路线选择、目标跨度以及路标带来的姿态信息。'
                 'B 使用相同 (s,g) 上的原生 CoGHP 动作标签，N 与 B 的差距衡量这一克隆任务下的剩余控制损失。',
                '', '| 轨迹来源 | D 与 F 同帧 L2 | L 与 F 同帧 L2 | B 与 N 同帧 L2 |',
                '|---|---:|---:|---:|'])
    for arm in ARM_NAMES:
        vals = [fmt(mean([x for x in b['frames'] if x['gathered_from']==arm and x['pair']==k],'mean_l2'),4)
                for k in ('D-F','L-F','B-N')]
        doc.append('| '+' | '.join([arm,*vals])+' |')
    doc.extend(['', '[逐回合与首步动作差](analysis/B/episodes.csv) · [分 seed、分任务和交叉分层](analysis/B/scores.csv) · '
                '[三项配对差与区间](analysis/B/contrasts.csv) · [同帧动作差](analysis/B/same_frame_actions.csv) · '
                '[检查点步数、SHA-256 与物理轨迹](analysis/B/evaluation_sources.csv) · [新学生标签、权重和训练记录](analysis/B/students.csv)',
                '', '## C · 恢复同一快照后互换动作','',
                f"预登记 {len(c['snapshots'])} 个快照槽，实际完成 {c['verified']} 个、{c['branches']} 条分支。"
                f"教师来源的教师分支有 {c['teacher_suffix_matches']}/{c['teacher_suffix_checks']} 条逐步复现旧后缀。"
                '按教师或学生来源抽取直行和转弯样本。按原种子重置并复演动作前缀，核对原始观测、完整积分状态、'
                '时限与环境随机状态，再用旧动作检查下一步。三臂从同一物理状态及动作随机流出发。'
                '提前终止时，25 步推进以终止位置计。教师原本成功指旧批次相同 seed、任务、回合编号的完整教师回合是否成功。',
                '', '| 分支 | 成功 / 快照 | 第 25 步平均净推进（格） | 相对全程教师的终局差（百分点，95% 区间） | 救回 / 损害 |',
                '|---|---:|---:|---:|---:|'])
    for arm,label in BRANCH_NAMES.items():
        row = branch_scores['all',arm]
        diff = branch_diffs.get(('all',arm))
        desc = interval(diff) if diff else '—'
        flip = f"{diff['rescued']} / {diff['harmed']}" if diff else '—'
        doc.append(f"| {label} | {row['success']}/{row['denominator']} | {fmt(row['progress_25_cells'],3)} | {desc} | {flip} |")
    doc.extend(['', '| 来源和旧教师结果 | 配对数 | 换一步终局差与区间（百分点） | 一步救回 / 损害 | '
                '换十步终局差与区间（百分点） | 十步救回 / 损害 |',
                '|---|---:|---:|---:|---:|---:|'])
    for source in ('F','D'):
        for success in ('success','failure'):
            name = f'source_{source}_old_teacher_{success}'
            x,y = [branch_diffs[name,arm] for arm in ('student_1','student_10')]
            label = ('教师轨迹' if source=='F' else '学生轨迹')+' · 旧教师'+('成功' if success=='success' else '失败')
            doc.append(f"| {label} | {x['pairs']} | {interval(x)} | {x['rescued']} / {x['harmed']} | "
                       f"{interval(y)} | {y['rescued']} / {y['harmed']} |")
    missed = [r for r in c['snapshots'] if r['status']!='verified']
    if missed:
        doc.extend(['',*(f"- {r['snapshot_id']} · {r['reason']}" for r in missed)])
    mix = {kind:sum(r['status']=='verified' and r['motion']==kind for r in c['snapshots'])
           for kind in ('straight','turn','other','low_motion')}
    doc.extend(['',f"验证快照中，直行 {mix['straight']}，转弯 {mix['turn']}，中间角度 {mix['other']}，低位移 {mix['low_motion']}。"
                'C 的区间在固定 seed × 任务内重抽快照，保留各层实际配对数。'
                f"换一步与换十步的第 25 步平均配对推进差分别为 {fmt(one['progress_25_delta_cells'])} 和 "
                f"{fmt(ten['progress_25_delta_cells'])} 格，实际分母为 {one['progress_pairs']} 和 {ten['progress_pairs']}。",
                '', '[快照列表与复演失败原因](analysis/C/snapshot_ledger.csv) · [逐分支账本](analysis/C/branch_ledger.csv) · '
                '[分组推进和成功](analysis/C/scores.csv) · [配对终局差与区间](analysis/C/contrasts.csv) · '
                '[完整状态、动作及轨迹来源](analysis/C/sources.csv)',
                '', '## 机制判断',''])
    ratios = [r for r in a['comparisons'] if r['domain']=='D' and r['contrast'].startswith('route')]
    doc.extend([
        f"- **输入覆盖。** 在学生轨迹中，图距超过训练 P95 相对 Q3–P95 的 L2 差，按身体支持配平前后分别为 "
        f"{fmt(mean(ratios,'unmatched_delta'))} 和 {fmt(mean(ratios,'matched_delta'))}。"
        '各 seed 的差异方向保留在表中。起点的低训练格对覆盖、长图距，以及身体与路标收紧后的近邻缺口共同提供覆盖证据。'
        '同层比较仍混合了更细的目标、身体与路线差异。',
        f"- **分支平均。** 在强分离的分向组中，{contracted_high}/{n_high} 对符合学生两动作向内收缩。"
        f"同时有 {expanded_high}/{n_high} 对达到或超过教师动作间距。垂直误差和这些反例限制了用单一平均机制解释整批失败。"
        '目标跨度和代表姿态也会随显式路标接口改变。',
        f"- **局部控制。** 给出真实路标后的净成功变化为 {primary['delta_pp']:+.2f} 个百分点，"
        f"F 相对 L 仍差 {gap['delta_pp']:+.2f} 个百分点，原生策略相对其克隆差 {native['delta_pp']:+.2f} 个百分点。"
        '这两个剩余差距反映各自的模仿与控制任务。快照换动作的救回和损害分别保留。'
        '该干预直接测量这些快照上的动作后果，动作偏差的成因仍需由覆盖和配对证据判断。',
        '', '## 运行与来源','',
        f"运行根为 `{root}`。三个 CoGHP 教师均与相同 seed 的学生配对。"
        f"新增 {b['updates']:,} 次更新，正式新回合 {b['episodes']:,}。C 的 {c['branches']} 条分支和所有复演单独计数。"
        'B 使用单张物理 GPU 1 训练、CPU 标签与评估。各工作进程的实际设备、命令、耗时和冻结源码保存在工作与阶段目录。'
        '计划、全量输入哈希、回合分配和处理身份随报告一并保存。',
        '', '[注册协议](protocol.json) · [两份父运行及检查点哈希](parent_inputs.json) · '
        '[回合登记](episode_allocation.json) · [历史回合排重](episode_usage_before.json) · [复核结果](analysis/integrity.json)',''])
    return '\n'.join(doc)


def report(root):
    root = Path(root)
    inputs = read(root/'parent_inputs.json')
    for path,digest in inputs.items():
        if sha(path)!=digest:
            raise ValueError(f'Registered read-only parent input changed: {path}')
    cfg = read(root/'config.json')
    a = diagnostics(root,cfg)
    b = official(root,cfg)
    c = snapshot_outcomes(root,cfg)
    text = render(root,cfg,a,b,c)
    tmp = root/'FINDINGS.md.tmp'
    tmp.write_text(text)
    tmp.replace(root/'FINDINGS.md')
    write(root/'analysis/summary.json',dict(
        official_episodes=b['episodes'],new_updates=b['updates'],snapshots=c['verified'],branches=c['branches'],
        A_domains=a['domains'],B_scores=[r for r in b['scores'] if r['group']=='all'],
        B_contrasts=[r for r in b['contrasts'] if r['group']=='all'],
        C_contrasts=[r for r in c['contrasts'] if r['group']=='all']))
    write(root/'analysis/integrity.json',dict(at=stamp(),parent_input_hashes_verified=len(inputs),
        episode_allocation_sha256=sha(root/'episode_allocation.json'),findings_sha256=sha(root/'FINDINGS.md')))
