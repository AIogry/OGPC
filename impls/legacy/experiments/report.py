#!/usr/bin/env python3
"""Create three compact artifacts from a completed frozen checkpoint evaluation.

This reporting script never runs inference, accesses a GPU, changes evaluation
code, or treats incomplete output as a zero result.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from html import escape
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from impls.legacy.experiments import settings as settings


BANDS = ('same', 'near', 'middle', 'far')
BAND_ZH = {'all': '全部', 'same': '同格', 'near': '近场', 'middle': '中场', 'far': '远场'}
COMPONENTS = ('xy', 'height', 'orientation', 'joints', 'linear_velocity', 'angular_velocity', 'joint_velocity')
COMPONENT_ZH = ('位置', '高度', '朝向', '关节角', '线速度', '角速度', '关节速度')
REJECTIONS = ('physical_invalid', 'nonfinite', 'already_reached', 'outside_envelope', 'below_rho_min')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def ratio(a, b):
    return float(a / b) if b else None


def mean(values):
    values = [float(x) for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(values)) if values else None


def rate(a, b):
    return {'numerator': int(a), 'denominator': int(b), 'rate': ratio(a, b)}


def success(record):
    return bool(record.get('success', record.get('full_success', False)))


def load_completed(root):
    root = Path(root).resolve()
    campaign = read(root / 'campaign.json')
    if campaign.get('status') != 'completed':
        raise ValueError(f'Evaluation is not completed: {campaign.get("status")!r}; no report was generated.')
    protocol = read(root / 'protocol.json')
    task_manifest = read(root / 'tasks.json')
    probe_manifest = read(root / 'probes.json')
    tasks = {int(t['task_id']): t for t in task_manifest['tasks']}
    if len(tasks) != protocol['task_count'] or len(tasks) != len(task_manifest['tasks']):
        raise ValueError('The registered task manifest is incomplete or duplicated.')
    conditions = [row['name'] for row in protocol['conditions']]
    seeds = sorted(map(int, protocol['checkpoint_paths']))
    expected = {(name, task_id) for name in conditions for task_id in tasks}
    runs = {}
    inputs = [root / name for name in ('campaign.json', 'protocol.json', 'tasks.json', 'probes.json')]
    for seed in seeds:
        directory = root / f'seed_{seed:03d}'
        paths = {name: directory / f'{name}.json' for name in (
            'run', 'closed_loop_records', 'local_probe_records', 'calibration_selection',
            'calibration_audit', 'candidate_diagnostics', 'summary')}
        if any(not path.is_file() for path in paths.values()):
            missing = [str(path) for path in paths.values() if not path.is_file()]
            raise ValueError(f'Missing completed evaluation artifacts: {missing}')
        data = {name: read(path) for name, path in paths.items()}
        if data['run'].get('status') != 'completed':
            raise ValueError(f'Seed {seed} has not completed; no partial result is imputed.')
        records = data['closed_loop_records']
        actual = {(r['condition'], int(r['task_id'])) for r in records}
        if actual != expected or len(records) != len(expected):
            raise ValueError(f'Seed {seed} is missing conditions/tasks or contains duplicate records.')
        for record in records:
            task = tasks[int(record['task_id'])]
            if int(record['seed']) != seed or record['band'] != task['band']:
                raise ValueError('Seed or task distance stratum does not match the frozen manifest.')
            if int(record['source_episode']) != int(task['source_episode']):
                raise ValueError('Task source episode differs from the frozen manifest.')
        expected_local = set()
        for split, probes in probe_manifest.items():
            temperatures = protocol['temperatures'] if split == 'calibration_select' else [data['summary']['effective_temperature']]
            expected_local.update((split, float(temp), kind, int(probe['probe_id']))
                                  for temp in temperatures for kind in ('teacher', 'generated') for probe in probes)
        actual_local = {(r['split'], float(r['temperature']), r['kind'], int(r['probe_id']))
                        for r in data['local_probe_records']}
        if actual_local != expected_local or len(data['local_probe_records']) != len(expected_local):
            raise ValueError(f'Seed {seed} has incomplete or duplicate local probe records.')
        fixed_ids = [int(r['task_id']) for r in data['candidate_diagnostics']]
        if set(fixed_ids) != set(tasks) or len(fixed_ids) != len(tasks):
            raise ValueError(f'Seed {seed} has incomplete fixed candidate diagnostics.')
        for field, hash_key in (('tasks.json', 'task_manifest_sha256'), ('probes.json', 'probe_manifest_sha256')):
            if protocol.get(hash_key) and digest(root / field) != protocol[hash_key]:
                raise ValueError(f'Frozen {field} digest no longer matches.')
        trace_path = directory / 'trajectories.npz'
        if not trace_path.is_file():
            raise ValueError(f'Seed {seed} has no completed decision trace archive.')
        data['envelope_breakdown'] = envelope_breakdown(trace_path, conditions, protocol['fit_only_envelope'], records)
        runs[seed] = data
        inputs.extend(paths.values())
        inputs.append(trace_path)
    return root, protocol, task_manifest, runs, inputs


def envelope_breakdown(path, conditions, envelope, records):
    """Read only small decision arrays, never unpack observation trajectories."""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for condition in conditions:
            prefix = condition + '__decision_'
            errors = archive[prefix + 'errors']
            k = archive[prefix + 'k']
            reason_bits = archive[prefix + 'reason_bits']
            valid_slots = np.arange(8)[None, :] < k[:, None]
            count = int(valid_slots.sum())
            expected = sum(r['candidates_generated'] for r in records if r['condition'] == condition)
            if count != expected:
                raise ValueError(f'Decision trace candidate count differs for {condition}.')
            component_failures = (errors > np.asarray(envelope)) & valid_slots[..., None]
            outside = np.any(component_failures, axis=-1)
            recorded_outside = ((reason_bits & 8) != 0) & valid_slots
            if not np.array_equal(outside, recorded_outside):
                raise ValueError(f'Decision envelope bits disagree with saved component errors: {condition}')
            result[condition] = dict(
                generated=count, outside_any=rate(int(outside.sum()), count),
                component_outside_per_generated={name: rate(int(component_failures[..., i].sum()), count)
                                                 for i, name in enumerate(COMPONENTS)},
                component_outside_per_domain_rejected={name: rate(int(component_failures[..., i].sum()), int(outside.sum()))
                                                       for i, name in enumerate(COMPONENTS)},
                note='Candidate slots beyond decision_k are excluded. Component violations overlap; denominator is explicit.')
    return result


def closed_summary(records):
    n = len(records)
    generated = sum(int(r['candidates_generated']) for r in records)
    accepted = sum(int(r['candidates_accepted']) for r in records)
    decisions = sum(int(r['decision_count']) for r in records)
    failures = sum(int(r['planning_failures']) for r in records)
    attempted = decisions - failures
    hits = sum(int(r['subgoal_successes']) for r in records)
    timeouts = sum(int(r['local_timeouts']) for r in records)
    # Rejections overlap: e.g. one physical-invalid candidate may also lie
    # outside the envelope. They must not be added to form an exclusive total.
    rejected = {key: sum(int(r.get('rejection_counts', {}).get(key, 0)) for r in records)
                for key in REJECTIONS}
    return dict(
        tasks=n, source_episodes=len({r['source_episode'] for r in records}),
        full_success=rate(sum(success(r) for r in records), n),
        xy_success=rate(sum(bool(r['xy_success']) for r in records), n),
        restricted_steps_mean=mean([r['steps'] if success(r) else r.get('budget', 2000) for r in records]),
        actual_steps_mean=mean([r['steps'] for r in records]),
        successful_steps_mean=mean([r['steps'] for r in records if success(r)]),
        planning_failure_tasks=rate(sum(bool(r['planning_failures']) for r in records), n),
        rejected_planning_decisions=rate(failures, decisions),
        generated_candidates=generated, accepted_candidates=rate(accepted, generated),
        candidate_rejections={key: rate(value, generated) for key, value in rejected.items()},
        candidate_legal=rate(generated - rejected['physical_invalid'], generated),
        candidate_within_envelope=rate(generated - rejected['outside_envelope'], generated),
        candidate_passes_rho=rate(generated - rejected['below_rho_min'], generated),
        candidate_rho_clipped=rate(sum(int(r.get('rho_clipped_candidates', 0)) for r in records), generated),
        accepted_subgoal_commands=attempted,
        subgoal_success=rate(hits, attempted), local_timeout=rate(timeouts, attempted),
        stable_cell_crossings_mean=mean([r.get('crossings', r.get('cell_transitions')) for r in records]),
        stable_cell_revisits_mean=mean([r.get('revisits', r.get('cell_revisits')) for r in records]),
        raw_cell_crossings_mean=mean([r.get('raw_cell_transitions') for r in records]),
        xy_path_length_mean=mean([r.get('path_length', r.get('path_length_xy')) for r in records]),
        k1_identity_decisions_checked=sum(int(r.get('k1_identity_checked', 0)) for r in records),
        reasons=dict(Counter(r.get('reason', r.get('stop_reason', 'unknown')) for r in records)))


def local_summary(records, bounds):
    proposed = len(records)
    legal = [r for r in records if r['legal']]
    executed = [r for r in records if int(r.get('steps', 0)) > 0]
    if any(not r['legal'] or not r['active'] for r in executed):
        raise ValueError('A local rollout is marked executed despite illegal/inactive admission.')
    hits = sum(success(r) for r in executed)
    component_passes = np.array([r['component_ever'] for r in executed], bool).reshape(-1, 7)
    best = np.asarray([r['best_simultaneous_errors'] for r in executed], float).reshape(-1, 7)
    bottlenecks = Counter(np.argmax(best / bounds, axis=1).tolist()) if len(best) else Counter()
    maxima = [r['best_max_normalized_error'] for r in executed]
    discounted_lower = [.99 ** int(r['steps']) if success(r) else 0. for r in executed]
    discounted_upper = [value + (0. if success(r) else .99 ** 101)
                        for value, r in zip(discounted_lower, executed)]
    return dict(
        proposed=proposed, legal=rate(len(legal), proposed),
        active=rate(sum(bool(r['active']) for r in records), proposed),
        executed=rate(len(executed), proposed),
        in_envelope=rate(sum(bool(r['in_envelope']) for r in records), proposed),
        success_per_executed=rate(hits, len(executed)),
        success_per_proposed=rate(hits, proposed),
        xy_success_per_executed=rate(sum(bool(r['xy_success']) for r in executed), len(executed)),
        source_episodes=len({r['episode'] for r in executed}),
        steps_mean=mean([r['steps'] for r in executed]),
        best_simultaneous_max_error_median=float(np.median(maxima)) if maxima else None,
        best_simultaneous_max_error_p90=float(np.quantile(maxima, .9)) if maxima else None,
        ever_passed_component={name: rate(int(component_passes[:, i].sum()), len(executed))
                               for i, name in enumerate(COMPONENTS)},
        bottleneck_at_best_simultaneous_state={name: int(bottlenecks[i]) for i, name in enumerate(COMPONENTS)},
        best_simultaneous_component_mean={name: mean(best[:, i]) for i, name in enumerate(COMPONENTS)},
        rho_mean=mean([r.get('rho') for r in records]),
        rho_mean_executed=mean([r.get('rho') for r in executed]),
        discounted_arrival_sample_mean_lower=mean(discounted_lower),
        discounted_arrival_sample_mean_upper=mean(discounted_upper),
        discounted_arrival_bounds_note='Empirical censoring bounds for gamma=.99, H=100, on the same executed probes; not confidence intervals or finite-horizon success probabilities.',
        reasons=dict(Counter(r.get('reason', 'unknown') for r in records)))


def unique_local_work(records):
    """Count teacher rollouts once despite reused temperature annotations."""
    unique = {}
    for row in records:
        key = (row['split'], row['kind'], int(row['episode']), int(row['probe_id']),
               None if row['kind'] == 'teacher' else float(row['temperature']))
        if key in unique:
            first = {k: v for k, v in unique[key].items() if k != 'temperature'}
            current = {k: v for k, v in row.items() if k != 'temperature'}
            if first != current:
                raise ValueError('Teacher records reused across temperatures have inconsistent outcomes.')
        else:
            unique[key] = row
    return dict(recorded_rows=len(records), unique_probe_executions=sum(int(r['steps']) > 0 for r in unique.values()),
                unique_proposed_slots=len(unique),
                teacher_reused_rows=len(records) - len(unique),
                note='Teacher outcomes are reused across temperatures and counted once here.')


def fixed_summary(records, rho_min):
    legal = np.asarray([r['legal'] for r in records], bool)
    local = np.asarray([r['local_envelope'] for r in records], bool)
    rho = np.asarray([r['rho'] for r in records], float)
    comparable = sum(int(r['map_pair_comparable']) for r in records)
    correct = sum(int(r['map_pair_correct']) for r in records)
    ties = sum(int(r.get('map_pair_ties', 0)) for r in records)
    return dict(tasks=len(records), proposed_candidates=int(legal.size),
                legal=rate(int(legal.sum()), legal.size),
                envelope_and_active=rate(int(local.sum()), local.size),
                passes_rho=rate(int((np.isfinite(rho) & (rho >= rho_min)).sum()), rho.size),
                common_admissible=rate(int((legal & local & np.isfinite(rho) & (rho >= rho_min)).sum()), legal.size),
                map_pair_ranking_accuracy=rate(correct, comparable), map_pair_ties=ties,
                interpretation='Pairwise ranking among legal candidates with unequal known map distances; position-only diagnostic, not full-state optimality truth.')


def build_diagnosis(protocol, tasks, runs, inputs, replay_control=None):
    conditions = [c['name'] for c in protocol['conditions']]
    bounds = np.array([protocol['goal_spec'][name] for name in COMPONENTS])
    all_records = [r for data in runs.values() for r in data['closed_loop_records']]
    closed = {}
    for scope in ['combined'] + [f'seed_{seed}' for seed in runs]:
        selected = all_records if scope == 'combined' else runs[int(scope.split('_')[1])]['closed_loop_records']
        closed[scope] = {}
        for condition in conditions:
            rows = [r for r in selected if r['condition'] == condition]
            closed[scope][condition] = {'all': closed_summary(rows)}
            closed[scope][condition].update({band: closed_summary([r for r in rows if r['band'] == band]) for band in BANDS})
    local, calibrations, fixed = {}, {}, {}
    for seed, run in runs.items():
        records = run['local_probe_records']
        groups = defaultdict(list)
        for row in records:
            groups[(row['split'], float(row['temperature']), row['kind'])].append(row)
        local[str(seed)] = {
            'work_accounting': unique_local_work(records),
            'groups': [dict(split=split, temperature=temp, kind=kind, **local_summary(rows, bounds))
                       for (split, temp, kind), rows in sorted(groups.items())]}
        selection, audit = run['calibration_selection'], run['calibration_audit']
        calibrations[str(seed)] = dict(
            selection_passed=bool(selection['calibrated']), audit_passed=bool(audit['calibrated']),
            local_domain_validated=bool(selection['calibrated'] and audit['calibrated']),
            selected_temperature=selection['temperature'], selected_rho_min=selection['rho_min'],
            effective_temperature=run['summary']['effective_temperature'],
            effective_rho_min=run['summary']['effective_rho_min'],
            selection_summary=selection.get('selection_summary'), audit_summary=audit['summary'],
            threshold_retuned=bool(audit.get('threshold_retuned', False)))
        fixed[str(seed)] = {'all': fixed_summary(run['candidate_diagnostics'], run['summary']['effective_rho_min'])}
        fixed[str(seed)].update({band: fixed_summary([r for r in run['candidate_diagnostics'] if r['band'] == band],
                                                    run['summary']['effective_rho_min']) for band in BANDS})
    paired = {}
    for reference in ('G0_K4', 'G1_K4'):
        if 'G2_K4' not in conditions or reference not in conditions:
            continue
        by_seed = {}
        for seed, run in runs.items():
            left = {r['task_id']: r for r in run['closed_loop_records'] if r['condition'] == 'G2_K4'}
            right = {r['task_id']: r for r in run['closed_loop_records'] if r['condition'] == reference}
            keys = sorted(left.keys() & right.keys())
            by_seed[str(seed)] = dict(tasks=len(keys), full_success_difference=mean([int(success(left[k])) - int(success(right[k])) for k in keys]),
                                     restricted_steps_difference=mean([
                                         (left[k]['steps'] if success(left[k]) else 2000)
                                         - (right[k]['steps'] if success(right[k]) else 2000) for k in keys]))
        paired[f'G2_K4 minus {reference}'] = by_seed
    return dict(
        metadata=dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                      report_script=str(Path(__file__).resolve()), report_script_sha256=digest(__file__),
                      input_sha256={str(path): digest(path) for path in inputs},
                      model_steps=100000, training_seeds=list(runs), unique_tasks=len(tasks['tasks']),
                      task_summary=tasks.get('summary'), conditions=conditions),
        interpretation=dict(
            local_success_denominators='Both successful/executed legal active probes and successful/all proposed slots are reported.',
            condition_replays='Conditions share tasks and model packages. Their repeated trajectories are paired observations, not additional independent tasks.',
            teacher_reuse='Teacher trajectories are reused at different proposal temperatures; temperature rows must not be summed as independent trials.',
            rejection_overlap='Candidate rejection reasons overlap and their percentages need not sum to 100%.',
            K1='G0/G1/G2 K=1 share the same trajectory; every decision asserts scorer identity. They are a negative control, not three independent experiments.',
            g_only='Direct final full-state goal execution for up to 2000 steps, without the local admission gate.',
            failed_calibration='If selection fails, the registered diagnostic matrix uses temperature=.1 and rho_min=.1; it does not support a trusted-local-domain causal interpretation. A failed independent audit also prevents that interpretation, without retuning.',
            component_passes='Separate ever-passed components need not occur simultaneously; only full-state success or simultaneous max normalized error <=1 confirms all seven.',
            stable_crossings='Crossings/revisits use stable 1.6-radius cell-core visits; raw boundary jitter is reported separately.',
            no_significance='Only two trained seeds: no significance claim. A degenerate [0,0] bootstrap from zero observed successes does not establish a true zero success probability.'),
        calibration=calibrations, closed_loop=closed, local_probes=local,
        fixed_candidate_diagnostics=fixed, paired_observed_differences=paired,
        envelope_rejection_components={str(seed): data['envelope_breakdown'] for seed, data in runs.items()},
        raw_action_replay_control=replay_control)


def pct(value):
    return '—' if value is None else f'{100 * value:.1f}%'


def number(value, digits=1):
    return '—' if value is None else f'{value:.{digits}f}'


def fraction(value):
    return f'{pct(value["rate"])} <small>({value["numerator"]}/{value["denominator"]})</small>'


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{escape(h)}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def closed_rows(diagnosis, scopes, bands):
    rows = []
    for scope in scopes:
        for condition in diagnosis['metadata']['conditions']:
            for band in bands:
                item = diagnosis['closed_loop'][scope][condition][band]
                rows.append([escape(scope), escape(condition), BAND_ZH[band], str(item['tasks']),
                             fraction(item['full_success']), fraction(item['xy_success']),
                             number(item['restricted_steps_mean']), number(item['actual_steps_mean']),
                             fraction(item['planning_failure_tasks']), fraction(item['accepted_candidates']),
                             fraction(item['subgoal_success']), fraction(item['local_timeout']),
                             number(item['stable_cell_crossings_mean']), number(item['stable_cell_revisits_mean']),
                             number(item['xy_path_length_mean'])])
    return rows


def render_html(diagnosis):
    metadata = diagnosis['metadata']
    headings = ['模型范围', '条件', '距离', '任务数', '完整成功', 'XY 成功', '限制步数', '实际步数',
                '规划失败任务', '有效候选', '子目标命中', '局部超时', '稳定跨格', '稳定回访', 'XY 路长']
    calibration_rows = []
    for seed, record in diagnosis['calibration'].items():
        summary = record['audit_summary']
        calibration_rows.append([seed, '通过' if record['selection_passed'] else '未通过',
                                 '通过' if record['audit_passed'] else '未通过',
                                 number(record['effective_temperature'], 2), number(record['effective_rho_min'], 2),
                                 str(summary['accepted']), pct(summary['coverage']),
                                 f'{pct(summary["success_rate"])} ({summary["successes"]}/{summary["accepted"]})',
                                 '已建立' if record['local_domain_validated'] else '未建立'])
    local_rows, component_rows, work_rows, rho_rows = [], [], [], []
    for seed, entry in diagnosis['local_probes'].items():
        account = entry['work_accounting']
        work_rows.append([seed, str(account['recorded_rows']), str(account['unique_proposed_slots']),
                          str(account['unique_probe_executions']), str(account['teacher_reused_rows'])])
        for group in entry['groups']:
            prefix = [seed, '选择集' if group['split'] == 'calibration_select' else '独立审查集',
                      number(group['temperature'], 2), group['kind']]
            local_rows.append(prefix + [str(group['proposed']), fraction(group['legal']),
                                        fraction(group['executed']), fraction(group['success_per_executed']),
                                        fraction(group['success_per_proposed']), fraction(group['xy_success_per_executed']),
                                        number(group['best_simultaneous_max_error_median'], 2),
                                        number(group['best_simultaneous_max_error_p90'], 2)])
            component_rows.append(prefix + [fraction(group['ever_passed_component'][name]) for name in COMPONENTS])
            if group['split'] == 'calibration_audit':
                rho_rows.append([seed, group['kind'], str(group['executed']['numerator']),
                                 number(group['rho_mean_executed'], 3),
                                 number(group['discounted_arrival_sample_mean_lower'], 3),
                                 number(group['discounted_arrival_sample_mean_upper'], 3),
                                 fraction(group['success_per_executed'])])
    reject_rows = []
    for scope, conditions in diagnosis['closed_loop'].items():
        for condition, bands in conditions.items():
            record = bands['all']
            reject_rows.append([scope, condition, str(record['generated_candidates'])]
                               + [fraction(record['candidate_rejections'][key]) for key in REJECTIONS]
                               + [fraction(record['rejected_planning_decisions'])])
    envelope_rows = []
    for seed, conditions in diagnosis['envelope_rejection_components'].items():
        for condition, row in conditions.items():
            envelope_rows.append([seed, condition, str(row['generated']), fraction(row['outside_any'])]
                                 + [fraction(row['component_outside_per_generated'][name]) for name in COMPONENTS])
    fixed_rows = []
    for seed, bands in diagnosis['fixed_candidate_diagnostics'].items():
        for band, record in bands.items():
            fixed_rows.append([seed, BAND_ZH[band], str(record['tasks']), fraction(record['legal']),
                               fraction(record['envelope_and_active']), fraction(record['passes_rho']),
                               fraction(record['common_admissible']), fraction(record['map_pair_ranking_accuracy']),
                               str(record['map_pair_ties'])])
    scopes = list(diagnosis['closed_loop'])
    valid_count = sum(r['local_domain_validated'] for r in diagnosis['calibration'].values())
    caveat = ('所有模型均通过选择及独立审查。' if valid_count == len(diagnosis['calibration']) else
              '至少一套模型未建立可信局部域；对应闭环结果是预先登记的诊断性比较，不能据此作可信局部执行前提下的因果归因。')
    checks = []
    for seed in metadata['training_seeds']:
        values = diagnosis['closed_loop'][f'seed_{seed}'].get('K1_shared', {}).get('all')
        if values:
            checks.append(f'seed {seed}：{values["k1_identity_decisions_checked"]} 次 K=1 决策核对')
    replay_html = ''
    replay = diagnosis.get('raw_action_replay_control')
    if replay:
        summary = replay['summary']
        followups = replay.get('followups', {})
        replay_extra = ''
        if 'one_step_control' in followups:
            one = followups['one_step_control']['summary']
            replay_extra += f"<p>相邻一步重放有 {one['full_successes']}/{one['probes']} 满足完整状态容差；轨迹误差会继续随步数累积。</p>"
        if 'action_alignment' in followups:
            alignment = followups['action_alignment']['summary']
            offsets = alignment['by_action_offset']
            replay_extra += f"<p>动作时序对照：正确 actions[t]、前一步动作、后一步动作的一步完整命中分别为 {offsets['0']['full_successes']}、{offsets['-1']['full_successes']}、{offsets['1']['full_successes']} / {alignment['paired_probes']}，不支持整体动作索引偏移一位的解释。复现偏差的具体原因尚未隔离，不能直接归因于软件版本或求解器状态。</p>"
        duration_rows = [[duration, str(item['probes']),
                          fraction(rate(item['endpoint_successes'], item['probes'])),
                          fraction(rate(item['ever_successes'], item['probes']))]
                         for duration, item in summary['by_duration'].items()]
        replay_html = f'''<div class="card"><h2>原始动作重放正对照：复现限制必须并列考虑</h2>
<p>在同一批 {summary['probes']} 个 audit 初态上，直接重放原数据动作到 teacher endpoint（不使用学习策略）。初态最大逐元素误差为 {summary['maximum_initial_absolute_error']:.3g}，但终点完整成功仅 {summary['endpoint_full_successes']}/{summary['probes']}（{pct(summary['endpoint_full_success_rate'])}）。因此 teacher 目标的低成功率不能全部归因于模型学习。</p>
{table(['记录跨度','probe 数','终点完整成功','途中完整成功'], duration_rows)}
{replay_extra}
<p>恢复后的 observation 一致，并不保证原轨迹逐步复现。原文件未提供求解器 warm-start 等额外积分状态；较长的开环动作序列也可能放大小扰动。这个对照揭示复现与完整状态目标的限制，不能单独断言环境错误；也不能把重放成功率视为学习策略的理论上限。该检查为事后诊断，未用于模型选择或修改评价门槛。</p></div>'''
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CoGHP · 100k checkpoint 完整评估</title><style>
body{{font:15px/1.6 system-ui,sans-serif;color:#183044;background:#f3f6f8;margin:0;padding:32px;}}
main{{max-width:1500px;margin:auto;}}h1{{font-size:30px;margin:0 0 6px}}h2{{font-size:21px;margin:30px 0 12px}}
p{{max-width:1100px}}.muted,small{{color:#607384}}.card{{background:white;padding:22px;border-radius:12px;margin:18px 0;box-shadow:0 2px 10px #16304408}}
.notice{{border-left:4px solid #c08218;background:#fff7e7;padding:14px 18px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}
th,td{{padding:8px 10px;text-align:right;border-bottom:1px solid #e8edf0}}th{{background:#edf3f7;color:#334d60;position:sticky;top:0}}td:first-child,th:first-child{{text-align:left}}
small{{font-size:11px}}summary{{cursor:pointer;font-weight:650}}img{{width:100%;height:auto}}code{{background:#eef2f5;padding:2px 5px;border-radius:4px}}
@media(max-width:700px){{body{{padding:12px}}.card{{padding:12px}}h1{{font-size:24px}}}}</style><main>
<h1>100k checkpoint 完整效果评估</h1><p class="muted">两套已冻结模型 · {metadata['unique_tasks']} 个固定验证任务 · {len(metadata['conditions'])} 个独立执行条件 · {escape(metadata['created_at'])}</p>
<p class="notice">{caveat} 只有两个训练 seed，不报告显著性。观察到 0 次成功不等于真实成功概率为零；退化 bootstrap 区间也不能证明这一点。</p>
{replay_html}
<div class="card"><img src="overview.png" alt="Full-state and XY task success, plus independent audit local probe success and legal coverage"></div>
<h2>校准与独立审查</h2><div class="card">{table(['seed','选择校准','独立审查','实际温度','实际 rho 门槛','审查接受数','审查覆盖率','接受域完整成功','可信局部域'], calibration_rows)}
<p>选择校准门槛为至少 100 个 probe、10 个 source episode、90% 完整成功，并要求 teacher/generated 两类均有接受样本。审查只使用固定温度和阈值，不再挑选。选择失败时依照登记采用温度 0.1、rho 门槛 0.1 执行诊断矩阵。</p></div>
<h2>完整闭环结果</h2><div class="card">{table(headings, closed_rows(diagnosis,['combined'],['all']))}
<p>完整成功要求七类状态误差在同一时刻同时达标，XY 只是位置诊断。限制步数在失败时一律记 2000；实际步数保留提前规划失败的真实执行成本。候选与子目标指标使用总计分子/分母，不对任务百分比直接求平均。</p>
<details><summary>各训练 seed 的整体结果</summary>{table(headings, closed_rows(diagnosis,scopes[1:],['all']))}</details>
<details><summary>每 seed／合并 × 同格、近、中、远场</summary>{table(headings, closed_rows(diagnosis,scopes,BANDS))}</details></div>
<h2>规划拒绝与执行诊断</h2><div class="card">{table(['范围','条件','生成候选','物理非法','非有限','已到达','域外','rho 不足','整次规划拒绝'], reject_rows)}
<details open><summary>域外候选具体超出了哪些完整状态误差范围</summary>{table(['seed','条件','实际候选数','任意分量域外',*COMPONENT_ZH], envelope_rows)}</details>
<p>上表直接读取每次决策保存的七项误差，与登记的 fit-only envelope 逐项比较。分母为实际生成候选；固定长度数组中的 padding 槽位不参与。一个候选可同时在多个分量域外。</p>
<p>候选拒绝原因可以重叠，其百分比不能相加。每次仅生成 K 个候选，不重试或补抽；全部无效则任务结束。稳定跨格与回访依据半径 1.6 的格子核心区访问，排除边界抖动。<code>g_only</code> 直接执行最终完整目标至多 2000 步，不经过局部候选门控。</p>
<p><code>K1_shared</code> 是 G0/G1/G2 的共用负对照轨迹；三者选择在每次决策逐项核对，不视为三次独立实验。{'；'.join(checks)}。</p></div>
<h2>局部执行：质量与覆盖率</h2><div class="card">{table(['seed','划分','温度','目标来源','提出数','合法/提出','执行/提出','成功/执行','成功/提出','XY 成功/执行','最佳同时误差中位','最佳同时误差 P90'], local_rows)}
<p>“最佳同时误差”是每个时刻七项误差除以各自容差后取最大值，再对整条轨迹取最小值；≤1 才表示同时达标。成功/执行评价已实际执行的合法活跃目标；成功/提出还反映生成器合法性与可执行覆盖率，二者分母不同。非法或未执行目标不伪装成真实失败 rollout。</p>
<details><summary>七个分量分别曾达标的比例（可以发生在不同时间）</summary>{table(['seed','划分','温度','目标来源',*COMPONENT_ZH], component_rows)}</details>
<details><summary>去除 teacher 跨温度复用后的真实工作量</summary>{table(['seed','记录行数','唯一提出槽位','实际 rollout','teacher 复用行'], work_rows)}</details>
<p>teacher 的一条实际轨迹可用于多个 proposal 温度的校准比较，但不是多个独立试验。不能将各分量“曾达标”误读成同时完整成功。</p></div>
<h2>Low value 与实际执行的对应</h2><div class="card">{table(['seed','audit 目标来源','同一组执行数','平均 rho','折扣到达量下界','折扣到达量上界','100 步成功率'], rho_rows)}
<p>这里在相同已执行 probe 上比较平均局部评分与删失到达量样本均值界：成功贡献 0.99 的到达步数次方；100 步未成功的上界增加 0.99<sup>101</sup>。这些是删失界，不是置信区间。rho 既不是已校准成功概率，也不能直接解释成 100 步成功率。</p></div>
<h2>固定候选上的 high value 位置排序诊断</h2><div class="card">{table(['seed','距离','任务数','合法候选','域内且活跃','rho 通过','共同有效','地图两两排序正确','critic 并列'], fixed_rows)}
<p>仅对有已知且不同地图距离的合法候选比较 high value 排序；同一任务候选对彼此相关。地图距离只描述位置路线，不能当作完整状态最优性真值，也不是闭环成功率。</p></div>
<p class="muted">报告仅读取已完成产物，不修改模型或登记代码。详细数值、输入 SHA256 与报告脚本 SHA256 见 <a href="diagnosis.json">diagnosis.json</a>。</p></main></html>'''
    return html


def plot_overview(diagnosis, path):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/coghp-evaluation-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    conditions = diagnosis['metadata']['conditions']
    overall = {name: rows['all'] for name, rows in diagnosis['closed_loop']['combined'].items()}
    local = []
    for seed, group in diagnosis['local_probes'].items():
        for row in group['groups']:
            if row['split'] == 'calibration_audit':
                local.append((f'Seed {seed} / {row["kind"]}', row))
    fig, axes = plt.subplots(1, 3, figsize=(22, max(7, .48 * len(conditions) + 1.8)),
                             gridspec_kw={'width_ratios': [1.15, 1.05, 1]})
    y = np.arange(len(conditions))
    axes[0].barh(y - .16, [overall[c]['full_success']['rate'] or 0 for c in conditions],
                 .30, label='Full-state success / tasks', color='#168879')
    axes[0].barh(y + .16, [overall[c]['xy_success']['rate'] or 0 for c in conditions],
                 .30, label='XY success / tasks', color='#86a9d2')
    for i, condition in enumerate(conditions):
        record = overall[condition]
        axes[0].text(.995, i, f'{record["full_success"]["numerator"]}/{record["tasks"]} full',
                     va='center', ha='right', fontsize=8, color='#34495a')
    axes[0].set_yticks(y, conditions)
    axes[0].invert_yaxis()
    axes[0].set_title('Closed-loop success: two frozen checkpoints')
    y = np.arange(len(local))
    axes[1].barh(y - .22, [row['legal']['rate'] or 0 for _, row in local], .2,
                 label='Legal / proposed', color='#c9d4df')
    axes[1].barh(y, [row['success_per_executed']['rate'] or 0 for _, row in local], .2,
                 label='Full success / executed', color='#168879')
    axes[1].barh(y + .22, [row['success_per_proposed']['rate'] or 0 for _, row in local], .2,
                 label='Full success / proposed', color='#ddad58')
    axes[1].set_yticks(y, [name for name, _ in local])
    for index, (_, row) in enumerate(local):
        if row['success_per_executed']['denominator'] == 0:
            axes[1].text(.99, index, 'No executions: success/executed undefined',
                         ha='right', va='center', fontsize=8, color='#8b5c1c')
    axes[1].invert_yaxis()
    axes[1].set_title('Independent audit: local probe quality and coverage')
    planning = [condition for condition in conditions if condition != 'g_only']
    positions = np.arange(len(planning))
    axes[2].barh(positions - .16, [overall[c]['planning_failure_tasks']['rate'] or 0 for c in planning],
                 .3, label='Planning failures / tasks', color='#b46454')
    axes[2].barh(positions + .16, [overall[c]['candidate_rejections']['outside_envelope']['rate'] or 0 for c in planning],
                 .3, label='Outside envelope / candidates', color='#d7af80')
    axes[2].set_yticks(positions, planning)
    axes[2].invert_yaxis()
    axes[2].set_title('Planning termination and admission failures')
    if not planning:
        axes[2].text(.5, .5, 'No planning conditions in this fixture', transform=axes[2].transAxes,
                     ha='center', va='center')
    for axis in axes:
        axis.set_xlim(0, 1)
        axis.set_xticks(np.linspace(0, 1, 6), ['0%', '20%', '40%', '60%', '80%', '100%'])
        axis.grid(axis='x', color='#dfe6eb', alpha=.7)
        axis.set_axisbelow(True)
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.08), fontsize=9, frameon=False)
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'100,000-step CoGHP evaluation | {diagnosis["metadata"]["unique_tasks"]} held-out tasks | no candidate retries',
                 fontsize=15, fontweight='bold')
    fig.text(.02, .012, 'XY is diagnostic only. Two training seeds do not establish significance. Empty denominators are reported as undefined in the tables.',
             fontsize=9, color='#52697c')
    fig.tight_layout(rect=(0, .06, 1, .94))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def generate(root, replay_path=None):
    root, protocol, tasks, runs, inputs = load_completed(root)
    replay = None
    default_replay = settings.path('diagnostics') / 'replay.json'
    if not default_replay.is_file():
        default_replay = settings.run('replay_control')
    candidate = Path(replay_path) if replay_path else default_replay
    if candidate.is_file():
        loaded = read(candidate)
        if str(root) == loaded.get('campaign'):
            for name, expected in [('protocol.json', loaded.get('protocol_sha256')),
                                   ('probes.json', loaded.get('probes_sha256'))]:
                if expected and digest(root / name) != expected:
                    raise ValueError('Replay control does not refer to this frozen protocol/probe set.')
            replay = {key: value for key, value in loaded.items() if key != 'records'}
            replay['source_path'] = str(candidate.resolve())
            inputs.append(candidate)
            replay['followups'] = {}
            for suffix, filename, input_name in (('one_step_control', 'replay_step.json', 'replay_step'),
                                                  ('action_alignment', 'action_alignment.json', 'action_alignment')):
                followup_path = candidate.with_name(filename)
                if not followup_path.is_file():
                    followup_path = settings.run(input_name)
                if followup_path.is_file():
                    followup = read(followup_path)
                    if followup.get('probes_sha256') == digest(root / 'probes.json'):
                        replay['followups'][suffix] = {key: value for key, value in followup.items() if key != 'records'}
                        inputs.append(followup_path)
        elif replay_path:
            raise ValueError('Explicit replay control belongs to a different evaluation campaign.')
    elif replay_path:
        raise ValueError('Explicit replay control file does not exist.')
    diagnosis = build_diagnosis(protocol, tasks, runs, inputs, replay)
    # Generate the plot first so missing plotting dependencies do not leave a
    # report claiming a complete artifact bundle.
    plot_overview(diagnosis, root / 'overview.png')
    (root / 'diagnosis.json').write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (root / 'report.html').write_text(render_html(diagnosis))
    return {'report': str(root / 'report.html'), 'overview': str(root / 'overview.png'),
            'diagnosis': str(root / 'diagnosis.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root', type=Path, required=True)
    parser.add_argument('--replay-control', type=Path,
                        help='Optional post-hoc raw-action control JSON; defaults to the matching repository control.')
    args = parser.parse_args()
    print(json.dumps(generate(args.campaign_root, args.replay_control), ensure_ascii=False))


if __name__ == '__main__':
    main()
