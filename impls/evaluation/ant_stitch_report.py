"""Rebuild handoff results and the completion ledger from immutable evidence."""
from collections import Counter, defaultdict
import gzip
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from impls.evaluation.ant_stitch_audit import episode, shard
from impls.experiments.ant_stitch_dispatch import formal_identity, inputs, model_preflight, schedule, shard_output
from impls.utils.baseline_support import read, sha, stamp, write


def graph_size(n, pairs, connection):
    values = np.array(pairs, dtype=np.int32).reshape(-1, 2)
    graph = csr_matrix((np.ones(len(values), dtype=np.int8), (values[:, 0], values[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=True, connection=connection)
    return int(np.bincount(labels).max())


def geometry_evidence(root, cfg):
    directory = root / 'geometry'
    manifest = read(directory / 'manifest.json')
    for name, digest in manifest['files'].items():
        if sha(directory / name) != digest:
            raise ValueError(f'Geometric evidence changed: {name}')
    if (manifest['dataset']['sha256'] != read(root / 'data.json')['train']['sha256'] or
        read(directory / 'audit.json')['status'] != 'passed'):
        raise ValueError('Missing audit or data identity mismatch')
    n = cfg['trajectory_count']
    radii = read(directory / 'radii.json')
    skeleton = read(directory / 'skeleton.json')['edges']
    if len(skeleton) != n - 1 or radii['episodes'] != n or radii['frames'] != cfg['frame_count']:
        raise ValueError('Full geometry forest/report counts differ from registered data')
    for threshold in radii['thresholds']:
        weight = int(threshold['radius_sq_integer'])
        edge_pairs = [(int(e['distance_sq_integer']), e['episode_a'], e['episode_b']) for e in skeleton]
        below = graph_size(n, [(a, b) for d, a, b in edge_pairs if d < weight], 'weak')
        inclusive = graph_size(n, [(a, b) for d, a, b in edge_pairs if d <= weight], 'weak')
        target = threshold['target_episodes']
        if (below, inclusive) != (threshold['strict_largest'], threshold['inclusive_largest']) or not (
                target <= inclusive and (weight == 0 or below < target)):
            raise ValueError('Skeleton did not reproduce the registered threshold')
    return radii


def _interval(differences, cfg):
    if not differences:
        return None
    values = np.asarray(differences)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    means = values[rng.integers(len(values), size=(cfg['bootstrap_replicates'], len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(means, [.025, .975]).tolist())


def tally(pairs, n, cfg):
    edge_scores, route_scores = defaultdict(Counter), defaultdict(Counter)
    graphs, contrasts = defaultdict(list), defaultdict(list)
    hit_steps = defaultdict(lambda: defaultdict(Counter))
    for question, arms in pairs:
        for level in question['radius_ids']:
            if 'hops' not in question:
                entry = edge_scores[level]
                entry['registered'] += 1
                if arms is None:
                    continue
                stitched, natural = arms
                received = stitched['stages'][0]['hit_step']
                entry['paired'] += 1
                entry['entry'] += received is not None
                entry['zero_step_entry'] += received == 0
                entry['joined'] += stitched['success']
                entry['b_original'] += natural['success']
                entry['joined_given_b'] += natural['success'] and stitched['success']
                entry['joined_only'] += stitched['success'] and not natural['success']
                entry['b_original_only'] += natural['success'] and not stitched['success']
                if received is not None:
                    hit_steps[level]['entry'][received] += 1
                if stitched['success']:
                    graphs[level].append((question['source_trajectory'], question['target_trajectory']))
                    finish = stitched['stages'][-1]
                    hit_steps[level]['stitched_b_plus'][finish['hit_step'] - finish['start_step']] += 1
                if natural['success']:
                    hit_steps[level]['original_b_plus'][natural['stages'][-1]['hit_step']] += 1
            else:
                hops = len(question['hops'])
                route = route_scores[level, hops]
                route['registered'] += 1
                if arms is None:
                    continue
                composed, direct = arms
                route['paired'] += 1
                route['complete'] += composed['success']
                route['composed_final'] += composed['final_goal_success']
                route['direct_final'] += direct['final_goal_success']
                entries = [stage for stage in composed['stages'] if stage['kind'] == 'entry']
                route['complete_within_radius'] += composed['success'] and all(
                    level in stage['within_radius_ids'] for stage in entries)
                for stage in entries:
                    route[f"hop_{stage['hop']}_started"] += 1
                    route[f"hop_{stage['hop']}_passed"] += stage['hit_step'] is not None
                failure = composed['first_failure']
                if failure:
                    route[f"failure_{failure['kind']}_{failure['hop']}_{failure['reason']}"] += 1
                contrasts[level, hops].append(int(composed['final_goal_success']) - int(direct['final_goal_success']))
    for level, counts in edge_scores.items():
        if counts['paired']:
            counts['weak_largest'] = graph_size(n, graphs[level], 'weak')
            counts['strong_largest'] = graph_size(n, graphs[level], 'strong')
            counts['weak_share'] = counts['weak_largest'] / n
            counts['strong_share'] = counts['strong_largest'] / n
            counts['paired_success_difference'] = (counts['joined_only'] - counts['b_original_only']) / counts['paired']
            counts['joined_given_b_rate'] = counts['joined_given_b'] / counts['b_original'] if counts['b_original'] else None
    return {
        'edges': {level: {**counts, 'first_arrival_steps': dict(hit_steps[level])}
                  for level, counts in edge_scores.items()},
        'routes': {f'{level}/{hops}': {**counts, 'final_paired_difference': _interval(contrasts[level, hops], cfg)}
                   for (level, hops), counts in route_scores.items()},
    }


def _preflight_inventory(root, cfg, data, weights):
    checks = {}
    training_dataset = cfg.get('weight_training_dataset', cfg['dataset'])
    engineering = root / 'preflight/navigate/engineering_summary.json'
    benchmark = read(engineering)['checkpoint_benchmarks'] if engineering.is_file() else {}
    with np.load(data['validation']['path'], allow_pickle=False) as frames:
        raw_xy = frames['qpos'][:, :2].astype(np.float64)
    for domain in ('navigate', 'stitch'):
        checks[domain] = {}
        for method in cfg['methods']:
            file = root / 'preflight' / domain / method / 'summary.json'
            if file.is_file():
                folder = file.parent
                fact, validation = read(file), read(folder / 'audit.json')
                digest = sha(file)
                checked = sha(folder / 'audit.json')
                if (domain == 'navigate' and method in benchmark and
                    (digest, checked) != (benchmark[method]['summary_sha256'], benchmark[method]['audit_sha256'])):
                    raise ValueError(f'Engineering preflight evidence changed: {method}')
                if (fact['weight_training_dataset'] != f'antmaze-giant-{domain}-v0' or
                    fact['dataset_sha256'] != data['validation']['sha256'] or not validation['passed'] or
                    fact['records_sha256'] != sha(folder / 'records.json') or
                    fact['trajectory_sha256'] != sha(folder / 'trajectories.npz') or
                    fact['input_identity']['validation_bank_sha256'] != sha(folder / 'validation_cases.json')):
                    raise ValueError(f'Preflight domain, archive or traces differ: {domain}/{method}')
                weight = weights[method]
                if fact['weight_training_dataset'] == training_dataset and weight['status'] == 'verified':
                    record = weight['record']
                    if any(fact[key] != record[key] for key in ('checkpoint_sha256', 'flags_sha256', 'source_signature')):
                        raise ValueError(f'Preflight checkpoint differs from the registered checkpoint: {domain}/{method}')
                rows = {q['question_id']: q for q in read(folder / 'validation_cases.json')}
                levels = {int(k): v for k, v in fact['radius_squared'].items()}
                records = read(folder / 'records.json')
                with np.load(folder / 'trajectories.npz', allow_pickle=False) as traces:
                    xy, actions, oi, ai = (traces[key] for key in (
                        'physical_xy', 'actions', 'observation_offsets', 'action_offsets'))
                    for i, row in enumerate(records):
                        episode(row, rows[row['question_id']], xy[oi[i]:oi[i+1]], actions[ai[i]:ai[i+1]],
                                raw_xy, levels, cfg, fact['environment']['dt'])
                checks[domain][method] = dict(summary=str(file.relative_to(root)), summary_sha256=digest,
                                              audit_sha256=checked, independently_replayed_rows=len(records))
    return checks


def report(root, cfg):
    radii = geometry_evidence(root, cfg)
    levels, hashes, _, eligible = inputs(root)
    bank = read(root / 'questions/manifest.json')
    question_audit = read(root / 'questions/audit.json')
    if not question_audit['passed'] or question_audit['manifest_sha256'] != hashes['questions/manifest.json']:
        raise ValueError('Question audit does not match the frozen bank')
    for name, digest in bank['files'].items():
        if sha(root / 'questions' / name) != digest:
            raise ValueError(f'Question ledger changed: {name}')
    for name, digest in bank['inputs'].items():
        if sha(root / 'geometry' / name) != digest:
            raise ValueError(f'Question source changed: {name}')
    dispatch = schedule(root, cfg)
    weights = read(root / 'weights.json')['methods']
    if set(weights) != set(cfg['methods']):
        raise ValueError('Weight ledger methods differ from the registered cohort')
    training_dataset = cfg.get('weight_training_dataset', cfg['dataset'])
    data = read(root / 'data.json')
    source_digest = read(root / 'rollout_source.json')['manifest_sha256'] if (
        root / 'rollout_source.json').is_file() else None
    with np.load(root / 'geometry/frames.npz', allow_pickle=False) as frames:
        raw_xy = frames['xy'].astype(np.float64)

    analysis = root / 'analysis'
    analysis.mkdir(exist_ok=True)
    paired_path = analysis / 'paired_rollouts.jsonl.gz'
    temporary = paired_path.with_suffix('.tmp')
    expected_paths = {shard_output(root, method, level, index)
                      for method in cfg['methods'] for level, chunks in dispatch['shards'].items()
                      for index in range(len(chunks))}
    unexpected = set(root.glob('rollouts/*/radius_*/shard_*')) - expected_paths
    errors = [{'shard': str(folder.relative_to(root)), 'reason': 'Unexpected shard outside the frozen dispatch plan'}
              for folder in sorted(unexpected)]
    missing, coverage = {}, {}
    verified_shards, trajectories, steps = 0, 0, 0
    with gzip.open(temporary, 'wt', encoding='utf-8') as ledger:
        for method, weight in weights.items():
            evidence = {}
            verified_weight = weight['status'] == 'verified'
            model = weight['record'] if verified_weight else None
            expected_preflight = model_preflight(root, model) / 'summary.json' if verified_weight else None
            for level, chunks in dispatch['shards'].items():
                for index, ids in enumerate(chunks):
                    folder = shard_output(root, method, level, index)
                    if not folder.exists():
                        continue
                    try:
                        if not verified_weight:
                            raise ValueError('Shard has no verified checkpoint')
                        identity = formal_identity(root, model, method, level, index, hashes, data, source_digest)
                        scores, summary = shard(folder, [eligible[question_id] for question_id in ids],
                                                model, identity, raw_xy, levels, cfg)
                    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
                        errors.append({'shard': str(folder.relative_to(root)), 'reason': str(error)})
                        continue
                    verified_shards += 1
                    trajectories += len(scores)
                    steps += summary['control_steps']
                    for ordinal, (key, record) in enumerate(scores.items()):
                        evidence[key] = (record, str(folder.relative_to(root)), ordinal)
            method_pairs = []
            missing_rows = Counter()
            for question_id, question in eligible.items():
                arms = ('composed', 'direct') if 'hops' in question else ('stitch', 'b_original')
                observed = [evidence.get((question_id, arm)) for arm in arms]
                status = []
                for arm, value in zip(arms, observed):
                    if value is None:
                        reason = weight['status'] if not verified_weight else (
                            'formal_shard_pending_or_unverified' if expected_preflight.exists() else 'registered_preflight_pending')
                        missing_rows[reason] += 1
                        status.append({'condition': arm, 'missing_reason': reason})
                    else:
                        record, folder, ordinal = value
                        status.append({'condition': arm, 'shard': folder, 'ordinal': ordinal, 'result': record})
                method_pairs.append((question, [value[0] for value in observed] if all(observed) else None))
                item = dict(method=method, weight_training_dataset=training_dataset,
                            evaluation_dataset=cfg['dataset'], question_id=question_id,
                            radius_ids=question['radius_ids'], arms=status)
                ledger.write(json.dumps(item, separators=(',', ':'), ensure_ascii=False) + '\n')
            missing[method] = missing_rows
            coverage[method] = tally(method_pairs, cfg['trajectory_count'], cfg)
    temporary.replace(paired_path)
    counts = {method: sum(values.values()) for method, values in missing.items()}
    if trajectories + sum(counts.values()) != dispatch['formal_condition_rows']:
        raise ValueError('Global condition accounting differs from frozen bank')
    weight_count = sum(item['status'] == 'verified' for item in weights.values())
    audit = dict(
        generated_at=stamp(), status='complete' if weight_count == len(cfg['methods']) and
        not any(counts.values()) and not errors else 'incomplete',
        weight_training_dataset=training_dataset, evaluation_dataset=cfg['dataset'],
        expected_unique_condition_rows=dispatch['formal_condition_rows'], verified_condition_rows=trajectories,
        expected_radius_reused_condition_rows=dispatch['radius_reused_condition_rows'],
        verified_control_steps=steps, verified_shards=verified_shards,
        missing_condition_rows_by_method=counts, missing_reasons_by_method=missing, errors=errors,
        missing_or_invalid_weights={m: w['status'] for m, w in weights.items() if w['status'] != 'verified'},
        input_sha256=hashes, weights_sha256=sha(root / 'weights.json'),
        pair_ledger_sha256=sha(paired_path), preflights=_preflight_inventory(root, cfg, data, weights),
        geometry_thresholds=[{k: t[k] for k in ('coverage', 'target_episodes', 'radius', 'radius_sq_integer',
                                                'strict_largest', 'inclusive_largest')}
                             for t in radii['thresholds']],
        geometry_audit_sha256=sha(root / 'geometry/audit.json'),
        question_audit_sha256=hashes['questions/audit.json'], worker_source_sha256=source_digest,
        parent_process_observation_sha256=sha(root / 'parent_process_observation.json')
        if (root / 'parent_process_observation.json').is_file() else None)
    write(analysis / 'completion_audit.json', audit)
    write(analysis / 'method_metrics.json', coverage)
    lines = findings(audit, radii, bank, coverage, cfg)
    temp_report = root / 'FINDINGS.md.tmp'
    temp_report.write_text('\n'.join(lines) + '\n')
    temp_report.replace(root / 'FINDINGS.md')
    return audit


def findings(audit, radii, bank, metrics, cfg):
    done = audit['verified_condition_rows']
    expected = audit['expected_unique_condition_rows']
    training_dataset = cfg.get('weight_training_dataset', cfg['dataset'])
    transfer = training_dataset != cfg['dataset']
    label = cfg.get('cohort_label', training_dataset)
    title = f'# {label} · AntMaze-Giant-Stitch 轨迹接续' if transfer else '# AntMaze-Giant-Stitch 轨迹连网与策略串联'
    text = [
        title, '',
        f"闭环已核验 **{done:,}/{expected:,}** 个回合。模型用 `{training_dataset}` 训练，"
        f"在 `{cfg['dataset']}` 冻结题库上评估。所有检查点均为 seed {cfg['model_seed']}、"
        f"{cfg['checkpoint_step']:,} 步。",
        '',
    ]
    if audit['missing_or_invalid_weights']:
        methods = '、'.join('CoGHP' if m == 'coghp' else m.upper() for m in audit['missing_or_invalid_weights'])
        text.extend([f'尚待核验权重的方法有 {methods}。', ''])
    text.extend([
        '## 整库几何', '',
        f"完整训练集含 {radii['episodes']:,} 条轨迹、{radii['frames']:,} 帧。"
        '以轨迹为节点，以两条轨迹原始物理 XY 帧的最短欧氏距离作为无向边权。', '',
        '| 覆盖目标 | 最小半径（米） | 半径下方最大分量 | 含等号最大分量 |',
        '|---|---:|---:|---:|',
    ])
    for t in radii['thresholds']:
        text.append(f"| {t['coverage']:.0%} | {t['radius']} | {t['strict_largest']:,} | {t['inclusive_largest']:,} |")
    text.extend(['', '用整数距离平方保留同距合并。独立空间索引枚举及骨架读回复现每个阈值两侧的分区。',
                 '[几何阈值](geometry/radii.json) · [合并骨架](geometry/skeleton.json) · [几何审计](geometry/audit.json)', '',
                 '## 冻结的试题', '',
                 '| 覆盖目标 | 可试逐边方向 | 无合格后续目标 | 合格帧对超半径 | 两接缝入选/可构造 | 四接缝入选/可构造 |',
                 '|---|---:|---:|---:|---:|---:|'])
    radius_labels = {str(level['level_id']): '/'.join(f'{q:.0%}' for q in level['coverages'])
                     for level in radii['levels']}
    for index, radius_label in radius_labels.items():
        count, route = bank['edge_counts'][index], bank['route_counts'][index]
        text.append(f"| {radius_label} | {count.get('eligible', 0):,} | {count.get('no_valid_goal', 0):,} | "
                    f"{count.get('outside_radius', 0):,} | {route['2']['selected']}/{route['2']['constructible']} | "
                    f"{route['4']['selected']}/{route['4']['constructible']} |")
    text.extend(['', '三个观测半径均小于 10 厘米接续容差。逐边试验的 A 记录起点满足零步切换条件，'
                 '因此这些回合考察贴邻记录物理状态能否续走。连续路线后续接缝从实际到达状态发起。',
                 '[题库及路线可构造数](questions/manifest.json) · [运行分片表](dispatch_plan.json)', '',
                 '## 跨域闭环' if transfer else '## 正式闭环', ''])
    if not done:
        text.extend(['冻结题库的配对闭环正在等待核验。'
                     ' [预检和资源估算](preflight/navigate/engineering_summary.json)', ''])
    else:
        text.extend([
            '| 几何覆盖目标 | 方法 | 已验证逐边配对 | 接入 | 联合成功 | B 对照成功 | B 成功时接续成功 | 接续−B | 成功边弱/强分量 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        ])
        for method, item in metrics.items():
            method_label = 'CoGHP' if method == 'coghp' else method.upper()
            for level, row in item['edges'].items():
                if row.get('paired'):
                    within_b = row['joined_given_b_rate']
                    retention = f"{row['joined_given_b']}/{row['b_original']} ({within_b:.1%})" if within_b is not None else '—'
                    text.append(f"| {radius_labels[str(level)]} | {method_label} | {row['paired']}/{row['registered']} | {row['entry']} | "
                                f"{row['joined']} | {row['b_original']} | {retention} | {100 * row['paired_success_difference']:+.2f} pp | "
                                f"{row['weak_largest']}/{row['strong_largest']} |")
        text.extend(['', '| 几何覆盖目标/跳数 | 方法 | 已验证路线配对 | 串联完整成功 | 串联/直达终点成功 | 全部接缝在半径内且完成 | 终点配对差（95% 区间） |',
                     '|---|---|---:|---:|---:|---:|---:|'])
        for method, item in metrics.items():
            method_label = 'CoGHP' if method == 'coghp' else method.upper()
            for level_hops, row in sorted(item['routes'].items()):
                if row.get('paired'):
                    level, hops = level_hops.split('/')
                    delta = row['final_paired_difference']
                    lo, hi = delta['ci95']
                    text.append(f"| {radius_labels[level]}/{hops} | {method_label} | {row['paired']}/{row['registered']} | {row['complete']} | "
                                f"{row['composed_final']}/{row['direct_final']} | {row['complete_within_radius']} | "
                                f"{100*delta['mean']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] pp |")
        text.extend(['', '成功边分量以 5,000 条训练轨迹为分母，对应已验证方向的覆盖下界。'
                     f"终点配对区间按路线整体重采样 {cfg['bootstrap_replicates']:,} 次，以冻结题库和单个 checkpoint 为条件。", ''])
    text.extend(['[逐对账本](analysis/paired_rollouts.jsonl.gz) · [统计](analysis/method_metrics.json) · '
                 '[完整性审计](analysis/completion_audit.json) · [权重及缺项](weights.json)', ''])
    return text
