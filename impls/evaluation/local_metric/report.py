"""Paired local-selection estimates and independent trace readback."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from impls.evaluation.local_metric.rollout import load_traces
from impls.runtime.artifacts import read, write


METRICS = ('xy', 'ddl', 'qrl_iqe')
KEEP = (1, 2, 3, 4, 6)


def first_hit(errors, radius, horizon):
    hits = np.flatnonzero(np.asarray(errors[:horizon + 1]) <= radius)
    return int(hits[0]) if len(hits) else None


def readback(path, queries, in_memory, radii, budgets):
    traces = load_traces(path)
    if len(traces) != len(queries) or len(traces) != len(in_memory):
        raise ValueError('Trace or query count changed')
    compared = 0
    continued = 0
    stops = defaultdict(int)
    steps = 0
    for row, saved, original in zip(queries, traces, in_memory, strict=True):
        if saved['query'] != row['query'] or original['query'] != row['query']:
            raise ValueError('Trace identity differs from query table')
        end = len(saved['errors']) - 1
        if not 0 <= end <= max(budgets):
            raise ValueError('Trace has an invalid control-step count')
        if saved['stop'] == 'budget' and end != max(budgets):
            raise ValueError('Budget-ended trace did not reach the budget')
        steps += end
        stops[saved['stop']] += 1
        hits = saved['native_hits']
        continued += bool(hits and hits[0] < end)
        if not np.array_equal(saved['errors'], original['errors']) or not np.array_equal(saved['xy'], original['xy']):
            raise ValueError('Stored position errors differ from live records')
        for radius in radii:
            for horizon in budgets:
                value = next((t for t, error in enumerate(saved['errors']) if t <= horizon and error <= radius), None)
                if value != first_hit(original['errors'], radius, horizon):
                    raise ValueError('First-hit recomputation mismatch')
                compared += 1
    return dict(valid=True, queries=len(queries), step_count=steps, stop_counts=dict(stops),
                readback_checks=compared, continued_after_native_hit=continued,
                max_restored_observation_delta=max(t['initial_observation_delta'] for t in traces))


def query_rows(queries, traces, radii, budgets, scores=None):
    result = []
    for j, (q, trace) in enumerate(zip(queries, traces, strict=True)):
        errors = trace['errors']
        row = {**q, 'stop': trace['stop'], 'steps': len(errors) - 1,
               'min_error_m': float(min(errors)), 'last_error_m': float(errors[-1]),
               'native_first_hit': next(iter(trace['native_hits']), None)}
        if scores is not None:
            row.update({metric: float(scores[metric][j]) for metric in METRICS})
        for budget in budgets:
            for radius in radii:
                row[f'hit_{budget}_{radius:g}m'] = first_hit(errors, radius, budget)
        result.append(row)
    return result


def save_csv(path, rows):
    if not rows:
        raise ValueError('Cannot publish an empty result table')
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temporary = Path(path).with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def pilot_audit(output, queries, traces, cfg, seconds):
    radii, budgets = cfg['radii_m'], [cfg['primary_budget']]
    result = readback(output / 'trajectories.npz', queries, traces, radii, budgets)
    save_csv(output / 'queries.csv', query_rows(queries, traces, radii, budgets))
    return dict(result, rollout_seconds=seconds)


def compare(rows, cfg):
    group = defaultdict(list)
    for row in rows:
        if row['cross'] and row['phase'] == 'evaluation':
            group[row['anchor']].append(row)
    if not group:
        raise ValueError('Missing held-out evaluation candidates')
    bank = sorted(group.values(), key=lambda x: x[0]['anchor'])
    for values in bank:
        if len(values) != cfg['cross_targets'] or len({row['target'] for row in values}) != len(values):
            raise ValueError('Invalid common candidate denominator')
        if any(row['xy_distance'] <= max(cfg['radii_m']) for row in values):
            raise ValueError('Time-zero success entered an evaluation denominator')
    cluster = np.array([rows[0]['group'] for rows in bank])
    scores = {m: np.array([[r[m] for r in v] for v in bank]) for m in METRICS}
    if not all(np.isfinite(m).all() for m in scores.values()):
        raise ValueError('Nonfinite metric score')
    if any(not np.any(np.ptp(scores[m], axis=1) > 1.e-7) for m in METRICS[1:]):
        raise ValueError('The learned model cannot distinguish any common candidate')
    orders = {}
    # Use one predeclared tie break, shared by all models and stable across reruns.
    candidate_keys = np.array([[r['target'] for r in v] for v in bank])
    for m in METRICS:
        orders[m] = np.lexsort((candidate_keys, scores[m]), axis=1)
    rng = np.random.default_rng(cfg['sampling_seed'])
    groups = [np.flatnonzero(cluster == k) for k in np.unique(cluster)]
    draws = rng.integers(len(groups), size=(cfg['bootstrap_replicates'], len(groups)))
    results, breakdown = [], []
    for budget in cfg['budgets']:
        for radius in cfg['radii_m']:
            key = f'hit_{budget}_{radius:g}m'
            answers = np.array([[r[key] is not None for r in v] for v in bank])
            hits = answers.sum(axis=1)
            for keep in KEEP:
                oracle = np.minimum(hits, keep) / keep
                selected = {name: np.take_along_axis(answers, order[:, :keep], axis=1)
                            for name, order in orders.items()}
                xy = selected['xy'].mean(axis=1)
                for name, outcomes in selected.items():
                    precision = outcomes.mean(axis=1)
                    difference = precision - xy
                    totals = np.asarray([difference[g].sum() for g in groups])
                    sizes = np.asarray([len(g) for g in groups])
                    draws_mean = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
                    bounds = np.quantile(draws_mean, [.025, .975])
                    results.append(dict(budget=budget, radius_m=radius, keep=keep, metric=name,
                                        anchors=len(answers), selected=outcomes.size, hits=int(outcomes.sum()),
                                        precision=float(precision.mean()), hit_any=float(outcomes.any(axis=1).mean()),
                                        oracle_precision=float(oracle.mean()), oracle_any=float((hits > 0).mean()),
                                        random_precision=float((hits / answers.shape[1]).mean()),
                                        oracle_gap=float((oracle - precision).mean()),
                                        diff_xy=float(difference.mean()), diff_lo=float(bounds[0]),
                                        diff_hi=float(bounds[1]),
                                        candidate_hit_histogram=np.bincount(hits, minlength=7).tolist()))
                    if keep == cfg['top_k'] and budget == cfg['primary_budget']:
                        buckets = defaultdict(list)
                        for i, indices in enumerate(orders[name][:, :keep]):
                            for j in indices:
                                q = bank[i][j]
                                label = (q['wall'], q['band'], q['movement_pair'])
                                buckets[label].append(answers[i, j])
                        for (wall, band, paired), outcome in sorted(buckets.items()):
                            breakdown.append(dict(metric=name, radius_m=radius, wall=wall, band=band,
                                                  movement_pair=paired, selected=len(outcome),
                                                  hits=int(sum(outcome)), precision=float(np.mean(outcome))))
    return results, breakdown


def independent_precision(rows, metric, horizon, radius, keep):
    key = f'hit_{horizon}_{radius:g}m'
    bank = defaultdict(list)
    for row in rows:
        if row['cross'] and row['phase'] == 'evaluation':
            bank[row['anchor']].append(row)
    totals = dict(hits=0, selected=0, oracle=0, any=0, all_hits=0, all_candidates=0)
    for values in bank.values():
        chosen = sorted(values, key=lambda row: (row[metric], row['target']))[:keep]
        possible = sum(row[key] is not None for row in values)
        totals['hits'] += sum(row[key] is not None for row in chosen)
        totals['selected'] += len(chosen)
        totals['oracle'] += min(keep, possible)
        totals['any'] += possible > 0
        totals['all_hits'] += possible
        totals['all_candidates'] += len(values)
    return totals


def _from_csv(path):
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if key in ('anchor', 'target', 'query', 'anchor_episode', 'group'):
                    row[key] = int(value)
                elif key in ('cross', 'movement_pair', 'wall'):
                    row[key] = value == 'True' if value else None
                elif key in METRICS or key in ('xy_distance', 'min_error_m', 'last_error_m'):
                    row[key] = float(value)
                elif key.startswith('hit_'):
                    row[key] = int(value) if value else None
            yield row


def summarize(root, cfg):
    """Recompute the final tables from raw saved positions and serialized answers."""
    from impls.runtime.artifacts import sha

    summary, primary, examples, audits = [], [], [], []
    for body in cfg['bodies']:
        base = root / body
        bank = read(base / 'bank/manifest.json')
        if cfg != bank['configuration']:
            raise ValueError('Formal settings changed after query registration')
        queries = read(base / 'bank/queries.json')
        with np.load(base / 'bank/frames.npz', allow_pickle=False) as frames:
            target_rows = np.searchsorted(frames['frame_rows'], [q['target'] for q in queries])
            goals = frames['qpos'][target_rows, :2]
        trained = read(base / 'models/completion.json')
        if trained['configuration'] != cfg or trained['data'] != bank['data']:
            raise ValueError('Metric training identity differs from the bank')
        for model, digest in trained['models'].items():
            checkpoint = base / 'models' / f"{model}-{cfg['metric_updates']}.msgpack"
            if sha(checkpoint) != digest:
                raise ValueError(f'Training checkpoint changed: {checkpoint}')
        for method in cfg['methods']:
            folder = base / 'actors' / method
            receipt = read(folder / 'completion.json')
            if receipt['identity']['bank'] != sha(base / 'bank/manifest.json'):
                raise ValueError('Formal receipt points to a different query bank')
            for file, digest in receipt['files'].items():
                if sha(folder / file) != digest:
                    raise ValueError(f'Actor result changed: {folder / file}')
            candidates = list(_from_csv(folder / 'queries.csv'))
            traces = load_traces(folder / 'trajectories.npz')
            if len(queries) != len(candidates) or len(queries) != len(traces):
                raise ValueError('Query count differs from published bank')
            checked_values = 0
            for proposed, row, trace, goal in zip(queries, candidates, traces, goals, strict=True):
                if any(row[k] != proposed[k] for k in ('query', 'anchor', 'target', 'anchor_episode', 'phase', 'cross')):
                    raise ValueError('Candidate identity changed during execution')
                errors = np.sqrt(np.sum((trace['xy'] - goal) ** 2, axis=1))
                if not np.array_equal(errors, trace['errors']):
                    raise ValueError('Error trace differs from saved physical position')
                for budget in cfg['budgets']:
                    for radius in cfg['radii_m']:
                        key = f'hit_{budget}_{radius:g}m'
                        computed = next((i for i, val in enumerate(errors[:budget + 1]) if val <= radius), None)
                        if row[key] != computed:
                            raise ValueError('Serialized first hit differs from physical positions')
                        checked_values += 1
            tail = read(folder / 'comparison.json')
            for row in tail:
                counts = independent_precision(candidates, row['metric'], row['budget'],
                                               row['radius_m'], row['keep'])
                if (row['hits'] != counts['hits'] or row['selected'] != counts['selected']
                        or not np.isclose(row['oracle_precision'], counts['oracle'] / counts['selected'])
                        or not np.isclose(row['oracle_any'], counts['any'] / row['anchors'])
                        or not np.isclose(row['random_precision'], counts['all_hits'] / counts['all_candidates'])):
                    raise ValueError('Serialized precision, oracle or random baseline differs')
                item = dict(body=body, actor=method, **row)
                item['candidate_hit_histogram'] = ' '.join(map(str, row['candidate_hit_histogram']))
                summary.append(item)
                if row['budget'] == cfg['primary_budget'] and row['keep'] == cfg['top_k']:
                    primary.append(item)
            audits.append(dict(body=body, actor=method, query_count=len(traces), first_hits=checked_values,
                               paired_conditions=len(tail)))
            if not any(example['body'] == body for example in examples):
                example = disagreement(body, method, candidates, traces, goals, cfg)
                if example:
                    examples.append(example)
    out = root / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / 'all_conditions.csv', summary)
    save_csv(out / 'precision_at_2.csv', primary)
    figures(out, summary, examples, cfg)
    write(out / 'completion_audit.json', dict(status='passed', actor_conditions=audits,
                                               formal_rollouts=sum(a['query_count'] for a in audits),
                                               first_hit_checks=sum(a['first_hits'] for a in audits),
                                               report_rows=len(summary), primary_rows=len(primary)))
    findings = ['# Giant-Stitch 局部 metric 对照', '',
                f"复核通过 {len(audits)} 个冻结 actor 条件，共 {sum(a['query_count'] for a in audits):,} 条正式执行记录。", '',
                '主比较为 32 步内的 Precision@2（所选连接成功率）。同一 actor 内共享候选与逐步执行记录。'
                'Oracle 是各 actor 在相同候选和到达判据下的可选上限。配对区间按起点组重采样，仅覆盖查询差异。', '',
                '| 机体 | 半径（m） | actor 数 | XY 成功率 | DDL 成功率 | QRL／IQE 成功率 | 匹配 oracle |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for body in cfg['bodies']:
        for radius in cfg['radii_m']:
            rows = [r for r in primary if r['body'] == body and r['radius_m'] == radius]
            averages = [np.mean([r['precision'] for r in rows if r['metric'] == m]) for m in METRICS]
            oracle = np.mean([r['oracle_precision'] for r in rows])
            rates = ' | '.join(f'{p:.1%}' for p in (*averages, oracle))
            findings.append(f"| {body} | {radius:g} | {len(cfg['methods'])} | {rates} |")
    findings.extend(['', '表内对 actor 等权平均。完整逐 actor 精度、差值区间、各种保留量、命中预算和分层明细见下列文件。', '',
                     '- [主结果](analysis/precision_at_2.csv)',
                     '- [全部条件](analysis/all_conditions.csv)',
                     '- [容差曲线](analysis/radius_curves.png)',
                     '- [保留量曲线](analysis/retention_curves.png)',
                     '- [完成审计](analysis/completion_audit.json)'])
    if examples:
        findings.append('- [分歧轨迹](analysis/disagreement.png)')
    (root / 'FINDINGS.md').write_text('\n'.join(findings) + '\n', encoding='utf-8')


def disagreement(body, method, rows, traces, goals, cfg):
    radius = min(cfg['radii_m'], key=lambda x: abs(.5 - x))
    label = f"hit_{cfg['primary_budget']}_{radius:g}m"
    groups = defaultdict(list)
    for row in rows:
        if row['cross'] and row['phase'] == 'evaluation':
            groups[row['anchor']].append(row)
    best = None
    for candidates in groups.values():
        winners = {m: min(candidates, key=lambda q: (q[m], q['target'])) for m in METRICS}
        divergent = len(set(q['query'] for q in winners.values()))
        score = (len(set(q[label] is not None for q in winners.values())), divergent)
        if divergent > 1 and (best is None or score > best[0]):
            best = score, winners
    if best is None:
        return None
    paths = [(name, traces[row['query']]['xy'], goals[row['query']], row[label])
             for name, row in best[1].items()]
    return dict(body=body, actor=method, paths=paths, radius=radius)


def figures(output, rows, examples, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = dict(xy='XY', ddl='DDL', qrl_iqe='QRL/IQE', oracle='Oracle', random='Random')
    for dimension, filename in [('radius_m', 'radius_curves.png'), ('keep', 'retention_curves.png')]:
        values = cfg['radii_m'] if dimension == 'radius_m' else KEEP
        fig, axes = plt.subplots(1, len(cfg['bodies']), figsize=(11, 3.8), sharey=True, squeeze=False)
        for body, axis in zip(cfg['bodies'], axes[0], strict=True):
            active = [r for r in rows if r['body'] == body and r['budget'] == cfg['primary_budget']]
            if dimension == 'radius_m':
                active = [r for r in active if r['keep'] == cfg['top_k']]
            else:
                radius = min(cfg['radii_m'], key=lambda x: abs(.5 - x))
                active = [r for r in active if r['radius_m'] == radius]
            for name in (*METRICS, 'oracle', 'random'):
                field = 'precision' if name in METRICS else name + '_precision'
                average = [np.mean([r[field] for r in active if r[dimension] == value and
                                    r['metric'] == (name if name in METRICS else 'xy')]) for value in values]
                axis.plot(values, average, marker='o', label=labels[name],
                          linestyle='--' if name in ('oracle', 'random') else '-')
            axis.set(title=body.title(), xlabel='Radius (m)' if dimension == 'radius_m' else f'Candidates kept ({radius:g} m)',
                     ylim=(0, 1.03), xticks=values)
            axis.grid(alpha=.25)
        axes[0, 0].set_ylabel('Selected connection success rate')
        axes[0, 0].legend(loc='best', fontsize=8)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
    if examples:
        fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 4), squeeze=False)
        for example, axis in zip(examples, axes[0], strict=True):
            for name, xy, goal, hit in example['paths']:
                line, = axis.plot(*xy.T, label=f"{labels[name]} ({'miss' if hit is None else 'hit'})")
                axis.scatter(*goal, marker='x', color=line.get_color())
                axis.add_patch(plt.Circle(goal, example['radius'], fill=False, color=line.get_color(), alpha=.35))
            axis.scatter(*example['paths'][0][1][0], marker='o', color='black', s=15)
            axis.set(title=f"{example['body']} / {example['actor']}", xlabel='X (m)', ylabel='Y (m)', aspect='equal')
            axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / 'disagreement.png', dpi=180)
        plt.close(fig)
