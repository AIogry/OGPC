"""Recompute the Ant local-policy range report from the sealed episode ledger."""
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binom

from impls.evaluation.ant_local_range_audit import audit_bank, audit_preflight, audit_registration, audit_shard
from impls.evaluation.ant_local_range_statistics import (
    alpha_per_look, decide_shell, descriptive_interval, statistical_regression,
)
from impls.utils.baseline_support import read, sha, stamp, write


def _valid_slots(bank, begin, end):
    return {i for i in range(begin, end) if bank['valid'][i]}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _hit(row, horizon):
    return row['hit_step'] is not None and row['hit_step'] <= horizon


def _counts(rows, cfg):
    n = len(rows)
    hits = {str(t): sum(_hit(row, t) for row in rows.values()) for t in cfg['readout_steps']}
    observed = [row['hit_step'] for row in rows.values() if row['hit_step'] is not None]
    return dict(n=n, hits=hits, timeouts=n - len(observed),
                median_first_hit_steps=float(np.median(observed)) if observed else None,
                descriptive_95={horizon: descriptive_interval(k, n) for horizon, k in hits.items()})


def _looks(cfg, active, spent, first, second):
    horizon = cfg['primary_steps']
    rows = lambda data: (sum(_hit(row, horizon) for row in data.values()), len(data))
    result = decide_shell(cfg, active=active, supplemented=spent, first=rows(first),
                          second=rows(second) if second is not None else None)
    alpha = alpha_per_look(cfg)
    for look in result['looks']:
        if look['n'] == look['fixed_n']:
            k, n, low = look['successes'], look['n'], look['corrected_lower']
            for q in active:
                # A tail test provides an independent check of the beta quantile decision.
                _require((binom.sf(k - 1, n, q) <= alpha) == (low >= q),
                         f'Binomial tail and corrected lower bound disagree at {k}/{n}')
    return result


def _load_shards(root, banks, bank_manifest, cfg, models, source):
    scores, shards = defaultdict(dict), {}
    for summary_path in sorted((root / 'rollouts').glob('**/summary.json')):
        meta = read(summary_path)
        index = meta['phase'], meta['shell']
        digest = bank_manifest['files'][f'{index[0]}_shell_{index[1]:02d}.npz']
        key, cases, summary = audit_shard(root, summary_path, banks[index], digest, cfg, models, source)
        relative = str(summary_path.parent.relative_to(root))
        same = scores[key]
        _require(not same.keys() & cases.keys(), f'Duplicate evaluated slot in {relative}')
        same.update(cases)
        shards[relative] = dict(key=key, start=summary['start'], stop=summary['stop'],
                                cases=set(cases), summary_sha256=sha(summary_path),
                                control_steps=summary['control_steps'],
                                preparation_resets=summary['slot_setup_resets'],
                                stabilization_actions=summary['slot_stabilization_controls'])
    return scores, shards


def _path_rows(paths, shards, scores, key, start, stop):
    _require(len(paths) == len(set(paths)), f'Shard repeated in {key}')
    rows, covered = {}, set()
    for path in paths:
        shard = shards[path]
        shape = set(range(shard['start'], shard['stop']))
        _require(shard['key'] == key and shape <= set(range(start, stop)) and not covered & shape,
                 f'Invalid shard identity or slot coverage: {path}')
        covered.update(shape)
        rows.update({slot: scores[key][slot] for slot in shard['cases']})
    _require(covered == set(range(start, stop)), f'Schedule does not cover the fixed slots for {key}')
    return rows


def _screen(cfg, models, banks, scores, shards):
    result = {}
    checked_shards = set()
    for model in [*models, 'zero']:
        result[model] = {}
        for condition in cfg['start_conditions']:
            rows = {}
            for shell in range(len(cfg['distance_edges_m']) - 1):
                bank = banks['screen', shell]
                key = ('screen', model, condition, shell)
                paths = [path for path, shard in shards.items() if shard['key'] == key]
                cases = _path_rows(paths, shards, scores, key, 0, cfg['screen_cases_per_shell'])
                checked_shards.update(paths)
                _require(set(cases) == _valid_slots(bank, 0, cfg['screen_cases_per_shell']),
                         f'Screen phase has missing or unexpected slots: {model} {condition} shell {shell}')
                rows[str(shell)] = _counts(cases, cfg)
            result[model][condition] = rows
    _require(checked_shards == {p for p, s in shards.items() if s['key'][0] == 'screen'},
             'Unaccounted screening output shard')
    return result


def _confirm(root, cfg, models, banks, scores, shards):
    tracks = {m: {condition: [] for condition in cfg['start_conditions']} for m in models}
    state = {(m, c): (sorted(cfg['thresholds']), False)
             for m in models for c in cfg['start_conditions']}
    first_n, second_n = cfg['confirm_cases_per_shell'], cfg['borderline_total_cases']
    checked_shards, decision_files = set(), {}
    zeros = {}
    for shell in range(len(cfg['distance_edges_m']) - 1):
        active_tracks = {entry for entry, (active, _) in state.items() if active}
        path = root / 'decisions' / f'shell_{shell:02d}.json'
        if not active_tracks:
            _require(not path.exists(), f'Confirmation continued after all prefixes stopped: {path}')
            continue
        saved = read(path)
        decision_files[str(path.relative_to(root))] = sha(path)
        _require(saved['shell'] == shell and
                 {(m, c) for m, cs in saved['tracks'].items() for c in cs} == active_tracks,
                 f'Confirmation entered the wrong tracks at shell {shell}')
        bank = banks['confirm', shell]
        first_slots, remaining = _valid_slots(bank, 0, first_n), _valid_slots(bank, first_n, second_n)
        for m, c in sorted(active_tracks):
            active, spent = state[m, c]
            decision = saved['tracks'][m][c]
            key = ('confirm', m, c, shell)
            first_paths, second_paths = decision['first_outputs'], decision['second_outputs']
            first = _path_rows(first_paths, shards, scores, key, 0, first_n)
            _require(set(first) == first_slots, f'First look missing accepted slots: {key}')
            expected = _looks(cfg, active, spent, first, None)
            credited = first
            if expected['needs_second']:
                appended = _path_rows(second_paths, shards, scores, key, first_n, second_n)
                _require(set(appended) == remaining, f'Second look missing accepted slots: {key}')
                credited = {**first, **appended}
                expected = _looks(cfg, active, spent, first, credited)
            else:
                _require(not second_paths, f'Unexpected second look: {key}')
            _require(decision['active_before'] == active and decision['supplemented_before'] == spent and
                     all(decision[k] == value for k, value in expected.items()) and set(scores.get(key, {})) == set(credited),
                     f'Loaded adaptive decision differs from score replay: {key}')
            checked_shards.update(first_paths + second_paths)
            state[m, c] = (expected['passed'], expected['used_supplement'])
            counts = [_counts(first, cfg)]
            if second_paths:
                counts.append(_counts(credited, cfg))
            tracks[m][c].append(dict(shell=shell, **expected, counts=counts))
        expected_controls = {c for _, c in active_tracks}
        _require(set(saved['zero_outputs']) == expected_controls,
                 f'Confirmation controls differ at shell {shell}')
        for condition in sorted(expected_controls):
            key = ('confirm', 'zero', condition, shell)
            paths = saved['zero_outputs'][condition]
            cases = _path_rows(paths, shards, scores, key, 0, first_n)
            _require(set(cases) == first_slots == set(scores.get(key, {})),
                     f'Zero control has missing, duplicate or added slots: {key}')
            zeros.setdefault(condition, {})[str(shell)] = _counts(cases, cfg)
            checked_shards.update(paths)
    all_confirmation = {name for name, item in shards.items() if item['key'][0] == 'confirm'}
    _require(checked_shards == all_confirmation, 'Unaccounted confirmation output shard')
    return tracks, zeros, decision_files


def _radius_summary(shells, cfg):
    edges = cfg['distance_edges_m']
    full_radius, full_total = None, 0
    full_counts = []
    for entry in shells:
        look = entry['looks'][-1]
        if not look['n'] or look['n'] != look['fixed_n'] or look['successes'] != look['n']:
            break
        full_radius = edges[entry['shell'] + 1]
        full_total += look['n']
        full_counts.append(look['n'])
    claims = {}
    for q in sorted(cfg['thresholds']):
        endpoint, floor, stopped = None, None, None
        for entry in shells:
            decision = entry['thresholds'].get(str(q))
            if decision is None:
                break
            if decision['status'] != 'passed':
                stopped = {**decision, 'shell': entry['shell'],
                           'interval': edges[entry['shell']:entry['shell'] + 2]}
                break
            endpoint = edges[entry['shell'] + 1]
            floor = decision['lower'] if floor is None else min(floor, decision['lower'])
        claims[str(q)] = dict(radius_m=endpoint, prefix_corrected_lower=floor, first_unconfirmed=stopped,
                              reached_outer_edge=endpoint == edges[-1])
    return dict(R_100obs_m=full_radius, R_100obs_n=full_total, R_100obs_counts=full_counts,
                claims=claims, shells=shells)


def _conservative(tracks, models, cfg):
    def reduced(rows):
        def smallest(values):
            return min(values) if all(value is not None for value in values) else None

        result = dict(R_100obs_m=smallest([row['R_100obs_m'] for row in rows]))
        for q in cfg['thresholds']:
            result[f'R_{int(100*q)}_m'] = smallest([row['claims'][str(q)]['radius_m'] for row in rows])
        return result

    result = {}
    for method in cfg['methods']:
        ids = [i for i, model in models.items() if model['method'] == method]
        result[method] = {c: reduced([tracks[m][c] for m in ids]) for c in cfg['start_conditions']}
        result[method]['both_start_conditions'] = reduced(
            [tracks[m][c] for m in ids for c in cfg['start_conditions']])
    return result


def _paired_effect(a, b, horizons):
    shared = a.keys() & b.keys()
    rows = {}
    for t in horizons:
        left = {i for i in shared if _hit(a[i], t)}
        right = {i for i in shared if _hit(b[i], t)}
        rows[str(t)] = dict(n=len(shared), left=len(left), right=len(right),
                            rescue=len(left - right), harm=len(right - left),
                            paired_difference=(len(left) - len(right)) / len(shared) if shared else None)
    return rows


def _contrasts(cfg, models, scores):
    effects = []
    both_starts = cfg['start_conditions']
    horizons = cfg['readout_steps']
    for phase in ('screen', 'confirm'):
        for shell in range(len(cfg['distance_edges_m']) - 1):
            for m in models:
                rows = [scores.get((phase, m, c, shell), {}) for c in both_starts]
                if all(rows):
                    effects.append(dict(phase=phase, shell=shell, comparison='recorded_minus_reset',
                                        left=m, right=m, condition='paired_starts',
                                        readouts=_paired_effect(rows[1], rows[0], horizons)))
                for c, model_rows in zip(both_starts, rows):
                    zero = scores.get((phase, 'zero', c, shell), {})
                    if model_rows and zero:
                        effects.append(dict(phase=phase, shell=shell, comparison='policy_minus_zero',
                                            left=m, right='zero', condition=c,
                                            readouts=_paired_effect(model_rows, zero, horizons)))
            for method in cfg['methods']:
                ids = sorted((m for m, info in models.items() if info['method'] == method),
                             key=lambda m: models[m]['seed'])
                for later, left in enumerate(ids):
                    for right in ids[:later]:
                        for c in both_starts:
                            one = scores.get((phase, left, c, shell), {})
                            two = scores.get((phase, right, c, shell), {})
                            if one and two:
                                effects.append(dict(phase=phase, shell=shell, comparison='paired_seeds',
                                                    left=left, right=right, condition=c,
                                                    readouts=_paired_effect(one, two, horizons)))
    return effects


def _compressed_text(path):
    return io.TextIOWrapper(gzip.GzipFile(filename=str(path), mode='wb', mtime=0), encoding='utf-8', newline='')


def _write_ledgers(root, banks, scores, cfg):
    directory = root / 'analysis'
    ledger = directory / 'paired_episodes.jsonl.gz'
    failure = directory / 'failure_positions.csv.gz'
    failure_columns = ['phase', 'shell', 'case_id', 'model', 'condition', 'region', 'sector', 'wall',
                       'anchor_row', 'goal_row', 'start_x', 'start_y', 'goal_x', 'goal_y', 'hit_step', 'termination']
    strata = defaultdict(Counter)
    groups = {
        'wall': ['clear', 'blocked', 'grazing'],
        'speed': ['near_stationary', 'moving'],
        'direction_of_velocity': ['reverse', 'other'],
        'region': list(range(9)), 'sector': list(range(cfg['angle_sectors'])),
    }
    horizons, primary = cfg['readout_steps'], cfg['primary_steps']
    with _compressed_text(ledger) as paired_stream, _compressed_text(failure) as failure_stream:
        failed_writer = csv.DictWriter(failure_stream, fieldnames=failure_columns)
        failed_writer.writeheader()
        for (phase, shell), data in sorted(banks.items()):
            by_slot = defaultdict(dict)
            for (phase_id, model, condition, j), rows in scores.items():
                if (phase_id, j) != (phase, shell):
                    continue
                for grouping, levels in groups.items():
                    for level in levels:
                        strata[phase, model, condition, shell, grouping, level]
                for slot, row in rows.items():
                    by_slot[slot].setdefault(condition, {})[model] = row
            for slot, results in sorted(by_slot.items()):
                bank_xy = data['initial_observations'][slot, 0, :2].tolist()
                row = dict(phase=phase, shell=shell, slot=slot, case_id=int(data['case_id'][slot]),
                           anchor_row=int(data['anchor_row'][slot]), goal_row=int(data['goal_row'][slot]),
                           anchor_episode=int(data['anchor_episode'][slot]), goal_episode=int(data['goal_episode'][slot]),
                           initial_xy=bank_xy, goal_xy=data['goal_xy'][slot].tolist(),
                           distance_m=float(data['distance'][slot]), excess_distance_m=float(data['excess_distance'][slot]),
                           start_cell=data['start_cell'][slot].tolist(), goal_cell=data['goal_cell'][slot].tolist(),
                           goal_observation_sha256=str(data['goal_sha256'][slot]),
                           reset_seed=int(data['env_seed'][slot]), action_seed=int(data['actor_seed'][slot]),
                           region=int(data['region'][slot]), sector=int(data['sector'][slot]),
                           grid_steps=int(data['grid_steps'][slot]), turn_count=int(data['turn_count'][slot]),
                           wall='blocked' if data['crosses_wall'][slot] else
                           'grazing' if data['wall_grazing'][slot] else 'clear',
                           conditions={})
                for c, model_results in results.items():
                    i = cfg['start_conditions'].index(c)
                    still = data['near_stationary'][slot, i]
                    reverse = data['reverse_velocity'][slot, i]
                    row['conditions'][c] = dict(
                        integration_sha256=str(data['integration_sha256'][slot, i]),
                        initial_speed_m_s=float(data['initial_speed'][slot, i]),
                        goal_direction_speed_m_s=float(data['velocity_alignment'][slot, i]),
                        near_stationary=bool(still), reverse_velocity=bool(reverse), models=model_results)
                    features = dict(wall=row['wall'], region=row['region'], sector=row['sector'],
                                    speed='near_stationary' if still else 'moving',
                                    direction_of_velocity='reverse' if reverse else 'other')
                    for model, outcome in model_results.items():
                        values = {f'hit_{t}': _hit(outcome, t) for t in horizons}
                        for kind, level in features.items():
                            group = strata[phase, model, c, shell, kind, level]
                            group['n'] += 1
                            group.update(values)
                        if not values[f'hit_{primary}']:
                            x, y = bank_xy
                            a, b = row['goal_xy']
                            failed_writer.writerow(dict(phase=phase, shell=shell, case_id=row['case_id'],
                                model=model, condition=c, region=row['region'], sector=row['sector'], wall=row['wall'],
                                anchor_row=row['anchor_row'], goal_row=row['goal_row'],
                                start_x=x, start_y=y, goal_x=a, goal_y=b,
                                hit_step=outcome['hit_step'], termination=outcome['termination']))
                paired_stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    tables = ['phase', 'model', 'condition', 'shell', 'stratum', 'level', 'n',
              *[f'hit_{t}' for t in horizons], 'evidence']
    by_stratum = directory / 'strata.csv'
    with by_stratum.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(tables)
        for key, count in sorted(strata.items()):
            n = count['n']
            # 59 is the smallest all-hit n whose ordinary 95% lower bound reaches 95%.
            evidence = 'empty' if n == 0 else 'limited' if n < 59 else 'descriptive'
            writer.writerow([*key, n, *[count[f'hit_{t}'] for t in horizons], evidence])
    return (ledger, failure, by_stratum)


def _tables(root, cfg, screen, tracks):
    directory = root / 'analysis'
    curves, looks = directory / 'success_curves.csv', directory / 'confirm_looks.csv'
    edges = cfg['distance_edges_m']
    with curves.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['phase', 'model', 'condition', 'shell', 'left_m', 'right_m', 'look',
                         'horizon', 'successes', 'n', 'descriptive_lower', 'descriptive_upper',
                         'median_first_hit_steps', 'timeouts'])
        for model, conditions in screen.items():
            for c, shells in conditions.items():
                for slot, row in shells.items():
                    j = int(slot)
                    for t, k in row['hits'].items():
                        writer.writerow(['screen', model, c, j, edges[j], edges[j + 1], 1, t, k, row['n'],
                                         *row['descriptive_95'][t], row['median_first_hit_steps'], row['timeouts']])
        for model, conditions in tracks.items():
            for c, track in conditions.items():
                for entry in track['shells']:
                    j = entry['shell']
                    for i, row in enumerate(entry['counts'], 1):
                        for t, k in row['hits'].items():
                            writer.writerow(['confirm', model, c, j, edges[j], edges[j + 1], i, t, k, row['n'],
                                             *row['descriptive_95'][t], row['median_first_hit_steps'], row['timeouts']])
    with looks.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'condition', 'shell', 'left_m', 'right_m', 'look', 'successes', 'n',
                         'fixed_n', 'corrected_lower', 'descriptive_lower', 'descriptive_upper',
                         'threshold', 'decision', 'reason', 'decision_at_look'])
        for model, conditions in tracks.items():
            for c, track in conditions.items():
                for entry in track['shells']:
                    j = entry['shell']
                    for i, row in enumerate(entry['looks'], 1):
                        for t, decision in entry['thresholds'].items():
                            writer.writerow([model, c, j, edges[j], edges[j + 1], i, row['successes'], row['n'],
                                             row['fixed_n'], row['corrected_lower'], *row['descriptive_interval_95'],
                                             t, decision['status'], decision['reason'], decision['look']])
    return curves, looks


def _plots(root, cfg, models, screen, tracks):
    os.environ.setdefault('MPLCONFIGDIR', str(root / 'analysis' / '.matplotlib'))
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .24})
    fixed_edges = cfg['distance_edges_m'][1:]
    colors = ['#006d77', '#ab3949', '#5443aa']
    saved = []
    for phase, data in (('screen', screen), ('confirm', tracks)):
        confirmed_shells = {row['shell'] for conditions in tracks.values()
                            for track in conditions.values() for row in track['shells']}
        single_shell = phase == 'confirm' and len(confirmed_shells) == 1
        fig, axes = plt.subplots(len(cfg['methods']), 2, figsize=(12.5, 9.4), sharex=True, sharey=True)
        for row, method in enumerate(cfg['methods']):
            ids = sorted((m for m, record in models.items() if record['method'] == method),
                         key=lambda m: models[m]['seed'])
            for col, condition in enumerate(cfg['start_conditions']):
                ax = axes[row, col]
                for m, color in zip(ids, colors):
                    if phase == 'screen':
                        plotted = [(int(j), values, None) for j, values in data[m][condition].items()]
                    else:
                        plotted = [(item['shell'], item['counts'][-1], item) for item in data[m][condition]['shells']]
                    active = [(j, values, item) for j, values, item in plotted if values['n']]
                    if not active:
                        continue
                    if single_shell:
                        _, values, _ = active[0]
                        horizons = cfg['readout_steps']
                        ax.plot(horizons, [values['hits'][str(t)] / values['n'] for t in horizons],
                                marker='o', markersize=4, linewidth=1.4, color=color)
                    else:
                        x = [fixed_edges[j] for j, _, _ in active]
                        for t, style, alpha in ((25, ':', .52), (100, '--', .57), (50, '-', 1.)):
                            y = [values['hits'][str(t)] / values['n'] for _, values, _ in active]
                            ax.plot(x, y, linestyle=style, marker='o', markersize=3.5, linewidth=1.35,
                                    color=color, alpha=alpha)
                    if phase == 'confirm':
                        for j, values, decision in active:
                            endpoint = decision['looks'][-1]['corrected_lower']
                            if endpoint is not None:
                                y = values['hits'][str(cfg['primary_steps'])] / values['n']
                                x = cfg['primary_steps'] if single_shell else fixed_edges[j]
                                ax.vlines(x, endpoint, y, color=color, alpha=.60, linewidth=.7)
                                ax.scatter(x, endpoint, s=24, facecolors='white', edgecolors=color, linewidth=.8,
                                           zorder=3)
                ax.axhline(.95, color='#555555', linewidth=.65, alpha=.67)
                ax.axhline(.99, color='#555555', linestyle='--', linewidth=.65, alpha=.67)
                ax.set_ylim(-.025, 1.03)
                if single_shell:
                    ax.set_xticks(cfg['readout_steps'])
                    ax.set_xlim(cfg['readout_steps'][0] - 5, cfg['readout_steps'][-1] + 5)
                else:
                    ax.set_xscale('log')
                    ax.set_xticks(fixed_edges, [f'{x:g}' for x in fixed_edges], rotation=25)
                    ax.set_xlim(fixed_edges[0] * .94, fixed_edges[-1] * 1.06)
                ax.set_title(f'{method.upper()} / {"reset body" if col == 0 else "recorded body"}', loc='left',
                             fontweight='semibold')
                if col == 0:
                    ax.set_ylabel('Success fraction')
                if row == len(cfg['methods']) - 1:
                    ax.set_xlabel('Control-step horizon' if single_shell else 'Upper shell edge (m)')
        proxies = [Line2D([0], [0], color=c, label=f'Training seed {i}')
                   for i, c in zip(cfg['policy_seeds'], colors)]
        if not single_shell:
            proxies.extend(Line2D([0], [0], color='black', linestyle=l, label=f'{t} steps')
                           for t, l in ((25, ':'), (50, '-'), (100, '--')))
        if phase == 'confirm':
            proxies.append(Line2D([0], [0], color='gray', linestyle='', marker='o', markerfacecolor='white',
                                  label='50-step adjusted lower bound'))
        if single_shell:
            j = next(iter(confirmed_shells))
            low, high = cfg['distance_edges_m'][j:j + 2]
            label = f'Confirmation at ({low:g}, {high:g}] m'
        else:
            label = 'Screening episodes' if phase == 'screen' else 'Confirmation and final sampled looks'
        fig.suptitle(f'Ant Giant-Navigate · {label}', y=.977, fontsize=16, fontweight='semibold')
        fig.legend(handles=proxies, loc='upper center', bbox_to_anchor=(.5, .945), ncol=len(proxies), frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .895), h_pad=1.8, w_pad=1.6)
        output = root / 'analysis' / f'{phase}_success.png'
        fig.savefig(output, dpi=170, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        saved.append(output)
    return saved


def _describe_radius(claim, radius):
    if claim is None:
        return '成功圈外尚无已确认半径'
    return ('≥' if radius.get('reached_outer_edge') else '') + f'{claim:g} m'


def findings(root, cfg, models, result, audit):
    events = cfg['distance_edges_m']
    condition_labels = dict(zip(cfg['start_conditions'], ('重置身体', '实录中途身体')))
    out = [
        '# Ant 局部策略适用范围 · Giant-Navigate', '',
        f"实测并读回复核 **{audit['verified_rounds']:,}** 个回合。九份冻结权重来自 "
        "GCIQL、GCIVL 和 CRL，各含训练 seed 0、1、2 的百万步检查点。",
        '', '主指标是 50 个控制步内首次进入 0.5 米成功圈。半径以实际起点到目标中心的距离分档。'
        '同一物理题的重置身体与实录身体共用起点 XY、异轨完整目标和随机流。',
        '',
        '## 各 checkpoint 的确认半径', '',
        'R100obs 栏仅汇报完整样本的零失败观察。R99 与 R95 括号内为通过前缀各档的最小校正单侧下限。'
        '所有确认档的边界为 ' + '、'.join(f'{x:g}' for x in events) + ' 米，左开右闭。',
        '',
        '| 方法 | seed / checkpoint SHA-256 前缀 | 起点 | R100obs（零失败样本数） | R99（下限） | R95（下限） | 首个未确认档 R99 / R95 | 近到远的确认成功数 / 分母（校正下限） |',
        '|---|---|---|---:|---:|---:|---|---|',
    ]
    for model, conditions in result['tracks'].items():
        record = models[model]
        for c, row in conditions.items():
            observed = row['R_100obs_m']
            r100 = f"{observed:g} m（{row['R_100obs_n']:,}）" if observed is not None else '无全中确认档'
            r99, r95 = (row['claims'][q] for q in ('0.99', '0.95'))

            def radius(claim):
                name = _describe_radius(claim['radius_m'], claim)
                floor = claim['prefix_corrected_lower']
                return f'{name}（{floor:.3%}）' if floor is not None else name

            def gap(claim):
                stopped = claim['first_unconfirmed']
                if stopped is None:
                    return '量至最外档'
                a, b = stopped['interval']
                return f'({a:g}, {b:g}]'

            def look_text(look):
                lower = look['corrected_lower']
                interval = f'{lower:.3%}' if lower is not None else '—'
                return f"{look['successes']}/{look['n']}（{interval}）"

            counts = ', '.join(' → '.join(look_text(k) for k in item['looks']) for item in row['shells'])
            out.append(f"| {record['method'].upper()} | {record['seed']} / `{record['checkpoint_sha256'][:12]}` | "
                       f"{condition_labels[c]} | {r100} | {radius(r99)} | {radius(r95)} | "
                       f"{gap(r99)} / {gap(r95)} | {counts or '—'} |")
    out += [
        '',
        '同一档里箭头连接第一眼与累计补测。达到最外档的可靠半径记为至少 12 米。'
        '原始分母、校正下限、普通描述区间、每档的判定及停止原因见[确认逐眼表](analysis/confirm_looks.csv)。',
        '',
        '## 三个 seed 共用的保守半径', '',
        '| 方法 | 起点 | R100obs | R99 | R95 |',
        '|---|---|---:|---:|---:|',
    ]
    for method, conditions in result['conservative_radii'].items():
        for c, radii in conditions.items():
            label = condition_labels.get(c, '两种起点共用')
            observed = radii['R_100obs_m']
            parts = [f'{observed:g} m' if observed is not None else '无共同全中确认档']
            for q in (99, 95):
                v = radii[f'R_{q}_m']
                parts.append(_describe_radius(v, {'reached_outer_edge': v == events[-1]}))
            out.append(f"| {method.upper()} | {label} | {' | '.join(parts)} |")
    out += ['', '每个半径取三份检查点各自半径的最小值。两种起点共用行再取两类起点的较小值。'
            '置信校正的单眼误差为 0.05 / 72，36 条可靠半径声明的整体第一类错误预算为 5%。',
            '', '## 与零力矩的近程配对', '',
            '| 阶段 | 起点 | 距离（米） | 策略×题目配对 | 策略成功 | 零力矩成功 | 救回 | 损害 |',
            '|---|---|---|---:|---:|---:|---:|---:|']
    pooled = defaultdict(Counter)
    for effect in result['contrasts']:
        if effect['comparison'] == 'policy_minus_zero' and effect['shell'] < 2:
            key = effect['phase'], effect['condition'], effect['shell']
            values = effect['readouts'][str(cfg['primary_steps'])]
            pooled[key].update({k: v for k, v in values.items() if k != 'paired_difference'})
    for (phase, c, shell), row in sorted(pooled.items()):
        label = '摸底' if phase == 'screen' else '确认第一眼共同题号'
        a, b = events[shell:shell + 2]
        cols = [row[k] for k in ('n', 'left', 'right', 'rescue', 'harm')]
        out.append(f'| {label} | {condition_labels[c]} | ({a:g}, {b:g}] | ' +
                   ' | '.join(f'{n:,}' for n in cols) + ' |')
    out += [
        '',
        '救回表示策略成功且零力矩失败，损害表示零力矩成功且策略失败。'
        '上表汇总策略×题目配对，各 seed 的同题结果可在逐题账本中对齐。补测不新增零力矩对照。'
        '逐方法、起点配对和三个时限的配对计数见[结构化结果](analysis/results.json)。',
        '',
        '## 曲线与覆盖', '',
        '[摸底曲线](analysis/screen_success.png) · [确认曲线](analysis/confirm_success.png) · '
        '[25、50、100 步的原始计数与区间](analysis/success_curves.csv)',
        '',
        '隔墙、擦边、直视、近静止和逆初速题保留在主分母。区域、方位和各几何条件的覆盖与失败计数见'
        '[分层表](analysis/strata.csv)及[失败坐标](analysis/failure_positions.csv.gz)。'
        '分层表把 n=0 标为空集，把 n<59 标为证据有限。59 是普通单侧 95% 下限在全中时达到 95% 的最小样本数。',
        '',
        '全部置信声明条件于固定留出库及预登记的有放回任务分布。观测全中是有限样本结果。'
        '各档可靠半径描述该抽样分布上的成功率，个别位置和朝向可见逐题账本。',
        '',
        '## 复核产物', '',
        f"重读 {audit['shards']:,} 个分片与 {audit['verified_control_steps']:,} 步物理动作，"
        '从每条轨迹的实际 XY 独立计算圈内首帧，并用逐题结果和二项尾概率复核前缀、两眼补测和停止。'
        '正式分母中的零步成功为 0。',
        '',
        f"题库独立核验 {audit['bank_accepted_cases']:,} 个候选题，"
        f"筛除历史完整题对登记涉及 {audit['historical_pair_exclusions']:,} 个身份。"
        f"预检另计 {audit['preflight']['rounds']:,} 个回合及 "
        f"{audit['preflight']['replay_actions']:,} 步同动作重放。",
        '',
        '[逐题配对账本](analysis/paired_episodes.jsonl.gz) · '
        '[完整性审计](analysis/completion_audit.json) · [题库与采样收据](bank/manifest.json) · '
        '[独立题库读回](bank/independent_readback.json) · '
        '[权重登记](weights.json) · [资源预检](resource_plan.json) · [执行协议](plan.md)',
    ]
    return '\n'.join(out) + '\n'


def report(root, cfg):
    root = Path(root).resolve()
    models, source = audit_registration(root, cfg)
    banks, manifest = audit_bank(root, cfg)
    proof = root / 'bank' / 'independent_readback.json'
    evidence = read(proof)
    _require(evidence['passed'] and evidence['manifest_sha256'] == sha(root / 'bank/manifest.json') and
             evidence['accepted'] == sum(int(b['valid'].sum()) for b in banks.values()),
             'Independent question bank readback differs')
    preflight = audit_preflight(root, banks, manifest, cfg, models, source)
    scores, shards = _load_shards(root, banks, manifest, cfg, models, source)
    screen = _screen(cfg, models, banks, scores, shards)
    raw_confirm, zeros, decisions = _confirm(root, cfg, models, banks, scores, shards)
    tracks = {m: {c: _radius_summary(rows, cfg) for c, rows in contexts.items()}
              for m, contexts in raw_confirm.items()}
    result = dict(methods={m: {k: row[k] for k in ('method', 'seed', 'checkpoint_sha256')}
                           for m, row in models.items()}, tracks=tracks, screen=screen,
                  confirm_zero_controls=zeros, conservative_radii=_conservative(tracks, models, cfg),
                  contrasts=_contrasts(cfg, models, scores), confidence=statistical_regression(cfg))
    directory = root / 'analysis'
    directory.mkdir(exist_ok=True)
    generated = [*_write_ledgers(root, banks, scores, cfg), *_tables(root, cfg, screen, tracks)]
    generated.extend(_plots(root, cfg, models, screen, tracks))
    write(directory / 'results.json', result)
    generated.append(directory / 'results.json')
    trial_counts = Counter()
    for (phase, model, c, shell), rows in scores.items():
        trial_counts[f'{phase}_{"zero" if model == "zero" else "policy"}'] += len(rows)
    audit = dict(at=stamp(), status='complete', independent_first_hit_replay=True,
                 binomial_tail_replay=True, training_updates=0, zero_step_formal=0,
                 shards=len(shards), verified_control_steps=sum(v['control_steps'] for v in shards.values()),
                 formal_preparation_resets=sum(v['preparation_resets'] for v in shards.values()),
                 formal_stabilization_actions=sum(v['stabilization_actions'] for v in shards.values()),
                 bank_resets=sum(x['native_resets'] for phase in manifest['shells'].values() for x in phase),
                 bank_stabilization_actions=sum(x['stabilization_controls']
                    for phase in manifest['shells'].values() for x in phase),
                 verified_rounds=sum(trial_counts.values()), trial_counts=dict(trial_counts),
                 preflight=preflight, independent_bank_audit_sha256=sha(proof),
                 bank_accepted_cases=evidence['accepted'], bank_invalid_slots=evidence['invalid_slots'],
                 historical_pair_exclusions=evidence['prior_complete_pairs'],
                 weight_count=len(models), registered_inputs_sha256=sha(root / 'protocol.json'),
                 weight_manifest_sha256=sha(root / 'weights.json'),
                 validation_archive_sha256=cfg['validation_sha256'], bank_manifest_sha256=sha(root / 'bank/manifest.json'),
                 evaluation_source_sha256=source['manifest_sha256'], phase_episode_ids=manifest['phase_episode_ids'],
                 adjudicated_looks=decisions, statistical_regression=result['confidence'],
                 shard_summary_sha256={path: row['summary_sha256'] for path, row in shards.items()},
                 analysis_sha256={str(path.relative_to(root)): sha(path) for path in generated})
    output = root / 'FINDINGS.md'
    output.write_text(findings(root, cfg, models, result, audit))
    audit['findings_sha256'] = sha(output)
    write(directory / 'completion_audit.json', audit)
    return audit
