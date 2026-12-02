"""Frozen evaluation tasks, local calibration and clustered descriptive statistics.

This module never fits model parameters or uses validation outcomes for selection.
All random choices use explicit local NumPy generators.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.goal_spec import GoalSpec, errors, reached


BANDS = ('same', 'near', 'middle', 'far')
ERROR_NAMES = ('xy', 'height', 'orientation', 'joints', 'linear_velocity',
               'angular_velocity', 'joint_velocity')


@dataclass
class ValidationData:
    path: str
    sha: str
    obs: np.ndarray
    actions: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    frame_episode: np.ndarray


class TaskManifest(list):
    """List-compatible tasks with sampling accounting available as ``summary``."""
    def __init__(self, tasks, summary):
        super().__init__(tasks)
        self.summary = summary


def load_validation(path):
    """Load complete raw Ant episodes without fitting any preprocessing."""
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as z:
        obs = np.asarray(z['observations'], dtype=np.float32)
        actions = np.asarray(z['actions'], dtype=np.float32)
        terminals = np.asarray(z['terminals']).reshape(-1)
        states = np.concatenate([z['qpos'], z['qvel']], axis=1)
        if not np.array_equal(obs, states):
            raise ValueError('Validation observations do not match raw qpos/qvel.')
    if (obs.ndim != 2 or obs.shape[1] != 29 or actions.shape != (len(obs), 8)
            or len(terminals) != len(obs) or not len(obs)):
        raise ValueError('Expected aligned raw Ant observations (N,29) and actions (N,8).')
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(actions)):
        raise ValueError('Validation contains non-finite states or actions.')
    if not np.all(np.isin(terminals, [False, True])):
        raise ValueError('Validation terminal flags must be binary.')
    ends = np.flatnonzero(terminals).astype(np.int32)
    if not len(ends) or ends[-1] != len(obs) - 1:
        raise ValueError('Validation file must end with a complete raw episode.')
    starts = np.r_[0, ends[:-1] + 1].astype(np.int32)
    frame_episode = np.repeat(np.arange(len(ends)), ends - starts + 1)
    return ValidationData(str(path), sha256(path), obs, actions, starts, ends, frame_episode)


def _band(distance):
    if distance == 0:
        return 'same'
    if distance < 10:
        return 'near'
    if distance < 20:
        return 'middle'
    return 'far'


def _allocate(candidates, quota, cap, rng):
    """Maximum flow avoids avoidable shortages from greedy episode allocation."""
    graph = defaultdict(list)

    def edge(a, b, capacity):
        forward = [b, int(capacity), len(graph[b])]
        reverse = [a, 0, len(graph[a])]
        graph[a].append(forward)
        graph[b].append(reverse)
        return forward

    source, sink = ('source',), ('sink',)
    episodes = sorted({ep for band in candidates.values() for ep in band})
    rng.shuffle(episodes)
    references = {}
    band_order = list(BANDS)
    rng.shuffle(band_order)
    for band in band_order:
        node = ('band', band)
        edge(source, node, quota)
        for ep in episodes:
            count = min(cap, len(candidates[band].get(ep, ())))
            if count:
                references[band, ep] = (count, edge(node, ('ep', ep), count))
    episode_edges = [edge(('ep', ep), sink, 0) for ep in episodes]
    # Expand every episode's capacity together: prefer broad episode coverage
    # before spending all eight slots in a small subset of episodes.
    for _ in range(cap):
        for link in episode_edges:
            link[1] += 1
        while True:
            previous = {source: None}
            queue = deque([source])
            while queue and sink not in previous:
                node = queue.popleft()
                for index, (other, capacity, _) in enumerate(graph[node]):
                    if capacity and other not in previous:
                        previous[other] = (node, index)
                        queue.append(other)
            if sink not in previous:
                break
            node = sink
            while node != source:
                before, index = previous[node]
                link = graph[before][index]
                link[1] -= 1
                graph[node][link[2]][1] += 1
                node = before
    return {(band, ep): capacity - link[1]
            for (band, ep), (capacity, link) in references.items()}


def build_tasks(validation, fit_data, seed=20261111, total_per_band=50,
                max_per_episode=8, candidate_queries=100000, require_xy_active=False):
    """Freeze witnessed same/near/middle/far tasks using only the fitted graph.

    Candidate pairs mix short offsets and uniform future states. This is a
    task-construction proposal, not an estimate of natural task frequencies.
    No task is duplicated to fill a missing stratum.
    """
    if total_per_band < 1 or max_per_episode < 1 or candidate_queries < 1:
        raise ValueError('Task budgets and episode capacity must be positive.')
    rng = np.random.default_rng(seed)
    candidates = {band: defaultdict(list) for band in BANDS}
    cells_xy = np.floor((validation.obs[:, :2] + 6) / 4).astype(np.int32)
    cells = cells_xy[:, 1] * fit_data.ncols + cells_xy[:, 0]
    # Reject coordinates outside the fitted indexing width rather than aliasing
    # an out-of-map coordinate onto an unrelated cell in an adjacent row.
    cell_valid = ((cells_xy[:, 0] >= 0) & (cells_xy[:, 0] < fit_data.ncols)
                  & (cells_xy[:, 1] >= 0))
    queries_per_episode = int(np.ceil(candidate_queries / len(validation.starts)))
    rejected = Counter()
    for ep, (lo, hi) in enumerate(zip(validation.starts, validation.ends)):
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            rejected['empty_episode'] += 1
            continue
        starts = rng.integers(lo, hi, size=queries_per_episode)
        future = rng.integers(starts + 1, hi + 1)
        short = np.minimum(starts + rng.integers(1, 51, size=len(starts)), hi)
        goals = np.where(rng.random(len(starts)) < .4, short, future)
        active = ~reached(validation.obs[starts], validation.obs[goals])
        if require_xy_active:
            active &= np.linalg.norm(validation.obs[starts,:2]-validation.obs[goals,:2],axis=-1) > GoalSpec().xy
        seen = set()
        for s, g, is_active in zip(starts, goals, active):
            s, g = int(s), int(g)
            pair = (s, g)
            if pair in seen:
                rejected['duplicate_candidate'] += 1
                continue
            seen.add(pair)
            if not is_active:
                rejected['already_reached'] += 1
                continue
            if not cell_valid[s] or not cell_valid[g]:
                rejected['outside_fitted_grid_indexing'] += 1
                continue
            distance = fit_data.distances.get(int(cells[s]), {}).get(int(cells[g]))
            if distance is None:
                rejected['no_fitted_graph_path'] += 1
                continue
            candidates[_band(distance)][ep].append((s, g, int(distance)))
    allocated = _allocate(candidates, total_per_band, max_per_episode, rng)
    tasks = []
    for band in BANDS:
        for ep in sorted(candidates[band]):
            count = allocated.get((band, ep), 0)
            rows = candidates[band][ep]
            choices = rng.choice(len(rows), size=count, replace=False)
            for index in choices:
                s, g, distance = rows[int(index)]
                tasks.append(dict(
                    task_id=len(tasks), source_episode=int(ep), start_index=s,
                    goal_index=g, initial=validation.obs[s].tolist(),
                    goal=validation.obs[g].tolist(),
                    reset_seed=int(rng.integers(0, 2**31 - 1)),
                    position_distance=distance, band=band, raw_witness_steps=g - s))
    actual = Counter(t['band'] for t in tasks)
    episode_counts = Counter(t['source_episode'] for t in tasks)
    return TaskManifest(tasks, dict(
        seed=int(seed), dataset_sha256=getattr(validation, 'sha', None),
        distance_definition='directed shortest grid path in fit-only observed adjacency',
        candidate_queries_requested=int(candidate_queries),
        candidate_queries_drawn=queries_per_episode * len(validation.starts),
        construction_distribution='40% local 1-50 steps, 60% uniform later raw frame',
        requested_per_band=int(total_per_band), max_per_episode=int(max_per_episode),
        counts={band: int(actual[band]) for band in BANDS},
        shortfall={band: int(total_per_band - actual[band]) for band in BANDS},
        source_episodes=len(episode_counts),
        maximum_tasks_from_episode=max(episode_counts.values(), default=0),
        candidate_counts={band: sum(map(len, bank.values())) for band, bank in candidates.items()},
        candidate_episode_counts={band: len(bank) for band, bank in candidates.items()},
        rejected_candidates=dict(rejected),
        task_distribution_is_deliberately_stratified=True))


def build_probes(train_data, split='calibration_select', per_episode=8, seed=20261111):
    """Witnessed short-range targets and matched final goals for HRM proposals.

    A generated candidate slot is fixed uniformly in 0..7 before inspecting
    predictions. Illegal draws remain in the denominator and are never replaced.
    """
    if split not in ('calibration_select', 'calibration_audit'):
        raise ValueError('Probes must use a registered calibration split.')
    if per_episode < 1:
        raise ValueError('per_episode must be positive.')
    split_id = 0 if split == 'calibration_select' else 1
    spec = GoalSpec()
    bounds = np.array([getattr(spec, name) for name in ERROR_NAMES])
    strata = ((1, 10), (11, 25), (26, 50))
    probes = []
    for ep_index, ep in enumerate(train_data.split[split]):
        rng = np.random.default_rng(np.random.SeedSequence([seed, split_id, ep]))
        lo, hi = int(train_data.starts[ep]), int(train_data.ends[ep])
        used = set()
        for slot in range(per_episode):
            low, high = strata[(slot + ep_index) % len(strata)]
            if hi - lo < low:
                raise ValueError(f'Episode {ep} cannot supply duration stratum {low}-{high}.')
            for _ in range(1000):
                s = int(rng.integers(lo, hi - low + 1))
                duration = int(rng.integers(low, min(high, hi - s) + 1))
                u = s + duration
                if (s, u) not in used and not reached(train_data.obs[s], train_data.obs[u]):
                    break
            else:
                raise ValueError(f'No unused active local probe for episode {ep}, slot {slot}.')
            used.add((s, u))
            for _ in range(1000):
                g = int(rng.integers(u, hi + 1))
                if not reached(train_data.obs[s], train_data.obs[g]):
                    break
            else:
                raise ValueError(f'Could not draw an active final goal for episode {ep}.')
            components = errors(train_data.obs[s], train_data.obs[u])
            body_error = float(np.max(components[1:] / bounds[1:]))
            probes.append(dict(
                probe_id=len(probes), split=split, source_episode=int(ep), episode=int(ep),
                start_index=s, teacher_goal_index=u, final_goal_index=g,
                initial=train_data.obs[s].tolist(), teacher_goal=train_data.obs[u].tolist(),
                final_goal=train_data.obs[g].tolist(), raw_witness_steps=duration,
                duration_stratum=f'{low}-{high}', initial_errors=components.tolist(),
                body_error_ratio=body_error,
                body_error_stratum='within_tolerance' if body_error <= 1 else (
                    'one_to_four_tolerances' if body_error <= 4 else 'over_four_tolerances'),
                reset_seed=int(rng.integers(0, 2**31 - 1)),
                proposal_seed=int(rng.integers(0, 2**31 - 1)),
                candidate_id=int(rng.integers(0, 8))))
    return probes


def _episode(record):
    return int(record.get('source_episode', record.get('episode', -1)))


def _full_success(record):
    return bool(record.get('full_success', record.get('success', False)))


def _eligible(record):
    rho = record.get('rho')
    return (bool(record.get('legal', False)) and bool(record.get('active', False))
            and bool(record.get('in_envelope', False)) and rho is not None
            and np.isfinite(rho))


def _interval(records, values, bootstrap_samples=1000, seed=20261111, two_level=False):
    """Resample source episodes, and training seeds when requested.

    This reports descriptive uncertainty only. In particular two training seeds
    do not establish a reliable population-of-training-seeds confidence interval.
    """
    if not len(records):
        return dict(estimate=None, lower=None, upper=None, source_episodes=0,
                    method='episode cluster bootstrap', boundary_warning=None)
    values = np.asarray(values, dtype=float)
    groups = defaultdict(lambda: defaultdict(list))
    for record, value in zip(records, values):
        groups[int(record.get('seed', 0))][_episode(record)].append(value)
    rng = np.random.default_rng(seed)
    seeds = sorted(groups)
    chosen = (rng.integers(0, len(seeds), size=(bootstrap_samples, len(seeds))) if two_level
              else np.broadcast_to(np.arange(len(seeds)), (bootstrap_samples, len(seeds))))
    totals, counts = np.zeros(bootstrap_samples), np.zeros(bootstrap_samples)
    for slot in range(len(seeds)):
        for seed_index, training_seed in enumerate(seeds):
            bootstrap_rows = np.flatnonzero(chosen[:, slot] == seed_index)
            if not len(bootstrap_rows):
                continue
            clusters = list(groups[training_seed].values())
            cluster_sums = np.array([sum(cluster) for cluster in clusters], float)
            cluster_counts = np.array([len(cluster) for cluster in clusters], int)
            draws = rng.integers(0, len(clusters), size=(len(bootstrap_rows), len(clusters)))
            totals[bootstrap_rows] += np.sum(cluster_sums[draws], axis=1)
            counts[bootstrap_rows] += np.sum(cluster_counts[draws], axis=1)
    samples = totals / counts
    lower, upper = np.quantile(samples, [.025, .975])
    boundary = None
    if np.all(values == values[0]):
        boundary = ('Constant observed outcomes make this bootstrap interval degenerate; '
                    'it does not establish a zero population failure/success probability.')
    return dict(estimate=float(np.mean(values)), lower=float(lower), upper=float(upper),
                source_episodes=len(set(_episode(r) for r in records)),
                training_seeds=len(seeds), bootstrap_samples=int(bootstrap_samples),
                method='seed then source-episode cluster bootstrap' if two_level else 'source-episode cluster bootstrap',
                boundary_warning=boundary)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _probe_summary(records, accepted, gamma=.99, horizon=100):
    n = len(accepted)
    success = [_full_success(r) for r in accepted]
    successful_steps = [int(r['steps']) for r in accepted
                        if _full_success(r) and r.get('steps') is not None]
    complete = [r for r in accepted if r.get('steps') is not None]
    # Missing rollout results are not silently treated as observed failures.
    lower = [gamma ** int(r['steps']) if _full_success(r) else 0. for r in complete]
    upper = [lo + (0. if _full_success(r) else gamma ** (horizon + 1))
             for lo, r in zip(lower, complete)]
    return dict(
        proposed=len(records), eligible=sum(_eligible(r) for r in records), accepted=n,
        coverage=_ratio(n, len(records)), source_episodes=len(set(_episode(r) for r in accepted)),
        successes=int(sum(success)), success_rate=_ratio(sum(success), n),
        success_interval=_interval(accepted, success),
        successful_steps_mean=float(np.mean(successful_steps)) if successful_steps else None,
        complete_rollouts=len(complete),
        full_success_cdf={str(t): _ratio(sum(_full_success(r) and int(r['steps']) <= t
                                           for r in complete), len(complete))
                          for t in (0, 1, 5, 10, 25, 50, horizon)},
        discounted_arrival_mean_lower=float(np.mean(lower)) if lower else None,
        discounted_arrival_mean_upper=float(np.mean(upper)) if upper else None,
        discounted_arrival_gamma=gamma, local_horizon=horizon,
        rho_mean=float(np.mean([r['rho'] for r in accepted])) if n else None,
        final_errors_mean={name: float(np.mean([r['final_errors'][i] for r in complete
                                                if r.get('final_errors') is not None]))
                           for i, name in enumerate(ERROR_NAMES)}
        if any(r.get('final_errors') is not None for r in complete) else None)


def _selection_summary(records, temperature, threshold):
    selected = [r for r in records if np.isclose(float(r['temperature']), temperature)]
    accepted = [r for r in selected if _eligible(r) and float(r['rho']) >= threshold]
    result = _probe_summary(selected, accepted)
    result['by_kind'] = {kind: _probe_summary([r for r in selected if r['kind'] == kind],
                                             [r for r in accepted if r['kind'] == kind])
                         for kind in ('teacher', 'generated')}
    return result


def select_calibration(records, temps=(0., .05, .1, .2),
                       rho_grid=tuple(np.arange(.1, 1., .1)), min_probes=100,
                       min_episodes=10, min_success=.9):
    """Select maximum coverage on selection episodes; never tune on audit data."""
    if any(r.get('split') == 'calibration_audit' for r in records):
        raise ValueError('Audit records may not be used for calibration selection.')
    grid = []
    for temperature in temps:
        selected = [r for r in records if np.isclose(float(r['temperature']), temperature)]
        for threshold in rho_grid:
            accepted = [r for r in selected if _eligible(r) and float(r['rho']) >= threshold]
            successes = sum(_full_success(r) for r in accepted)
            episodes = len(set(_episode(r) for r in accepted))
            kinds = Counter(r['kind'] for r in accepted)
            rate = _ratio(successes, len(accepted))
            passed = (len(accepted) >= min_probes and episodes >= min_episodes
                      and rate >= min_success and kinds['teacher'] > 0 and kinds['generated'] > 0)
            grid.append(dict(temperature=float(temperature), rho_min=float(threshold),
                             proposed=len(selected), accepted=len(accepted),
                             source_episodes=episodes, successes=int(successes), success_rate=rate,
                             coverage=_ratio(len(accepted), len(selected)),
                             accepted_by_kind=dict(kinds), passes=bool(passed)))
    valid = [row for row in grid if row['passes']]
    # Tie breaks are frozen: lower threshold, then lower temperature.
    best = max(valid, key=lambda x: (x['coverage'], -x['rho_min'], -x['temperature'])) if valid else None
    temperature = best['temperature'] if best else .1
    threshold = best['rho_min'] if best else None
    return dict(
        calibrated=best is not None, temperature=temperature, rho_min=threshold, grid=grid,
        selection_rule=dict(min_probes=min_probes, min_episodes=min_episodes,
                            min_success=min_success, require_both_probe_kinds=True,
                            maximize='coverage', tie_break='lower rho threshold, then lower temperature'),
        selection_summary=_selection_summary(records, temperature, threshold) if best else None,
        rollout_diagnostics={str(float(temp)): {
            kind: _probe_summary(
                [r for r in records if np.isclose(float(r['temperature']), temp) and r['kind'] == kind],
                [r for r in records if np.isclose(float(r['temperature']), temp) and r['kind'] == kind
                 and r.get('legal', False) and r.get('active', False) and r.get('steps', 0) > 0])
            for kind in ('teacher', 'generated')} for temp in temps},
        rollout_diagnostics_scope='all executed legal active probes before envelope/rho admission; not a calibrated domain',
        no_feasible_threshold_reason=None if best else 'No grid pair passed all frozen empirical gates.',
        exploratory_fallback=dict(temperature=.1, rho_min=.1, calibrated=False,
                                  purpose='diagnostic closed-loop tests; no trusted-domain claim'))


def audit_calibration(records, selection):
    """Report fixed selection on the audit split, without threshold retuning."""
    if any(r.get('split') == 'calibration_select' for r in records):
        raise ValueError('Selection records may not be used as independent audit records.')
    if not selection['calibrated']:
        diagnostic = selection['exploratory_fallback']
        return dict(calibrated=False, threshold_retuned=False, scope='exploratory fixed fallback',
                    temperature=diagnostic['temperature'], rho_min=diagnostic['rho_min'],
                    summary=_selection_summary(records, diagnostic['temperature'], diagnostic['rho_min']))
    summary = _selection_summary(records, selection['temperature'], selection['rho_min'])
    rule = selection['selection_rule']
    passed = (summary['accepted'] >= rule['min_probes']
              and summary['source_episodes'] >= rule['min_episodes']
              and summary['success_rate'] >= rule['min_success']
              and all(summary['by_kind'][kind]['accepted'] > 0 for kind in ('teacher', 'generated')))
    return dict(calibrated=bool(passed), threshold_retuned=False, scope='independent fixed-threshold audit',
                temperature=selection['temperature'], rho_min=selection['rho_min'], summary=summary)


def _metric_mean(records, *keys):
    values = []
    for record in records:
        for key in keys:
            if record.get(key) is not None:
                values.append(float(record[key]))
                break
    return dict(mean=float(np.mean(values)) if values else None, observations=len(values))


def _task_summary(records, bootstrap_samples):
    successes = [_full_success(r) for r in records]
    restricted = [(int(r.get('steps', r.get('env_steps', 0))) if _full_success(r)
                   else int(r.get('budget', 2000))) for r in records]
    successful = [r for r in records if _full_success(r)]
    return dict(
        tasks=len(records), successes=int(sum(successes)),
        full_success_rate=_ratio(sum(successes), len(records)),
        full_success_interval=_interval(records, successes, bootstrap_samples, two_level=True),
        xy_success=_metric_mean(records, 'xy_success'),
        restricted_steps_mean=float(np.mean(restricted)) if restricted else None,
        actual_env_steps=_metric_mean(records, 'steps', 'env_steps'),
        successful_steps=_metric_mean(successful, 'steps', 'env_steps'),
        xy_path_length=_metric_mean(records, 'xy_path_length', 'path_length'),
        excess_grid_crossings=_metric_mean(records, 'excess_grid_crossings'),
        revisits=_metric_mean(records, 'revisits', 'cell_revisits'),
        planning_failures=sum(bool(r.get('planning_failure', False)) for r in records),
        stop_reasons=dict(Counter(r.get('stop_reason', 'unspecified') for r in records)),
        valid_candidate_fraction=_metric_mean(records, 'valid_candidate_fraction'),
        local_timeouts=_metric_mean(records, 'local_timeouts'),
        subgoal_success_rate=_metric_mean(records, 'subgoal_success_rate'),
        wall_seconds=_metric_mean(records, 'wall_seconds'))


def build_aggregate(taskrecords, comparisons=None, bootstrap_samples=1000):
    """Describe condition/band effects and paired differences without p-values.

    ``comparisons`` is a sequence of (candidate, reference) condition names.
    Pairing always uses the same training seed and task id.
    """
    groups = defaultdict(list)
    seen = set()
    for record in taskrecords:
        key = (int(record['seed']), str(record['condition']), int(record['task_id']))
        if key in seen:
            raise ValueError(f'Duplicate seed/condition/task record: {key}')
        seen.add(key)
        groups[str(record['condition'])].append(record)
    output = dict(
        training_seeds=sorted(set(int(r['seed']) for r in taskrecords)),
        inference_scope='descriptive evaluation of the available frozen checkpoints',
        warning=(f'Only {len(set(int(r["seed"]) for r in taskrecords))} observed training seeds; '
                 'bootstrap intervals are descriptive, not a significance claim or a reliable population-of-training-seeds estimate.'),
        conditions={}, paired_comparisons={})
    for condition, records in sorted(groups.items()):
        summary = _task_summary(records, bootstrap_samples)
        summary['by_band'] = {band: _task_summary([r for r in records if r['band'] == band], bootstrap_samples)
                              for band in BANDS}
        summary['by_seed'] = {str(seed): _task_summary([r for r in records if int(r['seed']) == seed], bootstrap_samples)
                              for seed in output['training_seeds']}
        output['conditions'][condition] = summary
    for candidate, reference in comparisons or ():
        left = {(int(r['seed']), int(r['task_id'])): r for r in groups.get(candidate, ())}
        right = {(int(r['seed']), int(r['task_id'])): r for r in groups.get(reference, ())}
        common = sorted(left.keys() & right.keys())
        paired = [left[key] for key in common]
        success_differences = [int(_full_success(left[key])) - int(_full_success(right[key])) for key in common]
        step_differences = []
        for key in common:
            costs = [int(r.get('steps', r.get('env_steps', 0))) if _full_success(r)
                     else int(r.get('budget', 2000)) for r in (left[key], right[key])]
            step_differences.append(costs[0] - costs[1])
        output['paired_comparisons'][f'{candidate} minus {reference}'] = dict(
            matched_tasks=len(common), unmatched_candidate=len(left) - len(common),
            unmatched_reference=len(right) - len(common),
            full_success_difference=_interval(paired, success_differences, bootstrap_samples, two_level=True),
            restricted_steps_difference=_interval(paired, step_differences, bootstrap_samples, two_level=True))
    return output
