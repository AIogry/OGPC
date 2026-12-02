#!/usr/bin/env python3
"""Read-only verification of completed frozen evaluation traces and records.

Candidate sharing is compared only at each task's common initial state. Later
decision states can differ legitimately across scorers. No models are invoked.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'impls'))
import numpy as np
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.goal_spec import GoalSpec, errors, reached


from impls.legacy.experiments import settings as settings

def compare_arrays(left, right, atol=1e-6):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        return {'shape_match': False, 'exact': False, 'within_atol': False,
                'left_shape': list(left.shape), 'right_shape': list(right.shape), 'atol': atol}
    finite = np.isfinite(left) & np.isfinite(right)
    pattern = bool(np.array_equal(np.isnan(left), np.isnan(right))
                   and np.array_equal(np.isposinf(left), np.isposinf(right))
                   and np.array_equal(np.isneginf(left), np.isneginf(right)))
    maximum = float(np.max(np.abs(left[finite].astype(np.float64)-right[finite].astype(np.float64)))) if finite.any() else 0.
    return {'shape_match': True, 'exact': bool(np.array_equal(left, right, equal_nan=True)),
            'within_atol': bool(pattern and maximum <= atol), 'max_absolute_difference': maximum,
            'matching_nonfinite_pattern': pattern, 'finite_coordinate_pairs': int(finite.sum()), 'atol': atol}


def verify_seed(root, tasks, protocol, atol):
    status = json.loads((root/'run.json').read_text())
    if status.get('status') != 'completed':
        raise RuntimeError(f'Worker is not completed: {root}')
    records_path, traces_path = root/'closed_loop_records.json', root/'trajectories.npz'
    records = json.loads(records_path.read_text())
    task_by_id = {int(task['task_id']): task for task in tasks}
    spec = GoalSpec(**protocol['goal_spec'])
    conditions = {c['name']: c for c in protocol['conditions']}
    grouped = {name: [r for r in records if r['condition'] == name] for name in conditions}
    issues, checks = [], Counter()
    candidate_initial = {}

    def require(ok, message, **context):
        checks[message] += 1
        if not ok:
            issues.append({'check': message, **context})

    with np.load(traces_path, allow_pickle=False) as stored:
        for name, condition in conditions.items():
            rows = grouped[name]
            require(len(rows) == len(tasks), 'condition_task_count', condition=name,
                    observed=len(rows), expected=len(tasks))
            require(len({r['task_id'] for r in rows}) == len(rows), 'unique_task_ids', condition=name)
            observations = stored[name+'__observations']
            actions = stored[name+'__actions']
            oo = stored[name+'__observation_offsets']
            ao = stored[name+'__action_offsets']
            d_task = stored[name+'__decision_task_index']
            d_step = stored[name+'__decision_env_step']
            d_k = stored[name+'__decision_k']
            d_candidates = stored[name+'__decision_candidates']
            d_allowed = stored[name+'__decision_allowed']
            d_reasons = stored[name+'__decision_reason_bits']
            d_scores = stored[name+'__decision_scores']
            require(oo.shape == ao.shape == (len(rows)+1,), 'packed_offsets_shape', condition=name)
            require(int(oo[0]) == int(ao[0]) == 0 and int(oo[-1]) == len(observations)
                    and int(ao[-1]) == len(actions), 'packed_offsets_bounds', condition=name)
            require(bool(np.all(np.diff(oo) >= 1) and np.all(np.diff(ao) >= 0)),
                    'packed_offsets_monotonic', condition=name)
            require(bool(np.isfinite(observations).all() and np.isfinite(actions).all()),
                    'finite_trajectory_and_actions', condition=name)
            require(bool(np.all(np.abs(actions) <= 1.)), 'action_bounds', condition=name)
            initial = {}
            for index in np.flatnonzero(d_step == 0):
                task_index = int(d_task[index])
                require(task_index not in initial, 'single_initial_decision_per_task', condition=name,
                        task_index=task_index)
                initial[task_index] = np.asarray(d_candidates[index]).copy()
            if condition['mode'] == 'planning':
                candidate_initial[name] = initial
                require(len(initial) == len(tasks), 'initial_candidate_coverage', condition=name,
                        observed=len(initial), expected=len(tasks))
            else:
                require(len(d_task) == 0, 'g_only_has_no_generated_candidates', condition=name)
            total_row_decisions = 0
            for row in rows:
                task = task_by_id[int(row['task_id'])]
                i = int(row['trace_index'])
                trajectory = observations[int(oo[i]):int(oo[i+1])]
                action = actions[int(ao[i]):int(ao[i+1])]
                ctx = {'condition': name, 'task_id': int(row['task_id'])}
                steps = int(row['steps'])
                require(len(trajectory) == steps+1 and len(action) == steps, 'trajectory_step_lengths', **ctx)
                require(compare_arrays(trajectory[0], task['initial'], atol)['within_atol'],
                        'restored_initial_matches_task', **ctx)
                require(compare_arrays(trajectory[-1], row['final_state'], atol)['within_atol'],
                        'final_state_matches_record', **ctx)
                hit = np.flatnonzero(reached(trajectory, np.asarray(task['goal'], np.float32), spec))
                require(bool(row['success']) == bool(len(hit)), 'success_matches_full_state_trajectory', **ctx)
                if len(hit):
                    require(int(hit[0]) == steps == int(row['first_full_step']), 'terminates_at_first_global_hit', **ctx)
                    require(row['reason'] == 'full_state_success', 'success_stop_reason', **ctx)
                else:
                    require(row['first_full_step'] is None, 'failed_task_has_no_first_full_hit', **ctx)
                    require(row['reason'] in ('no_valid_candidate', 'global_budget_censored'), 'failure_stop_reason', **ctx)
                xy = np.linalg.norm(trajectory[:, :2]-np.asarray(task['goal'], np.float32)[:2], axis=-1) <= spec.xy
                require(bool(row['xy_success']) == bool(xy.any()), 'xy_diagnostic_matches_trajectory', **ctx)
                expected_xy_first = int(np.flatnonzero(xy)[0]) if xy.any() else None
                require(row['first_xy_step'] == expected_xy_first, 'first_xy_hit_matches_trajectory', **ctx)
                require(compare_arrays(errors(trajectory[-1], np.asarray(task['goal'], np.float32)),
                                       row['final_errors'], atol)['within_atol'], 'final_errors_match_trajectory', **ctx)
                require(row['restricted_steps'] == (steps if row['success'] else protocol['global_budget']),
                        'restricted_budget_metric', **ctx)
                require(steps <= protocol['global_budget'], 'global_budget_not_exceeded', **ctx)
                if row['reason'] == 'global_budget_censored':
                    require(steps == protocol['global_budget'], 'budget_censoring_at_exact_global_budget', **ctx)
                decisions = row['decisions']
                total_row_decisions += len(decisions)
                require(len(decisions) == row['decision_count'], 'decision_count_matches_records', **ctx)
                expected_generated = len(decisions)*condition['k'] if condition['mode'] == 'planning' else 0
                require(row['candidates_generated'] == expected_generated, 'candidate_budget_no_refills', **ctx)
                valid_total = 0
                for decision in decisions:
                    di = int(decision['trace_index'])
                    k = int(decision['k'])
                    require(int(d_task[di]) == i and int(d_step[di]) == decision['env_step'],
                            'decision_trace_points_to_correct_task_and_step', **ctx, decision=di)
                    require(int(d_k[di]) == k == condition['k'], 'registered_k_is_exact', **ctx, decision=di)
                    allowed = d_allowed[di, :k]
                    require(bool(np.array_equal(allowed, d_reasons[di, :k] == 0)),
                            'candidate_mask_matches_rejection_reasons', **ctx, decision=di)
                    require(int(allowed.sum()) == decision['valid_count'], 'valid_count_matches_mask', **ctx, decision=di)
                    valid_total += int(allowed.sum())
                    if not allowed.any():
                        require(decision['selected'] is None and row['reason'] == 'no_valid_candidate'
                                and decision['env_step'] == steps, 'empty_pool_terminates_without_fallback', **ctx, decision=di)
                    else:
                        selected = int(decision['selected'])
                        q = d_scores[di, condition['scorer'], :k]
                        # Scores are stored as float32 in the compact NPZ, which
                        # can turn a tiny original margin into a trace-only tie.
                        original_choice = int(decision['argmax_all_scorers'][condition['scorer']])
                        require(bool(allowed[selected]) and selected == original_choice
                                and float(q[selected]) >= float(np.max(q))-atol,
                                'selection_matches_original_argmax_and_compact_scores', **ctx, decision=di)
                        require(int(decision['local_steps']) <= protocol['local_budget'],
                                'local_budget_not_exceeded', **ctx, decision=di)
                require(valid_total == row['candidates_accepted'], 'accepted_candidate_total', **ctx)
            require(total_row_decisions == len(d_task), 'all_decision_traces_accounted', condition=name)
    candidate_comparisons = []
    reference_name = 'G0_K8'
    reference = candidate_initial[reference_name]
    for name, initial in candidate_initial.items():
        k = int(conditions[name]['k'])
        shared = sorted(initial.keys() & reference.keys())
        for i in shared:
            comparison = compare_arrays(initial[i][:k], reference[i][:k], atol)
            candidate_comparisons.append({'condition': name, 'reference': reference_name,
                                          'task_index': i, 'compared_prefix': k, **comparison})
            require(comparison['within_atol'], 'initial_shared_candidate_prefix_within_tolerance',
                    condition=name, reference=reference_name, task_index=i,
                    max_absolute_difference=comparison.get('max_absolute_difference'))
    by_condition = {}
    for name in candidate_initial:
        comparisons = [r for r in candidate_comparisons if r['condition'] == name]
        by_condition[name] = {
            'reference': reference_name, 'task_comparisons': len(comparisons),
            'exact_comparisons': sum(r['exact'] for r in comparisons),
            'within_atol_comparisons': sum(r['within_atol'] for r in comparisons),
            'maximum_absolute_difference': max((r.get('max_absolute_difference', 0.) for r in comparisons), default=None),
            'compared_prefix': conditions[name]['k'], 'atol': atol,
        }
    return {
        'seed': records[0]['seed'] if records else None, 'records': len(records),
        'condition_count': len(grouped), 'checks': dict(checks), 'issue_count': len(issues),
        'issues': issues, 'all_checks_passed': not issues,
        'candidate_sharing_scope': 'same task initial state only, comparing each condition prefix against G0_K8; later divergent states excluded',
        'initial_candidate_comparisons': by_condition,
        'all_initial_candidate_prefixes_exact': all(r['exact'] for r in candidate_comparisons),
        'all_initial_candidate_prefixes_within_atol': all(r['within_atol'] for r in candidate_comparisons),
        'record_file': str(records_path), 'record_sha256': sha256(records_path),
        'trajectory_file': str(traces_path), 'trajectory_sha256': sha256(traces_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=settings.run('base_evaluation'))
    parser.add_argument('--output', type=Path, default=settings.path('diagnostics')/'verification.json')
    parser.add_argument('--atol', type=float, default=1e-6)
    args = parser.parse_args()
    # An explicit completed-worker gate avoids partial archives and busy polling.
    for seed in (0, 1):
        root = args.campaign/f'seed_{seed:03d}'
        if not (root/'trajectories.npz').exists() or json.loads((root/'run.json').read_text()).get('status') != 'completed':
            raise RuntimeError(f'Full saved outputs are not ready for seed {seed}; invoke after completion.')
    protocol = json.loads((args.campaign/'protocol.json').read_text())
    tasks = json.loads((args.campaign/'tasks.json').read_text())['tasks']
    if sha256(args.campaign/'tasks.json') != protocol['task_manifest_sha256']:
        raise ValueError('Task manifest changed after registration.')
    seeds = [verify_seed(args.campaign/f'seed_{seed:03d}', tasks, protocol, args.atol) for seed in (0, 1)]
    result = {'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'campaign': str(args.campaign), 'purpose': 'post-hoc verification of actual stored GPU evaluation outputs; no inference or selection',
              'script_sha256': sha256(__file__), 'protocol_sha256': sha256(args.campaign/'protocol.json'),
              'task_manifest_sha256': protocol['task_manifest_sha256'], 'atol': args.atol,
              'all_checks_passed': all(row['all_checks_passed'] for row in seeds), 'seeds': seeds}
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite existing verification: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result['all_checks_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
