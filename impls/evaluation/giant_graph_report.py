"""Readback of official Giant pairings with per-step exact-route diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from impls.evaluation.baseline_campaign_report import (
    BODIES, CAP_SECONDS, audit_pair_table, body_of, check_pairing, extension_failed_attempts,
    finish, inventory, key_for, load_evaluation, pair_intervals, pair_rates, replay_trajectory,
    task_draws, verify_context, write_episode_index, x100_interval,
)
from impls.runtime.artifacts import read, sha, stamp, write


CONDITIONS = ('NATIVE', 'EXACT_G4')
SCORE_NAMES = ('exact_g4', 'native')
GRAPH_REASONS = ('waypoint', 'normal_final_goal', 'start_attach', 'goal_attach', 'no_path')
GRAPH_DIAGNOSTICS = ('initial_graph_reachable', 'graph_fallback_steps', 'graph_fallback_reasons',
                     'graph_waypoint_steps', 'graph_waypoint_switches', 'graph_command_switches',
                     'graph_waypoint_route_span_sum_m', 'graph_waypoint_euclidean_span_sum_m',
                     'graph_normal_final_goal_steps')


def configured_evaluation(task, receipt):
    """Load one condition using its registered cohort and actual physical budget."""
    from impls.evaluation.baseline_campaign_report import Evaluation, key_for
    from impls.runtime import groups

    groups.verify(task['group'])
    result=receipt['result']
    source=Path(result['execution_source'])
    if sha(source/'manifest.json')!=result['execution_manifest_sha256']:
        raise ValueError('Evaluation source manifest differs from its receipt')
    scientific=groups.verify(task['group'])
    if any(sha(source/name)!=digest for name,digest in scientific['implementation'].items()):
        raise ValueError('Executed source differs from the declared scientific implementation')
    for path,digest in receipt['files'].items():
        if sha(path)!=digest:
            raise ValueError(f'Configured evaluation artifact changed: {path}')
    origin,_=groups.registered_request(result['request'])
    summary_path=Path(result['summary']);summary=read(summary_path)
    spec={k:v for k,v in task['condition'].items() if k!='id'}
    actual={k:v for k,v in summary['condition_spec'].items() if k!='id'}
    if (spec!=actual or summary['preflight'] or summary['checkpoint_sha256']!=task['model']['checkpoint_sha256']
            or summary['protocol_sha256']!=sha(origin/'protocol.json')):
        raise ValueError('Actual controller, checkpoint or protocol differs from its registered condition')
    ledger=summary_path.parent/'records.json'
    if sha(ledger)!=summary['records_sha256'] or sha(summary_path.parent/'trajectories.npz')!=summary['trajectory_sha256']:
        raise ValueError('Configured evaluation ledger or trajectory changed')
    rows=sorted(read(ledger),key=lambda row:key_for(row,'official'))
    keys=[key_for(row,'official') for row in rows]
    bank=read(origin/'official_bank.json')
    cohort=bank['cohorts'][task['body']+'maze/official']
    cohort_file=origin/cohort['file']
    if (summary['bank_sha256']!=sha(origin/'official_bank.json') or summary['cohort_sha256']!=cohort['sha256']
            or sha(cohort_file)!=cohort['sha256'] or sha(cohort_file.with_suffix('.npz'))!=cohort['physics_sha256']):
        raise ValueError('Registered physical task-bank fingerprints changed')
    expected=read(origin/cohort['file'])
    expected=sorted(expected,key=lambda row:key_for(row,'official'))
    if (len(rows)!=task['episodes'] or len(rows)!=summary['episodes'] or len(set(keys))!=len(keys)
            or keys!=[key_for(row,'official') for row in expected]
            or (summary['max_episode_steps'],summary['radius'],summary['step_seconds'])!=
               (cohort['cap'],cohort['radius'],cohort['step_seconds'])):
        raise ValueError('Actual cases, denominator or control budget differ from the registered cohort')
    for row,case in zip(rows,expected):
        if any(row[field]!=case[field] for field in ('initial_state','goal','physical_goal','env_seed','actor_seed')):
            raise ValueError('Actual case differs from its frozen physical reset or random streams')
        if row['paired_physics_sha256']!=case['integration_sha256']:
            raise ValueError('Physical initial-state fingerprint changed')
    view=Evaluation(origin,task['model'],'official',dict(records=str(ledger)),summary,rows,keys)
    replay=replay_trajectory(view,cohort['cap']*cohort['step_seconds'],result.get('reused',False),motion_diagnostics=True)
    graph={}
    if task['graph']:
        representatives=np.load(Path(task['graph']['path'])/'data_graph/representatives.npy',mmap_mode='r')
        graph=graph_replay(view,task['graph']['summary_sha256'],task['condition']['lookahead_m'],representatives)
        _recompute_configured_commands(task,view)
    if sum(row['native_success'] for row in replay.values())!=summary['successes']:
        raise ValueError('Independent success count differs from the saved summary')
    return view,replay,graph


def _recompute_configured_commands(task, view):
    """Re-query every recorded physical XY, catching a parameter ignored by the rollout."""
    from impls.graphs.empirical import load_variant

    routes=load_variant(task['graph'],task['condition'])
    folder=Path(view.result['records']).parent
    raw_rows=read(folder/'records.json')
    with np.load(folder/'trajectories.npz') as physical,np.load(folder/'graph_trace.npz') as recorded:
        for i,row in enumerate(raw_rows):
            start,end=physical['action_offsets'][i:i+2]
            begin=physical['observation_offsets'][i]
            for offset in range(0,end-start,256):
                size=min(256,end-start-offset)
                states=np.zeros((size,len(row['goal'])),np.float64)
                states[:,:2]=physical['physical_xy'][begin+offset:begin+offset+size]
                goals=np.broadcast_to(np.asarray(row['goal']),states.shape)
                _,expected=routes.commands(states,goals,lookahead=task['condition']['lookahead_m'])
                reason=np.where(expected['landmark_node']==expected['goal_node'],1,0).astype(np.uint8)
                reason[expected['no_path']]=4;reason[expected['goal_status']==2]=3;reason[expected['start_status']==2]=2
                expected['reason']=reason
                expected['landmark_node']=np.where(reason!=0,-1,expected['landmark_node'])
                selected=slice(start+offset,start+offset+size)
                for key in ('start_node','goal_node','landmark_node','start_status','goal_status','reason'):
                    if not np.array_equal(expected[key],recorded[key][selected]):
                        raise ValueError(f'Executed graph decisions differ from configured parameters: {key}')
                if not np.allclose(expected['route_span_m'],recorded['route_span_m'][selected],rtol=0,atol=1e-10):
                    raise ValueError('Executed landmark distance differs from configured query')


def _match_configured(evaluations):
    first=evaluations[0]
    for current in evaluations[1:]:
        if first.keys!=current.keys or first.summary['cohort_sha256']!=current.summary['cohort_sha256']:
            raise ValueError('Configured conditions have different paired cases')
        for left,right in zip(first.rows,current.rows):
            if any(left[key]!=right[key] for key in ('initial_state','goal','physical_goal','env_seed','actor_seed','paired_physics_sha256')):
                raise ValueError('Configured conditions have different physical states or random streams')


def configured_report(root):
    from impls.runtime import groups
    from impls.evaluation.baseline_campaign_report import pair_rates, pair_intervals, task_draws
    from impls.evaluation.statistics import write_csv

    root,cfg=groups.registered_request(root)
    tasks=read(root/'tasks.json')['tasks']
    scores=[];episodes=[];views={};failures=[]
    for task in tasks:
        path=root/'task_results'/('__'.join(('eval-graph',task['id']))+'.json')
        if not path.exists():
            failures.append(dict(task=task['id'],reason='missing result receipt'))
            continue
        receipt=read(path)
        view,replay,graph=configured_evaluation(task,receipt)
        key=(task['body'],task['method'],task['seed'],task['condition']['id'])
        views[key]=view
        record=dict(body=task['body'],method=task['method'],seed=task['seed'],condition=task['condition']['id'],
                    episodes=len(view.rows),successes=sum(row['native_success'] for row in replay.values()),
                    checkpoint_sha256=task['model']['checkpoint_sha256'],checkpoint_step=task['model']['updates'],
                    reused=receipt['result'].get('reused',False),summary=receipt['result']['summary'],
                    **{k:v for k,v in task['condition'].items() if k not in ('id','controller')})
        scores.append(record)
        for pair_id,row in replay.items():
            episodes.append(dict(body=task['body'],method=task['method'],seed=task['seed'],condition=task['condition']['id'],
                                 task=pair_id[0],episode=pair_id[1],success=row['native_success'],steps=row['steps'],
                                 **{name:row[name] for name in ('env_seed','actor_seed','physics_sha256')},
                                 **graph.get(pair_id,{})))
    pairs=[];by_task=[];seed_summary=[]
    left_id,right_id=cfg['primary_comparison']
    for body in cfg['bodies']:
        for method in cfg['methods']:
            left_all=[];right_all=[];seeds=[];reference=None
            for seed in cfg['seeds']:
                left=views.get((body,method,seed,left_id));right=views.get((body,method,seed,right_id))
                if left is None or right is None:
                    continue
                _match_configured([left,right])
                if reference is not None:_match_configured([reference,left])
                reference=left
                draws=task_draws(left,cfg)
                rates=pair_rates(left.success,right.success,names=('left','right'))
                intervals,_=pair_intervals(left.success,right.success,draws,names=('left','right'))
                pairs.append(dict(body=body,method=method,seed=seed,left=left_id,right=right_id,**rates,**intervals))
                for task_id in sorted({row['task'] for row in left.rows}):
                    indices=np.array([i for i,row in enumerate(left.rows) if row['task']==task_id])
                    rng=np.random.default_rng(np.random.SeedSequence([cfg['bootstrap_seed'],task_id]))
                    sample=rng.integers(len(indices),size=(cfg['bootstrap_replicates'],len(indices)))
                    a,b=left.success[indices],right.success[indices]
                    rates=pair_rates(a,b,names=('left','right'))
                    intervals,_=pair_intervals(a,b,sample,names=('left','right'))
                    by_task.append(dict(body=body,method=method,seed=seed,task=task_id,left=left_id,right=right_id,**rates,**intervals))
                left_all.append(left.success);right_all.append(right.success);seeds.append(seed)
            if seeds:
                a,b=np.stack(left_all),np.stack(right_all)
                rates=pair_rates(a,b,names=('left','right'))
                intervals,_=pair_intervals(a,b,task_draws(reference,cfg),names=('left','right'))
                seed_summary.append(dict(body=body,method=method,seeds=seeds,left=left_id,right=right_id,**rates,**intervals))
    analysis=root/'analysis';analysis.mkdir(exist_ok=True)
    for name,rows in [('conditions',scores),('paired',pairs),('by_task',by_task),('seed_summary',seed_summary),('episodes',episodes)]:
        write_csv(analysis/(name+'.csv'),rows)
    reused=sum(row['episodes'] for row in scores if row['reused'])
    total=sum(row['episodes'] for row in scores)
    summary=dict(status='completed' if not failures else 'incomplete',planned_conditions=len(tasks),
                 completed_conditions=len(scores),planned_episodes=sum(t['episodes'] for t in tasks),
                 episodes=total,new_episodes=total-reused,reused_episodes=reused,failures=failures,
                 primary_comparison=cfg['primary_comparison'],source_receipts=len(scores))
    write(analysis/'independent_replay.json',dict(passed=not failures,**summary))
    lines=['# 图条件配对评估','',f'已完成 {len(scores)}/{len(tasks)} 个条件，共 {total} 回合。',
           f'主要比较为 {left_id} 减去 {right_id}。新增 {total-reused} 回合，复用 {reused} 回合。','',
           '| 身体 | 方法 | Seed | 左条件成功 | 右条件成功 | 配对差（百分点） | 95% 区间 | 救回 / 损害 |',
           '|---|---|---:|---|---|---:|---|---|']
    for row in pairs:
        n=row['episodes']
        lines.append(f"| {row['body']} | {row['method']} | {row['seed']} | {row['left_successes']}/{n} | {row['right_successes']}/{n} | {row['delta_pp']:+.2f} | [{row['ci_lo_pp']:+.2f}, {row['ci_hi_pp']:+.2f}] | {row['rescued']} / {row['harmed']} |")
    lines+=['','区间在每个官方任务内配对重采样。跨训练 seed 汇总共享同一题目的抽样，条件于已登记的训练 seed。',
            '[逐条件结果](analysis/conditions.csv) · [逐任务配对](analysis/by_task.csv) · [跨 seed 汇总](analysis/seed_summary.csv) · [逐回合复算](analysis/episodes.csv)']
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    write(root/'status.json',summary)
    groups.campaign_index(read(root/'request.json')['campaign_root'])
    return summary
OFFICIAL_KEYS = [(task, episode) for task in range(1, 6) for episode in range(660, 680)]
INTERFACE_DIMS = {'point': (2, 2), 'ant': (29, 8), 'humanoid': (69, 21)}


def verify_registration(root, parent, cfg):
    preflight_path = root/'preflight.json'
    preflight = read(preflight_path)
    graph_files = {body: root/'inputs'/body/'summary.json' for body in BODIES}
    graph_hashes = {body: sha(path) for body, path in graph_files.items()}
    if (not preflight['passed'] or preflight['probe_episodes'] != 2*preflight['pairs'] or
            (cfg['seeds'] == [0] and preflight['pairs'] != 27) or
            preflight['bank_sha256'] != sha(parent/'official_bank.json') or
            preflight['allocation_sha256'] != sha(root/'allocation.json') or
            preflight['graph_manifest_sha256'] != graph_hashes or
            cfg['lookahead_m'] != 4.0 or cfg['seeds'] not in ([0], [0, 1, 2]) or
            cfg['bootstrap_replicates'] != 10000):
        raise ValueError('Preflight receipt or configuration differs from the registered exact-route study')
    for manifest in graph_files.values():
        if any(sha(manifest.parent/name) != expected for name, expected in read(manifest)['files'].items()):
            raise ValueError(f'Graph assets changed after registration at {manifest}')
    return preflight, graph_hashes


def load_study(root, parent, cfg):
    recorded_models = inventory(root)
    models = {(body_of(r), r['method']): r for r in recorded_models}
    if (len(models) != 27 or len(recorded_models) != 27 or set(models) !=
            {(body, method) for body in BODIES for method in cfg['methods']} or
            any(r['seed'] != 0 or not r['env'].endswith('-giant-stitch-v0') for r in models.values())):
        raise ValueError('Expected all 27 seed 0 Giant-Stitch checkpoints')
    allocation = read(root/'allocation.json')
    jobs = {(j['model_id'], j['condition']): j for j in allocation['jobs']}
    expected = {(r['id'], condition) for r in models.values() for condition in CONDITIONS}
    if len(allocation['jobs']) != 54 or jobs.keys() != expected:
        raise ValueError('Unexpected formal rollout allocation')
    count = Counter()
    for (model, condition), job in jobs.items():
        source = Path(job['source_root']).resolve()
        if (job['episodes'] != 100 or job['bank'] != 'official' or
                (job['reused'] and (condition != 'NATIVE' or source != parent)) or
                (not job['reused'] and source != root)):
            raise ValueError(f'Wrong root or denominator allocated for {model}/{condition}')
        if job['reused'] and sha(source/'evaluations'/model/'official'/'result.json') != job['result_sha256']:
            raise ValueError(f'Reused NATIVE result changed for {model}')
        count[job['reused']] += job['episodes']
    if (count[False], count[True], sum(count.values())) != (allocation['new_episodes'], allocation['reused_episodes'], 5400):
        raise ValueError('Formal exact-route episode totals differ from allocation')
    return models, jobs, count


def graph_replay(ev, graph_hash, lookahead, representatives=None):
    """Verify graph diagnostics from the signed per-control-step trace and offsets."""
    ledger = ev.root/ev.result['records']
    rows = read(ledger)
    trace = ledger.parent/ev.summary['graph_trace']
    if (sha(trace) != ev.summary['graph_trace_sha256'] or ev.summary['graph_manifest_sha256'] != graph_hash or
            tuple(ev.summary['graph_reason_codes']) != GRAPH_REASONS
            or ev.summary['loaded_checkpoint_steps'] != ev.record.get('updates',1_000_000)):
        raise ValueError(f'Recorded graph or per-step graph trace differs at {ledger}')
    names = ('start_node', 'goal_node', 'start_status', 'goal_status', 'landmark_node',
             'route_span_m', 'euclidean_span_m', 'reason')
    with np.load(ledger.parent/ev.summary['trajectory'], allow_pickle=False) as physical:
        action_offsets = physical['action_offsets']
    with np.load(trace, allow_pickle=False) as graph:
        if not np.array_equal(graph['action_offsets'], action_offsets):
            raise ValueError(f'Graph decision and physics offsets differ at {ledger}')
        start, goal, start_status, goal_status, landmark, route, euclid, reason = (graph[name] for name in names)
    is_waypoint = reason == 0
    if (any(array.shape != (action_offsets[-1],) for array in
            (start, goal, start_status, goal_status, landmark, route, euclid, reason)) or
            not np.isin(reason, np.arange(len(GRAPH_REASONS))).all() or
            not np.isin(start_status, [0, 1, 2]).all() or not np.isin(goal_status, [0, 1, 2]).all() or
            not np.array_equal(start < 0, start_status == 2) or not np.array_equal(goal < 0, goal_status == 2) or
            not np.array_equal(reason == 2, start_status == 2) or
            not np.array_equal(reason == 3, (goal_status == 2) & (start_status != 2)) or
            np.any(landmark[~is_waypoint] != -1) or np.any(landmark[is_waypoint] < 0) or
            not np.isfinite(route).all() or np.any(route < 0) or np.any(route[reason >= 2] != 0) or
            np.any(route[is_waypoint] < lookahead) or not np.isfinite(euclid).all() or np.any(euclid < 0)):
        raise ValueError(f'Invalid per-step graph decision arrays at {trace}')
    checks = {}
    for i, row in enumerate(rows):
        lower, upper = action_offsets[i:i+2]
        sl = slice(lower, upper)
        modes = reason[sl]
        nodes = landmark[sl]
        waypoints = modes == 0
        node_change = nodes[1:] != nodes[:-1]
        counts = np.bincount(modes, minlength=len(GRAPH_REASONS))
        reasons = dict(zip(GRAPH_REASONS[2:], map(int, counts[2:])))
        checked = dict(initial_graph_reachable=bool(modes[0] < 2), graph_fallback_steps=sum(reasons.values()),
                       graph_fallback_reasons=reasons, graph_waypoint_steps=int(counts[0]),
                       graph_waypoint_switches=int(np.count_nonzero(waypoints[1:] & waypoints[:-1] & node_change)),
                       graph_command_switches=int(np.count_nonzero(node_change)),
                       graph_waypoint_route_span_sum_m=float(route[sl][waypoints].sum()),
                       graph_waypoint_euclidean_span_sum_m=float(euclid[sl][waypoints].sum()),
                       graph_normal_final_goal_steps=int(counts[1]))
        for field in GRAPH_DIAGNOSTICS:
            same = np.isclose(checked[field], row[field], rtol=1e-10, atol=1e-9) if field.endswith('_m') else checked[field] == row[field]
            if not same:
                raise ValueError(f'Graph diagnostics differ for {field} at {ledger} episode {i}')
        expected_first_reason = GRAPH_REASONS[modes[0]]
        first_command = row['graph_first_policy_goal']
        if (row['graph_first_reason'] != expected_first_reason or len(first_command) != len(row['goal']) or
                not np.isfinite(first_command).all() or (first_command == row['goal']) != (modes[0] != 0)):
            raise ValueError(f'First policy command differs from its graph trace at {ledger} episode {i}')
        if representatives is not None:
            first_node = int(nodes[0])
            if modes[0] == 0 and (first_node >= len(representatives) or
                                 not np.array_equal(first_command, representatives[first_node])):
                raise ValueError(f'First policy command differs from its full graph observation at {ledger} episode {i}')
            checked.update(graph_first_policy_goal=first_command, graph_first_waypoint_node=first_node,
                           graph_later_fallback_steps=int(np.count_nonzero(modes[1:] >= 2)))
        checked.update(initial_graph_reason=expected_first_reason, trace_action_start=int(lower),
                       trace_action_end=int(upper), graph_start_nearest_steps=int(np.count_nonzero(start_status[sl] == 1)),
                       graph_goal_nearest_steps=int(np.count_nonzero(goal_status[sl] == 1)),
                       graph_start_unattached_steps=int(np.count_nonzero(start_status[sl] == 2)),
                       graph_goal_unattached_steps=int(np.count_nonzero(goal_status[sl] == 2)))
        checks[key_for(row, ev.bank)] = checked
    return checks


def graph_totals(rows):
    steps = sum(r['steps'] for r in rows)
    fallback = sum(r['graph_fallback_steps'] for r in rows)
    waypoints = sum(r['graph_waypoint_steps'] for r in rows)
    initial_reasons = Counter(r['initial_graph_reason'] for r in rows)
    reasons = {name: sum(r['graph_fallback_reasons'][name] for r in rows) for name in GRAPH_REASONS[2:]}
    return dict(initial_reachable=sum(r['initial_graph_reachable'] for r in rows),
                initial_start_unattached=initial_reasons['start_attach'], initial_goal_unattached=initial_reasons['goal_attach'],
                initial_no_directed_route=initial_reasons['no_path'], graph_control_steps=steps,
                fallback_episodes=sum(r['graph_fallback_steps'] > 0 for r in rows),
                fallback_steps=fallback, fallback_pct=100*fallback/steps,
                fallback_start_attach_steps=reasons['start_attach'], fallback_goal_attach_steps=reasons['goal_attach'],
                fallback_no_path_steps=reasons['no_path'], normal_final_goal_steps=sum(r['graph_normal_final_goal_steps'] for r in rows),
                waypoint_steps=waypoints, waypoint_switches=sum(r['graph_waypoint_switches'] for r in rows),
                command_switches=sum(r['graph_command_switches'] for r in rows),
                waypoint_route_span_mean_m=sum(r['graph_waypoint_route_span_sum_m'] for r in rows)/waypoints if waypoints else None,
                waypoint_euclidean_span_mean_m=sum(r['graph_waypoint_euclidean_span_sum_m'] for r in rows)/waypoints if waypoints else None)


def motion_totals(rows, dt, name):
    hit = [r['first_hit_step'] for r in rows if r['native_success']]
    return {f'{name}_stagnated_timeouts':sum(r['stagnated'] for r in rows),
            f'{name}_median_hit_step':float(np.median(hit)) if hit else None,
            f'{name}_median_hit_seconds':float(np.median(hit)*dt) if hit else None,
            f'{name}_mean_best_grid_progress_cells':float(np.mean([r['initial_grid_distance']-r['best_grid_distance'] for r in rows])),
            f'{name}_mean_best_goal_progress_m':float(np.mean([r['start_goal_distance_m']-r['best_goal_distance_m'] for r in rows])),
            f'{name}_mean_path_distance_m':float(np.mean([r['trajectory_distance_m'] for r in rows]))}


def pair_row(evaluations, replay, indices, draws, *, extra_diagnostics=False):
    native, exact = evaluations
    keyset = [native.keys[i] for i in indices]
    base_rows, graph_rows = ([records[key] for key in keyset] for records in replay)
    a, b = exact.success[indices], native.success[indices]
    checked = (np.array([r['native_success'] for r in graph_rows]), np.array([r['native_success'] for r in base_rows]))
    if any(not np.array_equal(main, raw) for main, raw in zip((a, b), checked)):
        raise ValueError(f'Independent XY outcomes differ for {native.record["id"]}')
    bounds, _ = pair_intervals(a[None], b[None], draws, names=SCORE_NAMES)
    row = dict(body=body_of(native.record), method=native.record['method'], seed=native.record['seed'],
               cap_steps=native.summary['max_episode_steps'], radius_m=native.summary['radius'],
               **pair_rates(a, b, names=SCORE_NAMES), **bounds, **graph_totals(graph_rows),
               **motion_totals(base_rows, native.dt, 'native'), **motion_totals(graph_rows, exact.dt, 'exact_g4'))
    if extra_diagnostics:
        row.update(graph_failure_totals(graph_rows))
    audit_pair_table(row, *checked, draws, names=SCORE_NAMES)
    return row


def graph_failure_totals(rows):
    failed = [r for r in rows if not r['native_success']]
    return dict(initial_unreachable=sum(not r['initial_graph_reachable'] for r in rows),
                initial_reachable_failed=sum(r['initial_graph_reachable'] for r in failed),
                initial_unreachable_failed=sum(not r['initial_graph_reachable'] for r in failed),
                later_fallback_episodes=sum(r['graph_later_fallback_steps'] > 0 for r in rows),
                later_fallback_steps=sum(r['graph_later_fallback_steps'] for r in rows),
                failed_with_later_fallback=sum(r['graph_later_fallback_steps'] > 0 for r in failed),
                initially_reachable_failed_without_later_fallback=sum(
                    r['initial_graph_reachable'] and r['graph_later_fallback_steps'] == 0 for r in failed),
                timed_out=sum(r['native_failure'] == 'timeout' for r in rows))


def result_source_row(ev, job, condition, graph_hash):
    row, = write_episode_index([ev])
    result = ev.root/'evaluations'/ev.record['id']/('exact_g4' if condition == 'EXACT_G4' else 'official')/'result.json'
    trace_dir = (ev.root/ev.result['records']).parent
    graph_trace = ev.summary.get('graph_trace')
    row.update(condition=condition, reused=job['reused'], reuse_failure=job.get('reuse_failure'),
               source_root=str(ev.root), result=str(result), result_sha256=sha(result),
               checkpoint_step=ev.result['checkpoint_step'], flags_sha256=ev.record['flags_sha256'],
               source_signature=ev.record['source_signature'], summary=str(ev.root/ev.result['summary']),
               trajectory=str(trace_dir/ev.summary['trajectory']), graph_trace=str(trace_dir/graph_trace) if graph_trace else None,
               graph_trace_sha256=ev.summary.get('graph_trace_sha256'), graph_manifest_sha256=graph_hash)
    return row


def readback_exact_pair(parent, record, model_jobs, graph_hash, lookahead, references, *, representatives=None):
    evaluations = [load_evaluation(Path(job['source_root']), record, 'official', condition=condition)
                   for job, condition in zip(model_jobs, CONDITIONS)]
    native, exact = evaluations
    body = body_of(record)
    check_pairing([references.setdefault(body, native), *evaluations], match_reset=True)
    if native.keys != OFFICIAL_KEYS:
        raise ValueError(f'Wrong official episode IDs for {record["id"]}')
    graph = graph_replay(exact, graph_hash, lookahead, representatives)
    replay = [replay_trajectory(ev, CAP_SECONDS['official'], job['reused'], motion_diagnostics=True)
              for ev, job in zip(evaluations, model_jobs)]
    for key, row in replay[1].items():
        row.update(graph[key])
    episode_rows, sources = [], []
    for condition, ev, job, recovered in zip(CONDITIONS, evaluations, model_jobs, replay):
        verify_context(ev, parent)
        if any(r['policy_goal'] != r['goal'] for r in ev.rows):
            raise ValueError(f'Physical success was not scored against the original target for {record["id"]}')
        sources.append(result_source_row(ev, job, condition, graph_hash if condition == 'EXACT_G4' else None))
        for key, physical in zip(ev.keys, ev.rows):
            both = tuple(arm[key]['native_success'] for arm in replay)
            outcome = {(True, True): 'both_success', (True, False): 'harmed',
                       (False, True): 'rescued', (False, False): 'both_failure'}[both]
            row = recovered[key]
            graph_fields = {field: graph[key][field] if condition == 'EXACT_G4' else None for field in graph[key]}
            episode = dict(**row, condition=condition, success=row['native_success'], pair_outcome=outcome,
                           paired_initial_graph_reachable=graph[key]['initial_graph_reachable'])
            episode.update(graph_fields)
            if representatives is not None:
                dimensions = (len(physical['initial_state']), len(physical['first_action']))
                if dimensions != INTERFACE_DIMS[body] or len(physical['goal']) != dimensions[0]:
                    raise ValueError(f'Native complete-policy dimensions differ for {record["id"]}/{condition}/{key}')
                episode.update(seed=record['seed'], checkpoint_sha256=record['checkpoint_sha256'],
                               original_final_goal=physical['goal'], physical_success_target=physical['physical_goal'],
                               first_command=physical.get('graph_first_policy_goal', physical['goal']),
                               first_command_reason=physical.get('graph_first_reason', 'native'),
                               first_action=physical['first_action'])
            episode_rows.append(episode)
    return evaluations, replay, episode_rows, sources


def task_bootstrap(evaluation, cfg):
    draws = task_draws(evaluation, cfg)
    indices = np.arange(len(evaluation.keys))
    task_ids = np.array([key[0] for key in evaluation.keys])
    work = [(None, indices, draws)]
    for task in range(1, 6):
        task_mask = task_ids == task
        task_indices = indices[task_mask]
        work.append((task, task_indices, np.searchsorted(task_indices, draws[:, task_mask])))
    return work


def point_gcbc_rows(replay, keys):
    native, graph = replay
    strata = ('all', 'initial_directed_path', 'initial_unattached_start', 'initial_unattached_goal', 'initial_no_directed_path')
    reason = dict(zip(strata[2:], GRAPH_REASONS[2:]))
    out = []
    for task in (None, *range(1, 6)):
        task_keys = [k for k in keys if task is None or k[0] == task]
        for stratum in strata:
            if stratum == 'all':
                selected = task_keys
            elif stratum == 'initial_directed_path':
                selected = [k for k in task_keys if graph[k]['initial_graph_reachable']]
            else:
                selected = [k for k in task_keys if graph[k]['initial_graph_reason'] == reason[stratum]]
            a, b = (np.array([arm[k]['native_success'] for k in selected], dtype=bool) for arm in (graph, native))
            stats = pair_rates(a, b, names=SCORE_NAMES) if a.size else dict(
                episodes=0, exact_g4_successes=0, native_successes=0, exact_g4_percent=None, native_percent=None,
                delta_pp=None, rescued=0, harmed=0, both_success=0, both_failure=0)
            out.append(dict(task=task, stratum=stratum, exact_g4_failures=a.size-int(a.sum()), **stats))
    return out


def findings(tables, count, preflight, failures, cfg):
    pairs = tables['paired']
    point = next(r for r in pairs if (r['body'], r['method']) == ('point', 'gcbc'))
    totals = Counter()
    for row in pairs:
        totals.update({k: row[k] for k in ('episodes', 'native_successes', 'exact_g4_successes', 'rescued', 'harmed')})
    pooled_effect = 100*(totals['rescued']-totals['harmed'])/totals['episodes']
    route = {r['stratum']: r for r in tables['point_gcbc_reachability'] if r['task'] is None}
    has_path = route['initial_directed_path']
    unreachable = [v for k, v in route.items() if k not in ('all', 'initial_directed_path')]

    def effect(row):
        return f"{row['delta_pp']:+.1f} {x100_interval([row['ci_lo_pp'], row['ci_hi_pp']])}"

    doc = ['# Giant-Stitch 冻结策略的精确 4 米图路标评估', '',
           f"**Point GCBC** 加图救回 **{point['rescued']}/{point['episodes']}** 题，损害 {point['harmed']} 题。"
           f"直达 {point['native_successes']}/{point['episodes']}，加图 {point['exact_g4_successes']}/{point['episodes']}，"
           f"配对差 {effect(point)} 个百分点（95% 区间）。初始有向可达 {has_path['episodes']}/{point['episodes']}，"
           f"其中 {has_path['exact_g4_failures']} 题加图后仍失败。其余 {sum(r['episodes'] for r in unreachable)} 题初始无法规划，"
           f"加图臂失败 {sum(r['exact_g4_failures'] for r in unreachable)} 题。",
           f"27 组模型的全部同题配对中，直达成功 {totals['native_successes']:,}/{totals['episodes']:,}，"
           f"加图成功 {totals['exact_g4_successes']:,}/{totals['episodes']:,}，描述性汇总差 {pooled_effect:+.1f} 个百分点，"
           f"救回 {totals['rescued']:,} 题，损害 {totals['harmed']:,} 题。",
           f"正式回合 {sum(count.values()):,} 个，新增 {count[False]:,} 个，复用 {count[True]:,} 个。"
           f"另做配对预检 {preflight['probe_episodes']} 个回合，新增训练更新为零。",
           '', '## 官方 Giant 配对结果', '',
           '| 身体 | 方法 | 直达成功 | 加图成功 | 加图 − 直达（百分点，95% 区间） | 救回 / 损害 | 初始图可达 | 回退步数 / 控制步数 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        n = r['episodes']
        doc.append(f"| {r['body'].capitalize()} | {r['method'].upper()} | {r['native_successes']}/{n} | "
                   f"{r['exact_g4_successes']}/{n} | {effect(r)} | {r['rescued']} / {r['harmed']} | "
                   f"{r['initial_reachable']}/{n} | {r['fallback_steps']:,}/{r['graph_control_steps']:,} ({r['fallback_pct']:.1f}%) |")
    doc.extend(['', '## Point GCBC 按任务', '',
                '| 官方任务 | 直达成功 | 加图成功 | 配对差（百分点，95% 区间） | 救回 / 损害 | 初始图可达 | 回退比例 | 停滞超时直达 / 加图 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for r in tables['by_task']:
        if (r['body'],r['method']) == ('point','gcbc'):
            n = r['episodes']
            doc.append(f"| {r['task']} | {r['native_successes']}/{n} | {r['exact_g4_successes']}/{n} | {effect(r)} | "
                       f"{r['rescued']} / {r['harmed']} | {r['initial_reachable']}/{n} | {r['fallback_pct']:.1f}% | "
                       f"{r['native_stagnated_timeouts']} / {r['exact_g4_stagnated_timeouts']} |")
    doc.extend(['', '五项官方任务各 20 个回合（660–679）。Point 成功半径 1 米，Ant 和 Humanoid 为 0.5 米。'
                'Point、Ant 和 Humanoid 的时限依次为 1,000、1,000 和 4,000 步。按原最终目标用物理 XY 复算首次命中。',
                f"在每个官方任务内将两臂共同抽样 {cfg['bootstrap_replicates']:,} 次，取配对差的 2.5% 和 97.5% 分位。"
                '区间以这五项任务及登记的 seed 0 权重为条件。',
                '回退按起点无法附着、目标无法附着、无有向路的优先顺序计数。正常向最终目标执行的步数单列。'
                '路标跨度按全部中间路标步加权，路标切换只计连续两步的中间路标节点变化。'
                '停滞指超时且最后 10 秒内距该窗口起始位置的最大物理位移不超过 0.5 米。'
                '可达、回退和切换是轨迹诊断，无法单独确定控制失败的原因。',
                f"进程账本记录 {len(failures)} 次失败或中断尝试。", '',
                '[27 组配对主表](analysis/paired.csv) · [逐任务配对与图诊断](analysis/by_task.csv) · '
                '[Point GCBC 初始可达性分层](analysis/point_gcbc_reachability.csv) · [逐题复算账本](analysis/episode_replay.csv) · '
                '[模型与原始逐题轨迹](analysis/result_sources.csv) · [独立复核](analysis/independent_replay.json) · '
                '[失败与重试](analysis/failed_attempts.json) · [前序运行登记](parents.json) · '
                '[正式回合分配](allocation.json) · [配对预检](preflight.json)'])
    return doc


def exact_g4_report(root, cfg):
    if cfg['seeds'] == [0, 1, 2]:
        return three_seed_report(root, cfg)
    parent = Path(cfg['stitch_root']).resolve()
    provenance = read(root/'parents.json')
    if parent != Path(provenance['stitch_root']).resolve() or any(
            sha(path) != expected for path, expected in provenance['inputs'].items()):
        raise ValueError('Read-only parent sources differ from registration')
    preflight, graph_hashes = verify_registration(root, parent, cfg)
    records, jobs, count = load_study(root, parent, cfg)
    tables = {name: [] for name in ('paired', 'by_task', 'point_gcbc_reachability', 'episode_replay')}
    sources = []
    references = {}
    for body in BODIES:
        for method in cfg['methods']:
            record = records[body, method]
            model_jobs = [jobs[record['id'], condition] for condition in CONDITIONS]
            evaluations, replay, episodes, model_sources = readback_exact_pair(
                parent, record, model_jobs, graph_hashes[body], cfg['lookahead_m'], references)
            native, _ = evaluations
            tables['episode_replay'].extend(episodes)
            sources.extend(model_sources)
            for task, indices, draws in task_bootstrap(native, cfg):
                paired = pair_row(evaluations, replay, indices, draws)
                if task is None:
                    tables['paired'].append(dict(**paired, native_reused=model_jobs[0]['reused']))
                else:
                    tables['by_task'].append(dict(task=task, **paired))
            if (body, method) == ('point', 'gcbc'):
                tables['point_gcbc_reachability'] = point_gcbc_rows(replay, native.keys)
    if len(tables['episode_replay']) != 5400 or len(tables['paired']) != 27 or len(tables['by_task']) != 135:
        raise ValueError('Independent audit found an incomplete result matrix')
    failures = extension_failed_attempts(root)
    totals = {name: sum(row[name] for row in tables['paired']) for name in
              ('native_successes','exact_g4_successes','rescued','harmed','fallback_steps','graph_control_steps')}
    summary = dict(episodes=sum(count.values()), new_episodes=count[False], reused_episodes=count[True],
                   preflight_episodes=preflight['probe_episodes'], training_updates=0, models=27, seeds=[0], pair_rows=27,
                   task_rows=135, failed_or_interrupted_attempts=len(failures), totals=totals,
                   point_gcbc=next(r for r in tables['paired'] if (r['body'],r['method']) == ('point','gcbc')))
    finish(root, findings(tables, count, preflight, failures, cfg), tables, [], summary, sources=sources)
    dest = root/'analysis'
    write(dest/'failed_attempts.json', dict(at=stamp(), attempts=failures))
    checked = [f'{table}.csv' for table in tables] + ['result_sources.csv', 'summary.json', 'failed_attempts.json']
    write(dest/'independent_replay.json', dict(
        at=stamp(), status='passed', episodes=sum(count.values()), trajectories=len(sources), graph_traces=27,
        checkpoint_hashes_checked=27, pair_rows=27, task_rows=135, seeds=[0],
        coordinate_recompute='float64 squared physical XY distances against original final goal, actions 1 through cap',
        graph_diagnostic_recompute='per-array attachment indicators, modes, waypoint spans and switch counts',
        comparison_recompute='independent raw-hit flags, contingency counts, and sorted bootstrap percentiles',
        bootstrap_seed=cfg['bootstrap_seed'], bootstrap_replicates=cfg['bootstrap_replicates'],
        allocation_sha256=sha(root/'allocation.json'), preflight_sha256=sha(root/'preflight.json'),
        bank_sha256=preflight['bank_sha256'], graph_manifest_sha256=graph_hashes,
        output_sha256={name: sha(dest/name) for name in checked} | {'FINDINGS.md': sha(root/'FINDINGS.md')},
        report_source_sha256=sha(Path(__file__))))
    return summary


def registered_matrix(root, cfg, exact_parent, preflight):
    slots = read(root/'slots.json')['slots']
    slot_keys = [(body, method, seed) for body in BODIES for method in cfg['methods'] for seed in cfg['seeds']]
    by_slot = {(slot['body'], slot['method'], slot['seed']): slot for slot in slots}
    if len(slots) != 81 or set(by_slot) != set(slot_keys):
        raise ValueError('Slot ledger must list all 81 three-seed Giant-Stitch checkpoints')
    for (body, method, seed), slot in by_slot.items():
        if (slot['model_id'] != f'{method}__{body}maze-giant-stitch-v0__s{seed}' or
                slot['status'] not in ('verified', 'missing', 'rejected') or
                (slot['status'] != 'verified' and not slot['reason'])):
            raise ValueError(f'Invalid checkpoint slot: {slot}')
    selected = inventory(root)
    records = {record['id']: record for record in selected}
    verified = {slot['model_id'] for slot in slots if slot['status'] == 'verified'}
    if len(selected) != len(verified) or records.keys() != verified or not records:
        raise ValueError('Inventory and verified checkpoint slots disagree')
    for body, method, seed in slot_keys:
        ident = by_slot[body, method, seed]['model_id']
        if ident in records:
            record = records[ident]
            if (record['env'], record['method'], record['seed'], record['updates'], record['status']) != (
                    f'{body}maze-giant-stitch-v0', method, seed, 1_000_000, 'completed'):
                raise ValueError(f'Wrong registered training identity for {ident}')
    allocation = read(root/'allocation.json')
    jobs = {(job['model_id'], job['condition']): job for job in allocation['jobs']}
    if len(allocation['jobs']) != 2*len(records) or jobs.keys() != {
            (ident, condition) for ident in records for condition in CONDITIONS}:
        raise ValueError('Formal allocation differs from verified model/arm pairs')
    count = Counter()
    for (ident, condition), job in jobs.items():
        source = Path(job['source_root']).resolve()
        if (job['episodes'] != len(OFFICIAL_KEYS) or job['bank'] != 'official' or
                (job['reused'] == (source == root)) or
                (job['reused'] and condition == 'EXACT_G4' and source != exact_parent)):
            raise ValueError(f'Wrong evaluation root or denominator allocated for {ident}/{condition}')
        arm = 'exact_g4' if condition == 'EXACT_G4' else 'official'
        if job['reused'] and sha(source/'evaluations'/ident/arm/'result.json') != job['result_sha256']:
            raise ValueError(f'Reused {condition} result changed for {ident}')
        count[job['reused']] += job['episodes']
    if (count[False], count[True]) != (allocation['new_episodes'], allocation['reused_episodes']):
        raise ValueError('Registered formal episode counts differ from evaluation jobs')
    current = checked_probe_results(root, records, preflight)
    probed = {ident for ident, _ in current}
    if (len(current) != preflight['probe_episodes'] or len(probed) != preflight['pairs'] or
            current.keys() != {(ident, condition) for ident in probed for condition in CONDITIONS} or
            any(ident not in probed for (ident, _), job in jobs.items() if not job['reused'])):
        raise ValueError('Paired preflight did not cover newly allocated formal evaluations')
    historical = checked_probe_results(exact_parent, records, read(exact_parent/'preflight.json'), only_if_unprobed=probed)
    return [by_slot[key] for key in slot_keys], records, jobs, count, current, historical


def checked_probe_results(root, records, preflight, *, only_if_unprobed=None):
    rows = {}
    for probe in preflight.get('probe_results', []):
        ident, condition = probe['model_id'], probe['condition']
        if only_if_unprobed is not None and (ident in only_if_unprobed or ident not in records):
            continue
        if ident not in records or condition not in CONDITIONS or (ident, condition) in rows:
            raise ValueError(f'Unknown or duplicate preflight probe: {ident}/{condition}')
        path = root/probe['result']
        result = read(path)
        if (sha(path) != probe['result_sha256'] or result['model_id'] != ident or
                result['condition'] != condition or result['checkpoint_step'] != 1_000_000 or
                result['checkpoint_sha256'] != records[ident]['checkpoint_sha256']):
            raise ValueError(f'Preflight identity differs from model slot at {path}')
        rows[ident, condition] = {**probe, 'result': str(path)}
    return rows


def seed_aggregate(body, method, task, seed_rows, slot_metrics, draws):
    seed_rows = {row['seed']: row for row in seed_rows}
    counts = ('episodes', 'native_successes', 'exact_g4_successes', 'native_percent', 'exact_g4_percent',
              'delta_pp', 'ci_lo_pp', 'ci_hi_pp', 'rescued', 'harmed')
    row = dict(body=body, method=method, task=task, verified_seeds=list(seed_rows),
               seeds_available=len(seed_rows), complete_three_seeds=len(seed_rows) == 3)
    for seed, slot in slot_metrics.items():
        row[f'seed_{seed}_status'] = slot['status']
        for field in counts:
            row[f'seed_{seed}_{field}'] = seed_rows.get(seed, {}).get(field)
    for field in ('native_percent', 'exact_g4_percent', 'delta_pp'):
        values = [r[field] for r in seed_rows.values()]
        row[f'{field}_mean'] = float(np.mean(values)) if values else None
        row[f'{field}_min'] = min(values) if values else None
        row[f'{field}_max'] = max(values) if values else None
    row.update(ci_lo_pp=None, ci_hi_pp=None, episodes=0, native_successes=None, exact_g4_successes=None,
               rescued=None, harmed=None)
    if seed_rows:
        left, right = (np.stack(values) for values in zip(*(slot_metrics[seed]['raw_flags'] for seed in seed_rows)))
        stats = pair_rates(left, right, names=SCORE_NAMES)
        intervals, _ = pair_intervals(left, right, draws, names=SCORE_NAMES)
        shared_draws = np.concatenate([draws + rank*left.shape[1] for rank in range(len(left))], axis=1)
        audit_pair_table({**stats, **intervals}, left.ravel(), right.ravel(), shared_draws, names=SCORE_NAMES)
        if not np.isclose(stats['delta_pp'], row['delta_pp_mean'], atol=1e-12):
            raise ValueError(f'Equal seed weights disagree with raw count at {body}/{method}/{task}')
        row.update({name: stats[name] for name in ('episodes', 'native_successes', 'exact_g4_successes', 'rescued', 'harmed')})
        row.update({name: intervals[name] for name in ('ci_lo_pp', 'ci_hi_pp')})
    return row


def gciql_interface(slot, condition, source, evaluation, probe, probe_status, episodes):
    row = {key: slot[key] for key in ('body', 'method', 'seed', 'model_id', 'status', 'reason')}
    row.update(condition=condition, result=source.get('result'), result_sha256=source.get('result_sha256'),
               checkpoint=source.get('checkpoint'), checkpoint_steps=source.get('checkpoint_step'),
               checkpoint_sha256=source.get('checkpoint_sha256'), flags_sha256=source.get('flags_sha256'),
               source_signature=source.get('source_signature'), graph_manifest_sha256=source.get('graph_manifest_sha256'),
               reused=source.get('reused'), state_dimension=None, policy_goal_dimension=None, action_dimension=None,
               action_temperature=None, policy_interface=None, final_goal_verified_episodes=None,
               first_waypoint_episodes=None, first_original_goal_command_episodes=None,
               preflight_status=probe_status, preflight_receipt=probe.get('result'),
               preflight_receipt_sha256=probe.get('result_sha256'), preflight_task=probe.get('task'),
               preflight_episode=probe.get('episode'), preflight_final_goal=probe.get('original_goal'),
               preflight_physical_success_target=probe.get('physical_goal'), preflight_first_command=probe.get('command_goal'),
               preflight_command_reason=probe.get('command_reason'), preflight_first_action=probe.get('first_action'),
               preflight_initial_graph_reachable=probe.get('first_graph_reachable'),
               preflight_first_final_goal_hit=probe.get('first_final_goal_hit'))
    if evaluation:
        first = evaluation.rows[0]
        row.update(state_dimension=len(first['initial_state']), policy_goal_dimension=len(first['goal']),
                   action_dimension=len(first['first_action']), action_temperature=evaluation.summary['temperature'],
                   policy_interface=evaluation.summary['policy_interface'], final_goal_verified_episodes=len(episodes),
                   first_waypoint_episodes=sum(episode['first_command_reason'] == 'waypoint' for episode in episodes),
                   first_original_goal_command_episodes=sum(episode['first_command'] == episode['original_final_goal']
                                                            for episode in episodes))
    return row


def three_seed_findings(tables, summary, cfg):
    doc = ['# Giant-Stitch 精确 4 米图路标三 seed 复测', '',
           f"81 个预定权重槽位中，{summary['models']} 个通过核验并完成配对。"
           f"正式回合 {summary['episodes']:,} 个，新增 {summary['new_episodes']:,} 个，"
           f"复用 {summary['reused_episodes']:,} 个。另做 {summary['preflight_episodes']} 个预检回合，训练更新为零。"]
    for seed in cfg['seeds']:
        stats = summary['by_seed'][seed]
        if stats['models']:
            doc.append(f"Seed {seed} 完成 {stats['models']}/27 组。直达 {stats['native_successes']:,}/{stats['pairs']:,}，"
                       f"加图 {stats['exact_g4_successes']:,}/{stats['pairs']:,}，"
                       f"已核验权重的描述性差值 {stats['delta_pp']:+.1f} 个百分点，"
                       f"救回 {stats['rescued']:,} 题，损害 {stats['harmed']:,} 题。")
        else:
            doc.append(f'Seed {seed} 的 27 个槽位均未取得可核验成绩。')
    groups = tables['seed_summary']
    complete = [r for r in groups if r['complete_three_seeds']]
    positive = sum(r['delta_pp_min'] > 0 for r in complete)
    if complete:
        doc.append(f'{len(complete)}/27 个身体与方法组合具备三个 seed 的结果，其中 {positive} 个组合在三个 seed 上均为正收益。')
    if summary['models'] < 81:
        doc.append(f"尚有 {81-summary['models']} 个权重槽位缺项或未通过核验，完整矩阵的跨 seed 结论待补齐。"
                   '表中的均值、范围和区间条件于各组已核验的权重。')
    doc.extend(['', '## 三个训练 seed 的官方 Giant 配对', '',
                '| 身体 | 方法 | Seed 0 | Seed 1 | Seed 2 | 已核验 seed 等权差（95% 区间） | 差值最小至最大 |',
                '|---|---|---|---|---|---:|---:|'])

    def display_seed(row, seed):
        n = row[f'seed_{seed}_episodes']
        if n is None:
            return '缺权重' if row[f'seed_{seed}_status'] == 'missing' else '身份未核验'
        native = row[f'seed_{seed}_native_successes']
        exact = row[f'seed_{seed}_exact_g4_successes']
        return f"{native}/{n} → {exact}/{n}（{row[f'seed_{seed}_delta_pp']:+.1f}）"

    for row in groups:
        seed_text = ' | '.join(display_seed(row, seed) for seed in cfg['seeds'])
        mean = (f"{row['delta_pp_mean']:+.1f} {x100_interval([row['ci_lo_pp'], row['ci_hi_pp']])}"
                if row['seeds_available'] else '—')
        span = (f"[{row['delta_pp_min']:+.1f}, {row['delta_pp_max']:+.1f}]"
                if row['seeds_available'] > 1 else '—')
        doc.append(f"| {row['body'].capitalize()} | {row['method'].upper()} | {seed_text} | {mean} | {span} |")
    doc.extend(['', '每个 seed 单元格依次为直达成功数、加图成功数及同题配对差。配对差、范围及区间的单位均为百分点。'
                '每个任务内抽取 20 个题目索引，共重采样 10,000 次。每次抽样的索引在参与汇总的 seed 和两臂共享。'
                '95% 区间反映这批题目上的抽样波动，跨 seed 波动由逐 seed 结果与最小至最大范围反映。',
                '', '## GCIQL 的目标接口与失败轨迹', ''])

    gciql = [r for r in tables['paired'] if r['method'] == 'gciql' and r['status'] == 'verified']
    if gciql:
        doc.append('逐题复算核对了完整策略输入的维数及权重指纹。直达首步接收原最终目标，加图首步按图决策接收完整路标观测或原目标。'
                   '有路标时，其完整向量与冻结图的代表帧逐元素一致。两臂首次命中均从物理 XY 相对原终点独立计算。'
                   '每臂实际加载的百万步权重、策略源码、输入维数和预检动作均可查表。')
    for row in gciql:
        body, seed = row['body'], row['seed']
        doc.append(f"{body.capitalize()} seed {seed} 直达 {row['native_successes']}/{row['episodes']}，"
                   f"加图 {row['exact_g4_successes']}/{row['episodes']}。"
                   f"初始无路或无法附着 {row['initial_unreachable']} 题，其中失败 {row['initial_unreachable_failed']} 题。"
                   f"初始有路仍失败 {row['initial_reachable_failed']} 题，其中 {row['initially_reachable_failed_without_later_fallback']} 题"
                   f"此后从未回退。加图停滞超时 {row['exact_g4_stagnated_timeouts']} 题。")
    if len(gciql) < 9:
        doc.append('GCIQL 缺少部分训练 seed 的权重，现有日志可定位逐任务失败及其图状态，跨训练 seed 的集中程度待复测。')
    doc.extend(['', '| 身体 | Seed | 任务 | 直达成功 | 加图成功 | 配对差（95% 区间） | 初始无路 | 有路仍失败 | 后续回退题数 | 停滞超时 | 路标切换 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for row in tables['gciql_by_task']:
        if row['status'] == 'verified':
            doc.append(f"| {row['body'].capitalize()} | {row['seed']} | {row['task']} | "
                       f"{row['native_successes']}/{row['episodes']} | {row['exact_g4_successes']}/{row['episodes']} | "
                       f"{row['delta_pp']:+.1f} {x100_interval([row['ci_lo_pp'], row['ci_hi_pp']])} | "
                       f"{row['initial_unreachable']} | {row['initial_reachable_failed']} | {row['later_fallback_episodes']} | "
                       f"{row['exact_g4_stagnated_timeouts']} | {row['waypoint_switches']} |")
    doc.extend(['', '初始无路包括起点无法附着、目标无法附着及缺少有向路线，原始分项保留在逐任务表。'
                '后续回退从第二个控制步计数，正常向原终点执行单列。停滞指超时且最后 10 秒以内的最大位移不超过 0.5 米。'
                '这些轨迹分组描述失败发生时的情况。',
                '', f"失败或中断尝试共 {summary['failed_or_interrupted_attempts']} 次。", '',
                '[81 槽位清单](slots.json) · [逐 seed 配对](analysis/paired.csv) · [跨 seed 汇总](analysis/seed_summary.csv) · '
                '[逐任务配对](analysis/by_task.csv) · [按任务跨 seed 汇总](analysis/by_task_summary.csv) · '
                '[GCIQL 接口](analysis/gciql_interfaces.csv) · [GCIQL 逐任务](analysis/gciql_by_task.csv) · '
                '[逐题复算账本](analysis/episode_replay.csv) · [模型与轨迹来源](analysis/result_sources.csv) · '
                '[配对预检](preflight.json) · [独立复算](analysis/independent_replay.json) · '
                '[失败和恢复](analysis/failed_attempts.json)'])
    return doc


def three_seed_report(root, cfg):
    root = Path(root).resolve()
    parent = Path(cfg['stitch_root']).resolve()
    exact_parent = Path(cfg['exact_parent']).resolve()
    provenance = read(root/'parents.json')
    protocol = read(root/'protocol.json')
    registered_files = ('config', 'plan', 'inventory', 'allocation', 'parents', 'slots')
    for name in registered_files:
        path = root/f"{name}.{'md' if name == 'plan' else 'json'}"
        if name == 'slots' and 'slots_sha256' not in protocol:
            continue
        if sha(path) != protocol[f'{name}_sha256']:
            raise ValueError(f'File differs from frozen campaign protocol: {path}')
    if (parent != Path(provenance['stitch_root']).resolve() or
            exact_parent != Path(provenance['exact_parent']).resolve() or any(
                sha(path) != expected for path, expected in provenance['inputs'].items())):
        raise ValueError('Read-only parent sources differ from registration')
    preflight, graph_hashes = verify_registration(root, parent, cfg)
    historical_preflight = read(exact_parent/'preflight.json')
    if (not historical_preflight['passed'] or historical_preflight['bank_sha256'] != preflight['bank_sha256'] or
            historical_preflight['graph_manifest_sha256'] != graph_hashes or any(
                sha(exact_parent/'inputs'/body/'summary.json') != expected for body, expected in graph_hashes.items())):
        raise ValueError('Frozen official cohort or route graphs differ from the seed 0 campaign')
    slots, records, jobs, count, current, historical = registered_matrix(root, cfg, exact_parent, preflight)
    representatives = {body: np.load(root/'inputs'/body/'data_graph/representatives.npy', mmap_mode='r') for body in BODIES}
    references, statistics, raw_flags = {}, {}, {}
    sources, ledger, interfaces = [], [], []
    for slot in slots:
        ident, body = slot['model_id'], slot['body']
        model_sources, evaluations, episodes = [{}, {}], [None, None], []
        if slot['status'] == 'verified':
            record = records[ident]
            model_jobs = [jobs[ident, condition] for condition in CONDITIONS]
            evaluations, replay, episodes, model_sources = readback_exact_pair(
                parent, record, model_jobs, graph_hashes[body], cfg['lookahead_m'], references,
                representatives=representatives[body])
            native, _ = evaluations
            for task, indices, draws in task_bootstrap(native, cfg):
                statistics[ident, task] = pair_row(evaluations, replay, indices, draws, extra_diagnostics=True)
                raw_flags[ident, task] = tuple(np.array([arm[native.keys[i]]['native_success'] for i in indices], dtype=bool)
                                               for arm in reversed(replay))
            sources.extend(model_sources)
            ledger.extend(episodes)
        if slot['method'] == 'gciql':
            for condition, source, ev in zip(CONDITIONS, model_sources, evaluations):
                probe = current.get((ident, condition)) or historical.get((ident, condition), {})
                probe_status = ('current_verified' if (ident, condition) in current else
                                'historical_verified' if probe else None)
                interfaces.append(gciql_interface(slot, condition, source, ev, probe, probe_status,
                    [episode for episode in episodes if episode['condition'] == condition]))
    if len(ledger) != sum(count.values()) or len(sources) != len(jobs) or len(statistics) != 6*len(records):
        raise ValueError('Independent trace audit did not recover every allocated model/arm pair')

    fields = tuple(next(iter(statistics.values())))
    paired, by_task = [], []
    grouped = defaultdict(dict)
    for slot in slots:
        body, method, seed, ident, status = (slot[k] for k in ('body', 'method', 'seed', 'model_id', 'status'))
        grouped[body, method][seed] = slot
        identity = dict(body=body, method=method, seed=seed, model_id=ident, status=status, reason=slot['reason'])
        for task in (None, *range(1, 6)):
            assessed = statistics.get((ident, task), {})
            row = {**identity, 'task': task, **{field: assessed.get(field) for field in fields if field not in identity}}
            row.update(native_reused=jobs[ident, 'NATIVE']['reused'] if assessed else None,
                       exact_g4_reused=jobs[ident, 'EXACT_G4']['reused'] if assessed else None)
            (paired if task is None else by_task).append(row)
    aggregates, by_task_aggregates = [], []
    # All official cohorts have identical task/episode identities and ordering.
    for task, _, draws in task_bootstrap(next(iter(references.values())), cfg):
        for (body, method), group in grouped.items():
            eligible = [statistics[slot['model_id'], task] for slot in group.values() if slot['status'] == 'verified']
            per_seed = {seed: dict(status=slot['status'], raw_flags=raw_flags.get((slot['model_id'], task)))
                        for seed, slot in group.items()}
            row = seed_aggregate(body, method, task, eligible, per_seed, draws)
            (aggregates if task is None else by_task_aggregates).append(row)
    tables = dict(paired=paired, by_task=by_task, seed_summary=aggregates, by_task_summary=by_task_aggregates,
                  gciql_by_task=[row for row in by_task if row['method'] == 'gciql'],
                  gciql_interfaces=interfaces, episode_replay=ledger)
    failures = extension_failed_attempts(root)
    by_seed = {}
    for seed in cfg['seeds']:
        eligible = [row for row in paired if row['seed'] == seed and row['status'] == 'verified']
        totals = {key: sum(row[key] for row in eligible) for key in ('native_successes','exact_g4_successes','rescued','harmed')}
        n = sum(row['episodes'] for row in eligible)
        by_seed[seed] = dict(models=len(eligible), pairs=n, **totals,
                             delta_pp=100*(totals['rescued']-totals['harmed'])/n if n else None)
    shortfalls = [{key: slot[key] for key in ('body', 'method', 'seed', 'model_id', 'status', 'reason')}
                  for slot in slots if slot['status'] != 'verified']
    summary = dict(episodes=sum(count.values()), new_episodes=count[False], reused_episodes=count[True],
                   preflight_episodes=preflight['probe_episodes'], training_updates=0, models=len(records),
                   seeds=cfg['seeds'], expected_slots=len(slots), pair_rows=len(paired), verified_pair_rows=len(records),
                   task_rows=len(by_task), failures_or_interruptions=len(failures),
                   failed_or_interrupted_attempts=len(failures), by_seed=by_seed, missing_or_rejected_slots=shortfalls,
                   complete_matrix=not shortfalls)
    finish(root, three_seed_findings(tables, summary, cfg), tables, [], summary, sources=sources)
    dest = root/'analysis'
    write(dest/'failed_attempts.json', dict(at=stamp(), attempts=failures))
    checked = [f'{table}.csv' for table in tables] + ['result_sources.csv', 'summary.json', 'failed_attempts.json']
    write(dest/'independent_replay.json', dict(
        at=stamp(), status='passed', complete_matrix=summary['complete_matrix'], episodes=summary['episodes'],
        new_episodes=count[False], reused_episodes=count[True], trajectories=len(sources), graph_traces=len(records),
        checkpoint_hashes_checked=len(records), pair_rows=len(paired), verified_pair_rows=len(records), task_rows=len(by_task),
        verified_task_rows=5*len(records), expected_slots=len(slots), seeds=cfg['seeds'],
        coordinate_recompute='float64 squared physical XY distances against original final goal, actions 1 through cap',
        graph_diagnostic_recompute='per-action modes, attachment, spans and switches, full first waypoint from graph node',
        comparison_recompute='raw-hit flags, contingency counts, and independent sorted bootstrap percentiles',
        bootstrap_unit='official episode within task, drawn jointly across all available fixed seeds and both arms',
        bootstrap_seed=cfg['bootstrap_seed'], bootstrap_replicates=cfg['bootstrap_replicates'],
        allocation_sha256=sha(root/'allocation.json'), preflight_sha256=sha(root/'preflight.json'),
        slots_sha256=sha(root/'slots.json'), bank_sha256=preflight['bank_sha256'], graph_manifest_sha256=graph_hashes,
        output_sha256={name: sha(dest/name) for name in checked} | {'FINDINGS.md': sha(root/'FINDINGS.md')},
        report_source_sha256=sha(Path(__file__))))
    return summary
