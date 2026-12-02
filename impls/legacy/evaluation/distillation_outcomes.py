"""Recompute paired official and snapshot outcomes from saved source ledgers."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from impls.legacy.evaluation.distillation_branches import BRANCHES
from impls.legacy.evaluation.distillation_rollouts import weights
from impls.legacy.evaluation.point_ant_report import paired, score, write_csv
from impls.runtime.artifacts import read, sha


def seed_task_groups(seeds):
    yield 'all',slice(None),slice(None)
    for seed in seeds:
        yield f'seed {seed}',slice(seed,seed+1),slice(None)
    for t in range(5):
        yield f'task {t+1}',slice(None),slice(t,t+1)
    for seed in seeds:
        for t in range(5):
            yield f'seed {seed} task {t+1}',slice(seed,seed+1),slice(t,t+1)


def official(root,cfg):
    folder = root/'analysis/B'
    arms = cfg['conditions']
    seeds = cfg['seeds']
    schedule = read(root/'episode_allocation.json')['ant']
    inventory = {r['seed']:r for r in read(root/'inventory.json')['selected']}
    pairs = [('L','D'),('F','L'),('N','B')]
    success = {a:np.zeros((3,5,20),bool) for a in arms}
    progress = {a:np.full((3,5,20),np.nan) for a in arms}
    first = {a:np.empty((3,5,20,8)) for a in arms}
    episode_rows,rollout_ids,frame_results,training = [],[],[],[]
    for seed in seeds:
        path = root/'cohorts/ant'/f's{seed}.json'
        cohort = read(path)
        allocation = schedule[str(seed)]
        if len(cohort)!=100 or [x['task'] for x in allocation]!=np.repeat(range(1,6),20).tolist():
            raise ValueError('Unexpected cohort size or composition')
        if len({(r['task'],r['episode']) for r in allocation})!=100:
            raise ValueError('Duplicate episode in the allocation')
        frame_meta = read(folder/f's{seed}'/'frames.json')
        copied_teacher = inventory[seed]
        for arm in arms:
            entry = root/'evaluations/ant/coghp'/f's{seed}'/arm/'result.json'
            result = read(entry)
            records_path,trace = root/result['records'],Path(result['trajectory'])
            if (sha(records_path),sha(trace),sha(path))!=(result['records_sha256'],result['trajectory_sha256'],result['cohort_sha256']):
                raise ValueError(f'Changed official result: {entry}')
            if result['reused'] is not None:
                raise ValueError('Official mechanism test requires all-new rollouts')
            if arm in ('F','N'):
                cp = Path(copied_teacher['checkpoint'])
                step,digest = 1000000,copied_teacher['checkpoint_sha256']
            else:
                cp,digest,_ = weights(root,cfg,seed,arm)
                step = 300000
            if (result['loaded_checkpoint_step'],result['loaded_checkpoint_sha256'],sha(cp))!=(step,digest,digest):
                raise ValueError(f'Mismatch in loaded checkpoint for {seed} {arm}')
            if not cp.samefile(result['loaded_checkpoint_path']):
                raise ValueError('Weight file path differs from evaluation')
            rows = read(records_path)
            if len(rows)!=100 or result['episodes']!=100 or result['successes']!=sum(r['success'] for r in rows):
                raise ValueError('Invalid success count or denominator')
            with np.load(trace) as z:
                actions = z['actions']
                action_offsets = z['action_offsets']
            if not np.array_equal(np.diff(action_offsets),[r['steps'] for r in rows]):
                raise ValueError('Trace action offsets differ from episode records')
            actual_first = actions[action_offsets[:-1]]
            if not np.array_equal(actual_first,[r['first_action'] for r in rows]):
                raise ValueError('First action differs from official trajectory')
            if arm in ('L','B'):
                student_summary = read(cp.parent/'summary.json')
                desc = read(cp.parent/'training_config.json')
                labels = Path(desc['action_label_path'])
                label_hash = sha(labels)
                if (student_summary['new_updates']!=300000 or label_hash!=desc['action_label_sha256']
                    or label_hash!=student_summary['action_label_sha256']
                    or desc['input_goal_field']!=('landmarks' if arm=='L' else 'goals')):
                    raise ValueError('Training ledger does not agree with registered condition')
                if arm=='L':
                    expected_label = Path(cfg['parent_root'])/'ant/labels'/f'coghp__s{seed}'/'actions.npy'
                    if not labels.samefile(expected_label):
                        raise ValueError('L did not read the frozen F action labels')
                else:
                    label_meta = read(labels.parent/'summary.json')
                    if (label_meta['goal_field'],label_meta['row_count'],label_meta['temperature'])!=('goals',520000,0.):
                        raise ValueError('Native label generation differs from registration')
                training.append(dict(seed=seed,condition=arm,updates=student_summary['new_updates'],
                    label_file=str(labels),label_sha256=label_hash,checkpoint=str(cp),checkpoint_sha256=digest,
                    init_sha256=student_summary['initial_parameter_sha256'],
                    batches_sha256=student_summary['common_query_indices_sha256'],
                    wall_seconds=student_summary['training_wall_seconds'],**student_summary['metrics']))
            fpath = folder/f's{seed}'/f'{arm}.npz'
            if sha(fpath)!=frame_meta[arm]['sha256']:
                raise ValueError('Saved same-frame actions changed')
            with np.load(fpath) as z:
                offsets,tasks,episodes = [z[k] for k in ('offsets','tasks','episodes')]
                for a,b in (('L','F'),('D','F'),('B','N')):
                    l2 = np.linalg.norm(z[a]-z[b],axis=1)
                    per_episode = np.add.reduceat(l2,offsets[:-1])/np.diff(offsets)
                    frame_results.append(dict(gathered_from=arm,seed=seed,pair=f'{a}-{b}',episodes=len(tasks),
                        frames=len(l2),mean_l2=float(np.mean(per_episode)),row_p90=float(np.quantile(l2,.90))))
                if not np.array_equal(z[arm][offsets[:-1]],actual_first):
                    raise ValueError('Recomputed same-frame first actions differ from formal first actions')
            if len(tasks)!=len(rows) or not np.array_equal(tasks,[r['task'] for r in rows]) or not np.array_equal(episodes,[r['episode'] for r in rows]):
                raise ValueError('Same-frame and episode identities differ')
            success[arm][seed] = np.asarray([r['success'] for r in rows]).reshape(5,20)
            progress[arm][seed] = np.asarray([r['maze_progress_cells'] for r in rows],dtype=float).reshape(5,20)
            first[arm][seed] = actual_first.reshape(5,20,8)
            for rec,physical,allocated in zip(rows,cohort,allocation,strict=True):
                if (any(rec[k]!=allocated[k] or physical[k]!=allocated[k] for k in ('task','episode','env_seed','actor_seed'))
                    or rec['paired_physics_sha256']!=physical['integration_sha256'] or rec['goal']!=physical['goal']):
                    raise ValueError('Unpaired physical state, final goal or RNG')
                episode_rows.append(dict(seed=seed,arm=arm,**allocated,success=rec['success'],steps=rec['steps'],
                    progress_cells=rec['maze_progress_cells'],physics_sha256=rec['paired_physics_sha256'],
                    loaded_step=step,checkpoint_sha256=digest,source_result=str(entry.relative_to(root))))
            rollout_ids.append(dict(seed=seed,arm=arm,loaded_step=step,checkpoint=str(cp),weight_sha256=digest,
                                    records=result['records'],records_sha256=result['records_sha256'],
                                    trajectory=str(trace),trajectory_sha256=result['trajectory_sha256'],
                                    cohort_sha256=result['cohort_sha256'],frames_sha256=result['frame_sha256'],
                                    physical_steps=result['physical_steps'],wall_seconds=result['wall_seconds']))
    if len(episode_rows)!=1500 or sum(t['updates'] for t in training)!=1800000:
        raise ValueError('Planned formal rollouts or training updates incomplete')
    first_teacher = {a:('N' if a in ('N','B') else 'F') for a in arms}
    first_error = {a:np.linalg.norm(first[a]-first[b],axis=-1) for a,b in first_teacher.items()}
    case_position = {(s,r['task'],r['episode']):i%20
                     for s in seeds for i,r in enumerate(schedule[str(s)])}
    for row in episode_rows:
        s,a,t,e = [row[k] for k in ('seed','arm','task','episode')]
        i = case_position[s,t,e]
        row.update(first_action_l2_to=first_teacher[a],first_action_l2=float(first_error[a][s,t-1,i]))
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws = rng.integers(20,size=(3,5,cfg['bootstrap_replicates'],20),dtype=np.int32)
    counts,contrasts = [],[]
    for group,ss,tt in seed_task_groups(seeds):
        for arm in arms:
            p = progress[arm][ss,tt]
            counts.append(dict(group=group,arm=arm,**score(success[arm][ss,tt]),
                mean_progress_cells=float(np.nanmean(p)) if np.isfinite(p).any() else None,
                maze_progress_n=int(np.isfinite(p).sum()),first_action_l2_mean=float(first_error[arm][ss,tt].mean())))
        for a,b in pairs:
            result = paired(success[a][ss,tt],success[b][ss,tt],draws[ss,tt])
            low,high = result.pop('ci95_pp')
            contrasts.append(dict(group=group,left=a,right=b,pairs=success[a][ss,tt].size,**result,
                                  ci95_low_pp=float(low),ci95_high_pp=float(high)))
    for name,rows in [('episodes',episode_rows),('evaluation_sources',rollout_ids),('scores',counts),('contrasts',contrasts),
                      ('same_frame_actions',frame_results),('students',training)]:
        write_csv(folder/f'{name}.csv',rows)
    return dict(scores=counts,contrasts=contrasts,episodes=len(episode_rows),updates=sum(t['updates'] for t in training),
                frames=frame_results,training=training)


def snapshot_contrast(group,left,right,cfg):
    n = len(group)
    ids = defaultdict(list)
    for i,branches in enumerate(group):
        base = branches['teacher']
        ids[base['seed'],base['task']].append(i)
    a,b = zip(*[(items[left],items[right]) for items in group]) if group else ([],[])
    delta = np.array([int(x['success'])-int(y['success']) for x,y in zip(a,b)])
    progress = [x['progress_25_cells']-y['progress_25_cells'] for x,y in zip(a,b)
                if x['progress_25_cells'] is not None and y['progress_25_cells'] is not None]
    repeat = cfg['bootstrap_replicates']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    samples = np.zeros(repeat)
    if n:
        for rows in ids.values():
            sampled = rng.integers(len(rows),size=(repeat,len(rows)))
            samples += delta[np.array(rows)[sampled]].sum(axis=1)
        low,high = np.quantile(samples*100/n,[.025,.975])
    else:
        low,high = None,None
    return dict(left=left,right=right,pairs=n,left_success=sum(x['success'] for x in a),right_success=sum(y['success'] for y in b),
                rescued=int((delta>0).sum()),harmed=int((delta<0).sum()),delta_pp=float(delta.mean()*100) if n else None,
                ci95_low_pp=low,ci95_high_pp=high,progress_25_delta_cells=float(np.mean(progress)) if progress else None,
                progress_pairs=len(progress))


def snapshot_outcomes(root,cfg):
    folder = root/'analysis/C'
    selection = read(folder/'selection.json')
    snapshot_rows,records,sources = [],[],[]
    for seed in cfg['seeds']:
        path = folder/f's{seed}'
        summary = read(path/'summary.json')
        for filename,digest in summary['files'].items():
            if sha(path/filename)!=digest:
                raise ValueError(f'Changed snapshot diagnostic {path/filename}')
        snap = read(path/'snapshots.json')
        rows = read(path/'branches.json')
        snapshot_rows.extend(snap)
        records.extend({**r,'source_file':str((path/'branches.json').relative_to(root))} for r in rows)
        if len(rows)!=summary['branch_count']:
            raise ValueError('Branch count differs from summary')
        with np.load(path/'trajectories.npz') as z:
            if not np.array_equal(np.diff(z['action_offsets']),[r['branch_steps'] for r in rows]):
                raise ValueError('Branch trace counts differ')
            if len(rows) and not np.array_equal(z['actions'][z['action_offsets'][:-1]],[np.float32(r['first_action']) for r in rows]):
                raise ValueError('Branch first action differs from physical trace')
        sources.append(dict(seed=seed,teacher_sha256=summary['teacher_sha256'],student_sha256=summary['student_sha256'],
            snapshot_source=str((path/'snapshots.json').relative_to(root)),snapshots_sha256=summary['files']['snapshots.json'],
            trajectory=str((path/'trajectories.npz').relative_to(root)),trajectory_sha256=summary['files']['trajectories.npz'],
            ledger=str((path/'branches.json').relative_to(root)),ledger_sha256=summary['files']['branches.json']))
    if len(snapshot_rows)!=len(selection['slots']) or len(snapshot_rows)>60:
        raise ValueError('Snapshot ledger does not cover the registered slots')
    by_id = defaultdict(dict)
    for row in records:
        by_id[row['snapshot_id']][row['branch']] = row
    for s in snapshot_rows:
        arms = by_id.get(s['snapshot_id'],{})
        if s['status']=='verified':
            if set(arms)!=set(BRANCHES):
                raise ValueError('A replayable snapshot requires all three branches')
            if len({r['actor_key_after_prefix_sha256'] for r in arms.values()})!=1:
                raise ValueError('Branch random streams were not paired')
            for name,r in arms.items():
                if (s['integration_sha256']!=r['integration_sha256'] or s['remaining_budget']!=r['remaining_budget']
                    or not 0<r['branch_steps']<=s['remaining_budget']
                    or r['student_steps']!=min(BRANCHES[name],r['branch_steps'])
                    or (not r['success'] and not r['truncated'] and not r['terminated'])):
                    raise ValueError('Branch physics or time limit changed')
        elif arms:
            raise ValueError('An unreplayable snapshot has scored branches')
    if len(records)!=len(by_id)*3:
        raise ValueError('Unexpected duplicate or missing snapshot branch')
    selectors = {'all':lambda a:True,'source_F':lambda a:a['teacher']['source']=='F',
                 'source_D':lambda a:a['teacher']['source']=='D',
                 'old_teacher_success':lambda a:a['teacher']['teacher_original_success'],
                 'old_teacher_failure':lambda a:not a['teacher']['teacher_original_success'],
                 'teacher_continuation_success':lambda a:a['teacher']['success'],
                 'teacher_continuation_failure':lambda a:not a['teacher']['success']}
    selectors.update({f'seed {s}':lambda a,s=s:a['teacher']['seed']==s for s in cfg['seeds']})
    selectors.update({f'task {t}':lambda a,t=t:a['teacher']['task']==t for t in range(1,6)})
    for source in ('F','D'):
        for success in (True,False):
            suffix = 'success' if success else 'failure'
            selectors[f'source_{source}_old_teacher_{suffix}'] = (
                lambda a,s=source,v=success:a['teacher']['source']==s and a['teacher']['teacher_original_success']==v)
    scores,contrasts = [],[]
    for name,select in selectors.items():
        group = [arms for arms in by_id.values() if select(arms)]
        for arm in BRANCHES:
            rows = [a[arm] for a in group]
            advancement = [r['progress_25_cells'] for r in rows if r['progress_25_cells'] is not None]
            scores.append(dict(group=name,branch=arm,success=sum(r['success'] for r in rows),
                               denominator=len(rows),progress_25_cells=float(np.mean(advancement)) if advancement else None,
                               progress25_n=len(advancement)))
        for arm in ('student_1','student_10'):
            contrasts.append(dict(group=name,**snapshot_contrast(group,arm,'teacher',cfg)))
    details = []
    for r in snapshot_rows:
        details.append({k:r.get(k) for k in ('snapshot_id','seed','task','episode','source','requested_motion','motion',
                    'motion_fallback','status','reason','elapsed_steps','remaining_budget','teacher_original_success',
                    'integration_sha256','verified_prefix_and_next')})
    for name,rows in [('snapshot_ledger',details),('sources',sources),('scores',scores),('contrasts',contrasts)]:
        write_csv(folder/f'{name}.csv',rows)
    if records:
        write_csv(folder/'branch_ledger.csv',records)
    return dict(scores=scores,contrasts=contrasts,snapshots=details,branches=len(records),verified=len(by_id),
                teacher_suffix_matches=sum(r['same_original_teacher_suffix'] is True for r in records),
                teacher_suffix_checks=sum(r['same_original_teacher_suffix'] is not None for r in records))
