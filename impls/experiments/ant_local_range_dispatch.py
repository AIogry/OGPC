"""Screen the fixed bank and advance each reliability prefix in shell order."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from impls.evaluation.ant_local_range_statistics import decide_shell
from impls.experiments.point_ant_dispatch import Job, run_wave
from impls.utils.baseline_support import read, sha, stamp, write


def _specs(root, cfg, job):
    stage, model, *arguments = job.args
    conditions = cfg['start_conditions']
    if stage == 'preflight':
        spans = [(condition, shell, 0, cfg['preflight_cases_per_shell'])
                 for condition in conditions for shell in cfg['preflight_shells']]
        phase, directory = 'screen', root / 'preflight'
    elif stage == 'screen':
        spans = [(condition, shell, 0, cfg['screen_cases_per_shell'])
                 for condition in conditions for shell in range(len(cfg['distance_edges_m']) - 1)]
        phase, directory = stage, root / 'rollouts' / stage
    elif stage == 'confirm':
        condition, shell, look = arguments
        start, stop = (0, cfg['confirm_cases_per_shell']) if look == 'first' else (
            cfg['confirm_cases_per_shell'], cfg['borderline_total_cases'])
        chunk = cfg['confirm_shard_size']
        spans = [(condition, int(shell), i, min(i + chunk, stop)) for i in range(start, stop, chunk)]
        phase, directory = stage, root / 'rollouts' / stage
    else:
        raise ValueError(f'Unknown Ant range evaluation stage {stage}')
    return [(phase, condition, shell, start, stop, directory / model / condition /
             f'shell_{shell:02d}' / f'shard_{start:04d}_{stop:04d}')
            for condition, shell, start, stop in spans]


def _check_output(root, folder, *, preflight=False):
    summary = read(folder / 'summary.json')
    if (summary['protocol_sha256'] != sha(root / 'protocol.json') or summary['platform'] != 'cpu' or
        summary['evaluation_source_sha256'] != sha(root / 'evaluation_source.json') or
        summary['jax_platform'] != 'cpu' or summary['cuda_visible_devices'] not in (None, '') or
        summary['records_sha256'] != sha(folder / 'episodes.jsonl') or
        summary['trajectory_sha256'] != sha(folder / 'trajectories.npz')):
        raise ValueError(f'Output does not match the registered CPU trace: {folder}')
    if preflight and (not summary['passed'] or summary['preflight_sha256'] != sha(folder / 'preflight.json')):
        raise ValueError(f'Native preflight failed or changed: {folder}')
    return summary


def evaluate_job(root, cfg, job):
    from impls.evaluation.ant_local_range_rollouts import RangeEvaluator, run_shard

    stage, model, *_ = job.args
    models = {row['id']: row for row in read(root / 'weights.json')['selected']}
    record = None if model == 'zero' else models[model]
    specs = _specs(root, cfg, job)
    preflight = stage == 'preflight'
    if all(folder.joinpath('summary.json').is_file() for *_, folder in specs):
        for *_, folder in specs:
            _check_output(root, folder, preflight=preflight)
        return
    with RangeEvaluator(cfg, record, batch_size=cfg['batch_size']) as evaluator:
        for phase, condition, shell, start, stop, folder in specs:
            if not folder.joinpath('summary.json').is_file():
                folder.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=folder.parent) as tmp:
                    target = Path(tmp) / 'result'
                    run_shard(root, cfg, target, phase, shell, start, stop, condition, record,
                              preflight=preflight, batch_size=cfg['batch_size'], evaluator=evaluator)
                    _check_output(root, target, preflight=preflight)
                    target.rename(folder)
            else:
                _check_output(root, folder, preflight=preflight)


def _outputs(root, cfg, job):
    return [str(folder.relative_to(root)) for *_, folder in _specs(root, cfg, job)]


def _repair(root, cfg, job, attempt):
    completion = root / 'workers' / job.name / 'completed.json'
    preflight = job.args[0] == 'preflight'
    receipts = []
    for *_, folder in _specs(root, cfg, job):
        if not completion.exists() and not folder.exists():
            continue
        try:
            _check_output(root, folder, preflight=preflight)
        except (OSError, KeyError, ValueError, TypeError) as error:
            recovery = attempt / 'recovery' / job.name
            recovery.mkdir(parents=True, exist_ok=True)
            if completion.is_file():
                completion.rename(recovery / 'completed.json')
            identity = str(folder.relative_to(root))
            if folder.exists():
                old = recovery / identity
                old.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(old)
            receipts.append(dict(folder=identity, reason=str(error)))
    if receipts:
        write(attempt / 'recovery' / job.name / 'reasons.json', receipts)


def _wave(root, source, cfg, jobs, name, attempt):
    for job in jobs:
        _repair(root, cfg, job, attempt)
    try:
        run_wave(root, source, jobs, cfg, name)
    except RuntimeError as error:
        write(attempt / 'retry.json', dict(at=stamp(), wave=name, failure=str(error)))
        for job in jobs:
            _repair(root, cfg, job, attempt)
        run_wave(root, source, jobs, cfg, f'{name} retry')


def _count(root, cfg, folders):
    success, size = 0, 0
    ids = set()
    for relative in folders:
        path = root / relative
        summary = _check_output(root, path)
        with (path / 'episodes.jsonl').open() as file:
            rows = [json.loads(line) for line in file]
        if len(rows) != summary['episodes']:
            raise ValueError(f'Physical trace ledger size differs: {path}')
        for row in rows:
            if row['case_id'] in ids or row['hit_step'] == 0:
                raise ValueError(f'Duplicate or inside-circle confirmation sample: {row["case_id"]}')
            ids.add(row['case_id'])
            success += row['hit_step'] is not None and row['hit_step'] <= cfg['primary_steps']
        size += len(rows)
    return success, size


def _resource_plan(root, cfg, jobs):
    records = [_check_output(root, folder, preflight=True)
               for job in jobs for *_, folder in _specs(root, cfg, job)]
    actions = sum(row['control_steps'] for row in records)
    run_seconds = sum(row['evaluate_seconds'] for row in records)
    bytes_used = sum(row['output_bytes'] for row in records)
    estimate_steps = 303968 * cfg['max_steps']
    write(root / 'resource_plan.json', dict(
        at=stamp(), stage='CPU preflight', episodes=sum(row['episodes'] for row in records),
        control_steps=actions, cpu_slot_steps_per_second=actions / run_seconds, per_slot_seconds=run_seconds,
        cpu_workers=cfg['cpu_workers'], cpu_cores_per_worker=cfg['cpu_cores_per_worker'],
        estimated_worst_cpu_seconds_at_measured_rate=estimate_steps * run_seconds / actions / cfg['cpu_workers'],
        preflight_output_bytes=bytes_used, estimated_worst_bytes_at_measured_rate=bytes_used * estimate_steps / actions,
        free_disk_bytes=shutil.disk_usage(root).free,
    ))


def _confirmation(root, source, cfg, model_ids, attempt):
    active = {(m, c): (cfg['thresholds'], False) for m in model_ids for c in cfg['start_conditions']}
    base = root / 'decisions'
    for shell in range(len(cfg['distance_edges_m']) - 1):
        if not active:
            break
        first = {key: Job(('confirm', *key, str(shell), 'first')) for key in active}
        zero = {c: Job(('confirm', 'zero', c, str(shell), 'first')) for c in cfg['start_conditions']
                if any(key[1] == c for key in active)}
        write(attempt / f'shell_{shell:02d}_first.json', dict(
            jobs=[job.args for job in [*first.values(), *zero.values()]],
            active={m: {c: dict(thresholds=active[(m, c)][0], supplemented=active[(m, c)][1])
                        for c in cfg['start_conditions'] if (m, c) in active} for m in model_ids}))
        _wave(root, source, cfg, [*first.values(), *zero.values()], f'Confirm shell {shell} first look', attempt)
        first_out = {key: _outputs(root, cfg, job) for key, job in first.items()}
        first_counts = {key: _count(root, cfg, paths) for key, paths in first_out.items()}
        initial = {key: decide_shell(cfg, active=levels, first=first_counts[key], supplemented=used)
                   for key, (levels, used) in active.items()}
        second = {key: Job(('confirm', *key, str(shell), 'second')) for key, point in initial.items()
                  if point['needs_second']}
        write(attempt / f'shell_{shell:02d}_second.json', dict(
            jobs=[job.args for job in second.values()], first_looks=[
                dict(model_id=m, condition=c, **initial[(m, c)]) for m, c in active]))
        if second:
            _wave(root, source, cfg, list(second.values()), f'Confirm shell {shell} supplement', attempt)
        next_active = {}
        tracks = {}
        for (model, condition), (thresholds, used) in active.items():
            key = model, condition
            extra = _outputs(root, cfg, second[key]) if key in second else []
            cumulative = _count(root, cfg, first_out[key] + extra) if extra else None
            decision = decide_shell(cfg, active=thresholds, first=first_counts[key], supplemented=used, second=cumulative)
            if decision['needs_second']:
                raise AssertionError('Scheduled second look is missing')
            tracks.setdefault(model, {})[condition] = dict(
                **decision, active_before=thresholds, supplemented_before=used,
                first_outputs=first_out[key], second_outputs=extra)
            if decision['passed']:
                next_active[key] = decision['passed'], decision['used_supplement']
        receipt = dict(shell=shell, tracks=tracks, zero_outputs={c: _outputs(root, cfg, job) for c, job in zero.items()})
        path = base / f'shell_{shell:02d}.json'
        if path.exists() and read(path) != receipt:
            raise ValueError(f'Frozen adaptive decision differs at shell {shell}')
        if not path.exists():
            write(path, receipt)
        active = next_active


def dispatch(root, cfg, source, *, preflight_only=False):
    begun = time.monotonic()
    home = root / 'attempts'
    home.mkdir(exist_ok=True)
    earlier = sorted(home.glob('attempt_*'))
    attempt = home / f'attempt_{len(earlier):03d}'
    attempt.mkdir()
    write(attempt / 'invocation.json', dict(at=stamp(), previous=earlier[-1].name if earlier else None,
          source=str(source.relative_to(root)), source_manifest_sha256=sha(source / 'manifest.json'),
          bank_sha256=sha(root / 'bank/manifest.json'), preflight_only=preflight_only,
          reused_worker_markers=sorted(str(p.relative_to(root)) for p in root.glob('workers/*/completed.json'))))
    model_ids = [row['id'] for row in read(root / 'weights.json')['selected']]
    preflights = [Job(('preflight', m)) for m in [*model_ids, 'zero']]
    try:
        _wave(root, source, cfg, preflights, 'Native Ant paired CPU preflight', attempt)
        _resource_plan(root, cfg, preflights)
        write(root / 'status.json', dict(at=stamp(), status='preflight_passed'))
        if not preflight_only:
            _wave(root, source, cfg, [Job(('screen', m)) for m in [*model_ids, 'zero']], 'Ant range screening', attempt)
            write(root / 'status.json', dict(at=stamp(), status='screen_complete'))
            _confirmation(root, source, cfg, model_ids, attempt)
            write(root / 'status.json', dict(at=stamp(), status='evaluation_complete'))
    except Exception as error:
        write(attempt / 'result.json', dict(at=stamp(), status='failed', error=str(error),
                                           elapsed_seconds=time.monotonic() - begun))
        raise
    write(attempt / 'result.json', dict(at=stamp(), status='completed', elapsed_seconds=time.monotonic() - begun))
