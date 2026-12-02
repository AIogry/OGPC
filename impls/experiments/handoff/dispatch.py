from impls.evaluation.handoff.registration import checked_output, formal_identity, inputs, limits, model_preflight, schedule, shard_output
"""Resume CPU-only handoff shards in ascending measured-radius order."""
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from impls.experiments.baseline_campaign import stage_source
from impls.runtime.queue import Job, run_wave, snapshot
from impls.runtime.artifacts import read, sha, stamp, write
















def _preserve_bad_output(root, attempt, job, folder, check):
    marker = root / 'workers' / job.name / 'completed.json'
    if not marker.exists() and not folder.exists():
        return
    try:
        check()
    except (OSError, KeyError, TypeError, ValueError) as error:
        saved = attempt / 'quarantine' / job.name
        saved.mkdir(parents=True)
        if marker.exists():
            marker.rename(saved / 'completed.json')
        if folder.exists():
            folder.rename(saved / 'output')
        write(saved / 'reason.json', {'at': stamp(), 'reason': str(error), 'job': job.args})


def _frozen_worker_source(root):
    path = root / 'rollout_source.json'
    if not path.is_file():
        source, attempt = stage_source(root, 'rollouts')
        write(path, {'source': str(source.relative_to(root)), 'manifest_sha256': sha(source / 'manifest.json')})
        return source, attempt
    pinned = read(path)
    expected = root / pinned['source']
    if sha(expected / 'manifest.json') != pinned['manifest_sha256']:
        raise ValueError('Registered rollout source has changed')
    source = snapshot(expected.parent)
    stage = root / 'stages/rollouts'
    attempts = sorted(stage.glob('attempt_*'))
    attempt = stage / f'attempt_{len(attempts):03d}'
    attempt.mkdir()
    write(attempt / 'dispatch.json', {'at': stamp(), 'previous_attempt': attempts[-1].name,
                                     'source': pinned['source'], 'source_manifest_sha256': pinned['manifest_sha256']})
    return source, attempt


def _resource_plan(root, cfg, spec, preflight_methods=()):
    space = shutil.disk_usage(root)
    evidence = root / 'preflight/navigate/engineering_summary.json'
    estimate = read(evidence) if evidence.is_file() else {}
    projections = {
        'at': stamp(),
        'cpu_workers': cfg['cpu_workers'],
        'cpu_cores_per_worker': cfg['cpu_cores_per_worker'],
        'formal_condition_rows': spec['formal_condition_rows'],
        'cpu_free_storage_bytes': space.free,
        'engineering_evidence_sha256': sha(evidence) if estimate else None,
        'navigate_estimate': {k: estimate[k] for k in (
            'formal_control_step_cap_per_method', 'forecast_excludes_shard_overhead_per_slot_seconds',
            'approximate_trace_and_ledger_bytes', 'forecast_scope') if k in estimate},
        'formal_stitch_preflight': {},
    }
    if preflight_methods:
        weights = read(root / 'weights.json')['methods']
    for method in preflight_methods:
        summary = read(model_preflight(root, weights[method]['record']) / 'summary.json')
        projections['formal_stitch_preflight'][method] = {
            key: summary[key] for key in ('control_steps_per_second', 'rows_per_second', 'input_load_seconds',
                                          'control_steps', 'ledger_bytes', 'trajectory_bytes', 'episodes')
            if key in summary}
    write(root / 'resource_plan.json', projections)


def rollout_worker(root, cfg, data, stage, method, *args):
    from impls.evaluation.handoff.rollouts import run_preflight, run_shard

    weight = read(root / 'weights.json')['methods'][method]
    if weight['status'] != 'verified':
        raise ValueError(f'Unverified Ant Giant weight: {method}')
    record = weight['record']
    training_dataset = cfg.get('weight_training_dataset', cfg['dataset'])
    if training_dataset != record['env']:
        raise ValueError(f'Checkpoint domain differs from the registered cohort: {method}')
    settings = dict(limits=limits(cfg), batch_size=cfg['batch_size'], platform='cpu')
    if stage == 'preflight':
        output = model_preflight(root, record)
        if not (output / 'summary.json').is_file():
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent) as temp:
                target = Path(temp) / 'result'
                run_preflight(target, record, data['validation']['path'],
                              dataset_sha256=data['validation']['sha256'],
                              engineering_branch_root=root / 'preflight/navigate', **settings)
                checked_output(target, record, data['validation']['sha256'])
                target.rename(output)
        checked_output(output, record, data['validation']['sha256'])
        return

    level, index = args
    spec = read(root / 'dispatch_plan.json')
    radii, identities, _, eligible = inputs(root)
    if spec['input_sha256'] != identities:
        raise ValueError('Frozen rollouts input identity changed')
    questions = [eligible[k] for k in spec['shards'][level][int(index)]]
    worker_digest = sha(Path(__file__).resolve().parents[3] / 'manifest.json')
    identity = formal_identity(root, record, method, level, index, identities, data, worker_digest)
    output = shard_output(root, method, level, index)
    if (output / 'summary.json').is_file():
        checked_output(output, record, data['train']['sha256'], input_identity=identity)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp) / 'result'
        run_shard(target, record, data['train']['path'], questions, radii,
                  input_identity=identity, weight_training_dataset=training_dataset, **settings)
        checked_output(target, record, data['train']['sha256'], input_identity=identity)
        target.rename(output)


def dispatch(root, cfg, *, preflight_only=False):
    weights = read(root / 'weights.json')['methods']
    data = read(root / 'data.json')
    ready = [m for m in cfg['methods'] if weights[m]['status'] == 'verified']
    spec = None if preflight_only else schedule(root, cfg)
    failed = []
    if spec:
        source, attempt = _frozen_worker_source(root)
    if ready:
        if preflight_only:
            source, attempt = stage_source(root, 'preflight')
        preflights = [Job(('preflight', m)) for m in ready]
        for job in preflights:
            method = job.args[1]
            path = model_preflight(root, weights[method]['record'])
            _preserve_bad_output(root, attempt, job, path,
                                 lambda: checked_output(path, weights[method]['record'], data['validation']['sha256']))
        previous = sorted(str(p.relative_to(root)) for p in root.glob('workers/*/completed.json'))
        write(attempt / 'resume.json', {'previous_completion_markers': previous, 'methods': ready})
        try:
            run_wave(root, source, preflights, cfg, 'Ant Giant CPU preflight')
        except RuntimeError as error:
            failed.append(str(error))
        ready = [m for m in ready if (root / 'workers' / f'preflight__{m}' / 'completed.json').is_file()]
        if spec:
            _resource_plan(root, cfg, spec, ready)
            source_digest = sha(source / 'manifest.json')
            for level, shards in sorted(spec['shards'].items(), key=lambda pair: int(pair[0])):
                jobs = [Job(('rollout', method, level, str(i)))
                        for method in ready for i in range(len(shards))]
                if not jobs:
                    continue
                for job in jobs:
                    _, method, level_id, index = job.args
                    path = shard_output(root, method, level_id, index)
                    model = weights[method]['record']
                    identity = formal_identity(root, model, method, level_id, index,
                                               spec['input_sha256'], data, source_digest)
                    _preserve_bad_output(root, attempt, job, path, lambda: checked_output(
                        path, model, data['train']['sha256'], input_identity=identity))
                try:
                    run_wave(root, source, jobs, cfg, f'Ant Stitch radius {level} CPU rollouts')
                except RuntimeError as error:
                    failed.append(str(error))
                ready = [m for m in ready if all(
                    (root / 'workers' / f'rollout__{m}__{level}__{i}' / 'completed.json').is_file()
                    for i in range(len(shards)))]
        write(attempt / 'result.json', {'at': stamp(), 'verified_methods': ready, 'failures': failed})
    elif spec:
        _resource_plan(root, cfg, spec)
        write(attempt / 'result.json', {'at': stamp(), 'verified_methods': [], 'failures': [],
                                       'missing_weights': list(weights)})
    status = {
        'at': stamp(),
        'stage': 'awaiting_verified_weights' if len(ready) < len(cfg['methods']) and not failed else
        'worker_failures' if failed else 'preflight_complete' if preflight_only else 'rollouts_complete',
        'missing_or_invalid_weights': [m for m in cfg['methods'] if weights[m]['status'] != 'verified'],
        'verified_methods': ready,
        'failures': failed,
    }
    write(root / 'status.json', status)
