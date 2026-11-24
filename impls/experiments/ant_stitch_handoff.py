"""Register, freeze and dispatch the Ant Stitch handoff experiment."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from impls.experiments.baseline_campaign import stage_source
from impls.experiments.point_ant_dispatch import Job, run_wave
from impls.experiments.stitch_action_runner import dispatcher_lock
from impls.utils.baseline_support import read, sha, stamp, write

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / 'configs/ant_stitch_handoff_radius.json'


def register(root, cfg):
    if cfg.get('weight_training_dataset', cfg['dataset']) != cfg['dataset']:
        from impls.experiments.ant_stitch_transfer import register_transfer

        return register_transfer(root, cfg)
    from impls.utils.baseline_stitch_training import dataset_identity

    parent = Path(cfg['parent_root'])
    parent_plan = parent / 'training_plan.json'
    expected = read(parent_plan)['dataset_identity']['ant']
    command = [sys.executable, str(REPO / 'scripts/ogpc.py'), 'review-plan', cfg['design'],
               '--output', str(root)]
    for part in expected.values():
        command.extend(('--expect-sha256', part['path'], part['sha256']))
    checked = subprocess.check_output(command, cwd=REPO, text=True)
    print(checked, end='')
    observed = dataset_identity(Path(cfg['raw_directory']), 'ant')
    for part, facts in observed.items():
        if {**facts, 'observations': list(facts['observations']), 'actions': list(facts['actions'])} != expected[part]:
            raise ValueError(f'Registered Ant dataset differs from parent: {part}')
    if (observed['train']['episodes'], observed['train']['rows']) != (
            cfg['trajectory_count'], cfg['frame_count']):
        raise ValueError('Training layout differs from the configured full archive')
    root.mkdir(parents=True)
    write(root / 'config.json', cfg)
    write(root / 'data.json', observed)
    shutil.copy2(cfg['design'], root / 'plan.md')
    shutil.copy2(cfg['execution_prompt'], root / 'execution_prompt.md')
    (root / 'review_plan.log').write_text(checked)
    write(root / 'protocol.json', {
        'registered_at': stamp(),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
        'python': sys.executable,
        'device': {'platform': 'cpu', 'cuda_visible_devices': ''},
        'review_command': command,
        'parent_training_plan_sha256': sha(parent_plan),
        'registered_files': {name: sha(root / name) for name in (
            'config.json', 'data.json', 'plan.md', 'execution_prompt.md', 'review_plan.log')},
    })
    write(root / 'status.json', {'at': stamp(), 'stage': 'registered'})
    return cfg


def checked_config(root):
    protocol = read(root / 'protocol.json')
    for name, digest in protocol['registered_files'].items():
        if sha(root / name) != digest:
            raise ValueError(f'Registered input changed: {name}')
    return read(root / 'config.json')


def training_progress(parent, body, method):
    folder = parent / 'teachers' / body / method
    entries = []
    for attempt in sorted(folder.glob('attempt_*')):
        log = attempt / 'stdout.log'
        training = attempt / 'artifacts/train.csv'
        step = None
        if training.exists():
            with training.open() as f:
                for row in csv.DictReader(f):
                    if row.get('step', '').isdigit():
                        step = int(row['step'])
        entries.append({
            'path': str(attempt),
            'worker': read(attempt / 'worker.json') if (attempt / 'worker.json').is_file() else None,
            'log': str(log) if log.exists() else None,
            'log_mtime': log.stat().st_mtime if log.exists() else None,
            'latest_logged_step': step,
            'checkpoint_files': sorted(p.name for p in (attempt / 'artifacts').glob('params_*.pkl')),
        })
    return entries


def refresh_weights(root, cfg):
    if cfg.get('weight_training_dataset', cfg['dataset']) != cfg['dataset']:
        from impls.experiments.ant_stitch_transfer import refresh_transfer_weights

        return refresh_transfer_weights(root, cfg)
    from impls.utils.baseline_stitch_training import record_for
    from impls.utils.ogpc_sources import local_teacher_source

    parent = Path(cfg['parent_root'])
    plan_path = parent / 'training_plan.json'
    if sha(plan_path) != read(root / 'protocol.json')['parent_training_plan_sha256']:
        raise ValueError('Parent training plan changed after registration')
    plan = read(plan_path)
    data = read(root / 'data.json')
    parent_status = read(parent / 'status.json')
    weights = {}
    for method in cfg['methods']:
        result = parent / 'teachers/ant' / method / 'result.json'
        verification = {
            'result': str(result),
            'attempts': training_progress(parent, 'ant', method),
        }
        if not result.is_file():
            weights[method] = {**verification, 'status': 'missing_parent_result'}
            continue
        try:
            record = read(result)
            template = plan['templates'][f'ant/{method}']
            artifacts = Path(record['artifacts'])
            template_files = {
                Path(template['artifacts']) / 'flags.json': template['flags_sha256'],
                Path(template['artifacts']) / 'reproducibility.json': template['template_runtime_sha256'],
                Path(template['artifacts']).parent / 'run.json': template['template_run_sha256'],
            }
            for path, expected in template_files.items():
                if sha(path) != expected:
                    raise ValueError(f'Parent recipe identity changed: {path}')
            verified = record_for('ant', method, template, data, artifacts, steps=cfg['checkpoint_step'])
            identity = ('id', 'method', 'seed', 'env', 'source', 'source_signature', 'artifacts',
                        'checkpoint', 'checkpoint_sha256', 'flags_sha256', 'updates', 'status',
                        'dataset_identity')
            if any(verified[key] != record.get(key) for key in identity):
                raise ValueError('Parent result differs from checkpoint and registered recipe')
            flags = read(artifacts / 'flags.json')
            if (flags['agent']['agent_name'], flags['seed'], flags['train_steps'], record['env']) != (
                    method, cfg['model_seed'], cfg['checkpoint_step'], cfg['dataset']):
                raise ValueError('Model method, seed, step or domain differs')
            source = local_teacher_source(record)
            evidence = {name: sha(artifacts / name) for name in (
                'flags.json', 'completion.json', 'checkpoint_metadata.json', 'reproducibility.json',
                f"checkpoint_{cfg['checkpoint_step']}.json")}
            verification.update(status='verified', record=record, result_sha256=sha(result),
                                source=str(source), evidence=evidence)
        except (OSError, KeyError, ValueError, TypeError) as error:
            verification.update(status='invalid_parent_result', reason=str(error))
        weights[method] = verification

    previous = root / 'weights.json'
    if previous.is_file():
        for method, old in read(previous)['methods'].items():
            if old['status'] == 'verified' and weights[method].get('record') != old['record']:
                raise ValueError(f'Parent model identity changed after verification: {method}')
    active_attempts = {}
    for job in parent_status.get('active', []):
        fields = job.split('__')
        if len(fields) == 3 and fields[0] == 'train':
            _, body, method = fields
            active_attempts[job] = training_progress(parent, body, method)
    manifest = {
        'at': stamp(),
        'parent_status': parent_status,
        'parent_status_sha256': sha(parent / 'status.json'),
        'parent_active_attempts': active_attempts,
        'methods': weights,
    }
    write(previous, manifest)
    return manifest


def input_stage(root, cfg, stage, manifest):
    def verify():
        path = root / manifest
        for name, digest in read(path)['files'].items():
            if sha(path.parent / name) != digest:
                raise ValueError(f'Frozen {stage} output differs: {name}')
        if stage == 'questions':
            audit = read(path.parent / 'audit.json')
            if not audit['passed'] or audit['manifest_sha256'] != sha(path):
                raise ValueError('Question bank failed its frozen readback audit')

    if (root / manifest).is_file() and (stage != 'questions' or (root / 'questions/audit.json').is_file()):
        verify()
        return
    source, attempt = stage_source(root, stage)
    jobs = [Job((stage,))]
    if stage == 'questions':
        jobs.append(Job(('question-audit',), ('questions',)))
    run_wave(root, source, jobs, cfg, f'Ant Stitch {stage}')
    verify()
    write(attempt / 'verified.json', {'completed_at': stamp(), 'manifest_sha256': sha(root / manifest)})


def worker(root, cfg, stage, *args):
    data = read(root / 'data.json')
    if stage == 'geometry':
        from impls.utils.stitch_handoff_geometry import prepare_geometry

        return prepare_geometry(root, data['train']['path'], expected_sha256=data['train']['sha256'],
                                coverages=cfg['coverages'], expected_episodes=cfg['trajectory_count'],
                                expected_rows=cfg['frame_count'])
    if stage == 'questions':
        from impls.utils.ant_stitch_questions import build_questions

        return build_questions(root, cfg)
    if stage == 'question-audit':
        from impls.evaluation.ant_stitch_question_audit import audit_questions

        return audit_questions(root)
    if stage in {'preflight', 'rollout'}:
        from impls.experiments.ant_stitch_dispatch import rollout_worker

        return rollout_worker(root, cfg, data, stage, *args)
    raise ValueError(f'Unknown worker stage {stage}')


def dispatch_once(root, cfg):
    from impls.evaluation.ant_stitch_report import report
    from impls.experiments.ant_stitch_dispatch import dispatch

    input_stage(root, cfg, 'geometry', 'geometry/manifest.json')
    input_stage(root, cfg, 'questions', 'questions/manifest.json')
    refresh_weights(root, cfg)
    dispatch(root, cfg)
    return report(root, cfg)


def watch(root, cfg, poll_seconds):
    """Continue reading the existing parent queue until all verified workloads finish."""
    parent = Path(cfg['parent_root'])
    previous = None
    retry = False
    with (root / 'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            present = {}
            for method in cfg['methods']:
                path = parent / 'teachers/ant' / method / 'result.json'
                if path.is_file():
                    present[method] = sha(path)
            if present != previous or retry:
                write(root / 'watch_status.json', dict(at=stamp(), state='dispatching', parent_results=present))
                with dispatcher_lock(root):
                    audit = dispatch_once(root, cfg)
                if audit['status'] == 'complete':
                    write(root / 'watch_status.json', dict(at=stamp(), state='complete', parent_results=present))
                    return
                worker_errors = read(root / 'status.json').get('failures') or audit['errors']
                retry = bool(worker_errors and previous != present)
                previous = present
            missing = [method for method in cfg['methods'] if method not in present]
            if not missing and not retry:
                write(root / 'watch_status.json', dict(at=stamp(), state='needs_review', parent_results=present))
                raise RuntimeError('The registered parent result files exist, but formal validation is incomplete')
            write(root / 'watch_status.json', dict(at=stamp(), state='awaiting_parent_or_retry', pid=os.getpid(),
                                                   missing_parent_results=missing, parent_results=present,
                                                   poll_seconds=poll_seconds))
            time.sleep(poll_seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=(
        'register', 'geometry', 'questions', 'weights', 'preflight', 'dispatch', 'watch', 'report', 'status', 'worker'))
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--poll-seconds', type=int, default=60)
    parser.add_argument('job', nargs='*')
    args = parser.parse_intermixed_args(argv)
    base = read(args.config)
    for key in ('run_root', 'design', 'execution_prompt', 'parent_root', 'raw_directory'):
        base[key] = str((REPO / base[key]).resolve())
    if 'reference_run' in base:
        base['reference_run'] = str((REPO / base['reference_run']).resolve())
    root = (args.root or Path(base['run_root'])).resolve()
    if args.action == 'register':
        base['run_root'] = str(root)
        register(root, base)
        return
    cfg = checked_config(root)
    if args.action == 'worker':
        worker(root, cfg, *args.job)
        return
    if args.action == 'status':
        print((root / 'status.json').read_text(), end='')
        return
    if args.action == 'watch':
        if cfg.get('weight_training_dataset', cfg['dataset']) != cfg['dataset']:
            parser.error('The independent Navigate checkpoint cohort uses dispatch')
        if not 1 <= args.poll_seconds <= 60:
            parser.error('--poll-seconds must be between 1 and 60')
        watch(root, cfg, args.poll_seconds)
        return
    with dispatcher_lock(root):
        if args.action == 'dispatch':
            dispatch_once(root, cfg)
            return
        if args.action in {'geometry', 'questions'}:
            input_stage(root, cfg, 'geometry', 'geometry/manifest.json')
            write(root / 'status.json', {'at': stamp(), 'stage': 'geometry_frozen'})
        if args.action == 'questions':
            input_stage(root, cfg, 'questions', 'questions/manifest.json')
            write(root / 'status.json', {'at': stamp(), 'stage': 'questions_frozen'})
        if args.action in {'weights', 'preflight'}:
            refresh_weights(root, cfg)
        if args.action == 'preflight':
            from impls.experiments.ant_stitch_dispatch import dispatch

            dispatch(root, cfg, preflight_only=True)
        if args.action == 'report':
            from impls.evaluation.ant_stitch_report import report

            report(root, cfg)
