#!/usr/bin/env python3
"""One-shot gate: start the prepared 27-run MQE study after all 216 baselines pass.

A scheduler invokes this command again while waiting. It never sleeps, retries a
recorded launch, alters the predecessor, or replaces either frozen source tree.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

EXPECTED_PREDECESSOR_RUNS = 216
EXPECTED_TARGET_RUNS = 27
DEFAULT_ALLOWED_EXECUTABLES = (
    '/opt/todesk/bin/ToDesk_Session', '/opt/todesk/bin/ToDesk', '/opt/todesk/bin/ToDesk_Service',
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def exclusive_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def manifest_identity(runner, manifest):
    runner.validate_study(manifest['study'])
    if manifest.get('study_signature') != runner.signature(manifest['study']):
        raise ValueError('Frozen study signature mismatch.')
    if manifest['source']['code_signature'] != runner.signature(manifest['source']['files']):
        raise ValueError('Frozen source inventory signature mismatch.')
    if not manifest['datasets'] or any(not item.get('sha256') for item in manifest['datasets'].values()):
        raise ValueError('Frozen dataset manifest lacks SHA256 identities.')


def read_predecessor(after, target):
    dependency = target['study'].get('dependency')
    if not dependency or dependency.get('require_success') is not True:
        raise ValueError('Target study must declare a pinned successful predecessor dependency.')
    if dependency.get('expected_runs') != EXPECTED_PREDECESSOR_RUNS:
        raise ValueError('Pinned predecessor must contain all 216 baseline runs.')
    if Path(dependency['campaign']).resolve() != after:
        raise ValueError('--after differs from the target study dependency.')
    contents = (after / 'campaign.json').read_bytes()
    if hashlib.sha256(contents).hexdigest() != dependency['manifest_sha256']:
        raise ValueError('Predecessor manifest differs from the pinned SHA256.')
    parent = json.loads(contents)
    if parent['source']['code_signature'] != dependency['source_signature']:
        raise ValueError('Predecessor source differs from the pinned source signature.')
    return parent


def dependency_status(runner, root, manifest):
    """Cheap first phase: inspect all selected attempts, without hashing checkpoints."""
    jobs = runner.selected_plan(manifest['study'], root)
    if len(jobs) != EXPECTED_PREDECESSOR_RUNS:
        raise ValueError(f'Expected {EXPECTED_PREDECESSOR_RUNS} predecessor jobs, found {len(jobs)}.')
    counts = Counter()
    for job in jobs:
        record = Path(job['run_dir']) / 'run.json'
        if not record.exists():
            counts['pending'] += 1
            continue
        state = read(record)
        status = state.get('status')
        counts[status or 'unknown'] += 1
        if status in ('failed', 'cancelled'):
            raise ValueError(f'Dependency needs attention: {runner.run_key(job)} ({status}).')
        if status not in ('running', 'completed'):
            raise ValueError(f'Unexpected dependency status: {runner.run_key(job)} ({status}).')
        if status == 'completed':
            if (state.get('returncode') != 0
                    or state.get('source_signature') != manifest['source']['code_signature']
                    or state.get('git_commit') != manifest['source']['git_commit']
                    or state.get('study_signature') != manifest['study_signature']
                    or state.get('job_signature') != runner.signature(job)
                    or Path(state.get('source_dir', '')).resolve() != Path(manifest['source_dir']).resolve()):
                raise ValueError(f'Invalid completed dependency provenance: {runner.run_key(job)}.')
    launcher = read(root / 'launcher_runtime.json')
    if launcher.get('status') in ('failed', 'stopped', 'cancelled') or launcher.get('returncode', 0) != 0:
        raise ValueError('Predecessor launcher failed/stopped; inspect it before continuing.')
    finished = (launcher.get('status') == 'completed' and launcher.get('returncode') == 0
                and bool(launcher.get('finished_at')))
    if not finished and launcher.get('launcher_pid') is not None and runner.process_has_exited(launcher['launcher_pid']):
        raise ValueError('Predecessor launcher exited without a successful completion record; inspect before continuing.')
    ready = counts['completed'] == len(jobs) and finished
    return dict(ready=ready, expected=len(jobs), counts=dict(counts),
                launcher_finished=bool(finished)), jobs


def target_activity(runner, root, manifest):
    """An intent/log is evidence of a possible launch even if PID recording failed."""
    intent = root / 'deferred_launch_intent.json'
    process = root / 'launcher_process.json'
    log = root / 'launcher.log'
    states = [read(path) for path in (root / 'runs').glob('*/*/seed_*/attempt_*/run.json')]
    runtime_path = root / 'launcher_runtime.json'
    if not (intent.exists() or process.exists() or log.exists() or states or runtime_path.exists()):
        return None
    if not process.exists() and not states and not runtime_path.exists():
        return dict(status='uncertain', health='needs_attention', run_root=str(root),
                    detail='A launch intent/log exists without a PID or run record; refusing to launch again.')
    counts = dict(Counter(state.get('status', 'unknown') for state in states))
    runtime = read(runtime_path) if runtime_path.exists() else {}
    health = 'running_or_starting'
    if any(counts.get(key, 0) for key in ('failed', 'cancelled')) or runtime.get('status') in ('stopped', 'failed', 'cancelled'):
        health = 'needs_attention'
    elif runtime.get('status') == 'completed' and runtime.get('returncode') == 0:
        health = 'completed'
    elif process.exists():
        pid = read(process).get('pid')
        if pid is not None and runner.process_has_exited(pid):
            health = 'needs_attention'
    return dict(status='already_launched', health=health, counts=counts, run_root=str(root),
                launcher_status=runtime.get('status', 'not_recorded'))


def validate_ready(runner, after, parent, root, target, jobs):
    """Expensive audit runs only after cheap readiness and resource checks pass."""
    for manifest in (parent, target):
        manifest_identity(runner, manifest)
        runner.verify_snapshot(Path(manifest['source_dir']), manifest['source'])
    if parent['datasets'] != target['datasets']:
        raise ValueError('MQE and predecessor must use identical frozen datasets and paths.')
    directories = {Path(item['path']).parent.resolve() for item in target['datasets'].values()}
    if len(directories) != 1:
        raise ValueError('Prepared datasets must share one explicit dataset directory.')
    dataset_root = directories.pop()
    actual = runner.dataset_inventory(target['study'], dataset_root, hash_files=True)
    if actual != target['datasets']:
        raise ValueError('Dataset identity differs from the frozen campaigns.')
    for job in jobs:
        runner.validate_completed(job, parent['study'])
        flags = read(Path(job['run_dir']) / 'artifacts' / 'flags.json')
        if Path(flags.get('dataset_dir', '')).resolve() != dataset_root:
            raise ValueError(f'Dependency used a different dataset directory: {runner.run_key(job)}.')
    return dataset_root


def existing_lock(stack, path):
    """Never create or modify the predecessor's lock; its normal launcher created it."""
    lock = stack.enter_context(path.open('r'))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def launch_once(runner, after, root, gpus, workers_per_gpu, execute=False,
                allowed_executables=DEFAULT_ALLOWED_EXECUTABLES):
    after, root = Path(after).resolve(), Path(root).resolve()
    if after == root:
        raise ValueError('Dependency and target must be different campaigns.')
    if gpus != ['0'] or workers_per_gpu != 2:
        raise ValueError('This gate requires GPU 0 and exactly two workers.')
    target = read(root / 'campaign.json')
    parent = read_predecessor(after, target)
    manifest_identity(runner, target)
    manifest_identity(runner, parent)
    runner.validate_hardware(target['study'], gpus, workers_per_gpu)
    if {spec['agent'] for spec in target['study']['methods'].values()} != {'mqe'}:
        raise ValueError('The target campaign must contain only MQE.')
    if len(runner.selected_plan(target['study'], root)) != EXPECTED_TARGET_RUNS:
        raise ValueError(f'Expected {EXPECTED_TARGET_RUNS} target MQE runs.')
    activity = target_activity(runner, root, target)
    if activity is not None:
        return activity
    status, jobs = dependency_status(runner, after, parent)
    if not status['ready']:
        return dict(status='waiting', dependency=str(after), run_root=str(root), **status)
    with ExitStack() as locks:
        try:
            existing_lock(locks, after.parent / f'.{after.name}.launcher.lock')
        except BlockingIOError:
            return dict(status='waiting_predecessor_lock', dependency=str(after), run_root=str(root))
        # A launcher may have finished or restarted since the first status scan.
        parent = read_predecessor(after, target)
        status, jobs = dependency_status(runner, after, parent)
        if not status['ready']:
            return dict(status='waiting', dependency=str(after), run_root=str(root), **status)
        target_lock = root.parent / f'.{root.name}.launcher.lock'
        if target_lock.exists():
            try:
                with target_lock.open('r') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return dict(status='already_launched', health='launcher_lock_active', run_root=str(root))
        allowed = runner.trusted_gpu_executables(allowed_executables)
        try:
            runner.check_gpu_occupancy(gpus, allowed_executables=allowed)
        except ValueError as error:
            if str(error).startswith('Selected GPUs already have compute processes:'):
                return dict(status='waiting_gpu', run_root=str(root), detail=str(error))
            raise
        dataset_root = validate_ready(runner, after, parent, root, target, jobs)
        source = Path(target['source_dir']).resolve()
        launcher = source / 'scripts/run_baselines.py'
        if not launcher.is_file():
            raise ValueError(f'Prepared baseline launcher is missing: {launcher}')
        command = [sys.executable, '-u', str(launcher), '--run-root', str(root),
                   '--dataset-root', str(dataset_root), '--gpus', '0', '--workers-per-gpu', '2',
                   '--wandb-mode', 'offline', '--execute']
        for executable in allowed:
            command.extend(['--allow-gpu-executable', executable])
        if not execute:
            return dict(status='ready', run_root=str(root), dependency=str(after), command=command)
        # Validation can take time; check resources and target activity again before intent.
        activity = target_activity(runner, root, target)
        if activity is not None:
            return activity
        try:
            runner.check_gpu_occupancy(gpus, allowed_executables=allowed)
        except ValueError as error:
            if str(error).startswith('Selected GPUs already have compute processes:'):
                return dict(status='waiting_gpu', run_root=str(root), detail=str(error))
            raise
        record = dict(created_at=now(), command=command, dependency=str(after),
                      dependency_manifest_signature=runner.signature(parent),
                      dependency_source_signature=parent['source']['code_signature'],
                      target_manifest_signature=runner.signature(target),
                      source_signature=target['source']['code_signature'], physical_gpus=gpus,
                      workers_per_gpu=workers_per_gpu, allowed_gpu_executables=list(allowed),
                      gate_path=str(Path(__file__).resolve()), gate_sha256=runner.digest(Path(__file__).resolve()))
        exclusive_json(root / 'deferred_launch_intent.json', record)
        env = os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        for name in ('JAX_PLATFORMS', 'JAX_PLATFORM_NAME'):
            env.pop(name, None)
        with (root / 'launcher.log').open('x') as log:
            process = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record.update(pid=process.pid, started_at=now())
        runner.write_json(root / 'launcher_process.json', record)
        return dict(status='started', run_root=str(root), **record)


def load_runner(root):
    manifest = read(root / 'campaign.json')
    source = Path(manifest['source_dir']).resolve()
    path = source / 'scripts/run_baselines.py'
    # Verify the imported file before executing code from the prepared snapshot.
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != manifest['source']['files'].get('scripts/run_baselines.py'):
        raise ValueError('Prepared runner differs from the frozen source inventory.')
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location('deferred_baseline_runner', path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--workers-per-gpu', type=int, default=2)
    parser.add_argument('--allow-gpu-executable', action='append', default=None)
    parser.add_argument('--execute', action='store_true', help='Otherwise inspect without writing any files.')
    args = parser.parse_args(argv)
    after, root = args.after.resolve(), args.run_root.resolve()
    if after == root:
        raise ValueError('Dependency and target must be different campaigns.')
    runner = load_runner(root)
    options = dict(gpus=args.gpus.split(','), workers_per_gpu=args.workers_per_gpu,
                   execute=args.execute, allowed_executables=(args.allow_gpu_executable
                   if args.allow_gpu_executable is not None else DEFAULT_ALLOWED_EXECUTABLES))
    if args.execute:
        with (root / '.deferred-launch.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                result = dict(status='gate_busy', run_root=str(root))
            else:
                try:
                    result = launch_once(runner, after, root, **options)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                    result = dict(status='needs_attention', error=str(error), run_root=str(root))
                runner.write_json(root / 'deferred_gate_status.json', dict(checked_at=now(), **result))
    else:
        result = launch_once(runner, after, root, **options)
    print(json.dumps(result, indent=2))
    return 2 if result['status'] in ('needs_attention', 'uncertain') or result.get('health') == 'needs_attention' else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(json.dumps(dict(status='needs_attention', error=str(error))), file=sys.stderr)
        sys.exit(2)
