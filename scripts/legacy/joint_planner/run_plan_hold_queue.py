#!/usr/bin/env python3
"""Run a finite CPU-only queue of paired frozen-checkpoint hold evaluations.

The default/dry-run path is read-only. Execution freezes the evaluator and its
passive helper, pins every input, and never retries an incomplete/failed job.
Failure stops dispatch; already running siblings finish. Signals terminate only
child process groups created by this invocation. There is no training or monitor.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading


ROOT = Path(__file__).resolve().parents[3]
QUEUE_PROTOCOL = 'frozen-plan-hold-queue-v1'
EVALUATOR_PROTOCOL = 'frozen-latent-command-hold-v2'


def now():
    return datetime.now(timezone.utc).isoformat()


def json_text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json_text(value))
    temporary.replace(path)


def _finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite numeric output in evaluation metadata.')
    if isinstance(value, dict):
        for item in value.values():
            _finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _finite_json(item)


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return value


def _positive_list(values, name):
    if not isinstance(values, list) or not values or len(set(values)) != len(values):
        raise ValueError(f'{name} must be a nonempty list of distinct positive integers.')
    return [_positive(value, name) for value in values]


def load_plan(path):
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    if not isinstance(raw, (dict, list)):
        raise ValueError('Plan must be a JSON object with jobs, or a job list.')
    jobs = raw if isinstance(raw, list) else raw.get('jobs')
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('A finite plan must contain a nonempty jobs list.')
    result = []
    ids = set()
    allowed = {'job_id', 'campaign', 'artifacts', 'checkpoint', 'holds', 'episodes', 'tasks', 'geometry'}
    required = {'job_id', 'campaign', 'artifacts', 'checkpoint', 'holds', 'episodes'}
    for item in jobs:
        if not isinstance(item, dict) or set(item) - allowed or required - set(item):
            raise ValueError(f'Job requires {sorted(required)}; optional fields are tasks/geometry.')
        job_id = item['job_id']
        if not isinstance(job_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', job_id) or job_id in ids:
            raise ValueError(f'Invalid or duplicate job_id: {job_id!r}')
        ids.add(job_id)
        job = dict(item)
        for field in ('campaign', 'artifacts', 'geometry'):
            if field in job:
                supplied = Path(job[field])
                job[field] = str((supplied if supplied.is_absolute() else path.parent / supplied).resolve())
        job['geometry'] = job.get('geometry', str(Path(job['artifacts']) / 'junction_geometry.json'))
        job['checkpoint'] = _positive(job['checkpoint'], 'checkpoint')
        job['episodes'] = _positive(job['episodes'], 'episodes')
        job['holds'] = _positive_list(job['holds'], 'holds')
        job['tasks'] = _positive_list(job.get('tasks', [1, 2, 3, 4, 5]), 'tasks')
        if 1 not in job['holds']:
            raise ValueError('Every job must include cached hold=1; native is always evaluated.')
        result.append(job)
    return result


def pin_inputs(job):
    campaign = Path(job['campaign']) / 'campaign.json'
    artifacts = Path(job['artifacts'])
    paths = dict(campaign=campaign, flags=artifacts / 'flags.json',
                 metadata=artifacts / 'checkpoint_metadata.json',
                 reproducibility=artifacts / 'reproducibility.json',
                 checkpoint=artifacts / f'params_{job["checkpoint"]}.pkl',
                 geometry=Path(job['geometry']))
    pins = {name: dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size)
            for name, path in paths.items()}
    manifest = json.loads(campaign.read_text())
    pins['source_signature'] = manifest['source']['code_signature']
    return pins


def verify_input_pins(pins):
    for name, record in pins.items():
        if name == 'source_signature':
            continue
        path = Path(record['path'])
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise ValueError(f'Pinned evaluation input changed: {name}: {path}')


def verify_campaign_sources(jobs):
    for campaign in sorted({job['campaign'] for job in jobs}):
        manifest = json.loads((Path(campaign) / 'campaign.json').read_text())
        source = Path(manifest['source_dir'])
        for relative, expected in manifest['source']['files'].items():
            if sha256(source / relative) != expected:
                raise ValueError(f'Frozen campaign source changed: {source / relative}')


def prepare_manifest(root, jobs, python, *, execute, evaluator_source=None, behavior_source=None):
    """Validate an existing freeze, or create a new freeze only when executing."""
    path = root / 'queue' / 'manifest.json'
    frozen = root / 'evaluator_source'
    destinations = dict(evaluator='scripts/evaluate_plan_hold.py', helper='impls/legacy/utils/junction_behavior.py')
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get('protocol') != QUEUE_PROTOCOL or manifest['jobs'] != jobs or manifest['python'] != python:
            raise ValueError('Existing queue has a different immutable plan/python; use a new output root.')
        for name, record in manifest['frozen_files'].items():
            if record['relative_path'] != destinations[name] or sha256(frozen / record['relative_path']) != record['sha256']:
                raise ValueError(f'Frozen evaluator/helper changed: {name}')
        for pins in manifest['input_pins'].values():
            verify_input_pins(pins)
        return manifest
    if root.exists() and set(p.name for p in root.iterdir()) - {'.queue.lock'}:
        raise ValueError('Output root contains files without a queue manifest; inspect them before retrying.')
    sources = dict(evaluator=Path(evaluator_source or Path(__file__).with_name('evaluate_plan_hold.py')),
                   helper=Path(behavior_source or ROOT / destinations['helper']))
    manifest = dict(protocol=QUEUE_PROTOCOL, created_at=now(), python=python, jobs=jobs,
                    input_pins={job['job_id']: pin_inputs(job) for job in jobs},
                    queue_script_sha256=sha256(__file__), frozen_files={
                        name: dict(relative_path=destinations[name], sha256=sha256(source))
                        for name, source in sources.items()})
    if execute:
        (root / 'queue' / 'job_records').mkdir(parents=True)
        (root / 'queue' / 'logs').mkdir()
        (root / 'jobs').mkdir()
        for name, source in sources.items():
            destination = frozen / destinations[name]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as src, destination.open('xb') as dst:
                shutil.copyfileobj(src, dst)
            if sha256(destination) != manifest['frozen_files'][name]['sha256']:
                raise ValueError('Evaluator changed while freezing; inspect this incomplete output root.')
            destination.chmod(0o444)
        # An interrupted freeze without this final manifest is intentionally not auto-repaired.
        write_json(path, manifest)
    return manifest


def child_environment():
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_PLATFORM_NAME='cpu',
               PYTHONDONTWRITEBYTECODE='1', XLA_PYTHON_CLIENT_PREALLOCATE='false',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
               EGL_PLATFORM='surfaceless')
    for name in ('MUJOCO_EGL_DEVICE_ID', 'XLA_FLAGS', 'PYTHONPATH'):
        env.pop(name, None)
    return env


def job_command(root, job, python):
    return [python, '-u', str(root / 'evaluator_source/scripts/evaluate_plan_hold.py'),
            '--campaign', job['campaign'], '--artifacts', job['artifacts'],
            '--output', str(root / 'jobs' / job['job_id'] / 'evaluation'),
            '--checkpoint', str(job['checkpoint']), '--holds', ','.join(map(str, job['holds'])),
            '--episodes', str(job['episodes']), '--tasks', ','.join(map(str, job['tasks'])),
            '--geometry', job['geometry'], '--platform', 'cpu']


def validate_completed(root, job, manifest):
    """Validate the pinned protocol, every requested episode/hash, and summary."""
    output = root / 'jobs' / job['job_id'] / 'evaluation'
    pins = manifest['input_pins'][job['job_id']]
    verify_input_pins(pins)
    protocol_path = output / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    flags = json.loads(Path(pins['flags']['path']).read_text())
    repro = json.loads(Path(pins['reproducibility']['path']).read_text())
    expected = dict(protocol=EVALUATOR_PROTOCOL, campaign=job['campaign'], artifacts=job['artifacts'],
                    checkpoint_step=job['checkpoint'], checkpoint_sha256=pins['checkpoint']['sha256'],
                    flags_sha256=pins['flags']['sha256'], metadata_sha256=pins['metadata']['sha256'],
                    source_signature=pins['source_signature'],
                    evaluator_sha256=manifest['frozen_files']['evaluator']['sha256'],
                    behavior_helper_sha256=manifest['frozen_files']['helper']['sha256'],
                    geometry_sha256=pins['geometry']['sha256'], holds=job['holds'], tasks=job['tasks'],
                    episodes=job['episodes'], execution_modes=['native', 'cached'], backend='cpu',
                    env_name=flags['env_name'], config=flags['agent'], eval_seed=repro['eval_seed'],
                    eval_temperature=flags['eval_temperature'], eval_gaussian=flags.get('eval_gaussian'),
                    max_steps=None)
    for key, value in expected.items():
        if key not in protocol or protocol[key] != value:
            raise ValueError(f'Evaluation protocol mismatch: {job["job_id"]}: {key}')
    protocol_hash = sha256(protocol_path)
    summary_path = output / 'summary.json'
    summary = json.loads(summary_path.read_text())
    _finite_json(summary)
    if (summary.get('complete') is not True or summary.get('checkpoint_unchanged') is not True
            or summary.get('protocol_sha256') != protocol_hash):
        raise ValueError(f'Incomplete or incompatible evaluation summary: {job["job_id"]}')
    arms = [('native', 1), *[('cached', hold) for hold in job['holds']]]
    expected_keys = {(mode, hold, task) for mode, hold in arms for task in job['tasks']}
    results = summary.get('results', [])
    keys = [(row['execution_mode'], row['hold_steps'], row['task_id']) for row in results]
    if set(keys) != expected_keys or len(keys) != len(expected_keys):
        raise ValueError('Summary is missing/duplicating requested mode/hold/task combinations.')
    for row in results:
        if row['episodes'] != job['episodes'] or type(row['successes']) is not int or not 0 <= row['successes'] <= job['episodes']:
            raise ValueError('Summary has incorrect episode or success counts.')
        if not math.isclose(row['success_rate'], row['successes'] / job['episodes'], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Summary success rate does not match its counts.')
    episodes = 0
    observed_successes = defaultdict_counts()
    for mode, hold in arms:
        arm = 'native' if mode == 'native' else f'cached_hold_{hold:03d}'
        for task in job['tasks']:
            for episode in range(job['episodes']):
                directory = output / arm / f'task_{task:02d}' / f'episode_{episode:04d}'
                record = json.loads((directory / 'episode.json').read_text())
                if (record.get('complete') is not True or record.get('protocol_sha256') != protocol_hash
                        or record.get('execution_mode') != mode or record.get('hold_steps') != hold
                        or record.get('task_id') != task or record.get('episode_index') != episode
                        or record.get('evaluation_budget_censored') is not False):
                    raise ValueError(f'Incomplete or mismatched episode: {directory}')
                if record.get('trajectory_sha256') != sha256(directory / 'trajectory.npz'):
                    raise ValueError(f'Corrupt episode trajectory: {directory}')
                if type(record.get('success')) is not bool:
                    raise ValueError(f'Invalid episode success: {directory}')
                observed_successes[(mode, hold, task)] += int(record['success'])
                episodes += 1
    for row in results:
        if row['successes'] != observed_successes[(row['execution_mode'], row['hold_steps'], row['task_id'])]:
            raise ValueError('Summary does not match saved episode successes.')
    paired = summary.get('native_vs_cached1', [])
    paired_keys = [(row['task_id'], row['episode_index']) for row in paired]
    expected_pairs = {(task, episode) for task in job['tasks'] for episode in range(job['episodes'])}
    if set(paired_keys) != expected_pairs or len(paired_keys) != len(expected_pairs):
        raise ValueError('Missing/duplicated native-versus-cached1 paired comparisons.')
    return dict(protocol_sha256=protocol_hash, summary_sha256=sha256(summary_path), verified_episodes=episodes)


def defaultdict_counts():
    # Keep the queue dependent only on the Python standard library.
    from collections import defaultdict
    return defaultdict(int)


def inspect_existing_jobs(root, jobs, manifest):
    pending = []
    completed = []
    manifest_path = root / 'queue/manifest.json'
    manifest_hash = sha256(manifest_path) if manifest_path.exists() else None
    for job in jobs:
        state_path = root / 'queue/job_records' / f'{job["job_id"]}.json'
        output = root / 'jobs' / job['job_id']
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get('job') != job or state.get('manifest_sha256') != manifest_hash:
                raise ValueError(f'Job record does not match this queue manifest: {job["job_id"]}')
            if state.get('status') != 'completed' or state.get('returncode') != 0:
                raise ValueError(f'Existing {state.get("status")} job requires attention; no automatic retry: {job["job_id"]}')
            verified = validate_completed(root, job, manifest)
            if state.get('validation') != verified:
                raise ValueError(f'Completed output changed after it was recorded: {job["job_id"]}')
            completed.append(job['job_id'])
        elif output.exists():
            raise ValueError(f'Output directory has no owned completion record: {output}')
        else:
            pending.append(job)
    state_path = root / 'queue/state.json'
    if pending and state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get('status') in ('running', 'failed', 'interrupted'):
            raise ValueError(f'Existing queue is {state["status"]}; inspect it instead of automatically resuming.')
    return pending, completed


def terminate_owned_child(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_one(root, job, manifest, stop, failed, dispatch_lock):
    record_path = root / 'queue/job_records' / f'{job["job_id"]}.json'
    process = None
    record = dict(job=job, status='starting', started_at=now(),
                  manifest_sha256=sha256(root / 'queue/manifest.json'),
                  command=job_command(root, job, manifest['python']),
                  log=str(root / 'queue/logs' / f'{job["job_id"]}.log'))
    try:
        with dispatch_lock:
            if stop.is_set() or failed.is_set():
                return dict(job_id=job['job_id'], status='not_started')
            verify_input_pins(manifest['input_pins'][job['job_id']])
            if stop.is_set() or failed.is_set():
                return dict(job_id=job['job_id'], status='not_started')
            output = root / 'jobs' / job['job_id']
            output.mkdir(exist_ok=False)
            write_json(record_path, record)
            with Path(record['log']).open('x') as log:
                process = subprocess.Popen(record['command'], cwd=root / 'evaluator_source',
                                           env=child_environment(), stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
            record.update(status='running', pid=process.pid)
            write_json(record_path, record)
        print(json.dumps(dict(status='started', job_id=job['job_id'], pid=process.pid)), flush=True)
        while process.poll() is None:
            if stop.wait(0.25):
                terminate_owned_child(process)
                break
        record['returncode'] = process.returncode
        if stop.is_set():
            record['status'] = 'interrupted'
        elif process.returncode != 0:
            record['status'] = 'failed'
            record['error'] = f'Evaluator exited with status {process.returncode}.'
        else:
            record['validation'] = validate_completed(root, job, manifest)
            record['status'] = 'completed'
    except Exception as error:
        if process is not None:
            terminate_owned_child(process)
        record.update(status='interrupted' if stop.is_set() else 'failed', error=str(error),
                      returncode=process.returncode if process is not None else None)
    finally:
        if process is not None and process.poll() is None:
            terminate_owned_child(process)
    if record['status'] != 'completed':
        with dispatch_lock:
            failed.set()
    record['finished_at'] = now()
    write_json(record_path, record)
    print(json.dumps(dict(status=record['status'], job_id=job['job_id'])), flush=True)
    return dict(job_id=job['job_id'], status=record['status'])


def execute_jobs(root, pending, completed, manifest, workers, *, stop=None, handle_signals=True):
    stop = stop or threading.Event()
    failed = threading.Event()
    dispatch_lock = threading.Lock()
    old_handlers = {}
    if handle_signals:
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, lambda _signum, _frame: stop.set())
    state = dict(protocol=QUEUE_PROTOCOL, status='running', pid=os.getpid(), started_at=now(),
                 workers=workers, completed=list(completed), results=[], pending=[j['job_id'] for j in pending])
    write_json(root / 'queue/state.json', state)
    remaining = iter(pending)
    futures = {}
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            try:
                def submit_next():
                    if stop.is_set() or failed.is_set():
                        return False
                    job = next(remaining, None)
                    if job is None:
                        return False
                    future = executor.submit(run_one, root, job, manifest, stop, failed, dispatch_lock)
                    futures[future] = job
                    return True
                for _ in range(workers):
                    if not submit_next():
                        break
                while futures:
                    done, _ = wait(futures, timeout=0.25, return_when=FIRST_COMPLETED)
                    for future in done:
                        job = futures.pop(future)
                        try:
                            result = future.result()
                        except Exception as error:
                            failed.set()
                            result = dict(job_id=job['job_id'], status='failed', error=str(error))
                        state['results'].append(result)
                        if result['status'] == 'completed':
                            state['completed'].append(job['job_id'])
                        if result['status'] != 'not_started':
                            state['pending'].remove(job['job_id'])
                    write_json(root / 'queue/state.json', state)
                    while len(futures) < workers and submit_next():
                        pass
            except BaseException:
                # Wake owned workers before ThreadPoolExecutor waits for them.
                stop.set()
                raise
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
    state['status'] = 'interrupted' if stop.is_set() else 'failed' if failed.is_set() else 'completed'
    state['finished_at'] = now()
    write_json(root / 'queue/state.json', state)
    return state


def run_queue(plan_path, output_root, *, workers=2, python=sys.executable, execute=False,
              evaluator_source=None, behavior_source=None, stop=None, handle_signals=True):
    _positive(workers, 'workers')
    jobs = load_plan(plan_path)
    root = Path(output_root).resolve()
    executable = shutil.which(str(python))
    if executable is None:
        raise ValueError(f'Python executable not found: {python}')
    # Preserve a virtualenv's invocation path even when its interpreter is a
    # symlink: resolving it can silently switch to the base environment.
    python = str(Path(executable).absolute())
    if not execute:
        manifest = prepare_manifest(root, jobs, python, execute=False,
                                    evaluator_source=evaluator_source, behavior_source=behavior_source)
        verify_campaign_sources(jobs)
        pending, completed = inspect_existing_jobs(root, jobs, manifest)
        return dict(status='ready' if pending else 'already_completed', workers=workers,
                    jobs=len(jobs), completed=completed, pending=[job['job_id'] for job in pending],
                    commands=[job_command(root, job, python) for job in pending], output_root=str(root))
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('A queue invocation is already running for this output root.') from error
        manifest = prepare_manifest(root, jobs, python, execute=True,
                                    evaluator_source=evaluator_source, behavior_source=behavior_source)
        verify_campaign_sources(jobs)
        pending, completed = inspect_existing_jobs(root, jobs, manifest)
        if not pending:
            return dict(status='already_completed', completed=completed, output_root=str(root))
        return execute_jobs(root, pending, completed, manifest, workers,
                            stop=stop, handle_signals=handle_signals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--python', default=sys.executable)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        result = run_queue(args.plan, args.output_root, workers=args.workers,
                           python=args.python, execute=args.execute)
        print(json_text(result), end='')
        return 130 if result['status'] == 'interrupted' else 1 if result['status'] == 'failed' else 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(json_text(dict(status='needs_attention', error=str(error))), end='')
        return 1


if __name__ == '__main__':
    sys.exit(main())
