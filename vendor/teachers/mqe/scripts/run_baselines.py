#!/usr/bin/env python3
"""Plan, execute, or summarize a declarative local study (standard library only).

Execution copies and hashes the actual source, including uncommitted changes.
Training uses that snapshot; Git HEAD alone is never claimed to identify dirty
code. GPUs have a configurable number of workers. Existing attempts are never
replaced.
"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import platform
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import statistics
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
_CHECKPOINT_HASHES = {}
_CHECKPOINT_LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def safe_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError(f'Unsafe identifier: {value!r}')
    return value


def load_study(path):
    return validate_study(json.loads(path.read_text()))


def validate_study(study):
    safe_name(study['study_id'])
    if study.get('common_agent'):
        raise ValueError('Use per-method recipes; global agent overrides are forbidden.')
    if not study['methods'] or not study['environments']:
        raise ValueError('Study must contain methods and environments.')
    for field in ('methods', 'environments'):
        order = study[field[:-1] + '_order']
        if len(order) != len(set(order)) or set(order) != set(study[field]):
            raise ValueError(f'Invalid explicit {field} order.')
    for name, method in study['methods'].items():
        safe_name(name)
        if method['agent'] not in ('gcbc', 'gcivl', 'gciql', 'qrl', 'crl', 'hiql', 'ota', 'coghp', 'mqe'):
            raise ValueError(f'Unsupported agent: {method["agent"]}')
        environments = method.get('environments', list(study['environments']))
        for field in ('environment_overrides', 'recipe_provenance'):
            if set(method[field]) != set(environments):
                raise ValueError(f'Every environment needs explicit {field}: {name}')
        if (not environments or len(environments) != len(set(environments))
                or set(environments) - set(study['environments'])):
            raise ValueError(f'Invalid environment scope for {name}')
        overrides = method.get('seeds_by_environment', {})
        if set(overrides) - set(environments):
            raise ValueError(f'Seed override outside environment scope for {name}')
        for seeds in [method['seeds'], *overrides.values()]:
            if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 for s in seeds):
                raise ValueError(f'Invalid seeds for {name}')
    for name, spec in study['environments'].items():
        safe_name(name)
        if spec:
            raise ValueError('Environment-wide agent overrides are forbidden.')
    protocol = study['protocol']
    allowed = {'train_steps', 'log_interval', 'eval_interval', 'save_interval', 'save_steps',
               'eval_episodes', 'eval_temperature', 'video_episodes', 'eval_on_cpu',
               'fixed_validation_batch', 'require_deterministic_gpu'}
    if set(protocol) - allowed:
        raise ValueError(f'Unknown protocol fields: {set(protocol) - allowed}')
    for field in ('train_steps', 'log_interval', 'eval_interval', 'save_interval', 'eval_episodes'):
        if type(protocol[field]) is not int or protocol[field] <= 0:
            raise ValueError(f'{field} must be a positive integer')
    steps = study['metric']['steps']
    if not steps or len(steps) != len(set(steps)):
        raise ValueError('Metric steps must be nonempty and unique.')
    for step in steps:
        if type(step) is not int or step <= 0 or step > protocol['train_steps'] or step % protocol['eval_interval']:
            raise ValueError(f'Metric step {step} is outside the evaluation schedule.')
    for step in protocol.get('save_steps', []):
        if type(step) is not int or not 0 < step <= protocol['train_steps']:
            raise ValueError(f'Invalid checkpoint step: {step}')
    saved = set(protocol.get('save_steps', [])) | set(
        range(protocol['save_interval'], protocol['train_steps'] + 1, protocol['save_interval']))
    if set(steps) - saved:
        raise ValueError('Every scoring step must have a retained checkpoint.')
    validate_hardware(study, study['hardware']['physical_gpus'], study['hardware']['workers_per_gpu'])
    return study


def select(values, requested, label):
    if requested is None:
        return list(values)
    chosen = requested.split(',')
    if not chosen or len(chosen) != len(set(chosen)) or set(chosen) - set(values):
        raise ValueError(f'Invalid {label}: {requested}; available: {",".join(values)}')
    return chosen


def plan(study, campaign, methods=None, environments=None, attempt=0):
    jobs = []
    for environment in select(study['environment_order'], environments, 'environments'):
        for method in select(study['method_order'], methods, 'methods'):
            spec = study['methods'][method]
            if environment not in spec.get('environments', study['environments']):
                continue
            agent = {**spec['overrides'], **spec['environment_overrides'][environment]}
            for seed in spec.get('seeds_by_environment', {}).get(environment, spec['seeds']):
                jobs.append(dict(method=method, environment=environment, seed=seed,
                                 agent_name=spec['agent'], agent=agent, attempt=attempt,
                                 recipe_provenance=spec['recipe_provenance'][environment],
                                 run_dir=str(campaign / 'runs' / method / environment
                                             / f'seed_{seed:03d}' / f'attempt_{attempt:03d}')))
    if study.get('seed_major_order', False):
        jobs.sort(key=lambda job: job['seed'])
    return jobs


def run_key(job):
    return f'{job["method"]}/{job["environment"]}/seed_{job["seed"]:03d}'


def selected_plan(study, campaign, methods=None, environments=None, attempt=None):
    """Preserve explicitly selected retries; never pick the best result automatically."""
    path = campaign / 'attempt_selection.json'
    selection = json.loads(path.read_text()) if path.exists() else {}
    all_jobs = plan(study, campaign)
    if set(selection) - {run_key(job) for job in all_jobs}:
        raise ValueError('Attempt selection contains unknown run identities.')
    if any(type(value) is not int or value < 0 for value in selection.values()):
        raise ValueError('Invalid selected attempt.')
    jobs = plan(study, campaign, methods, environments)
    for job in jobs:
        chosen = selection.get(run_key(job), 0) if attempt is None else attempt
        job['attempt'] = chosen
        job['run_dir'] = str(Path(job['run_dir']).parent / f'attempt_{chosen:03d}')
    return jobs


def retry_failed_jobs(jobs):
    """Plan a fresh attempt only for selected failed runs; never mutate files here."""
    result, retries = [], []
    for original in jobs:
        job = dict(original)
        directory = Path(job['run_dir'])
        if directory.exists():
            state = json.loads((directory / 'run.json').read_text())
            if state['status'] == 'failed':
                existing = [int(path.name.removeprefix('attempt_'))
                            for path in directory.parent.iterdir()
                            if re.fullmatch(r'attempt_[0-9]+', path.name)]
                chosen = max([job['attempt'], *existing]) + 1
                job['attempt'] = chosen
                job['run_dir'] = str(directory.parent / f'attempt_{chosen:03d}')
                retries.append(dict(run_key=run_key(job), previous_attempt=original['attempt'],
                                    new_attempt=chosen, previous_run_dir=str(directory),
                                    new_run_dir=job['run_dir'], previous_error=state.get('error')))
        result.append(job)
    return result, retries


def record_attempt_selection(study, campaign, jobs):
    selection = {run_key(job): job['attempt'] for job in selected_plan(study, campaign)}
    selection.update({run_key(job): job['attempt'] for job in jobs})
    write_json(campaign / 'attempt_selection.json', selection)


def flag_value(value):
    if isinstance(value, list):
        return ','.join(str(item) for item in value)
    return str(value)


def command(job, study, source, provenance, wandb_mode, dataset_root=None):
    agent_file = f'agents/{job["agent_name"]}.py'
    arguments = {
        **study['protocol'], 'run_dir': str(Path(job['run_dir']) / 'artifacts'),
        'run_group': job['method'], 'wandb_project': 'OfflineGCRLBaselines', 'wandb_mode': wandb_mode,
        'env_name': job['environment'], 'seed': job['seed'], 'require_gpu': True,
        'checkpoint_signature_required': True,
        'experiment_git_commit': provenance['git_commit'],
        'experiment_code_signature': provenance['code_signature'],
        'agent': agent_file,
    }
    if dataset_root is not None:
        arguments['dataset_dir'] = str(dataset_root)
    return [sys.executable, '-u', str(source / 'impls/main.py'),
            *[f'--{key}={flag_value(value)}' for key, value in arguments.items()],
            *[f'--agent.{key}={flag_value(value)}' for key, value in job['agent'].items()]]


def child_environment(source, dataset_root, gpu, seed):
    env = os.environ.copy()
    # Use one known numerical setup for every run, regardless of old shell scripts.
    env.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONPATH=f'{source}:{source / "impls"}', PYTHONHASHSEED=str(seed),
               PYTHONDONTWRITEBYTECODE='1', OGBENCH_DATASET_DIR=str(dataset_root),
               MPLCONFIGDIR=f'/tmp/offline-gcrl-baseline-mpl-{os.getuid()}',
               XLA_FLAGS='--xla_gpu_deterministic_ops', XLA_PYTHON_CLIENT_PREALLOCATE='false',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    # CUDA visibility does not select MuJoCo's EGL device. Keep rendering on
    # the requested physical GPU as well (CPU diagnostics retain their default).
    if gpu:
        env['MUJOCO_EGL_DEVICE_ID'] = gpu
    else:
        env.pop('MUJOCO_EGL_DEVICE_ID', None)
    for name in ('JAX_PLATFORMS', 'JAX_PLATFORM_NAME'):
        env.pop(name, None)
    return env


def dataset_inventory(study, root, hash_files=False):
    result = {}
    for environment in study['environments']:
        for suffix in ('.npz', '-val.npz'):
            path = root / (environment + suffix)
            stat = path.stat()  # A missing dataset is an error, never a skipped run/download.
            if not path.is_file() or stat.st_size == 0:
                raise ValueError(f'Empty or invalid dataset: {path}')
            record = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            if hash_files:
                record['sha256'] = digest(path)
            result[path.name] = record
    return result


def source_inventory(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args])
    names = git('ls-files', '-z', '--cached', '--others', '--exclude-standard').decode().split('\0')
    files = {}
    for name in sorted(set(filter(None, names))):
        if any(part in ('__pycache__', '.pytest_cache') for part in Path(name).parts):
            continue
        path = root / name
        if not path.exists():  # Record deleted tracked files in git_status, not in the snapshot.
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Source snapshot requires regular files: {path}')
        files[name] = digest(path)
    return dict(git_commit=git('rev-parse', 'HEAD').decode().strip(),
                git_branch=git('rev-parse', '--abbrev-ref', 'HEAD').decode().strip(),
                git_status=git('status', '--porcelain', '--untracked-files=all').decode(),
                original_worktree=str(root), files=files, code_signature=signature(files))


def verify_snapshot(source, provenance):
    actual = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
    if actual != provenance['files']:
        raise ValueError('Frozen source snapshot differs from its recorded file hashes.')


def freeze(campaign, study, datasets, source_root=None):
    manifest_path = campaign / 'campaign.json'
    if campaign.exists():
        manifest = json.loads(manifest_path.read_text())
        source = Path(manifest.get('source_dir', campaign / 'source'))
        if source_root is not None and source_root.resolve() != source.resolve():
            raise ValueError('Requested source directory differs from the frozen campaign.')
        if manifest['study'] != study or manifest['datasets'] != datasets:
            raise ValueError('Existing campaign has different study/data. Use a new run root.')
        verify_snapshot(source, manifest['source'])
        return source, manifest['source']
    source = source_root.resolve() if source_root is not None else campaign / 'source'
    if source.exists():
        raise ValueError(f'Source destination already exists: {source}')
    if source.is_relative_to(ROOT) or ROOT.is_relative_to(source):
        raise ValueError('Frozen source must be separate from the development tree.')
    provenance = source_inventory(ROOT)
    campaign.mkdir(parents=True, exist_ok=False)
    source.mkdir(parents=True, exist_ok=False)
    for name in provenance['files']:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
        target.chmod(0o444 | (target.stat().st_mode & 0o111))
    verify_snapshot(source, provenance)
    if source != campaign / 'source':
        (campaign / 'source').symlink_to(source, target_is_directory=True)
    # Persist the complete study even when this invocation selects only some jobs.
    write_json(manifest_path, dict(created_at=now(), study=study, datasets=datasets,
                                   source=provenance, source_dir=str(source), study_signature=signature(study),
                                   environment_source='CoGHP vendored ogbench, frozen in source/ogbench',
                                   runtime=runtime_inventory()))
    return source, provenance


def trusted_gpu_executables(paths):
    """Explicit executable allowlist, restricted to administrator-owned binaries."""
    result = []
    for value in paths:
        path = Path(value)
        if not path.is_absolute():
            raise ValueError(f'Allowed GPU executable must be absolute: {value}')
        path = path.resolve(strict=True)
        info = path.stat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0
                or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
                or not info.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)):
            raise ValueError(f'Allowed GPU executable must be root-owned, executable and not group/world-writable: {path}')
        if str(path) not in result:
            result.append(str(path))
    return tuple(result)


def process_has_exited(pid):
    try:
        Path(f'/proc/{pid}').stat()
    except FileNotFoundError:
        return True
    except OSError:
        return False  # Permission errors are not evidence of process exit.
    return False


def gpu_process_is_allowed(pid, reported_path, allowed_executables):
    if not str(pid).isdigit() or int(pid) <= 0 or reported_path not in allowed_executables:
        return False
    # Recheck ownership/permissions on every launch, including after app updates.
    try:
        verified = trusted_gpu_executables([reported_path])
    except (OSError, ValueError):
        return False
    if verified != (reported_path,):
        return False
    try:
        return str(Path(f'/proc/{pid}/exe').resolve(strict=True)) == reported_path
    except PermissionError:
        # Root-owned remote-desktop sessions may hide /proc/exe from our user.
        # Permit only an exact driver-reported path, a root process, and exact argv0
        # for the administrator-owned executable already verified above.
        try:
            status = Path(f'/proc/{pid}/status').read_text()
            uid_lines = [line.split()[1:] for line in status.splitlines() if line.startswith('Uid:')]
            argv0 = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0', 1)[0]
            return uid_lines == [['0', '0', '0', '0']] and argv0 == os.fsencode(reported_path)
        except OSError:
            return False
    except OSError:
        return False


def operational_launcher_identity(allowed_executables):
    path = Path(__file__).resolve()
    return dict(path=str(path), sha256=digest(path),
                gpu_allow_policy=dict(allowed_executables=list(allowed_executables),
                    matching='exact NVML path and live proc/exe; root-only exact argv0 fallback if proc/exe permission denied'))


def check_gpu_occupancy(gpus, allowed_processes=None, owned_processes=None, allowed_executables=()):
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader'], text=True)
    devices = {row[0].strip(): (row[1].strip(), row[2].strip()) for row in csv.reader(output.splitlines())}
    if set(gpus) - set(devices):
        raise ValueError(f'Requested GPU IDs absent from nvidia-smi: {gpus}')
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'], text=True)
    selected = {devices[gpu][0] for gpu in gpus}
    gpu_by_uuid = {devices[gpu][0]: gpu for gpu in gpus}
    allowed_processes = allowed_processes or {}
    occupied = []
    for line in processes.splitlines():
        row = [part.strip() for part in next(csv.reader([line]))]
        if row[0] not in selected:
            continue
        # Exact PID AND executable matching, never a blanket occupancy bypass.
        if len(row) >= 3 and allowed_processes.get(row[1]) == row[2]:
            continue
        # Live children of this launcher may share their assigned GPU. Verify
        # /proc's executable instead of NVIDIA's sometimes-symlinked name.
        if len(row) >= 3 and owned_processes is not None and owned_processes.owns(gpu_by_uuid[row[0]], row[1]):
            continue
        if len(row) >= 3 and gpu_process_is_allowed(row[1], row[2], allowed_executables):
            continue
        if len(row) >= 2 and row[1].isdigit() and int(row[1]) > 0 and process_has_exited(row[1]):
            continue  # The NVML snapshot raced a process exit.
        occupied.append(line)
    if occupied:
        raise ValueError('Selected GPUs already have compute processes: ' + '; '.join(occupied))
    return devices


class GPUProcessRegistry:
    """Serialize occupancy checks and launches; recognize only live own children."""

    def __init__(self, allowed_processes=None, allowed_executables=()):
        self.allowed_executables = tuple(allowed_executables)
        self.allowed_processes = dict(allowed_processes or {})
        self._lock = threading.RLock()
        self._processes = {}

    def owns(self, gpu, pid):
        with self._lock:
            record = self._processes.get(str(pid))
            if record is None:
                return False
            process, assigned_gpu, executable = record
            if assigned_gpu != gpu or process.poll() is not None:
                return False
            try:
                return Path(f'/proc/{process.pid}/exe').resolve(strict=True) == executable
            except OSError:
                # A disappearing process or inaccessible executable is not an
                # ownership proof. Keep the occupancy check conservative.
                return False

    def spawn(self, gpu, cmd, **popen_kwargs):
        executable = Path(cmd[0])
        if not executable.is_absolute():
            raise ValueError('Managed GPU child executable must be an absolute path.')
        executable = executable.resolve(strict=True)
        with self._lock:
            check_gpu_occupancy([gpu], self.allowed_processes, owned_processes=self,
                                allowed_executables=self.allowed_executables)
            process = subprocess.Popen(cmd, **popen_kwargs)
            self._processes[str(process.pid)] = (process, gpu, executable)
            return process

    def unregister(self, process):
        with self._lock:
            record = self._processes.get(str(process.pid))
            if record is not None and record[0] is process:
                del self._processes[str(process.pid)]


def check_gpus(gpus, dataset_root, source, allowed_processes=None, allowed_executables=()):
    devices = check_gpu_occupancy(gpus, allowed_processes, allowed_executables=allowed_executables)
    probe = ('import jax, ogbench, pathlib; '
             'assert jax.default_backend() == "gpu", jax.devices(); '
             'assert pathlib.Path(ogbench.__file__).resolve().is_relative_to(pathlib.Path.cwd().parent); '
             'print(jax.devices())')
    for gpu in gpus:
        result = subprocess.run([sys.executable, '-c', probe], cwd=source / 'impls',
                                env=child_environment(source, dataset_root, gpu, 0),
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise ValueError(f'JAX GPU {gpu} preflight failed:\n{result.stderr}\n{result.stdout}')
        print(f'GPU {gpu}: {devices[gpu][1]} {result.stdout.strip()}', flush=True)


def read_metric(path, metric):
    wanted = metric['steps']
    values = {}
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'step', metric['column']} <= set(reader.fieldnames or []):
            raise ValueError(f'Missing metric/step column: {path}')
        for row in reader:
            step = int(row['step'])
            if step not in wanted:
                continue
            if step in values:
                raise ValueError(f'Duplicate evaluation step {step}: {path}')
            value = float(row[metric['column']])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid success rate at {step}: {value}')
            values[step] = value
    if set(values) != set(wanted):
        raise ValueError(f'Missing evaluation steps {sorted(set(wanted) - set(values))}: {path}')
    return dict(values={str(step): values[step] for step in wanted}, mean=statistics.mean(values.values()))


def checkpoint_digest(path):
    # Reports are regenerated after every completed run. Rehash only when inode,
    # size, mtime or ctime changes, avoiding repeated reads of all large states.
    stat = path.stat()
    key = (str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    with _CHECKPOINT_LOCK:
        if key not in _CHECKPOINT_HASHES:
            _CHECKPOINT_HASHES[key] = digest(path)
        return _CHECKPOINT_HASHES[key]


def validate_completed(job, study):
    artifacts = Path(job['run_dir']) / 'artifacts'
    flags = json.loads((artifacts / 'flags.json').read_text())
    if flags['env_name'] != job['environment'] or flags['seed'] != job['seed']:
        raise ValueError(f'Run identity mismatch: {artifacts}')
    if flags['agent']['agent_name'] != job['agent_name']:
        raise ValueError(f'Agent implementation mismatch: {artifacts}')
    if flags.get('eval_tasks') is not None or flags.get('eval_gaussian') is not None:
        raise ValueError(f'Expected all evaluation tasks and no added action noise: {artifacts}')
    metadata = json.loads((artifacts.parent / 'run.json').read_text())
    if metadata.get('job_signature') != signature(job) or metadata.get('study_signature') != signature(study):
        raise ValueError(f'Run configuration identity mismatch: {artifacts}')
    if (flags.get('experiment_code_signature') != metadata['source_signature']
            or flags.get('experiment_git_commit') != metadata['git_commit']):
        raise ValueError(f'Checkpoint provenance mismatch: {artifacts}')
    for key, value in job['agent'].items():
        if flags['agent'].get(key) != value:
            raise ValueError(f'Agent config mismatch for {key}: {artifacts}')
    for key, value in study['protocol'].items():
        actual = flags[key]
        if key == 'save_steps':
            actual = [int(step) for step in actual]
        if actual != value:
            raise ValueError(f'Protocol mismatch for {key}: {artifacts}')
    identity = dict(config=flags['agent'], environment=job['environment'], seed=job['seed'])
    expected_metadata = dict(schema_version=1, **identity, configuration_signature=signature(identity),
                             git_commit=metadata['git_commit'], code_signature=metadata['source_signature'])
    completion = json.loads((artifacts / 'completion.json').read_text())
    if (completion['status'] != 'completed' or completion['final_step'] != study['protocol']['train_steps']
            or completion['metadata'] != expected_metadata):
        raise ValueError(f'Training completion record mismatch: {artifacts}')
    checkpoint_steps = set(study['protocol'].get('save_steps', []))
    checkpoint_steps.update(range(study['protocol']['save_interval'],
                                  study['protocol']['train_steps'] + 1,
                                  study['protocol']['save_interval']))
    for step in checkpoint_steps:
        checkpoint = artifacts / f'params_{step}.pkl'
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise ValueError(f'Missing checkpoint at {step}: {artifacts}')
        record = json.loads((artifacts / f'checkpoint_{step}.json').read_text())
        if (record['step'] != step or record['file'] != checkpoint.name
                or record['bytes'] != checkpoint.stat().st_size or record['metadata'] != expected_metadata):
            raise ValueError(f'Checkpoint metadata mismatch at {step}: {artifacts}')
        if checkpoint_digest(checkpoint) != record['sha256']:
            raise ValueError(f'Checkpoint checksum mismatch at {step}: {artifacts}')
    return read_metric(artifacts / 'eval.csv', study['metric'])



def terminate_child(process):
    """Stop a process group created by this launcher, and reap its direct child."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_one(job, gpu, study, source, provenance, dataset_root, wandb_mode, stop,
            launch_registry=None, operational_launcher=None):
    run_dir = Path(job['run_dir'])
    run_dir.mkdir(parents=True, exist_ok=False)
    cmd = command(job, study, source, provenance, wandb_mode, dataset_root)
    env = child_environment(source, dataset_root, gpu, job['seed'])
    env['MPLCONFIGDIR'] = str(run_dir / 'mplconfig')
    metadata = dict(job, study_signature=signature(study), job_signature=signature(job), status='running', started_at=now(), physical_gpu=gpu, command=cmd,
                    source_signature=provenance['code_signature'], source_dir=str(source),
                    git_commit=provenance['git_commit'], python=sys.executable,
                    runtime_environment={k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
                        'PYTHONPATH', 'PYTHONHASHSEED', 'OGBENCH_DATASET_DIR', 'XLA_FLAGS',
                        'XLA_PYTHON_CLIENT_PREALLOCATE', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                        'MUJOCO_EGL_DEVICE_ID', 'MUJOCO_GL', 'PYOPENGL_PLATFORM', 'MPLCONFIGDIR')})
    if operational_launcher is not None:
        metadata['operational_launcher'] = operational_launcher
    write_json(run_dir / 'run.json', metadata)
    print(f'START GPU={gpu} {job["method"]} {job["environment"]} seed={job["seed"]}', flush=True)
    try:
        with (run_dir / 'stdout.log').open('x') as log:
            options = dict(cwd=source / 'impls', env=env, stdout=log,
                           stderr=subprocess.STDOUT, start_new_session=True)
            process = (subprocess.Popen(cmd, **options) if launch_registry is None
                       else launch_registry.spawn(gpu, cmd, **options))
            try:
                metadata['pid'] = process.pid
                write_json(run_dir / 'run.json', metadata)
                while process.poll() is None:
                    if stop.wait(0.25):
                        terminate_child(process)
                        break
                metadata['returncode'] = process.returncode
            finally:
                # Also reap a child if recording metadata or polling fails.
                try:
                    if process.poll() is None:
                        terminate_child(process)
                finally:
                    if launch_registry is not None:
                        launch_registry.unregister(process)
        if stop.is_set():
            metadata['status'] = 'cancelled'
        elif process.returncode != 0:
            metadata['status'] = 'failed'
        else:
            metadata['metric'] = validate_completed(job, study)
            metadata['status'] = 'completed'
            metadata['training_finished_at'] = now()
    except Exception as error:
        metadata.update(status='failed', error=str(error))
    metadata['finished_at'] = now()
    write_json(run_dir / 'run.json', metadata)
    print(f'{metadata["status"].upper()} {run_dir}', flush=True)
    return int(metadata['status'] != 'completed')


def dispatch(jobs, gpus, runner, stop, workers_per_gpu=1, failure_event=None):
    if type(workers_per_gpu) is not int or workers_per_gpu <= 0:
        raise ValueError('workers_per_gpu must be a positive integer')
    pending = queue.Queue()
    failed = failure_event if failure_event is not None else threading.Event()
    for job in jobs:
        pending.put(job)

    def worker(gpu):
        while not stop.is_set() and not failed.is_set():
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return 0
            try:
                if runner(job, gpu):
                    failed.set()  # Let in-flight runs finish, but do not dispatch more jobs.
                    return 1
            except Exception:
                failed.set()
                raise
            finally:
                pending.task_done()
        return 1

    with ThreadPoolExecutor(max_workers=len(gpus) * workers_per_gpu) as pool:
        futures = [pool.submit(worker, gpu) for gpu in gpus for _ in range(workers_per_gpu)]
        return int(any([future.result() for future in futures]))


def validate_hardware(study, gpus, workers_per_gpu):
    if (not gpus or len(gpus) != len(set(gpus))
            or any(not isinstance(g, str) or not re.fullmatch(r'0|[1-9][0-9]*', g) for g in gpus)):
        raise ValueError('GPUs must be unique physical GPU indices.')
    if type(workers_per_gpu) is not int or workers_per_gpu <= 0:
        raise ValueError('workers_per_gpu must be a positive integer')
    requested = dict(physical_gpus=gpus, workers_per_gpu=workers_per_gpu)
    if requested != study['hardware']:
        raise ValueError(f'Hardware differs from declared study: {requested} != {study["hardware"]}')


def collect_results(jobs, study):
    results, summaries, grouped = [], [], {}
    for job in sorted(jobs, key=lambda j: (j['environment'], j['method'], j['seed'])):
        row = {key: job[key] for key in ('method', 'environment', 'seed', 'attempt', 'run_dir')}
        row.update(recipe_kind=job['recipe_provenance']['kind'], status='incomplete', error='', mean_success='')
        for step in study['metric']['steps']:
            row[f'success_{step}'] = ''
        try:
            state = json.loads((Path(job['run_dir']) / 'run.json').read_text())
            if state['status'] != 'completed':
                row['status'] = state['status']
                raise ValueError(f'status={state["status"]}')
            metric = validate_completed(job, study)
            row.update(status='completed', mean_success=metric['mean'])
            row.update({f'success_{step}': value for step, value in metric['values'].items()})
            grouped.setdefault((job['method'], job['environment']), []).append((job['seed'], metric['mean']))
        except (OSError, ValueError, KeyError) as error:
            row['error'] = str(error)
        results.append(row)
    for method, environment in sorted({(job['method'], job['environment']) for job in jobs}):
        values = grouped.get((method, environment), [])
        spec = study['methods'][method]
        expected = spec.get('seeds_by_environment', {}).get(environment, spec['seeds'])
        complete = len(values) == len(expected) and {seed for seed, _ in values} == set(expected)
        scores = [score for _, score in values]
        summaries.append(dict(method=method, environment=environment,
                              recipe_kind=study['methods'][method]['recipe_provenance'][environment]['kind'],
                              status='completed' if complete else 'incomplete',
                              completed_seeds=len(values), expected_seeds=len(expected),
                              mean_success=statistics.mean(scores) if complete else '',
                              sample_sd=statistics.stdev(scores) if complete and len(scores) > 1 else ''))
    return results, summaries


def summarize(jobs, study, output=None, campaign=None):
    results, summaries = collect_results(jobs, study)
    print('method | environment | seed | status | mean (%)', file=output)
    for row in results:
        score = f'{100 * row["mean_success"]:.2f}' if row['status'] == 'completed' else row['error']
        print(f'{row["method"]} | {row["environment"]} | {row["seed"]} | {row["status"]} | {score}', file=output)
    print('\nAcross-seed summaries (sample SD; incomplete groups are not scored):', file=output)
    for row in summaries:
        if row['status'] == 'completed':
            sd = f'{100 * row["sample_sd"]:.2f}' if row['sample_sd'] != '' else 'N/A'
            score = f'{100 * row["mean_success"]:.2f} | SD={sd}'
        else:
            score = 'INCOMPLETE'
        print(f'{row["method"]} | {row["environment"]} | seeds={row["completed_seeds"]}/{row["expected_seeds"]} | {score}', file=output)
    if campaign is not None:
        for name, rows in (('results.csv', results), ('summary.csv', summaries)):
            temporary = campaign / (name + '.tmp')
            with temporary.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(campaign / name)
    return int(any(row['status'] != 'completed' for row in results))


def publish_results(jobs, study, campaign):
    report = io.StringIO()
    summarize(jobs, study, output=report, campaign=campaign)
    temporary = campaign / 'results.txt.tmp'
    temporary.write_text(report.getvalue())
    temporary.replace(campaign / 'results.txt')


def runtime_inventory():
    result = dict(python=sys.executable, python_version=sys.version, platform=platform.platform())
    packages = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], text=True, capture_output=True, timeout=60)
    if packages.returncode:
        raise ValueError(f'Cannot record dependency versions: {packages.stderr}')
    result['pip_freeze'] = packages.stdout.splitlines()
    return result


def pending_jobs(jobs, study):
    pending = []
    for job in jobs:
        run_dir = Path(job['run_dir'])
        if run_dir.exists():
            state = json.loads((run_dir / 'run.json').read_text())
            if state['status'] != 'completed':
                raise ValueError(f'Existing {state["status"]} attempt: {run_dir}. '
                                 'Select explicit --attempt N and filters to retry; no automatic overwrite/resume.')
            validate_completed(job, study)
        else:
            pending.append(job)
    return pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, help='Study JSON; optional for an existing frozen campaign.')
    parser.add_argument('--run-root', type=Path, required=True, help='An external campaign directory.')
    parser.add_argument('--source-root', type=Path, help='Optional separate frozen source directory.')
    parser.add_argument('--dataset-root', type=Path, default=Path('/data/qijunrong/06-RL/offline-rl/data/raw_ogbench'))
    parser.add_argument('--gpus', default='0', help='Must match the physical GPUs declared by the study.')
    parser.add_argument('--workers-per-gpu', type=int, default=2,
                        help='Must match the study; navigation baseline uses two concurrent GPU 0 processes.')
    parser.add_argument('--allow-gpu-executable', action='append', default=[], metavar='ABSOLUTE_PATH',
                        help='Permit this exact trusted executable on the GPU, verifying each live process identity.')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Select a fresh attempt only for failed selected runs; keep completed and unstarted runs unchanged.')
    parser.add_argument('--methods', help='Comma-separated method IDs from the study.')
    parser.add_argument('--environments', help='Comma-separated complete environment IDs.')
    parser.add_argument('--attempt', type=int, help='Select this attempt explicitly; default retains the campaign selection (initially 0). Never overwrites earlier attempts.')
    parser.add_argument('--wandb-mode', choices=('offline', 'disabled'), default='offline')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--dry-run', action='store_true', help='Read-only plan; no visible GPU required.')
    modes.add_argument('--execute', action='store_true')
    modes.add_argument('--prepare', action='store_true', help='Hash data and freeze code without starting training.')
    modes.add_argument('--summarize', action='store_true', help='Print exact-step results without modifying files.')
    args = parser.parse_args(argv)
    if args.retry_failed and (args.attempt is not None or not (args.execute or args.dry_run)):
        parser.error('--retry-failed requires --execute or --dry-run and cannot be combined with --attempt.')
    allowed_executables = trusted_gpu_executables(args.allow_gpu_executable)
    operational_launcher = operational_launcher_identity(allowed_executables)
    campaign, dataset_root = args.run_root.resolve(), args.dataset_root.resolve()
    if args.attempt is not None and args.attempt < 0:
        raise ValueError('--attempt must be non-negative')
    manifest_path = campaign / 'campaign.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if args.study is None and manifest is None:
        parser.error('--study is required for a new campaign.')
    study = validate_study(manifest['study']) if args.study is None else load_study(args.study)
    if manifest is not None and study != manifest['study']:
        raise ValueError('Study differs from campaign.json; use the frozen study or a new run root.')
    jobs = selected_plan(study, campaign, args.methods, args.environments, args.attempt)
    retries = []
    if args.retry_failed:
        jobs, retries = retry_failed_jobs(jobs)
    if not jobs:
        raise ValueError('No runs selected.')
    if args.summarize:
        return summarize(jobs, study)
    gpus = args.gpus.split(',')
    validate_hardware(study, gpus, args.workers_per_gpu)
    if campaign.is_relative_to(ROOT):
        raise ValueError('Place --run-root outside the development/snapshot source directory.')
    source = (Path(manifest.get('source_dir', campaign / 'source')) if manifest is not None
              else (args.source_root.resolve() if args.source_root else campaign / 'source'))
    if args.source_root is not None and args.source_root.resolve() != source.resolve():
        raise ValueError('Requested source directory differs from the frozen campaign.')
    datasets = dataset_inventory(study, dataset_root)
    pending = pending_jobs(jobs, study)
    print(f'Study={study["study_id"]} total={len(jobs)} completed={len(jobs)-len(pending)} pending={len(pending)}')
    print(f'GPUs={gpus}; workers/GPU={args.workers_per_gpu}; max concurrent runs={len(gpus) * args.workers_per_gpu}; Python={sys.executable}')
    print(f'Protocol={json.dumps(study["protocol"])}\nMetric={study["metric"]}')
    print(f'Datasets={len(datasets)} files; output={campaign}')
    print(f'Allowed GPU executables={list(allowed_executables)}; failed runs selected for retry={len(retries)}')
    preview = manifest['source'] if manifest is not None else dict(git_commit='<recorded-at-execution>', code_signature='<source-snapshot-sha256>')
    if args.dry_run:
        for job in pending:
            print(shlex.join(command(job, study, source, preview, args.wandb_mode, dataset_root)))
        print('DRY RUN: no files written or training started; GPU availability and dataset SHA256 not checked.')
        return 0
    # Lock before creating/freezing the campaign, so launchers cannot race preparation.
    campaign.parent.mkdir(parents=True, exist_ok=True)
    lock_path = campaign.parent / f'.{campaign.name}.launcher.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another launcher owns this campaign.') from error
        jobs = selected_plan(study, campaign, args.methods, args.environments, args.attempt)
        if args.retry_failed:
            jobs, retries = retry_failed_jobs(jobs)
        pending = pending_jobs(jobs, study)
        if not args.prepare and pending:
            print('Checking GPU occupancy...', flush=True)
            check_gpu_occupancy(gpus, allowed_executables=allowed_executables)
        print('Hashing datasets and freezing actual source...', flush=True)
        datasets = dataset_inventory(study, dataset_root, hash_files=True)
        source, provenance = freeze(campaign, study, datasets, args.source_root)
        print(f'Frozen source={source} Git={provenance["git_commit"]} signature={provenance["code_signature"]}', flush=True)
        if not args.prepare:
            record_attempt_selection(study, campaign, jobs)
        report_jobs = selected_plan(study, campaign)
        publish_results(report_jobs, study, campaign)
        if args.prepare:
            print('PREPARED: source/data recorded; no training started.', flush=True)
            return 0
        if not pending:
            return 0
        print('Checking JAX on assigned GPU using frozen source...', flush=True)
        check_gpus(gpus, dataset_root, source, allowed_executables=allowed_executables)
        launcher = dict(started_at=now(), launcher_pid=os.getpid(), physical_gpus=gpus,
                        workers_per_gpu=args.workers_per_gpu,
                        max_concurrent_runs=len(gpus) * args.workers_per_gpu,
                        study_signature=signature(study), selected_jobs=len(jobs), pending_jobs=len(pending),
                        runtime=runtime_inventory(), operational_launcher=operational_launcher,
                        retry_failed=args.retry_failed, retries=retries)
        history = campaign / 'launchers'
        history.mkdir(exist_ok=True)
        history_path = history / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{os.getpid()}.json'
        write_json(history_path, launcher)
        write_json(campaign / 'launcher_runtime.json', launcher)
        stop, failed, report_lock = threading.Event(), threading.Event(), threading.Lock()
        previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            def run_and_report(job, gpu):
                result = run_one(job, gpu, study, source, provenance, dataset_root,
                                 args.wandb_mode, stop, launch_registry=launch_registry,
                                 operational_launcher=operational_launcher)
                if result:
                    failed.set()  # Stop dispatch before potentially expensive report validation.
                with report_lock:
                    publish_results(report_jobs, study, campaign)
                return result
            launch_registry = GPUProcessRegistry(allowed_executables=allowed_executables)
            result = dispatch(pending, gpus, run_and_report, stop, workers_per_gpu=args.workers_per_gpu, failure_event=failed)
            launcher.update(finished_at=now(), returncode=result, status='completed' if not result else 'stopped')
            write_json(history_path, launcher)
            write_json(campaign / 'launcher_runtime.json', launcher)
            return result
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(2)
