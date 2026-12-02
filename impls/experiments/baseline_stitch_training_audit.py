"""Readback and reporting for registered Giant-Stitch training campaigns."""
import os
from pathlib import Path
import pickle
import re

import numpy as np

from impls.runtime.queue import Job
from impls.experiments import baseline_training as training
from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, write


PARITY_STANDARD = 'bitwise equality for every persisted state leaf'


def _signed_state(checkpoint):
    checkpoint = Path(checkpoint)
    step = int(checkpoint.stem.removeprefix('params_'))
    sidecar = read(checkpoint.with_name(f'checkpoint_{step}.json'))
    if (sidecar['step'], sidecar['file'], sidecar['bytes'], sidecar['sha256']) != (
            step, checkpoint.name, checkpoint.stat().st_size, sha(checkpoint)):
        raise ValueError(f'Signed checkpoint bytes differ at {checkpoint}')
    with checkpoint.open('rb') as stream:
        payload = pickle.load(stream)
    if (payload['step'], payload['metadata']) != (step, sidecar['metadata']):
        raise ValueError(f'Signed checkpoint payload identity differs at {checkpoint}')
    network = payload['agent']['network']
    counts = _optimizer_counts(network['opt_state'])
    if int(network['step']) != step + 1 or not counts or any(count != step for count in counts):
        raise ValueError(f'Network or optimizer update count differs at {checkpoint}')
    return payload, sidecar['sha256']


def _optimizer_counts(value):
    if not isinstance(value, dict):
        return []
    return [count for key, child in value.items()
            for count in ([int(child)] if key == 'count' else _optimizer_counts(child))]


def _equal_leaves(left, right, field):
    if type(left) is not type(right):
        raise ValueError(f'Checkpoint state type differs at {field}')
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f'Checkpoint state keys differ at {field}')
        return sum(_equal_leaves(left[key], right[key], f'{field}/{key}') for key in left)
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f'Checkpoint state length differs at {field}')
        return sum(_equal_leaves(a, b, f'{field}/{i}') for i, (a, b) in enumerate(zip(left, right)))
    if isinstance(left, (np.ndarray, np.generic, float, complex)):
        a, b = np.asarray(left), np.asarray(right)
        equal = a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    else:
        equal = left == right
    if not equal:
        raise ValueError(f'Checkpoint state differs at {field}')
    return 1


def _probe_evidence(checkpoint):
    artifacts = Path(checkpoint).resolve().parent
    attempt = artifacts.parent
    flags = read(artifacts/'flags.json')
    runtime = read(artifacts/'reproducibility.json')
    worker = read(attempt/'worker.json')
    log = (attempt/'stdout.log').read_text(errors='replace')
    updates = [int(step) for step in re.findall(r'UPDATE_OK step=(\d+)', log)]
    if not updates or worker['gpu'] != runtime['cuda_visible_devices'] or runtime['jax_backend'] != 'gpu':
        raise ValueError(f'Probe lacks native updates or expected GPU evidence at {attempt}')
    return flags, runtime, updates


def audit_resume_parity(reference_file, resumed_file, *, restore_file=None):
    """Verify a native signed scratch/split/resumed comparison on the same GPU."""
    reference_file, resumed_file = Path(reference_file), Path(resumed_file)
    reference, reference_hash = _signed_state(reference_file)
    resumed, resumed_hash = _signed_state(resumed_file)
    if reference.keys() != resumed.keys():
        raise ValueError('Checkpoint payload fields differ in the resume comparison')
    leaves = {key: _equal_leaves(reference[key], resumed[key], key) for key in reference}
    ref_flags, ref_runtime, ref_updates = _probe_evidence(reference_file)
    res_flags, res_runtime, res_updates = _probe_evidence(resumed_file)
    budget, boundary = resumed['step'], res_flags['restore_epoch']
    if not isinstance(boundary, int) or not 0 < boundary < budget or not res_flags['restore_path']:
        raise ValueError('Resume probe did not load a checkpoint before the comparison endpoint')
    actual_restore = Path(res_flags['restore_path']).resolve()/f'params_{boundary}.pkl'
    if restore_file is not None and Path(restore_file).resolve() != actual_restore:
        raise ValueError('Resume probe loaded a different checkpoint than the registered split')
    split, split_hash = _signed_state(actual_restore)
    split_flags, split_runtime, split_updates = _probe_evidence(actual_restore)
    if (ref_flags['restore_epoch'], ref_flags['restore_path'], split_flags['restore_epoch'],
            split_flags['restore_path'], ref_updates[0], split_updates[0], res_updates[0]) != (
            None, None, None, None, 1, 1, boundary+1):
        raise ValueError('Probe logs do not prove scratch initialization and the first resumed update')
    if (split['step'], split['metadata'], ref_flags['train_steps'], split_flags['train_steps'],
            res_flags['train_steps']) != (boundary, reference['metadata'], budget, boundary, budget):
        raise ValueError('Probe budgets or checkpoint identities differ')
    runtime_fields = ('seed', 'python_version', 'package_versions', 'platform', 'jax_backend',
                      'jax_devices', 'dataset_dir', 'cuda_visible_devices', 'xla_flags',
                      'pythonhashseed', 'fixed_validation_batch', 'data_sizes', 'train_dataset_seed',
                      'validation_dataset_seed', 'environment_seed', 'eval_seed')
    for key in runtime_fields:
        if ref_runtime[key] != res_runtime[key] or ref_runtime[key] != split_runtime[key]:
            raise ValueError(f'Probe runtime differs at {key}')
    return dict(passed=True, comparison=PARITY_STANDARD, updates=budget, split_updates=boundary,
                gpu_uuid=ref_runtime['cuda_visible_devices'], seed=ref_runtime['seed'],
                reference=str(reference_file), reference_sha256=reference_hash,
                resumed=str(resumed_file), resumed_sha256=resumed_hash,
                restore=str(actual_restore), restore_sha256=split_hash, matched_leaves=leaves,
                first_updates=dict(reference=1, split=1, resumed=boundary+1))


def audit_gpu_overlap(samples, workers):
    """Require native trainers on separate physical devices in the same sample."""
    by_gpu = {worker['gpu']: worker for worker in workers}
    if (len(workers) != 2 or len(by_gpu) != 2 or len({w['pid'] for w in workers}) != 2
            or {w['seed'] for w in workers} != {1, 2}
            or 'humanoid' not in {w['body'] for w in workers}):
        raise ValueError('Dual-device preflight must include both seeds and Humanoid on separate devices')
    evidence = {gpu: [] for gpu in by_gpu}
    overlap_host = []
    overlap_rss = []
    for sample in samples:
        devices = sample.get('devices', [])
        observations = {}
        for device in devices:
            uuid = device['uuid']
            owners = [p for p in device['compute'] if p['pid'] in {w['pid'] for w in workers}]
            if len(owners) > 1 or (owners and (uuid not in by_gpu or owners[0]['pid'] != by_gpu[uuid]['pid'])):
                raise ValueError(f'Trainer on the wrong GPU or shared GPU in sample {sample["at"]}')
            if owners:
                observations[uuid] = dict(physical_gpu=device['index'],
                                          used_mib=owners[0]['memory_mib'],
                                          rss_kib=owners[0].get('rss_kib'),
                                          total_used_mib=device['memory_used_mib'],
                                          free_mib=device['memory_free_mib'])
        if set(observations) == set(by_gpu) and {x['physical_gpu'] for x in observations.values()} == {0, 1}:
            overlap_host.append(sample['memory_available_kib'])
            if all(obs['rss_kib'] is not None for obs in observations.values()):
                overlap_rss.append(sum(obs['rss_kib'] for obs in observations.values()))
            for uuid, observation in observations.items():
                evidence[uuid].append(observation)
    if not overlap_host:
        raise ValueError('No simultaneous native trainer PIDs on physical GPU 0 and 1 were sampled')
    return dict(passed=True, overlap_samples=len(overlap_host), min_host_available_kib=min(overlap_host),
                peak_combined_trainer_rss_kib=max(overlap_rss, default=None),
                workers=[dict(worker, physical_gpu=evidence[gpu][0]['physical_gpu'],
                              peak_process_gpu_mib=max((x['used_mib'] for x in evidence[gpu]
                                                        if x['used_mib'] is not None), default=None),
                              peak_gpu_used_mib=max(x['total_used_mib'] for x in evidence[gpu]),
                              min_gpu_free_mib=min(x['free_mib'] for x in evidence[gpu]))
                         for gpu, worker in by_gpu.items()])


def audit_cross_seed_rejection(root, checkpoint_file, body, method, seed):
    """Exercise the same signed checkpoint validator used by the launcher."""
    plan = read(Path(root)/'training_plan.json')
    path = Path(checkpoint_file)
    step = int(path.stem.removeprefix('params_'))
    template, data = plan['templates'][f'{body}/{method}'], plan['dataset_identity'][body]
    payload, digest = _signed_state(path)
    stored_seed = payload['metadata']['seed']
    if stored_seed == seed:
        raise ValueError('Cross-seed probe requires a checkpoint from another seed')
    training.validate_resume_checkpoint(path.parent, step, body, method, stored_seed, template, data)
    try:
        training.validate_resume_checkpoint(path.parent, step, body, method, seed, template, data)
    except ValueError as error:
        if 'seed' not in str(error).lower():
            raise
        return dict(passed=True, checkpoint=str(path), checkpoint_sha256=digest,
                    checkpoint_seed=stored_seed, requested_seed=seed, rejected_with=str(error))
    raise ValueError('Cross-seed checkpoint was accepted')


def audit_seed0_compatibility(parent_root, plan, bodies, methods):
    """Verify legacy path layout and independently rediscover registered weights."""
    parent_root = Path(parent_root)
    parent = read(parent_root/'stitch_inventory.json')
    expected = {r['id']: r for r in parent['selected']
                if r['seed'] == 0 and r['method'] in methods and r['env'].split('maze-', 1)[0] in bodies}
    legacy_roots = [parent_root/'teachers']
    if 'gcivl__pointmaze-giant-stitch-v0__s0' in expected:
        legacy_roots.append(baseline_artifact(training.POINT_ARCHIVE))
    found, rejected, receipt = training.discover_stitch_checkpoints(
        legacy_roots, plan['dataset_identity'], methods, bodies, [0])
    if len(expected) != len(bodies)*len(methods) or found.keys() != expected.keys() or rejected:
        raise ValueError(f'Legacy seed 0 discovery differs: {rejected}, {receipt["missing_slots"]}')
    for ident, historical in expected.items():
        body = historical['env'].split('maze-', 1)[0]
        legacy_output = parent_root/'teachers'/body/historical['method']
        if training.training_output(parent_root, body, historical['method'], 0) != legacy_output.resolve():
            raise ValueError(f'Legacy seed 0 output path differs for {ident}')
        legacy_result = read(legacy_output/'result.json')
        if len({found[ident]['checkpoint_sha256'], legacy_result['checkpoint_sha256'],
                historical['checkpoint_sha256']}) != 1:
            raise ValueError(f'Legacy seed 0 checkpoint digest differs for {ident}')
    return dict(passed=True, inventory=str(parent_root/'stitch_inventory.json'),
                inventory_sha256=sha(parent_root/'stitch_inventory.json'), discovery=receipt)


def _optional(path):
    return read(path) if path.is_file() else {}


def _training_attempts(root, task, base):
    job = Job(('train', task['body'], task['method'], str(task['seed'])))
    worker_attempts = sorted((root/'workers'/job.name).glob('attempt_[0-9]*'))
    native_attempts = sorted(base.glob('attempt_[0-9]*'))
    attempts = []
    for directory in worker_attempts:
        invocation = _optional(directory/'invocation.json')
        exit_record = _optional(directory/'exit.json')
        attempts.append(dict(path=str(directory), **{key: (exit_record or invocation).get(key)
                             for key in ('physical_gpu', 'gpu_uuid', 'pid', 'exit_code',
                                         'peak_gpu_mib_by_pid', 'trainer_gpu_pids')}))
    return native_attempts, attempts


def _native_lineage(native, base):
    flags = [(attempt/'artifacts', read(attempt/'artifacts/flags.json')) for attempt in native
             if (attempt/'artifacts/flags.json').is_file()]
    launches = []
    for artifacts, flag in flags:
        restored = flag['restore_path']
        stage = artifacts.parent
        worker = read(stage/'worker.json')
        exit_record = _optional(stage/'exit.json')
        if restored:
            source = Path(restored).resolve()
            prior = {Path(item['artifacts']).resolve() for item in launches}
            if source not in prior or not source.is_relative_to(base):
                raise ValueError(f'Formal resume is outside the earlier attempts for {base}')
        launches.append(dict(artifacts=str(artifacts), seed=flag['seed'], restored_from=restored,
                             restored_step=flag['restore_epoch'], cuda_visible_devices=worker['gpu'],
                             native_pid=worker['pid'], native_exit_code=exit_record.get('exit_code'),
                             stdout=str(stage/'stdout.log')))
    return launches


def _recovery_checkpoint(native_attempts, task, plan):
    body, method, seed = task['body'], task['method'], task['seed']
    data, template = plan['dataset_identity'][body], plan['templates'][f'{body}/{method}']
    candidates = [(int(side.stem.split('_')[1]), side.parent)
                  for attempt in native_attempts for side in (attempt/'artifacts').glob('checkpoint_[0-9]*.json')
                  if side.stem.split('_')[1].isdigit()]
    rejected = []
    for step, folder in sorted(candidates, reverse=True):
        if step >= task['updates']:
            continue
        try:
            checkpoint = training.validate_resume_checkpoint(folder, step, body, method, seed, template, data)
        except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
            rejected.append(dict(folder=str(folder), updates=step, reason=str(error)))
            continue
        return checkpoint, rejected
    return None, rejected


def _pid_alive(pid):
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def write_training_report(root, tasks):
    """Independently discover final checkpoints and preserve unfinished jobs."""
    root = Path(root).resolve()
    plan = read(root/'training_plan.json')
    bases = {task['id']: training.training_output(root, task['body'], task['method'], task['seed'])
             for task in tasks}
    found, rejected, discovery = training.discover_stitch_checkpoints(
        [root/'teachers'], plan['dataset_identity'], {t['method'] for t in tasks},
        {t['body'] for t in tasks}, {t['seed'] for t in tasks})
    selected, outcomes = [], []
    for task in tasks:
        ident, base = task['id'], bases[task['id']]
        native, workers = _training_attempts(root, task, base)
        outcome = dict(**task, attempts=workers, native_attempts=[str(p) for p in native])
        result = _optional(base/'result.json')
        record = found.get(ident)
        if record and result:
            try:
                if (Path(record['artifacts']).parent.parent != base
                        or result['checkpoint_sha256'] != record['checkpoint_sha256']
                        or Path(result['checkpoint']).resolve() != Path(record['checkpoint']).resolve()
                        or result['updates'] != task['updates']):
                    raise ValueError('Completed launcher receipt differs from independent discovery')
                lineage = _native_lineage(native, base)
                if not lineage or {item['seed'] for item in lineage} != {task['seed']}:
                    raise ValueError('Formal native launches do not share the registered seed')
                body, method, seed = task['body'], task['method'], task['seed']
                state = training.validate_resume_checkpoint(
                    Path(record['artifacts']), task['updates'], body, method, seed,
                    plan['templates'][f'{body}/{method}'], plan['dataset_identity'][body])
                runtime_path = Path(record['artifacts'])/'reproducibility.json'
                runtime = read(runtime_path)
                gpu = runtime['cuda_visible_devices']
                if (runtime['jax_backend'] != 'gpu'
                        or gpu not in {item['gpu_uuid'] for item in workers}):
                    raise ValueError('Native backend or CUDA UUID differs from registered training device')
                completion_path = Path(record['artifacts'])/'completion.json'
                selected.append(dict(record, dataset=task['env'], body=task['body'], completion=str(completion_path),
                                     completion_sha256=sha(completion_path), launch_result=str(base/'result.json'),
                                     runtime=str(runtime_path), runtime_sha256=sha(runtime_path),
                                     optimizer_updates=state['step'], native_launches=lineage))
                outcome.update(status='completed', updates=state['step'], checkpoint=record['checkpoint'],
                               checkpoint_sha256=state['checkpoint_sha256'], completion=str(completion_path),
                               native_launches=lineage)
            except (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
                outcome.update(status='failed', reason=str(error))
        if outcome.get('status') != 'completed':
            latest = native[-1] if native else None
            trainer = _optional(latest/'worker.json') if latest else {}
            native_exit = _optional(latest/'exit.json') if latest else {}
            dispatch = workers[-1] if workers else {}
            if 'status' not in outcome:
                if native_exit and native_exit.get('exit_code') != 0:
                    outcome.update(status='failed', reason=f'Native trainer exited {native_exit["exit_code"]}')
                elif dispatch.get('exit_code') not in (None, 0):
                    outcome.update(status='failed', reason=f'Dispatch worker exited {dispatch["exit_code"]}')
                elif ((not native_exit and _pid_alive(trainer.get('pid')))
                      or (dispatch.get('exit_code') is None and _pid_alive(dispatch.get('pid')))):
                    outcome.update(status='running', reason='Training process is active')
                elif not workers and not native:
                    outcome.update(status='pending', reason='No formal launch has been recorded')
                else:
                    outcome.update(status='incomplete', reason='No validated training completion')
            outcome['discovery_rejections'] = rejected.get(ident, [])
            outcome['resume_checkpoint'], outcome['rejected_checkpoints'] = _recovery_checkpoint(native, task, plan)
            if latest:
                outcome['log'] = str(latest/'stdout.log')
            elif workers:
                outcome['log'] = str(Path(workers[-1]['path'])/'stdout.log')
        outcomes.append(outcome)
    preflight = root/'preflight/seed12.json'
    summary = dict(at=stamp(), planned=len(tasks), completed=len(selected), outcomes=outcomes,
                   preflight=str(preflight) if preflight.is_file() else None, discovery=discovery)
    write(root/'stitch_inventory.json', dict(selected=selected))
    write(root/'analysis/training_status.json', summary)
    lines = ['# Giant-Stitch 原生基线补训', '',
             f'已验收 {len(selected)}/{len(tasks)} 项百万步训练。训练器沿用原配置的定期验证与评估。', '',
             '| 数据集 | 身体 | 方法 | Seed | 状态 | GPU | 已验证检查点 | 完成回执或停因 |',
             '| --- | --- | --- | ---: | --- | --- | --- | --- |']
    for row in outcomes:
        devices = sorted({attempt['physical_gpu'] for attempt in row['attempts']
                          if attempt['physical_gpu'] is not None})
        gpu = ' / '.join(map(str, devices)) or '—'
        if row['status'] == 'completed':
            checkpoint = f"[{row['updates']:,}]({Path(row['checkpoint']).relative_to(root)})"
            note = f"[完成回执]({Path(row['completion']).relative_to(root)})"
        else:
            resume = row['resume_checkpoint']
            checkpoint = (f"[{resume['step']:,}]({Path(resume['checkpoint']).relative_to(root)})"
                          if resume else '—')
            note = row['reason']
            if 'log' in row:
                note += f" · [日志]({Path(row['log']).relative_to(root)})"
        lines.append(f"| {row['env']} | {row['body'].title()} | {row['method'].upper()} | {row['seed']} | "
                     f"{row['status']} | {gpu} | {checkpoint} | {note.replace('|', '/')} |")
    lines.extend(('', '[百万步检查点及 SHA-256](stitch_inventory.json) · '
                  '[逐项状态与续跑断点](analysis/training_status.json) · [登记任务](tasks.json)'))
    if preflight.is_file():
        lines.append('[双卡与续跑预检](preflight/seed12.json)')
    report = root/'FINDINGS.md'
    temporary = report.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines)+'\n')
    temporary.replace(report)
    return summary
