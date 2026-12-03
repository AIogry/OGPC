"""Readback and reporting for registered Giant-Stitch training campaigns."""
import os
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import pickle
import re
import subprocess
import threading

import numpy as np

from impls.runtime.queue import Job
from impls.experiments import baseline_training as training
from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, write


PARITY_STANDARD = 'bitwise equality for every persisted state leaf'


def run_training_preflight(config, campaign_root):
    """Exercise the public group lifecycle, then compare against frozen native training."""
    from impls.runtime.configuration import resolve
    from impls.runtime.groups import verify_result

    cfg = resolve(config)
    recipe_path,registered_recipe,_=training.recipe_source(cfg)
    recipe_sha256=sha(recipe_path)
    root = Path(campaign_root)/'preflight'
    root.mkdir(parents=True,exist_ok=True)
    probe = copy.deepcopy(cfg)
    steps,boundary = cfg['preflight_steps'],cfg['preflight_split_step']
    probe.update(purpose='preflight',run_root=str(root),validation_receipt=None,
                 import_parent_seeds=[],training_search_roots=[],preflight_cases=[],stop_after_step=None,mode='resume')
    probe['training_overrides'].update(train_steps=steps,save_interval=steps,save_steps=[boundary,steps],
                                      log_interval=min(250,boundary),eval_interval=steps+1,eval_tasks=1,eval_episodes=1)
    phases = read(root/'phases.json') if (root/'phases.json').exists() else {}
    probe_seeds=sorted(set(cfg['seeds'])|{case['seed'] for case in cfg['preflight_cases']})
    phase_specs = [('initial',[0],'resume',None),('continuous',probe_seeds,'fresh',None),
                   ('stopped',probe_seeds,'fresh',boundary),('resumed',probe_seeds,'resume',None)]
    for name,seeds,mode,stop in phase_specs:
        if name in phases:
            request = Path(phases[name])
        else:
            settings = dict(probe,seeds=seeds,mode=mode,stop_after_step=stop)
            request = training.register_grouped(root,settings)
            phases[name] = str(request)
            write(root/'phases.json',phases)
        receipt = request/'analysis/training_status.json'
        if receipt.exists():
            prior = read(receipt)
            expected = 'paused' if stop is not None else 'completed'
            valid = all(row['status']==expected for row in prior['results'])
            if valid:
                for task in read(request/'tasks.json')['tasks']:
                    result_path=request/'task_results'/(training.task_name(task)+'.json')
                    saved=read(result_path)
                    if any(sha(p)!=h for p,h in saved['files'].items()):
                        raise ValueError(f'Preflight artifact changed in phase {name}')
                continue
        training.execute_grouped(request)
    continuous = read(Path(phases['continuous'])/'analysis/training_status.json')['results']
    resumed = read(Path(phases['resumed'])/'analysis/training_status.json')['results']
    original = {row['model_id']:row for row in continuous}
    parity = [audit_resume_parity(original[row['model_id']]['checkpoint'],row['checkpoint']) for row in resumed]
    rejections = []
    resume_root = Path(phases['resumed'])
    for row in resumed:
        wrong_seed = next((seed for seed in cfg['seeds'] if seed != row['seed']), row['seed']+1)
        rejections.append(audit_cross_seed_rejection(resume_root,Path(row['checkpoint']),training.task_domain(row),row['method'],wrong_seed))
    initial_groups = read(Path(phases['initial'])/'training_plan.json')['groups']
    current_groups = read(resume_root/'training_plan.json')['groups']
    if initial_groups != current_groups:
        raise ValueError('Split seed submissions did not join the same scientific groups')
    for group in current_groups.values():
        seed_rows = read(Path(group['path'])/'tasks.json')['seeds']
        if not set([0,*cfg['seeds']]) <= set(seed_rows):
            raise ValueError('A seed was omitted from the shared experiment group')
    before = {row['model_id']:row['checkpoint_sha256'] for row in resumed}
    # Repeated execution of a finished submission must verify its results without new attempts.
    attempts_before = {str(Path(row['group']['path'])/f"seed_{row['seed']:03d}"):
                       len(list((Path(row['group']['path'])/f"seed_{row['seed']:03d}").glob('attempt_*')))
                       for row in resumed}
    training.execute_grouped(resume_root)
    repeated = read(resume_root/'analysis/training_status.json')['results']
    if before != {row['model_id']:row['checkpoint_sha256'] for row in repeated} or any(
            len(list(Path(path).glob('attempt_*'))) != count for path,count in attempts_before.items()):
        raise ValueError('Repeated submission retrained a completed seed')
    workers = [read(Path(row['attempt'])/'worker.json') for row in resumed]
    samples = [sample for path in resume_root.glob('workers/*/attempt_*/gpu_telemetry.json') for sample in read(path)]
    devices = []
    for index in cfg['physical_gpus']:
        subset = [worker for worker in workers if worker['physical_gpu']==index]
        if subset:
            devices.append(audit_shared_gpu(samples,subset,physical_gpu=index,
                           processes=min(cfg['processes_per_gpu'],len(subset))))
    cases = cfg['preflight_cases'] or [dict(body=cfg['bodies'][0],maze_scale=maze,method=method,seed=cfg['seeds'][0]) for method in cfg['methods'] for maze in cfg['maze_scales']]
    source_parity = _source_preflight(root,cfg,Path(phases['continuous']),cases)
    executed_sources = {name:dict(path=str(Path(path)/'source'),
                                  manifest_sha256=sha(Path(path)/'source/manifest.json'),
                                  execution_signature=training.training_execution_signature(Path(path)/'source'))
                        for name,path in phases.items()}
    signatures={source['execution_signature'] for source in executed_sources.values()}
    if len(signatures)!=1:
        raise ValueError('Training dependencies changed between preflight phases; validate one frozen version')
    execution_signature,=signatures
    result = dict(passed=True,at=stamp(),methods=cfg['methods'],bodies=cfg['bodies'],seeds=cfg['seeds'],
                  physical_gpus=cfg['physical_gpus'],processes_per_gpu=cfg['processes_per_gpu'],
                  phases=phases,groups=current_groups,resume_parity=parity,cross_seed_rejections=rejections,
                  device_overlap=devices,source_parity=source_parity,repeat_completed=True,
                  training_execution_signature=execution_signature,executed_sources=executed_sources,
                  recipe_source_sha256=recipe_sha256)
    if cfg.get('training_parent'):result['training_parent_sha256']=result['recipe_source_sha256']
    result['maze_scales']=cfg['maze_scales']
    result['formal_recipes'] = {}
    if sha(recipe_path)!=recipe_sha256 or any(read(Path(path)/'training_plan.json')['origin_sha256']!=recipe_sha256 for path in phases.values()):
        raise ValueError('Recipe changed during preflight; validate one registered recipe version')
    for key,template in training.grouped_templates(cfg,registered_recipe).items():
        flags=training.effective_flags(template,0)
        result['formal_recipes'][key]={k:flags[k] for k in training.SCIENTIFIC_FLAGS if k!='seed'}
    result['dataset_sha256']={body:{split:part['sha256'] for split,part in rows.items()}
                              for body,rows in read(resume_root/'training_plan.json')['dataset_identity'].items()}
    path = Path(cfg['validation_receipt']) if cfg['validation_receipt'] else root/'receipt.json'
    if path.exists():
        history=path.parent/(path.stem+'_history')
        history.mkdir(exist_ok=True)
        previous=history/f'receipt_{len(list(history.glob("receipt_*.json"))):04d}.json'
        previous.write_bytes(path.read_bytes())
    write(path,result)
    print(f'Training preflight passed; receipt at {path}',flush=True)
    return result


def _source_preflight(root, cfg, continuous_root, cases):
    from impls.runtime.execution import gpu_lock, gpu_inventory

    plan = read(continuous_root/'training_plan.json')
    continuous = {row['model_id']:row for row in read(continuous_root/'analysis/training_status.json')['results']}
    devices = {index:gpu_inventory(index) for index in cfg['physical_gpus']}
    slots = {index:threading.Semaphore(cfg['processes_per_gpu']) for index in devices}
    with ExitStack() as ownership:
        fds = {index:ownership.enter_context(gpu_lock(device['uuid'],hold_inherited=True)) for index,device in devices.items()}

        def compare_case(case):
            body,method,seed = training.domain_key(case['body'],case.get('maze_scale','giant')),case['method'],case['seed']
            ident = f'{method}__{training.dataset_name(body)}__s{seed}'
            maintained = continuous[ident]
            worker = read(Path(maintained['attempt'])/'worker.json')
            index = worker['physical_gpu']
            gpu = devices[index]['uuid']
            template = dict(plan['templates'][f'{body}/{method}'],maintained_trainer=False)
            data = plan['dataset_identity'][body]
            base = root/'source_reference'/ident
            base.mkdir(parents=True,exist_ok=True)
            receipt = base/'parity.json'
            if receipt.exists():
                result = read(receipt)
                if sha(result['reference']) != result['reference_sha256'] or sha(result['maintained']) != result['maintained_sha256']:
                    raise ValueError('Reference training comparison changed')
                return result
            out=base/f'attempt_{len(list(base.glob("attempt_*"))):03d}'
            out.mkdir()
            command,cwd,environment = training._command(body,seed,template,data,out,gpu,index,None,None)
            environment.update(JAX_PLATFORMS='cuda,cpu',XLA_FLAGS='--xla_gpu_deterministic_ops',
                               PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            write(out/'invocation.json',dict(command=command,cwd=str(cwd),environment=environment,
                  purpose='source_parity',preflight=False,seed=seed,dataset=data['train']['path'].split('/')[-1].removesuffix('.npz'),
                  dataset_sha256={key:part['sha256'] for key,part in data.items()},resume=None))
            with slots[index],(out/'stdout.log').open('w') as log:
                process=subprocess.Popen(command,cwd=cwd,env={**os.environ,**environment},stdout=log,
                                         stderr=subprocess.STDOUT,pass_fds=(fds[index],))
                write(out/'worker.json',dict(pid=process.pid,gpu=gpu,physical_gpu=index,seed=seed,body=training.domain_parts(body)[0],method=method))
                code=process.wait()
            write(out/'exit.json',dict(exit_code=code,at=stamp()))
            if code:
                raise RuntimeError(f'Native reference failed: {out}/stdout.log')
            flags=training.effective_flags(template,seed)
            original=training.record_for(body,method,template,data,out/'artifacts',seed=seed,steps=flags['train_steps'],gpu=gpu)
            result=audit_source_parity(original['checkpoint'],maintained['checkpoint'])
            write(receipt,result)
            return result

        with ThreadPoolExecutor(max_workers=len(devices)*cfg['processes_per_gpu']) as pool:
            return list(pool.map(compare_case,cases))


def audit_shared_gpu(samples, workers, *, physical_gpu, processes):
    """Verify actual native PIDs, shared-device overlap and the configured concurrency limit."""
    pids = {int(worker['pid']) for worker in workers}
    if len(pids) != len(workers):
        raise ValueError('Native trainer PID identities must be distinct')
    expected = {worker['gpu'] for worker in workers}
    if len(expected) != 1 or any(worker['physical_gpu'] != physical_gpu for worker in workers):
        raise ValueError('Native workers disagree on the physical GPU')
    uuid, = expected
    overlap = []
    observed = set()
    peak = 0
    for sample in samples:
        mapping = {device['gpu_uuid']:device['physical_gpu'] for device in sample.get('devices',[])}
        actual = [row for row in sample.get('compute',[]) if row['pid'] in pids]
        if any(row['gpu_uuid'] != uuid or mapping.get(uuid) != physical_gpu for row in actual):
            raise ValueError('A native trainer executed on an unregistered physical GPU')
        live = {row['pid'] for row in actual}
        observed.update(live)
        peak = max(peak,len(live))
        if len(live) > processes:
            raise ValueError('Native training concurrency exceeded the registered allocation')
        if len(live) == processes:
            overlap.append(dict(at=sample['at'],pids=sorted(live)))
    if not overlap or observed != pids:
        raise ValueError('Telemetry did not witness every trainer and the requested overlap')
    return dict(passed=True,physical_gpu=physical_gpu,gpu_uuid=uuid,trainer_pids=sorted(pids),
                peak_concurrency=peak,overlap_samples=overlap)


def audit_source_parity(reference_file, maintained_file):
    """Read both signed checkpoints and compare every persisted numerical and random state."""
    original,original_hash = _signed_state(reference_file)
    current,current_hash = _signed_state(maintained_file)
    matched = _equal_leaves(original,current,'checkpoint')
    first = read(Path(reference_file).parent/'reproducibility.json')
    second = read(Path(maintained_file).parent/'reproducibility.json')
    for key in ('seed','package_versions','jax_backend','cuda_visible_devices','xla_flags',
                'train_dataset_seed','validation_dataset_seed','environment_seed','eval_seed'):
        if first[key] != second[key]:
            raise ValueError(f'Original and maintained training runtime differ at {key}')
    return dict(passed=True,reference=str(reference_file),reference_sha256=original_hash,
                maintained=str(maintained_file),maintained_sha256=current_hash,matched_leaves=matched)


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
    split_limit = split_flags.get('stop_after_step') or split_flags['train_steps']
    if split_flags.get('stop_after_step') is not None and split_flags['train_steps'] != budget:
        raise ValueError('Execution-only stop changed the registered total update budget')
    if (split['step'], split['metadata'], ref_flags['train_steps'], split_limit,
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


def audit_grouped_completion(root):
    """Read signed models, native receipts and frozen sources after a grouped run."""
    root, _ = training.grouped_request(root)
    plan = read(root/'training_plan.json')
    tasks = read(root/'tasks.json')['tasks']
    checked_data, checked_sources, outcomes = {}, {}, []
    for task in tasks:
        body, method, seed, step = (task[k] for k in ('body', 'method', 'seed', 'updates'))
        domain=training.task_domain(task)
        name = training.task_name(task)
        receipt_path = root/'task_results'/(name+'.json')
        receipt = read(receipt_path)
        if receipt['task'] != task or any(sha(p) != digest for p, digest in receipt['files'].items()):
            raise ValueError(f'Grouped training receipt or its artifacts changed: {name}')
        result = receipt['result']
        if result['status'] != 'completed':
            raise ValueError(f'Training has no completed model: {name}')
        checkpoint = Path(result['checkpoint'])
        artifacts = checkpoint.parent
        payload, digest = _signed_state(checkpoint)
        metadata = payload['metadata']
        if (payload['step'], metadata['seed'], metadata['environment'], metadata['config']['agent_name'], digest) != (
                step, seed, training.dataset_name(domain), method, result['checkpoint_sha256']):
            raise ValueError(f'Checkpoint payload differs from the requested task: {name}')
        template = plan['templates'][f'{domain}/{method}']
        imported = result.get('origin_kind') == 'imported_parent'
        if imported:
            template = dict(template, maintained_trainer=False)
        data = plan['dataset_identity'][domain]
        training.record_for(domain, method, template, data, artifacts, seed=seed, steps=step)
        for split, part in data.items():
            path = part['path']
            if path not in checked_data:
                checked_data[path] = sha(path)
            if checked_data[path] != part['sha256']:
                raise ValueError(f'Registered {body} {split} dataset changed')
        runtime = read(artifacts/'reproducibility.json')
        outcome = dict(model_id=task['model_id'], body=body, dataset=training.dataset_name(domain), method=method, seed=seed, updates=step,
                       checkpoint=str(checkpoint), checkpoint_sha256=digest,
                       network_step=int(payload['agent']['network']['step']),
                       optimizer_counts=_optimizer_counts(payload['agent']['network']['opt_state']),
                       imported=imported, reused=result.get('reused', False),
                       receipt=str(receipt_path), receipt_sha256=sha(receipt_path),
                       completion=str(artifacts/'completion.json'),
                       completion_sha256=sha(artifacts/'completion.json'))
        if not imported:
            attempt = artifacts.parent
            launch, worker, exit_record = [read(attempt/name) for name in
                                          ('invocation.json', 'worker.json', 'exit.json')]
            source_request, source_cfg = training.grouped_request(launch['request'])
            source = source_request/'source'
            if (exit_record['exit_code'] != 0
                    or runtime['agent_class_module'] != training.training_binding(method,training.effective_flags(template,seed)['agent'])['agent_module']
                    or Path(runtime['training_entry_file']).resolve() != source/'impls/experiments/baseline_trainer.py'
                    or worker['physical_gpu'] not in source_cfg['physical_gpus']
                    or worker['physical_gpu'] != launch['physical_gpu']
                    or worker['gpu'] != runtime['cuda_visible_devices']):
                raise ValueError(f'Native implementation, completion or device differs: {name}')
            if str(source) not in checked_sources:
                manifest = source/'manifest.json'
                files = read(manifest)
                if any(sha(source/path) != expected for path, expected in files.items()):
                    raise ValueError(f'Executed frozen source changed: {source}')
                signature = training.training_execution_signature(source)
                if source_cfg['purpose'] == 'formal':
                    gate = source_request/'accepted_preflight.json'
                    if (sha(gate) != read(source_request/'accepted_preflight_identity.json')['sha256']
                            or signature != read(gate)['training_execution_signature']):
                        raise ValueError(f'Executed source differs from accepted preflight: {source}')
                checked_sources[str(source)] = dict(manifest_sha256=sha(manifest), files=len(files),
                                                    execution_signature=signature)
            outcome.update(attempt=str(attempt), source=str(source), native_pid=worker['pid'],
                           physical_gpu=worker['physical_gpu'], gpu_uuid=worker['gpu'],
                           runtime_sha256=sha(artifacts/'reproducibility.json'),
                           invocation_sha256=sha(attempt/'invocation.json'))
        outcomes.append(outcome)
    audit = dict(passed=True, at=stamp(), planned=len(tasks), completed=len(outcomes),
                 verified_updates=sum(row['updates'] for row in outcomes),
                 tasks_sha256=sha(root/'tasks.json'), training_plan_sha256=sha(root/'training_plan.json'),
                 datasets=checked_data, sources=checked_sources, models=outcomes)
    write(root/'analysis/completion_audit.json', audit)
    return audit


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
