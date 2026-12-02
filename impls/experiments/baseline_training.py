"""Prepare Giant-Stitch baselines and identify completed frozen training runs."""
import csv
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np

from impls.runtime.training import teacher_invocation
from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, write
from impls.runtime.sources import local_teacher_source, ogpc_root
from impls.runtime.groups import registered_request as grouped_request

REFERENCE = 'impls/exp/baseline/diagnostics_20261116_mechanism_repair/inventory.json'
STITCH_TEMPLATE_PLAN = 'impls/exp/baseline/giant_stitch_baselines_seed0_20261123/training_plan.json'
POINT_ARCHIVE = 'impls/exp/baseline/action_g4_pointmaze_giant_stitch_20261118/teacher'
RAW = '/data/qijunrong/06-RL/offline-rl/data/raw_ogbench'
FINAL = 1_000_000
TRAIN_HASH = {
    'point': '73cb5b24aad0328d1895f6ff1cc87d44cf4691917cacfec4c574a605538a79da',
    'ant': 'c697fa4ebd0442d66839e1e4a57092657195e52e8905155903d4d21363eb886e',
    'humanoid': 'f9052874fced91edee5615ae9c6814c15e79f050efeecb2d84a5bb69a9f0bf3e',
}
# The signed baseline flag dictionary also includes host-dependent absl logging/test flags.
SCIENTIFIC_FLAGS = ('agent','seed','run_group','fixed_validation_batch','train_dataset_seed',
                    'validation_dataset_seed','environment_seed','eval_seed','eval_on_cpu',
                    'eval_only','eval_tasks','eval_episodes','eval_interval','eval_gaussian',
                    'eval_temperature','video_episodes','video_frame_skip','log_interval',
                    'require_gpu','require_deterministic_gpu','checkpoint_signature_required',
                    'experiment_code_signature','experiment_git_commit','save_interval','save_steps','train_steps')
STREAMS = ('train_dataset_seed', 'validation_dataset_seed', 'environment_seed', 'eval_seed')


def effective_flags(template, seed):
    original = read(Path(template['artifacts'])/'flags.json')
    effective = copy.deepcopy(original)
    effective.update(template.get('training_overrides', {}))
    overrides = template.get('agent_overrides', {})
    if set(overrides) - set(effective['agent']):
        raise ValueError(f'Unknown algorithm settings: {sorted(set(overrides) - set(effective["agent"]))}')
    if 'agent_name' in overrides or 'dataset_class' in overrides:
        raise ValueError('Algorithm identity and dataset class must come from the registered recipe')
    for key,value in overrides.items():
        prior = effective['agent'][key]
        if isinstance(prior,bool) and type(value) is not bool:
            raise ValueError(f'{key} requires a boolean')
        if type(prior) is int and type(value) is not int:
            raise ValueError(f'{key} requires an integer')
        if isinstance(prior,float) and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)):
            raise ValueError(f'{key} requires a finite number')
        if isinstance(prior,(list,tuple)) and not isinstance(value,(list,tuple)):
            raise ValueError(f'{key} requires a sequence')
        if isinstance(prior,str) and not isinstance(value,str):
            raise ValueError(f'{key} requires text')
    effective['agent'].update(overrides)
    for key in ('lr','learning_rate','batch_size'):
        if key in effective['agent'] and (isinstance(effective['agent'][key],bool) or effective['agent'][key] <= 0):
            raise ValueError(f'{key} must be positive')
    effective['seed'] = seed
    effective['save_steps'] = [str(step) for step in effective['save_steps']]
    return effective


def dataset_identity(raw, body):
    dataset = f'{body}maze-giant-stitch-v0'
    parts = {}
    for subset,suffix in [('train',''),('validation','-val')]:
        path = raw/(dataset+suffix+'.npz')
        digest = sha(path)
        if subset == 'train' and digest != TRAIN_HASH[body]:
            raise ValueError(f'Training data differ from registered source: {path}')
        with ZipFile(path) as z:
            shapes = {}
            for field in ('observations','actions'):
                with z.open(field+'.npy') as f:
                    version = np.lib.format.read_magic(f)
                    reader = np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                    shapes[field] = list(reader(f)[0])
        with np.load(path,allow_pickle=False) as z:
            ends = z['terminals'].astype(bool).reshape(-1)
        if not ends[-1] or any(v[0]!=len(ends) for v in shapes.values()) or not ends.any():
            raise ValueError(f'Incomplete trajectory arrays: {path}')
        parts[subset] = dict(path=str(path),sha256=digest,bytes=path.stat().st_size,rows=len(ends),
                             episodes=int(ends.sum()),transitions=int((~ends).sum()),**shapes)
    return parts


def _short_run_flags(original, seed, steps):
    overrides = dict(train_steps=steps, eval_interval=steps+1, eval_tasks=1, eval_episodes=1,
                     save_steps=[str(steps)], save_interval=steps,
                     log_interval=min(250, original['log_interval']) if seed else min(250, steps))
    if not seed:
        overrides['eval_seed'] = 2026112301
    return overrides


def _verify_flags(body, method, seed, template, data, artifacts, steps, preflight):
    flags = read(artifacts/'flags.json')
    original = read(Path(template['artifacts'])/'flags.json')
    effective = effective_flags(template, seed)
    expected = {k:effective[k] for k in SCIENTIFIC_FLAGS}
    expected.update(seed=seed, env_name=f'{body}maze-giant-stitch-v0')
    if preflight:
        expected.update(_short_run_flags(original, seed, steps))
    differences = {key: (flags[key], value) for key, value in expected.items() if flags[key] != value}
    if differences:
        raise ValueError(f'Training flags mismatch for {method}/{body}/seed {seed}: {differences}')
    if Path(flags['dataset_dir']).resolve() != Path(data['train']['path']).parent.resolve():
        raise ValueError('Actual training dataset directory differs from registration')
    return flags


def _metadata(body, seed, template):
    flags = effective_flags(template, seed)
    identity = dict(config=flags['agent'], environment=f'{body}maze-giant-stitch-v0', seed=seed)
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(schema_version=1, **identity, configuration_signature=config_hash,
                git_commit=flags['experiment_git_commit'], code_signature=template['source_signature'])


def _verified_checkpoint(artifacts, step, metadata):
    side = read(artifacts/f'checkpoint_{step}.json')
    if side['metadata'] != metadata:
        raise ValueError(f'Checkpoint dataset, seed, method, config or source differs: {artifacts} step {step}')
    checkpoint = artifacts/f'params_{step}.pkl'
    if (side['step'], side['file'], side['bytes'], side['sha256']) != (
            step, checkpoint.name, checkpoint.stat().st_size, sha(checkpoint)):
        raise ValueError(f'Checkpoint update count, filename, size or SHA-256 differs: {checkpoint}')
    return checkpoint, side


def _verify_full_state(checkpoint, side, method):
    with checkpoint.open('rb') as stream:
        payload = pickle.load(stream)
    if (payload['step'], payload['metadata']) != (side['step'], side['metadata']):
        raise ValueError(f'Full-state payload update count or metadata differs: {checkpoint}')
    for name in ('train_sampler_rng', 'validation_sampler_rng'):
        bit_generator = np.random.PCG64()
        bit_generator.state = payload[name]
    agent = payload['agent']
    network = agent['network']
    if not network['params'] or network['opt_state'] is None or np.asarray(agent['rng']).shape != (2,):
        raise ValueError(f'Missing parameter, optimizer or policy RNG state: {checkpoint}')
    if int(network['step']) != side['step']+1:
        raise ValueError(f'Network update count differs: {checkpoint}')
    def counts(value):
        if not isinstance(value, dict):
            return []
        return [number for key, child in value.items()
                for number in ([int(child)] if key == 'count' else counts(child))]
    optimizer_counts = counts(network['opt_state'])
    if not optimizer_counts or any(count != side['step'] for count in optimizer_counts):
        raise ValueError(f'Optimizer update count differs: {checkpoint}')
    pending = [network['params'],network['opt_state']]
    while pending:
        value = pending.pop()
        if isinstance(value,dict):
            pending.extend(value.values())
        elif isinstance(value,(list,tuple)):
            pending.extend(value)
        elif isinstance(value,(np.ndarray,np.generic)) and not np.isfinite(value).all():
            raise ValueError(f'Nonfinite parameter or optimizer state: {checkpoint}')


def _verify_new_launch(artifacts, flags, runtime, data, preflight):
    launch = read(artifacts.parent/'invocation.json')
    resume = launch['resume']
    if (launch['preflight'], launch['seed'], launch['dataset'], launch['dataset_sha256'],
        launch['environment']['CUDA_VISIBLE_DEVICES'], flags['restore_epoch'], flags['restore_path']) != (
            preflight, flags['seed'], flags['env_name'], {key: part['sha256'] for key, part in data.items()},
            runtime['cuda_visible_devices'], resume['step'] if resume else None, resume['artifacts'] if resume else None):
        raise ValueError(f'Launcher dataset, seed, GPU or restore identity differs: {artifacts}')
    if (Path(runtime['ogbench_file']).resolve() != (Path(launch['cwd']).parent/'ogbench/__init__.py').resolve()
            or Path(runtime['dataset_dir']).resolve() != Path(flags['dataset_dir']).resolve()
            or len(runtime['jax_devices']) != 1):
        raise ValueError(f'Runtime dataset, source tree or visible device count differs: {artifacts}')


def record_for(body, method, template, data, artifacts, *, seed=0, steps=FINAL, preflight=False, gpu=None):
    artifacts = Path(artifacts)
    flags = _verify_flags(body, method, seed, template, data, artifacts, steps, preflight)
    expected = _metadata(body, seed, template)
    done = read(artifacts/'completion.json')
    rt = read(artifacts/'reproducibility.json')
    metadata = read(artifacts/'checkpoint_metadata.json')
    cp, side = _verified_checkpoint(artifacts, steps, expected)
    if (done['status'], done['final_step'], done['metadata'], metadata) != ('completed', steps, expected, expected):
        raise ValueError('Incomplete training or checkpoint metadata mismatch')
    if seed or template.get('maintained_trainer'):
        _verify_new_launch(artifacts, flags, rt, data, preflight)
        _verify_full_state(cp, side, method)
    sizes=rt['data_sizes']
    if (sizes['train_rows'],sizes['train_valid_transitions'],sizes['validation_rows'],rt['jax_backend'])!=(
            data['train']['rows'],data['train']['transitions'],data['validation']['rows'],'gpu'):
        raise ValueError('Actual framework dataset or JAX backend differs')
    if rt['package_versions'] != read(Path(template['artifacts'])/'reproducibility.json')['package_versions']:
        raise ValueError('Training package versions differ')
    if gpu is not None and rt['cuda_visible_devices'] != str(gpu):
        raise ValueError('Actual training device differs from requested GPU')
    stream_values = {}
    for component, name in enumerate(STREAMS, 1):
        value = flags[name]
        if value is None:
            value = int(np.random.SeedSequence([seed & 0xFFFFFFFF, component]).generate_state(1, dtype=np.uint32)[0])
        stream_values[name] = value
    if rt['seed'] != seed or any(rt[name] != value for name, value in stream_values.items()):
        raise ValueError('Actual training seed or derived random stream differs')
    evalrows = []
    if (artifacts/'eval.csv').is_file():
        with (artifacts/'eval.csv').open() as stream:
            evalrows = list(csv.DictReader(stream))
    first_step = (flags['restore_epoch'] or 0) + 1
    expects_evaluation = first_step == 1 or steps // flags['eval_interval'] > (first_step - 1) // flags['eval_interval']
    if (expects_evaluation and not evalrows
            or evalrows and not preflight and steps % flags['eval_interval'] == 0 and int(evalrows[-1]['step']) != steps):
        raise ValueError('Missing registered terminal training evaluation')
    final = evalrows[-1] if evalrows else {}
    dataset = expected['environment']
    result = dict(id=f'{method}__{dataset}__s{seed}',method=method,seed=seed,env=dataset,source=template['source'],
                source_signature=metadata['code_signature'],artifacts=str(artifacts),checkpoint=str(cp),
                checkpoint_sha256=side['sha256'],flags_sha256=sha(artifacts/'flags.json'),updates=steps,
                status='completed',dataset_identity=data,training_elapsed_seconds=done['elapsed_seconds'],
                cuda_visible_devices=rt['cuda_visible_devices'],
                task_final={k:float(v) for k,v in final.items() if k.startswith('evaluation/task')},
                final_success=float(final['evaluation/overall_success']) if final else None)
    if seed:
        result.update(body=body, random_streams=stream_values, completion=str(artifacts/'completion.json'),
                      completion_sha256=sha(artifacts/'completion.json'),
                      restore_step=flags['restore_epoch'], restore_path=flags['restore_path'])
    return result


def _checkpoint_launch(artifacts, identity, flags, source, evidence):
    """Cross-check the existing campaign or Stitch launcher receipt when present."""
    for name in ('run.json', 'invocation.json'):
        path = artifacts.parent/name
        if not path.is_file():
            continue
        launch = read(path)
        if name == 'run.json' and (launch['status'], launch['returncode']) != ('completed', 0):
            raise ValueError('Campaign launcher does not report a successful exit')
        fields = identity if name == 'run.json' else {k: identity[k] for k in ('method', 'source_signature')}
        if any(launch.get(key, value) != value for key, value in fields.items()):
            raise ValueError(f'Launcher identity differs: {path}')
        launched_source = launch.get('source_dir')
        if launched_source is None and launch.get('cwd'):
            launched_source = Path(launch['cwd']).parent
        if launched_source and Path(launched_source).resolve() != source.resolve():
            raise ValueError(f'Launcher and runtime source paths differ: {path}')
        command = launch['command']
        expected = dict(env_name=identity['environment'], seed=str(identity['seed']),
                        agent=f"agents/{identity['method']}.py", train_steps=str(FINAL),
                        experiment_code_signature=identity['source_signature'],
                        experiment_git_commit=flags['experiment_git_commit'])
        for key, value in expected.items():
            arg = '--'+key+'='
            if [word[len(arg):] for word in command if word.startswith(arg)] != [value]:
                raise ValueError(f'Launcher --{key} differs from resolved flags: {path}')
        directories = [Path(word.split('=', 1)[1]).expanduser().resolve()
                       for word in command if word.startswith('--dataset_dir=')]
        if directories != [Path(flags['dataset_dir']).resolve()]:
            raise ValueError(f'Launcher --dataset_dir differs from resolved flags: {path}')
        evidence[f'../{name}'] = sha(path)
    path = artifacts.parent/'exit.json'
    if path.is_file():
        exit_record = read(path)
        if exit_record.get('exit_code', exit_record.get('status')) != 0:
            raise ValueError('Stitch launcher does not report a successful exit')
        evidence['../exit.json'] = sha(path)


def _discovered_checkpoint(artifacts, flags, data, method, seed, env, file_hashes, evidence):
    completion = read(artifacts/'completion.json')
    evidence['flags.json'] = sha(artifacts/'flags.json')
    evidence['completion.json'] = sha(artifacts/'completion.json')
    if (flags['train_steps'], flags['eval_only'], flags['checkpoint_signature_required'],
        completion['status'], completion['final_step']) != (FINAL, False, True, 'completed', FINAL):
        raise ValueError('No successful signed million-step training completion')
    names = ('reproducibility.json', 'checkpoint_metadata.json', f'checkpoint_{FINAL}.json')
    runtime, metadata, sidecar = [read(artifacts/name) for name in names]
    for name in names:
        evidence[name] = sha(artifacts/name)
    config_identity = dict(config=flags['agent'], environment=env, seed=seed)
    config_hash = hashlib.sha256(json.dumps(config_identity, sort_keys=True).encode()).hexdigest()
    signature = flags['experiment_code_signature']
    if not signature or not flags['experiment_git_commit']:
        raise ValueError('Training source signature or Git identity is missing')
    expected_metadata = dict(schema_version=1, **config_identity, configuration_signature=config_hash,
                             code_signature=signature, git_commit=flags['experiment_git_commit'])
    if any(m != expected_metadata for m in (metadata, completion['metadata'], sidecar['metadata'])):
        raise ValueError('Completion, checkpoint, or resolved training configuration identity differs')

    sizes = dict(train_rows=data['train']['rows'], validation_rows=data['validation']['rows'],
                 train_valid_transitions=data['train']['transitions'])
    directory = Path(flags['dataset_dir']).expanduser().resolve()
    if (runtime['seed'], runtime['data_sizes'], Path(runtime['dataset_dir']).expanduser().resolve()) != (
            seed, sizes, directory):
        raise ValueError('Observed dataset directory, array sizes, or training seed differs from resolved flags')
    for split, suffix in (('train', ''), ('validation', '-val')):
        expected = data[split]
        path = (directory/f'{env}{suffix}.npz').resolve()
        if path != Path(expected['path']).resolve() or path.stat().st_size != expected['bytes']:
            raise ValueError(f'Used {split} dataset path or size differs from registered Stitch data: {path}')
        if path not in file_hashes:
            file_hashes[path] = sha(path)
        if file_hashes[path] != expected['sha256']:
            raise ValueError(f'Used {split} dataset SHA-256 differs from registered Stitch data: {path}')

    ogbench = Path(runtime['ogbench_file'])
    if not ogbench.is_absolute() or ogbench.parts[-2:] != ('ogbench', '__init__.py'):
        raise ValueError('Runtime did not identify the frozen OGBench source')
    versions = runtime['package_versions']
    if not {'numpy', 'jax', 'jaxlib', 'flax', 'optax', 'distrax', 'mujoco', 'gymnasium'} <= versions.keys():
        raise ValueError('Runtime package identity is incomplete')
    source = ogbench.parents[1]
    local = local_teacher_source(source, signature)
    if local.name != ('mqe' if method == 'mqe' else 'navigation') or not (local/'impls/agents'/f'{method}.py').is_file():
        raise ValueError('Frozen source variant differs from the recorded method')
    identity = dict(method=method, environment=env, seed=seed, source_signature=signature)
    _checkpoint_launch(artifacts, identity, flags, source, evidence)

    checkpoint = artifacts/f'params_{FINAL}.pkl'
    if (sidecar['file'], sidecar['step'], sidecar['bytes']) != (checkpoint.name, FINAL, checkpoint.stat().st_size):
        raise ValueError('Million-step checkpoint filename, update number or size differs from the sidecar')
    if sha(checkpoint) != sidecar['sha256']:
        raise ValueError('Million-step checkpoint SHA-256 differs from the sidecar')
    evidence[checkpoint.name] = sidecar['sha256']
    return dict(id=f'{method}__{env}__s{seed}', method=method, env=env, seed=seed, status='completed',
                updates=FINAL, source=str(source), source_signature=signature,
                artifacts=str(artifacts), checkpoint=str(checkpoint), checkpoint_sha256=sidecar['sha256'],
                flags_sha256=evidence['flags.json'], dataset_identity=data,
                training_elapsed_seconds=completion['elapsed_seconds'],
                cuda_visible_devices=runtime.get('cuda_visible_devices'))


def discover_stitch_checkpoints(search_roots, datasets, methods, bodies, seeds):
    """Return verified records, candidate rejections, and a JSON-ready read-only scan receipt.

    Select by parsed training flags, never by a path's seed or environment label.
    The first copy of identical signed checkpoint bytes wins in configured root
    order. A slot with conflicting verified weights stays unresolved. Slots with
    no matching flags are recorded separately in the scan's ``missing_slots``.
    """
    methods, seeds = set(methods), set(seeds)
    stitch_envs = {f'{body}maze-giant-stitch-v0': body for body in bodies}
    navigate_envs = {env.replace('-stitch-', '-navigate-') for env in stitch_envs}
    requested = {f'{method}__{env}__s{seed}' for env in stitch_envs for method in methods for seed in seeds}
    receipt = dict(roots=[], flags_scanned=0, flags_errors=[], stitch_flags_by_seed={},
                   giant_navigate_flags_by_seed={}, candidates=[])
    seen, file_hashes, records, rejections = set(), {}, {}, {}
    missing = []
    candidates = {key: [] for key in sorted(requested)}
    for configured in search_roots:
        root = Path(configured).expanduser().resolve()
        scan = dict(path=str(root), is_directory=root.is_dir(), flags_files=0, errors=[])
        receipt['roots'].append(scan)
        if not scan['is_directory']:
            continue
        for directory, subdirs, files in os.walk(root, onerror=lambda error: scan['errors'].append(str(error))):
            subdirs.sort()
            if 'flags.json' not in files:
                continue
            path = (Path(directory)/'flags.json').resolve()
            scan['flags_files'] += 1
            if path in seen:
                continue
            seen.add(path)
            receipt['flags_scanned'] += 1
            try:
                flags = read(path)
                env, seed, method = flags['env_name'], flags['seed'], flags['agent']['agent_name']
            except (OSError, ValueError, KeyError, TypeError) as error:
                receipt['flags_errors'].append(dict(path=str(path), error=str(error)))
                continue
            if not isinstance(env, str) or not isinstance(method, str) or type(seed) is not int:
                receipt['flags_errors'].append(dict(path=str(path), error='Invalid environment, method or seed'))
                continue
            if env in stitch_envs or env in navigate_envs:
                counts = receipt['stitch_flags_by_seed' if env in stitch_envs else 'giant_navigate_flags_by_seed']
                counts[str(seed)] = counts.get(str(seed), 0)+1
            key = f'{method}__{env}__s{seed}'
            if key not in candidates:
                continue
            entry = dict(id=key, flags=str(path), search_root=str(root), evidence={})
            receipt['candidates'].append(entry)
            try:
                record = _discovered_checkpoint(path.parent, flags, datasets[stitch_envs[env]], method,
                                                seed, env, file_hashes, entry['evidence'])
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                entry.update(status='rejected', reason=f'{type(error).__name__}: {error}')
                continue
            entry.update(status='verified', checkpoint=record['checkpoint'], source=record['source'],
                         checkpoint_sha256=record['checkpoint_sha256'], source_signature=record['source_signature'])
            candidates[key].append((record, entry))

    for key, matches in candidates.items():
        if not matches:
            reasons = [f"{entry['flags']}: {entry['reason']}" for entry in receipt['candidates'] if entry['id'] == key]
            if reasons:
                rejections[key] = reasons
            else:
                missing.append(key)
        elif len({record['checkpoint_sha256'] for record, _ in matches}) > 1:
            rejections[key] = [f"Conflicting verified checkpoints: {record['checkpoint']} ({record['checkpoint_sha256']})"
                               for record, _ in matches]
            for _, entry in matches:
                entry['status'] = 'conflict'
        else:
            records[key], selected = matches[0]
            selected['status'] = 'selected'
            for _, entry in matches[1:]:
                entry['status'] = 'duplicate'
    receipt.update(verified_slots=len(records), missing_slots=missing, rejected_slots=len(rejections),
                   unresolved_slots=len(missing)+len(rejections),
                   dataset_sha256={str(path): digest for path, digest in file_hashes.items()})
    return records, rejections, receipt


def _verify_template(body, method, template):
    artifacts = Path(template['artifacts'])
    paths = {artifacts.parent/'run.json': template['template_run_sha256'],
             artifacts/'flags.json': template['flags_sha256'],
             artifacts/'reproducibility.json': template['template_runtime_sha256']}
    if any(sha(path) != expected for path, expected in paths.items()):
        raise ValueError(f'Training template changed: {artifacts}')
    flags = read(artifacts/'flags.json')
    if (flags['env_name'], flags['agent']['agent_name'], flags['seed'], flags['train_steps'],
        flags['experiment_code_signature'], flags['restore_path'], flags['restore_epoch']) != (
            f'{body}maze-giant-navigate-v0', method, 0, FINAL, template['source_signature'], None, None):
        raise ValueError(f'Unexpected training template identity: {artifacts}')
    return flags


def _prepare_from_frozen(root, bodies, methods, raw_directory, seeds, source_plan):
    parent = Path(source_plan or baseline_artifact(STITCH_TEMPLATE_PLAN)).expanduser().resolve()
    audit = parent.parent/'analysis/completion_audit.json'
    digest = sha(parent)
    if digest != read(audit)['training_plan_sha256']:
        raise ValueError(f'Parent training plan differs from its completion audit: {parent}')
    source = read(parent)
    data = {body: dataset_identity(Path(raw_directory).expanduser().resolve(), body) for body in bodies}
    if any(data[body] != source['dataset_identity'][body] for body in bodies):
        raise ValueError('Registered Stitch dataset identity differs from the signed parent plan')
    templates = {}
    for body in bodies:
        for method in methods:
            key = f'{body}/{method}'
            template = source['templates'][key]
            flags = _verify_template(body, method, template)
            if any(flags[name] is not None for name in STREAMS):
                raise ValueError(f'Template overrides the native seed derivations: {key}')
            local_teacher_source(template)
            templates[key] = template
    plan = dict(dataset_identity=data, templates=templates, seeds=list(seeds), origin=str(parent),
                origin_sha256=digest, origin_audit=str(audit), origin_audit_sha256=sha(audit), prepared_at=stamp())
    write(root/'training_plan.json', plan)
    return plan


def prepare(root, bodies, methods, raw_directory=RAW, *, seeds=(0,), source_plan=None):
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    path=root/'training_plan.json'
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f'Invalid training seeds: {seeds}')
    if path.exists():
        plan = read(path)
        if tuple(plan.get('seeds', [0])) != seeds:
            raise ValueError('Existing training plan has a different seed allocation')
        if seeds != (0,) and (set(plan['dataset_identity']) != set(bodies)
                or set(plan['templates']) != {f'{body}/{method}' for body in bodies for method in methods}
                or any(Path(split['path']).parent != Path(raw_directory).expanduser().resolve()
                       for parts in plan['dataset_identity'].values() for split in parts.values())
                or sha(plan['origin']) != plan['origin_sha256'] or sha(plan['origin_audit']) != plan['origin_audit_sha256']):
            raise ValueError('Existing training plan differs from requested matrix or frozen inputs')
        return plan
    if seeds != (0,):
        return _prepare_from_frozen(root, bodies, methods, raw_directory, seeds, source_plan)
    src=baseline_artifact(REFERENCE)
    records=read(src)['selected']
    data={body:dataset_identity(Path(raw_directory).resolve(),body) for body in bodies}
    templates={}
    for body in bodies:
        for method in methods:
            record, = [r for r in records if (r['seed'],r['method'],r['env'])==(0,method,f'{body}maze-giant-navigate-v0')]
            flags=Path(record['artifacts'])/'flags.json'
            if sha(flags)!=record['flags_sha256']:
                raise ValueError(f'Wrong template flags: {flags}')
            local_teacher_source(record)
            run=flags.parent.parent/'run.json'
            templates[f'{body}/{method}']={**record,'template_run_sha256':sha(run),
                                          'template_runtime_sha256':sha(flags.parent/'reproducibility.json')}
    if 'point/gcivl' in templates:
        old=baseline_artifact(POINT_ARCHIVE)
        identity=read(old/'identity.json')
        verify=record_for('point','gcivl',templates['point/gcivl'],data['point'],old/'artifacts')
        for key in ('id','method','source_signature','seed','checkpoint_sha256','flags_sha256'):
            if identity[key]!=verify[key]:
                raise ValueError(f'Stitch reuse identity mismatch: {key}')
        for key,sub in [('train','train'),('official_validation','validation')]:
            if identity['dataset_identity'][key]['sha256']!=data['point'][sub]['sha256']:
                raise ValueError('Archived Stitch training data changed')
        if read(old/'artifacts/flags.json')['restore_path'] is not None:
            raise ValueError('Point GCIVL reuse must originate from scratch')
        write(root/'teachers/point/gcivl/result.json',{**verify,'reused':True,'identity_sha256':sha(old/'identity.json')})
    plan=dict(dataset_identity=data,templates=templates,origin=str(src),origin_sha256=sha(src),prepared_at=stamp())
    write(path,plan)
    return plan


def validate_resume_checkpoint(folder, step, body, method, seed, template, data):
    """Verify native parameters, optimizer, update counters and both sampler states."""
    folder = Path(folder).resolve()
    expected = _metadata(body, seed, template)
    checkpoint, side = _verified_checkpoint(folder, step, expected)
    flags = read(folder/'flags.json')
    steps = flags['train_steps']
    if not 1 <= step <= steps or (not template.get('maintained_trainer') and steps > FINAL):
        raise ValueError(f'Checkpoint step is outside the registered budget: {checkpoint}')
    flags = _verify_flags(body, method, seed, template, data, folder, steps,
                          False if template.get('maintained_trainer') else steps != FINAL)
    if read(folder/'checkpoint_metadata.json') != expected:
        raise ValueError(f'Runtime checkpoint identity differs: {checkpoint}')
    if seed or template.get('maintained_trainer'):
        _verify_new_launch(folder, flags, read(folder/'reproducibility.json'), data,
                           False if template.get('maintained_trainer') else steps != FINAL)
        _verify_full_state(checkpoint, side, method)
    return dict(step=step, artifacts=str(folder), checkpoint=str(checkpoint), checkpoint_sha256=side['sha256'],
                metadata=expected)


def _resume(attempts, body, method, seed, template, data):
    candidates = []
    rejected = []
    for previous in attempts:
        folder = previous/'artifacts'
        for side in folder.glob('checkpoint_[0-9]*.json'):
            step = int(side.stem.removeprefix('checkpoint_'))
            if step < FINAL:
                candidates.append((step, folder))
    for step, folder in sorted(candidates, reverse=True):
        try:
            verified = validate_resume_checkpoint(folder, step, body, method, seed, template, data)
            return verified, rejected
        except (OSError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as error:
            rejected.append(dict(step=step, artifacts=str(folder), error=f'{type(error).__name__}: {error}'))
    return None, rejected


def training_output(root, body, method, seed=0, *, preflight=False, preflight_name=None):
    plan_file = Path(root)/'training_plan.json'
    if plan_file.exists():
        plan = read(plan_file)
        if 'groups' in plan:
            return Path(plan['groups'][f'{body}/{method}']['path'])/f'seed_{seed:03d}'
    base = Path(root).resolve()/('preflight' if preflight else 'teachers')
    if preflight_name is not None:
        if not preflight or not preflight_name or preflight_name in ('.', '..') or Path(preflight_name).name != preflight_name:
            raise ValueError(f'Invalid preflight run name: {preflight_name!r}')
        base /= preflight_name
    base = base/body/method
    return base/f'seed_{seed:03d}' if seed else base


def _inputs(root, body, method, seed, preflight_steps):
    plan = read(Path(root)/'training_plan.json')
    if seed not in plan.get('seeds', [0]):
        raise ValueError(f'Training seed {seed} is absent from the registered plan')
    if preflight_steps is not None and not 1 <= preflight_steps < FINAL:
        raise ValueError(f'Preflight must use a positive sub-million budget: {preflight_steps}')
    return plan['templates'][f'{body}/{method}'], plan['dataset_identity'][body]


def _command(body, seed, template, data, out, gpu, gpu_index, preflight_steps, resume):
    dataset = f'{body}maze-giant-stitch-v0'
    command, cwd, env = teacher_invocation(template, {'dataset': dataset}, out)
    replacements = {'dataset_dir': str(Path(data['train']['path']).parent)}
    if seed:
        replacements['seed'] = seed
    replacements.update(template.get('training_overrides', {}))
    for key, value in template.get('agent_overrides', {}).items():
        replacements['agent.'+key] = value
    if 'save_steps' in replacements:
        replacements['save_steps'] = ','.join(map(str, replacements['save_steps']))
    if preflight_steps is not None:
        original = read(Path(template['artifacts'])/'flags.json')
        replacements.update(_short_run_flags(original, seed, preflight_steps))
        replacements['save_steps'] = ','.join(replacements['save_steps'])
    if resume is not None:
        replacements.update(restore_epoch=resume['step'], restore_path=resume['artifacts'])
    command = [arg for arg in command if arg.split('=')[0].removeprefix('--') not in replacements]
    command += [f'--{key}={value}' for key, value in replacements.items()]
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(0 if gpu_index is None else gpu_index),
               OGBENCH_DATASET_DIR=replacements['dataset_dir'], XLA_PYTHON_CLIENT_PREALLOCATE='false',
               JAX_PLATFORMS='cuda,cpu')
    if template.get('maintained_trainer'):
        from impls.runtime.sources import ogpc_root
        import sys
        command = [sys.executable, '-u', '-m', 'impls.experiments.baseline_training', 'native',
                   '--source-signature', template['source_signature'], *command[3:]]
        env['PYTHONPATH'] = str(ogpc_root())
    return command, cwd, env


def _explicit_restore(restore, body, method, seed, template, data, preflight_steps):
    if restore is None:
        return None
    step, folder = restore
    if preflight_steps is None or not 1 <= step < preflight_steps:
        raise ValueError('Explicit restore requires a preflight and a checkpoint below its update budget')
    return validate_resume_checkpoint(folder, step, body, method, seed, template, data)


def training_command(root, body, method, seed=0, *, gpu='0', gpu_index=None, preflight_steps=None,
                     preflight_name=None, restore=None):
    """Render the initial command from the registered plan without creating an attempt."""
    template, data = _inputs(root, body, method, seed, preflight_steps)
    base = training_output(root, body, method, seed, preflight=preflight_steps is not None,
                           preflight_name=preflight_name)
    resume = _explicit_restore(restore, body, method, seed, template, data, preflight_steps)
    return _command(body, seed, template, data, base/'attempt_000', gpu, gpu_index, preflight_steps, resume)


def run(root, body, method, seed=0, *, gpu='0', gpu_index=None, preflight_steps=None, preflight_name=None, restore=None):
    """Run one registered training task or isolated short preflight."""
    template, data = _inputs(root, body, method, seed, preflight_steps)
    preflight = preflight_steps is not None
    steps = preflight_steps if preflight else FINAL
    base = training_output(root, body, method, seed, preflight=preflight, preflight_name=preflight_name)
    resume = _explicit_restore(restore, body, method, seed, template, data, preflight_steps)
    dataset = f'{body}maze-giant-stitch-v0'
    base.mkdir(parents=True,exist_ok=True)
    with (base/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=base/'result.json'
        if result.exists():
            completed=read(result)
            if (completed['updates'], completed['id'], sha(completed['checkpoint'])) != (
                    steps, f'{method}__{dataset}__s{seed}', completed['checkpoint_sha256']):
                raise ValueError('Completed output changed')
            if seed and preflight and (completed['restore_step'], completed['restore_path']) != (
                    (resume['step'], resume['artifacts']) if resume else (None, None)):
                raise ValueError('Completed preflight used a different restore source')
            return completed
        _verify_template(body, method, template)
        for part in data.values():
            if sha(part['path'])!=part['sha256']:
                raise ValueError(f"Dataset file changed: {part['path']}")
        attempts = sorted(base.glob('attempt_[0-9]*'), key=lambda path: int(path.name.removeprefix('attempt_')))
        if attempts:
            latest = attempts[-1]
            exit_file = latest/'exit.json'
            prior_gpu = read(latest/'invocation.json')['environment']['CUDA_VISIBLE_DEVICES'] if (latest/'invocation.json').is_file() else gpu
            if ((latest/'artifacts/completion.json').exists()
                    and (not exit_file.is_file() or read(exit_file)['exit_code'] == 0)):
                rec = record_for(body, method, template, data, latest/'artifacts', seed=seed, steps=steps,
                                 preflight=preflight, gpu=prior_gpu)
                if seed and preflight and (rec['restore_step'], rec['restore_path']) != (
                        (resume['step'], resume['artifacts']) if resume else (None, None)):
                    raise ValueError('Recovered preflight used a different restore source')
                write(result, {**rec, 'reused': False, 'attempt': str(latest)})
                return read(result)
        rejected = []
        if not preflight:
            resume, rejected = _resume(attempts, body, method, seed, template, data)
        attempt_number = int(attempts[-1].name.removeprefix('attempt_'))+1 if attempts else 0
        out = base/f'attempt_{attempt_number:03d}'
        command, cwd, env = _command(body, seed, template, data, out, gpu, gpu_index, preflight_steps, resume)
        out.mkdir()
        write(out/'invocation.json', dict(started=stamp(), method=method, body=body, seed=seed, dataset=dataset,
              steps=steps, preflight=preflight, template_run_sha256=template['template_run_sha256'],
              source_signature=template['source_signature'], command=command, cwd=str(cwd), environment=env,
              dataset_sha256={key: part['sha256'] for key, part in data.items()}, physical_gpu=gpu_index,
              resume=resume, rejected_resume_checkpoints=rejected))
        fds = [lock.fileno()]
        if seed and 'OGPC_GPU_LOCK_FD' in os.environ:
            fds.append(int(os.environ['OGPC_GPU_LOCK_FD']))
        with (out/'stdout.log').open('a',buffering=1) as log:
            # A surviving trainer keeps both its condition and physical GPU slot locked.
            process=subprocess.Popen(command,cwd=cwd,env={**os.environ,**env},stdout=log,
                                     stderr=subprocess.STDOUT,pass_fds=tuple(fds))
            write(out/'worker.json', dict(pid=process.pid, gpu=str(gpu), physical_gpu=gpu_index, seed=seed,
                                         id=f'{method}__{dataset}__s{seed}', body=body, method=method,
                                         dataset=dataset, started=stamp()))
            code=process.wait()
        write(out/'exit.json',dict(finished=stamp(),exit_code=code))
        if code:
            raise RuntimeError(f'Teacher exited {code}: {out}/stdout.log')
        rec = record_for(body, method, template, data, out/'artifacts', seed=seed, steps=steps,
                         preflight=preflight, gpu=gpu)
        write(result,{**rec,'reused':False,'attempt':str(out)})
        return read(result)


def register_grouped(root, config):
    """Create an immutable submission referencing reusable, seed-independent groups."""
    from impls.runtime.configuration import resolve
    from impls.runtime import groups

    cfg = resolve(config)
    root = Path(root).resolve()
    groups.ensure_campaign_root(root)
    cfg['run_root'] = str(root)
    parent = Path(cfg['training_parent'])
    parent_plan = parent/'training_plan.json'
    if sha(parent_plan) != read(parent/'analysis/completion_audit.json')['training_plan_sha256']:
        raise ValueError('Parent training recipe is not the audited recipe')
    source = read(parent_plan)
    # Validate overrides before reading large data files.
    templates = {}
    for body in cfg['bodies']:
        for method in cfg['methods']:
            key = f'{body}/{method}'
            template = dict(source['templates'][key], maintained_trainer=True,
                            training_overrides=cfg['training_overrides'], agent_overrides=cfg['agent_overrides'])
            _verify_template(body, method, template)
            flags = effective_flags(template, 0)
            if any(type(flags[k]) is not int or flags[k] < 1 for k in
                   ('train_steps','save_interval','log_interval','eval_interval','eval_episodes')):
                raise ValueError(f'Invalid effective training budget: {key}')
            if any(int(step) <= 0 or int(step) > flags['train_steps'] for step in flags['save_steps']):
                raise ValueError(f'Checkpoint schedule is outside the effective update budget: {key}')
            if cfg['stop_after_step'] is not None and cfg['stop_after_step'] > flags['train_steps']:
                raise ValueError('stop_after_step exceeds train_steps')
            templates[key] = template
    data = {body: dataset_identity(Path(cfg['raw_directory']), body) for body in cfg['bodies']}
    for body in cfg['bodies']:
        for split in data[body]:
            if any(data[body][split][k] != source['dataset_identity'][body][split][k]
                   for k in ('sha256','bytes','rows','observations','actions')):
                raise ValueError('Training data content differs from the frozen parent recipe')
    parent_records = read(parent/'stitch_inventory.json')['selected']
    discovered = {}
    discovery = None
    if cfg['training_search_roots']:
        discovered,rejected,scan = discover_stitch_checkpoints(cfg['training_search_roots'],data,
                                                              cfg['methods'],cfg['bodies'],cfg['seeds'])
        if any('Conflicting verified checkpoints' in reason for reasons in rejected.values() for reason in reasons):
            raise ValueError(f'Conflicting completed checkpoints require an explicit source choice: {rejected}')
        discovery = dict(scan=scan,rejected=rejected,selected=discovered)
    with groups.locked(root/'registration.lock'):
        requests = root/'requests'
        requests.mkdir(exist_ok=True)
        request = requests/f'request_{len(list(requests.glob("request_*"))):04d}'
        request.mkdir()
        if discovery is not None:
            write(request/'checkpoint_discovery.json',discovery)
        plan = dict(schema_version=2, dataset_identity=data, templates=templates, seeds=cfg['seeds'],
                    origin=str(parent_plan), origin_sha256=sha(parent_plan), groups={})
        tasks = []
        for key, template in templates.items():
            body, method = key.split('/')
            flags = effective_flags(template, 0)
            shared_flags = {k:flags[k] for k in SCIENTIFIC_FLAGS if k != 'seed'}
            scientific = dict(kind='baseline_training', body=body, method=method,
                              dataset=f'{body}maze-giant-stitch-v0',
                              data={split:{k:v for k,v in part.items() if k != 'path'} for split,part in data[body].items()},
                              training=shared_flags, source_signature=template['source_signature'],
                              numeric_packages=read(Path(template['artifacts'])/'reproducibility.json')['package_versions'])
            group = groups.register(cfg['groups_root'], scientific, cfg['seeds'], request=str(request))
            plan['groups'][key] = group
            # Existing seed-0 weights join the group only when their whole recipe matches.
            parent_candidates=[record for record in parent_records if record['seed'] in cfg['import_parent_seeds']]
            for record in [*parent_candidates,*discovered.values()]:
                if (record['method'],record['env']) != (method,scientific['dataset']):
                    continue
                actual = read(Path(record['artifacts'])/'flags.json')
                if any(actual[k] != v for k,v in shared_flags.items()):
                    continue
                checked = record_for(body,method,source['templates'][key],data[body],record['artifacts'],
                                     seed=record['seed'],steps=flags['train_steps'])
                _verify_full_state(Path(checked['checkpoint']),read(Path(checked['artifacts'])/f"checkpoint_{checked['updates']}.json"),method)
                groups.register(cfg['groups_root'],scientific,[record['seed']],request=str(request))
                folder = Path(group['path'])/f"seed_{record['seed']:03d}"
                with groups.locked(folder/'training.lock'):
                    if not (folder/'result.json').exists():
                        groups.publish_result(folder,{**checked,'origin_kind':'imported_parent','reused':True},
                                              [checked['checkpoint'],Path(checked['artifacts'])/'completion.json',
                                               Path(checked['artifacts'])/'flags.json',Path(checked['artifacts'])/'checkpoint_metadata.json',
                                               Path(checked['artifacts'])/f"checkpoint_{checked['updates']}.json"])
                        write(folder/'reference.json',dict(parent=str(parent),original_artifacts=record['artifacts'],
                              checkpoint_sha256=record['checkpoint_sha256']))
            for seed in cfg['seeds']:
                tasks.append(dict(body=body,method=method,seed=seed,updates=flags['train_steps'],group=group,
                                  model_id=f'{method}__{body}maze-giant-stitch-v0__s{seed}'))
            groups.summarize(group['path'])
        write(request/'config.json',cfg)
        write(request/'training_plan.json',plan)
        write(request/'tasks.json',dict(tasks=tasks))
        (request/'plan.md').write_bytes(Path(cfg['design']).read_bytes())
        write(request/'protocol.json',dict(schema_version=2,study_kind=cfg['study_kind'],
              registered_at=stamp(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ogpc_root(),text=True).strip(),
              files={name:sha(request/name) for name in
                                         ('config.json','training_plan.json','tasks.json','plan.md')}))
        write(request/'request.json',dict(campaign_root=str(root),request=str(request)))
        write(root/'active_request.json',dict(request=str(request)))
        write(request/'status.json',dict(status='registered',planned=len(tasks)))
    print(f'Registered {len(tasks)} tasks in {len(plan["groups"])} shared experiment groups at {request}',flush=True)
    return request


def run_grouped(root, body, method, seed, *, allow_launch=True):
    """Execute or restore one seed under a held group-seed lock."""
    from impls.runtime import groups

    root,cfg = grouped_request(root)
    plan = read(root/'training_plan.json')
    task, = [t for t in read(root/'tasks.json')['tasks'] if (t['body'],t['method'],t['seed'])==(body,method,seed)]
    group = task['group']
    groups.verify(group)
    template,data = plan['templates'][f'{body}/{method}'],plan['dataset_identity'][body]
    target = task['updates']
    base = Path(group['path'])/f'seed_{seed:03d}'
    with groups.locked(base/'training.lock') as lock:
        result_path = base/'result.json'
        if result_path.exists():
            try:
                prior = groups.verify_result(result_path)
                if (prior.get('env'),prior.get('method'),prior.get('seed'),prior.get('updates')) != (
                        f'{body}maze-giant-stitch-v0',method,seed,target):
                    raise ValueError('Completed result belongs to a different seed or recipe')
                provenance_template = dict(template,maintained_trainer=False) if prior.get('origin_kind')=='imported_parent' else template
                record_for(body,method,provenance_template,data,Path(prior['checkpoint']).parent,seed=seed,steps=target)
            except (ValueError,OSError,KeyError) as error:
                if not allow_launch:
                    if cfg['mode']=='reuse':raise
                    return None
                rejected_folder = base/'rejected_results'
                rejected_folder.mkdir(exist_ok=True)
                preserved = rejected_folder/f'receipt_{len(list(rejected_folder.glob("receipt_*.json"))):03d}.json'
                result_path.rename(preserved)
                write(base/'invalid_result.json',dict(at=stamp(),error=str(error),receipt=str(preserved)))
            else:
                if cfg['mode'] != 'fresh' or prior.get('request') == str(root):
                    return _publish_task(root,task,dict(prior,reused=True))
                if not allow_launch:
                    return None
                write(Path(prior.get('attempt',base))/'completed_result.json',prior)
                result_path.unlink()
        if cfg['mode'] == 'reuse':
            raise ValueError(f'No verified completed result to reuse for {task["model_id"]}')
        if not allow_launch:
            return None
        gpu = os.environ['CUDA_VISIBLE_DEVICES']
        physical = int(os.environ['OGPC_GPU_PHYSICAL_INDEX'])
        attempts = sorted(base.glob('attempt_[0-9]*'))
        same_request = [p for p in attempts if (p/'invocation.json').exists() and read(p/'invocation.json').get('request')==str(root)]
        previous_invocations = [read(p/'invocation.json') for p in attempts if (p/'invocation.json').exists()]
        generation = str(root)
        if previous_invocations and (cfg['mode'] == 'resume' or same_request):
            generation = previous_invocations[-1].get('generation', previous_invocations[-1]['request'])
        resume = None
        rejected = []
        candidates = []
        if cfg['mode'] == 'resume' or same_request:
            for previous in attempts:
                if not (previous/'invocation.json').exists():
                    continue
                previous_input = read(previous/'invocation.json')
                if previous_input.get('generation',previous_input['request']) != generation:
                    continue
                for side in (previous/'artifacts').glob('checkpoint_[0-9]*.json'):
                    candidates.append((int(side.stem.removeprefix('checkpoint_')),side.parent))
            for step,folder in sorted(candidates,reverse=True):
                try:
                    checked = validate_resume_checkpoint(folder,step,body,method,seed,template,data)
                    if step > target:
                        raise ValueError('Saved step exceeds this group budget')
                    if step == target:
                        rec = record_for(body,method,template,data,folder,seed=seed,steps=target)
                        saved = groups.publish_result(base,dict(rec,request=str(root),attempt=str(folder.parent),reused=True),
                                                      [rec['checkpoint'],folder/'flags.json',folder/'completion.json'])
                        return _publish_task(root,task,saved)
                    resume = checked
                    break
                except (ValueError,OSError,KeyError,EOFError,pickle.UnpicklingError) as error:
                    rejected.append(dict(path=str(folder),step=step,error=str(error)))
        out = base/f'attempt_{len(attempts):03d}'
        out.mkdir()
        for part in data.values():
            if sha(part['path']) != part['sha256']:
                raise ValueError('Registered training data changed')
        command,cwd,env = _command(body,seed,template,data,out,gpu,physical,None,resume)
        if cfg['stop_after_step'] is not None:
            command.append(f"--stop_after_step={cfg['stop_after_step']}")
        write(out/'invocation.json',dict(started=stamp(),request=str(root),purpose=cfg['purpose'],generation=generation,group=group,method=method,body=body,
              seed=seed,dataset=f'{body}maze-giant-stitch-v0',steps=target,preflight=False,
              command=command,cwd=str(cwd),environment=env,source_signature=template['source_signature'],
              dataset_sha256={name:part['sha256'] for name,part in data.items()},physical_gpu=physical,
              resume=resume,rejected_resume_checkpoints=rejected))
        write(base/'status.json',dict(status='running',attempt=str(out),request=str(root),seed=seed))
        fds = [lock.fileno()]
        if 'OGPC_GPU_LOCK_FD' in os.environ:
            fds.append(int(os.environ['OGPC_GPU_LOCK_FD']))
        with (out/'stdout.log').open('w') as log:
            process = subprocess.Popen(command,cwd=cwd,env={**os.environ,**env},stdout=log,stderr=subprocess.STDOUT,
                                       pass_fds=tuple(fds))
            write(out/'worker.json',dict(pid=process.pid,gpu=gpu,physical_gpu=physical,method=method,body=body,
                                        seed=seed,dataset=f'{body}maze-giant-stitch-v0',started=stamp()))
            code = process.wait()
        write(out/'exit.json',dict(exit_code=code,finished=stamp()))
        if code:
            write(base/'status.json',dict(status='interrupted',attempt=str(out),exit_code=code,seed=seed))
            raise RuntimeError(f'Training failed with exit {code}: {out}/stdout.log')
        artifacts = out/'artifacts'
        done = read(artifacts/'completion.json')
        if done['status'] == 'paused':
            checkpoint = validate_resume_checkpoint(artifacts,done['final_step'],body,method,seed,template,data)
            result = dict(status='paused',seed=seed,updates=done['final_step'],checkpoint=checkpoint['checkpoint'],
                          checkpoint_sha256=checkpoint['checkpoint_sha256'],attempt=str(out),request=str(root))
            write(base/'status.json',result)
        else:
            rec = record_for(body,method,template,data,artifacts,seed=seed,steps=target,gpu=gpu)
            runtime = read(artifacts/'reproducibility.json')
            if runtime['agent_class_module'] != 'impls.agents.'+method:
                raise ValueError('Trainer used an unexpected algorithm implementation')
            result = groups.publish_result(base,dict(rec,request=str(root),attempt=str(out),reused=False),
                                           [rec['checkpoint'],artifacts/'completion.json',artifacts/'flags.json',
                                            artifacts/'reproducibility.json',artifacts/'checkpoint_metadata.json',
                                            artifacts/f'checkpoint_{target}.json'])
            write(base/'status.json',dict(status='completed',seed=seed,attempt=str(out)))
        write(out/'result.json',result)
        _publish_task(root,task,result)
    groups.summarize(group['path'])
    return result


def _publish_task(root, task, result):
    files = {result['checkpoint']:sha(result['checkpoint'])}
    folder = Path(result['checkpoint']).parent
    for name in ('flags.json','checkpoint_metadata.json','reproducibility.json','completion.json'):
        if (folder/name).exists():
            files[str(folder/name)] = sha(folder/name)
    sidecar = folder/f"checkpoint_{result['updates']}.json"
    files[str(sidecar)] = sha(sidecar)
    receipt = dict(task=task,result=result,files=files)
    name = '__'.join(('train',task['body'],task['method'],str(task['seed'])))
    write(Path(root)/'task_results'/(name+'.json'),receipt)
    return result


def grouped_report(root, *, update_status=False):
    from impls.runtime import groups

    root,cfg = grouped_request(root)
    tasks = read(root/'tasks.json')['tasks']
    rows = []
    for task in tasks:
        groups.verify(task['group'])
        name = '__'.join(('train',task['body'],task['method'],str(task['seed'])))
        file = root/'task_results'/(name+'.json')
        result = dict(status='pending',updates=None)
        if file.exists():
            receipt = read(file)
            if any(sha(p)!=h for p,h in receipt['files'].items()):
                raise ValueError(f'Training task artifact changed: {name}')
            result = receipt['result']
            if result['status']=='completed':
                plan = read(root/'training_plan.json')
                template=plan['templates'][f"{task['body']}/{task['method']}"]
                if result.get('origin_kind')=='imported_parent':
                    template=dict(template,maintained_trainer=False)
                record_for(task['body'],task['method'],template,
                           plan['dataset_identity'][task['body']],Path(result['checkpoint']).parent,
                           seed=task['seed'],steps=task['updates'])
        else:
            status_file=Path(task['group']['path'])/f"seed_{task['seed']:03d}"/'status.json'
            if status_file.exists():
                observed=read(status_file)
                if observed.get('request')==str(root):result.update(observed)
        rows.append({**task,'planned_updates':task['updates'],**result})
    for group in {task['group']['path'] for task in tasks}:
        groups.summarize(group)
    completed = [row for row in rows if row['status']=='completed']
    summary = dict(status='completed' if len(completed)==len(tasks) else 'incomplete',
                   planned=len(tasks),completed=len(completed),results=rows)
    write(root/'analysis/training_status.json',summary)
    write(root/'stitch_inventory.json',dict(selected=completed))
    lines = ['# 基线训练结果','',f'已完成 {len(completed)}/{len(tasks)} 项训练。','',
             '| 身体 | 方法 | Seed | 状态 | 已验证 / 目标更新数 | checkpoint |', '|---|---|---:|---|---:|---|']
    for row in rows:
        checkpoint = row.get('checkpoint')
        link = f'[权重]({checkpoint})' if checkpoint else ''
        lines.append(f"| {row['body']} | {row['method']} | {row['seed']} | {row['status']} | {row.get('updates') or '—'} / {row['planned_updates']} | {link} |")
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    if update_status:
        state='paused' if rows and all(row['status']=='paused' for row in rows) else summary['status']
        write(root/'status.json',dict(status=state,planned=len(tasks),completed=len(completed)))
    groups.campaign_index(read(root/'request.json')['campaign_root'])
    return summary


def execute_grouped(root):
    from impls.runtime.execution import gpu_lock, gpu_inventory
    from impls.runtime.queue import Job, run_wave, snapshot
    from impls.runtime.groups import locked

    root,cfg = grouped_request(root)
    with locked(root/'dispatch.lock'):
        plan = read(root/'training_plan.json')
        for template in plan['templates'].values():
            expected = read(Path(template['artifacts'])/'reproducibility.json')['package_versions']
            for package,version in expected.items():
                if importlib.metadata.version(package) != version:
                    raise ValueError(f'Activate the registered training environment: {package} must be {version}')
        if cfg['purpose'] == 'formal':
            if not cfg['validation_receipt']:
                raise ValueError('Formal training requires a completed registered preflight receipt')
            pinned=root/'accepted_preflight.json'
            identity=root/'accepted_preflight_identity.json'
            if pinned.exists():
                if sha(pinned)!=read(identity)['sha256']:
                    raise ValueError('Accepted preflight receipt changed')
                gate=read(pinned)
            else:
                gate=read(cfg['validation_receipt'])
            if not (root/'source').exists():
                import shutil
                import tempfile
                approved=Path(gate['executed_sources']['resumed']['path'])
                if sha(approved/'manifest.json')!=gate['executed_sources']['resumed']['manifest_sha256']:
                    raise ValueError('Accepted training source manifest changed')
                with tempfile.TemporaryDirectory(dir=root,prefix='.accepted-source-') as temporary:
                    staging=Path(temporary)/'source'
                    shutil.copytree(approved,staging)
                    staging.rename(root/'source')
            source = snapshot(root)
            if not gate.get('passed') or gate.get('training_execution_signature') != training_execution_signature(source):
                raise ValueError('Training implementation differs from the accepted preflight')
            if gate.get('physical_gpus') != cfg['physical_gpus'] or gate.get('processes_per_gpu') != cfg['processes_per_gpu']:
                raise ValueError('Device allocation differs from the accepted preflight')
            if not set(cfg['methods']) <= set(gate.get('methods',[])):
                raise ValueError('Preflight did not cover every requested algorithm')
            for key,template in plan['templates'].items():
                flags=effective_flags(template,0)
                recipe={k:flags[k] for k in SCIENTIFIC_FLAGS if k!='seed'}
                if gate.get('formal_recipes',{}).get(key)!=recipe:
                    raise ValueError(f'Training recipe differs from accepted preflight: {key}')
            for body,parts in plan['dataset_identity'].items():
                if gate.get('dataset_sha256',{}).get(body)!={split:part['sha256'] for split,part in parts.items()}:
                    raise ValueError('Training data differ from accepted preflight')
            if not pinned.exists():
                write(pinned,gate)
                write(identity,dict(source=cfg['validation_receipt'],sha256=sha(pinned)))
        else:
            source = snapshot(root)
        tasks = read(root/'tasks.json')['tasks']
        for task in tasks:
            receipt=root/'task_results'/('__'.join(('train',task['body'],task['method'],str(task['seed'])))+'.json')
            valid=False
            if receipt.exists():
                try:
                    saved=read(receipt)
                    valid=saved['result']['status']=='completed' and all(sha(path)==digest for path,digest in saved['files'].items())
                except (OSError,ValueError,KeyError):
                    valid=False
            if not valid:
                if receipt.exists():
                    rejected=root/'rejected_task_receipts';rejected.mkdir(exist_ok=True)
                    receipt.rename(rejected/(receipt.stem+f'_{len(list(rejected.iterdir())):03d}.json'))
                run_grouped(root,task['body'],task['method'],task['seed'],allow_launch=False)
        if all((root/'task_results'/('__'.join(('train',t['body'],t['method'],str(t['seed'])))+'.json')).exists() for t in tasks):
            summary=grouped_report(root,update_status=True)
            if summary['completed']==len(tasks):
                return
        devices = [gpu_inventory(index) for index in cfg['physical_gpus']]
        slots = [dict(physical_gpu=d['physical_index'],gpu_uuid=d['uuid'],slot=i)
                 for d in devices for i in range(cfg['processes_per_gpu'])]
        runtime = dict(cfg,worker_command='baseline-study',gpu_stages=['train'],gpu_workers=len(slots),
                       gpu_slots=slots,cpu_workers=cfg['cpu_workers'])
        write(root/'device_admission.json',dict(devices=devices,slots=slots))
        jobs = [Job(('train',row['body'],row['method'],str(row['seed']))) for row in tasks]
        with ExitStack() as ownership:
            fds = {d['uuid']:ownership.enter_context(gpu_lock(d['uuid'],hold_inherited=True)) for d in devices}
            runtime['_device_lock_fds'] = fds
            try:
                run_wave(root,source,jobs,runtime,'registered experiment-group training')
            except BaseException as error:
                summary = grouped_report(root)
                write(root/'status.json',dict(status='interrupted',error=str(error),
                                             completed=summary['completed'],planned=summary['planned']))
                raise
            else:
                grouped_report(root,update_status=True)


def training_execution_signature(base=None):
    """Fingerprint the training dependency closure, independently of graph reporting code."""
    from impls.runtime.sources import ogpc_root
    repo = Path(base or ogpc_root())
    paths = [repo/'impls/experiments/baseline_training.py', repo/'impls/experiments/baseline_trainer.py',
             repo/'impls/experiments/baseline_campaign.py', repo/'scripts/ogpc.py',
             repo/'impls/evaluation/native_policy.py']
    for directory in ('agents','networks','data','runtime'):
        paths.extend((repo/'impls'/directory).glob('*.py'))
    files = {str(p.relative_to(repo)):sha(p) for p in sorted(set(paths))}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def grouped_main(action, root, config=None, job=None):
    if action == 'prepare':
        register_grouped(root, config)
        return
    root,cfg = grouped_request(root)
    if action == 'status':
        print((root/'status.json').read_text())
    elif action == 'report':
        summary = grouped_report(root)
        if summary['status'] == 'completed':
            from impls.experiments.baseline_stitch_training_audit import audit_grouped_completion
            audit_grouped_completion(root)
        print(json.dumps(dict(status=summary['status'],completed=summary['completed'],planned=summary['planned'])))
    elif action == 'execute':
        return execute_grouped(root)
    elif action == 'worker':
        stage,body,method,seed = json.loads(job)
        if stage != 'train':
            raise ValueError(f'Unsupported grouped worker stage: {stage}')
        run_grouped(root,body,method,int(seed))
    else:
        raise ValueError(f'Unsupported grouped action: {action}')


if __name__ == '__main__':
    if len(sys.argv) < 4 or sys.argv[1:3] != ['native','--source-signature']:
        raise SystemExit('Native execution is launched by baseline-study with a registered source signature')
    signature = sys.argv[3]
    # Resolve the maintained package before adding the historical environment/config search path.
    import impls.agents
    from impls.runtime.provenance import verify_baseline_migration
    verify_baseline_migration()
    source = local_teacher_source('/registered/baseline/source', signature)
    sys.path[:0] = [str(source/'impls'),str(source)]
    from absl import app
    from impls.experiments.baseline_trainer import main as native_main
    app.run(native_main, argv=[sys.argv[0],*sys.argv[4:]])
