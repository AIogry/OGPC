"""Prepare Giant-Stitch baselines and identify completed frozen training runs."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
from zipfile import ZipFile

import numpy as np

from impls.runtime.training import teacher_invocation
from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, write
from impls.runtime.sources import local_teacher_source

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
    expected = {k:original[k] for k in SCIENTIFIC_FLAGS}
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
    flags = read(Path(template['artifacts'])/'flags.json')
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
    if method in ('gcbc', 'gciql', 'gcivl'):
        adam = network['opt_state']['0']
        if int(adam['count']) != side['step'] or not adam['mu'] or not adam['nu']:
            raise ValueError(f'Adam update count or moment state differs: {checkpoint}')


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
    if seed:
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
    if (not evalrows and (not preflight or flags['restore_epoch'] is None)
            or not preflight and int(evalrows[-1]['step']) != FINAL):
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
    if not 1 <= step <= steps <= FINAL:
        raise ValueError(f'Checkpoint step is outside the registered budget: {checkpoint}')
    flags = _verify_flags(body, method, seed, template, data, folder, steps, steps != FINAL)
    if read(folder/'checkpoint_metadata.json') != expected:
        raise ValueError(f'Runtime checkpoint identity differs: {checkpoint}')
    if seed:
        _verify_new_launch(folder, flags, read(folder/'reproducibility.json'), data, steps != FINAL)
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
