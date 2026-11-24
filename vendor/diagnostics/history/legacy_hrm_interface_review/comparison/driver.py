#!/usr/bin/env python3
"""Two-seed continuation to one million updates with a matched MLP control.

Original numerical training code is unchanged. Each seed shares its low learner
and MQE between the two proposal architectures. MLP replays the first 100k
proposal batches, then both proposals consume the exact same batch per update.
"""
import argparse
import copy
import csv
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT / 'scripts'), str(ROOT)]
import numpy as np
from round1.data import Samplers, sha256
from round1.runtime import gpu_inventory, gpu_lock, process_identity, training_environment
from evaluate_dual_value_round1 import stamp, write, phase, TRAIN_RUN, CACHE
from train_dual_value_pilot import prepare

CRITICS = TRAIN_RUN.parent / 'high_value_validation_200k_20261111'
TARGET = 1_000_000
MILESTONES = (200_000, 500_000, 1_000_000)


def verify_frozen(protocol):
    for relative, digest in protocol['source_files'].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f'Frozen source changed: {relative}')


def atomic_pickle(path, payload, **metadata):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(payload, stream, pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    write(path.with_suffix('.json'), {'sha256': sha256(path), **metadata})


def module_steps(states, mlp):
    return {**{name: int(state.step) - 1 for name, state in states.items()},
            'mlp': int(mlp.step) - 1}


def check_counts(states, mlp, expected):
    actual = module_steps(states, mlp)
    if actual != expected:
        raise ValueError(f'Module update counts differ: {actual} != {expected}')


def checkpoint_payload(states, mlp, samplers, config, protocol, lineage, campaign,
                       phase_name, mlp_sampler=None):
    import flax.serialization
    import jax
    counts = module_steps(states, mlp)
    return {
        'schema': 'round1_million_v1', 'step': min(counts.values()),
        'module_steps': counts, 'phase': phase_name, 'config': config,
        'models': {name: jax.device_get(flax.serialization.to_state_dict(state))
                   for name, state in states.items()},
        'mlp': jax.device_get(flax.serialization.to_state_dict(mlp)),
        'mlp_config': {'core_width': 256},
        'samplers': copy.deepcopy(samplers.get_state()),
        'mlp_warmup_rng': (copy.deepcopy(mlp_sampler.rngs['proposal'].bit_generator.state)
                           if mlp_sampler is not None else None),
        'lineage': lineage, 'campaign': str(campaign),
        'source_archive_sha256': protocol['source_archive_sha256'],
        'created_at': stamp(),
    }


def restored_million(path, states, mlp, samplers, warmup_sampler, config, protocol):
    """Explicit restart support, including optimizer and mixed-stage RNG states."""
    import flax.serialization
    from round1.checkpoints import _verify_config, _verify_tree
    path = Path(path)
    sidecar = json.loads(path.with_suffix('.json').read_text())
    if sha256(path) != sidecar['sha256']:
        raise ValueError('Continuation checkpoint digest mismatch.')
    with path.open('rb') as stream:
        saved = pickle.load(stream)
    if saved.get('schema') != 'round1_million_v1':
        raise ValueError('Unknown continuation checkpoint schema.')
    if saved.get('source_archive_sha256') != protocol['source_archive_sha256']:
        raise ValueError('Continuation checkpoint belongs to different frozen code.')
    _verify_config(saved['config'], config)
    counts = saved.get('module_steps', {})
    if (set(counts) != {'low', 'mqe', 'proposal', 'mlp'} or
            any(isinstance(v, bool) or not isinstance(v, int) or not 0 < v <= TARGET
                for v in counts.values()) or saved.get('step') != min(counts.values())):
        raise ValueError('Continuation module counts or minimum step are invalid.')
    phase_name = saved.get('phase')
    if phase_name == 'mlp_replay_first_100k':
        valid = (counts['low'] == counts['proposal'] == 100000 and
                 counts['mqe'] == 200000 and counts['mlp'] <= 100000 and
                 saved.get('mlp_warmup_rng') is not None)
    elif phase_name == 'training_to_1m':
        valid = (counts['low'] == counts['proposal'] == counts['mlp'] >= 100000 and
                 counts['mqe'] == max(200000, counts['proposal']) and
                 saved.get('mlp_warmup_rng') is None)
    else:
        valid = False
    if not valid:
        raise ValueError('Continuation phase, counts or MLP warmup RNG are inconsistent.')
    if set(saved.get('samplers', {})) != {'value', 'low_actor', 'mqe', 'proposal'}:
        raise ValueError('Continuation requires all four sampler RNG streams.')
    if set(saved.get('models', {})) != set(states):
        raise ValueError('Continuation model keys differ.')
    restored = {}
    for name, template in states.items():
        restored[name] = flax.serialization.from_state_dict(template, saved['models'][name])
        _verify_tree(template, restored[name], name)
    new_mlp = flax.serialization.from_state_dict(mlp, saved['mlp'])
    _verify_tree(mlp, new_mlp, 'mlp')
    check_counts(restored, new_mlp, saved['module_steps'])
    if sidecar.get('module_steps') != saved['module_steps'] or sidecar['step'] != saved['step']:
        raise ValueError('Continuation sidecar counts differ.')
    pending_rngs = copy.deepcopy(samplers.rngs)
    for name, rng in pending_rngs.items():
        rng.bit_generator.state = copy.deepcopy(saved['samplers'][name])
    pending_warm = copy.deepcopy(warmup_sampler.rngs['proposal'])
    if saved['mlp_warmup_rng'] is not None:
        pending_warm.bit_generator.state = copy.deepcopy(saved['mlp_warmup_rng'])
    samplers.set_state({name: rng.bit_generator.state for name, rng in pending_rngs.items()})
    warmup_sampler.rngs['proposal'].bit_generator.state = pending_warm.bit_generator.state
    return restored, new_mlp, saved['lineage']


def worker(args):
    import flax.serialization
    import jax
    from round1.learning import create_models, update_low, update_mqe, update_proposal
    from round1_million.mlp import create_mlp
    from round1_million.resume import load_sources

    root = args.run_root
    if root.exists() and not args.resume:
        raise FileExistsError(f'Refuse to overwrite an existing worker: {root}')
    root.mkdir(parents=True, exist_ok=bool(args.resume))
    protocol = json.loads((args.campaign_root / 'protocol.json').read_text())
    verify_frozen(protocol)
    if sha256(args.campaign_root / 'source.zip') != protocol['source_archive_sha256']:
        raise ValueError('Frozen archive digest mismatch.')
    if not jax.devices() or any(device.platform != 'gpu' for device in jax.devices()):
        raise RuntimeError(f'GPU required: {jax.devices()}')
    phase(root, 'initialize', seed=args.worker, target_total_steps=TARGET)
    data, pool, manifest = prepare(Path(protocol['cache']), 32768)
    original = Path(protocol['base_checkpoints'][str(args.worker)])
    critic_path = Path(protocol['critic_checkpoints'][str(args.worker)])
    if (sha256(original) != protocol['base_sha256'][str(args.worker)] or
            sha256(critic_path) != protocol['critic_sha256'][str(args.worker)]):
        raise ValueError('Registered source checkpoints changed.')
    config = json.loads((original.parent / 'flags.json').read_text())
    config['steps'] = TARGET
    for package, version in config['versions'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'Runtime package changed: {package}')
    for key, value in config['runtime_environment'].items():
        if os.environ.get(key) != value:
            raise ValueError(f'Numerical runtime setting changed: {key}')
    for key in ('contract', 'pool_sha256', 'unique_labels', 'pool_summary'):
        if manifest[key] != config['pool_manifest'][key]:
            raise ValueError(f'Training pool changed: {key}')
    states = create_models(config, args.worker)
    samplers = Samplers(data, pool, args.worker)
    states, counts, lineage = load_sources(
        original, critic_path,
        config, states, samplers, ROOT)
    mlp = create_mlp(config, args.worker)
    warmup_sampler = Samplers(data, pool, args.worker)
    if args.resume:
        states, mlp, lineage = restored_million(
            args.resume, states, mlp, samplers, warmup_sampler, config, protocol)
    write(root / 'config.json', config)
    write(root / 'lineage.json', lineage)
    params = {name: sum(int(x.size) for x in jax.tree_util.tree_leaves(state.params))
              for name, state in {**states, 'mlp': mlp}.items()}
    write(root / 'parameter_counts.json', params)
    begin = time.monotonic()
    timings = {'mlp_warmup_seconds': 0., 'aligned_training_seconds': 0.}
    stream = (root / (f'train_restart_{time.time_ns()}.csv' if args.resume else 'train.csv')).open('x')
    columns = ['stage', 'step', 'elapsed_seconds', 'seconds_per_update',
               'low_loss', 'mqe_loss', 'hrm_mse', 'mlp_mse']
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    last_log = time.monotonic()
    last_step = int(mlp.step) - 1

    def record(stage, step, metrics):
        nonlocal last_log, last_step
        now = time.monotonic()
        row = {'stage': stage, 'step': step, 'elapsed_seconds': now - begin,
               'seconds_per_update': (now-last_log) / max(1, step-last_step), **metrics}
        writer.writerow(row)
        stream.flush()
        phase(root, stage, last_step=step, module_steps=module_steps(states, mlp),
              elapsed_seconds=now-begin, seconds_per_update=row['seconds_per_update'],
              target_total_steps=TARGET, metrics=metrics)
        last_log, last_step = now, step

    def numeric(metrics):
        values = {key: float(value) for key, value in jax.device_get(metrics).items()}
        if not all(np.isfinite(value) for value in values.values()):
            raise FloatingPointError(f'Nonfinite training metrics: {values}')
        return values

    def save(name, stage, warm=None):
        payload = checkpoint_payload(states, mlp, samplers, config, protocol,
                                     lineage, args.campaign_root, stage, warm)
        path = root / name
        atomic_pickle(path, payload, step=payload['step'], module_steps=payload['module_steps'])
        return path

    try:
        warm_begin = time.monotonic()
        # Same sampler seed, same prepared label pool, same batch size as old HRM.
        warm_start = int(mlp.step)
        for step in range(warm_start, 100_001):
            mlp, mm = update_proposal(mlp, warmup_sampler.proposal(config['batch_size']))
            mm = numeric(mm)
            if step == warm_start or step % 1000 == 0:
                record('mlp_replay_first_100k', step, {'mlp_mse': mm['mse']})
            if step % 50_000 == 0 and step < 100_000:
                save('latest.pkl', 'mlp_replay_first_100k', warmup_sampler)
        if warm_start <= 100_000:
            if warmup_sampler.get_state()['proposal'] != samplers.get_state()['proposal']:
                raise ValueError('MLP did not replay the exact first 100k HRM sampling stream.')
            write(root / 'matched_batches_check.json', {
                'first_100k_proposal_rng_matches_original_hrm': True,
                'later_updates': 'one sampled batch passed unchanged to both independent proposals',
                'same_initial_shared_named_layers': True,
            })
            atomic_pickle(root / 'mlp_0100000.pkl', {
                'step': 100000, 'config': config,
                'mlp': jax.device_get(flax.serialization.to_state_dict(mlp)),
                'proposal_rng': warmup_sampler.get_state()['proposal'],
                'original_hrm_checkpoint': str(original),
            }, step=100000)
        timings['mlp_warmup_seconds'] = time.monotonic() - warm_begin
        start = int(states['proposal'].step)
        expected = module_steps(states, mlp)
        if expected['low'] != expected['proposal'] or expected['mlp'] != expected['proposal']:
            raise ValueError('Proposal/low counts must align before joint continuation.')
        if expected['mqe'] != max(200_000, expected['proposal']):
            raise ValueError('Unexpected MQE continuation offset.')
        last_log, last_step = time.monotonic(), start-1
        training_begin = time.monotonic()
        for step in range(start, TARGET+1):
            states['low'], lm = update_low(states['low'], samplers.low(config['batch_size']))
            lm = numeric(lm)
            qm = None
            if step > 200_000:
                states['mqe'], qm = update_mqe(states['mqe'], samplers.mqe(config['batch_size']))
                qm = numeric(qm)
            batch = samplers.proposal(config['batch_size'])
            states['proposal'], hm = update_proposal(states['proposal'], batch)
            mlp, mm = update_proposal(mlp, batch)
            hm, mm = numeric(hm), numeric(mm)
            if step == start or step % 1000 == 0:
                record('training_to_1m', step, {
                    'low_loss': lm['value_loss']+lm['actor_loss'],
                    'mqe_loss': qm['critic_loss'] if qm else '',
                    'hrm_mse': hm['mse'], 'mlp_mse': mm['mse']})
            if step % 50_000 == 0:
                check_counts(states, mlp, {'low': step, 'proposal': step,
                                          'mlp': step, 'mqe': max(step, 200_000)})
                if step in MILESTONES:
                    path = save(f'checkpoint_{step:07d}.pkl', 'training_to_1m')
                    # Latest is a hard link to this immutable checkpoint until replaced.
                    for suffix in ('.pkl', '.json'):
                        link = root / ('latest'+suffix)
                        temporary = root / ('latest'+suffix+'.link')
                        temporary.unlink(missing_ok=True)
                        os.link(path.with_suffix(suffix), temporary)
                        temporary.replace(link)
                else:
                    save('latest.pkl', 'training_to_1m')
        timings['aligned_training_seconds'] = time.monotonic()-training_begin
        write(root / 'training_timings.json', timings)
        final_path = root / 'checkpoint_1000000.pkl'
        # Verify the actual stored complete state before releasing it for inference.
        with final_path.open('rb') as file:
            saved = pickle.load(file)
        for name, state in {**states, 'mlp': mlp}.items():
            serialized = saved['mlp'] if name == 'mlp' else saved['models'][name]
            restored = flax.serialization.from_state_dict(state, serialized)
            for a, b in zip(jax.tree_util.tree_leaves(flax.serialization.to_state_dict(state)),
                            jax.tree_util.tree_leaves(flax.serialization.to_state_dict(restored))):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        write(root / 'checkpoint_reload_check.json', {'all_parameters_optimizer_constants_exact': True,
                                                       'module_steps': saved['module_steps']})
        stream.close()
        phase(root, 'training_completed', last_step=TARGET, module_steps=saved['module_steps'])
        del states, mlp, saved, restored, state, data, pool, samplers, warmup_sampler
        if 'batch' in locals():
            del batch
        gc.collect()
        jax.clear_caches()
        verify_frozen(protocol)
        from evaluate_round1_million import run_evaluation
        run_evaluation(final_path, root / 'evaluation', args.campaign_root)
        write(root / 'run.json', {'status': 'completed', 'pid': os.getpid(), 'seed': args.worker,
              'completed_at': stamp(), 'last_step': TARGET, 'training_and_evaluation_complete': True,
              'module_steps': {'low': TARGET, 'mqe': TARGET, 'proposal': TARGET, 'mlp': TARGET}})
    finally:
        stream.close()


def freeze(root, gpu, cache):
    files = []
    for folder in ('impls/round1', 'impls/round1_million', 'impls/networks', 'impls/utils', 'ogbench'):
        files += [p for p in (ROOT / folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix != '.pyc']
    files += list((ROOT / 'scripts').glob('*.py'))
    files = sorted(set(files))
    with zipfile.ZipFile(root / 'source.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    source_files = {str(path.relative_to(ROOT)): sha256(path) for path in files}
    base = {str(seed): str(TRAIN_RUN / f'seed_{seed:03d}' / 'checkpoint_0100000.pkl') for seed in (0, 1)}
    critics = {str(seed): str(CRITICS / f'seed_{seed:03d}' / 'critic_0200000.pkl') for seed in (0, 1)}
    protocol = {
        'schema': 'round1_million_v1', 'created_at': stamp(), 'target_total_steps': TARGET,
        'physical_gpu': gpu, 'seeds': [0, 1], 'max_gpu_workers': 2,
        'base_checkpoints': base, 'critic_checkpoints': critics,
        'base_sha256': {k: sha256(p) for k, p in base.items()},
        'critic_sha256': {k: sha256(p) for k, p in critics.items()},
        'cache': str(cache.resolve()), 'source_files': source_files,
        'source_archive_sha256': sha256(root / 'source.zip'),
        'training': {
            'low': 'Continue original complete 100k state and exact low/value sampling streams.',
            'mqe': 'Reuse same-lineage 200k MQE; hold until other original learners reach200k, then continue.',
            'hrm': 'Original HRM128 H8 L4, original BC, original 100k optimizer and sampling stream.',
            'mlp': 'Original encoders/head, 256->256->128 feedforward core, independent Adam; replay HRM batches0..100k, then share batches.',
            'batch_size': 256, 'learning_rate': .0003, 'objective': 'unchanged full-state Gaussian BC',
            'proposal_parameters': {'hrm': 1941533, 'mlp': 1938589},
            'matched': ['data', 'example order', 'updates', 'batch size', 'optimizer', 'loss',
                        'common layer initial values', 'low actor', 'low value', 'MQE', 'candidate noise'],
            'not_matched': 'Compute and wall-clock are measured, not equalized; HRM repeats its shared core.',
            'no_Q_gradient_into_proposals': True,
        },
        'milestones': list(MILESTONES), 'rolling_backup_interval': 50000,
        'automatic_process_retries': False,
        'evaluation': {'after_training': True, 'position_threshold_m': .5,
                       'main_replan_interval': 25, 'global_budget': 2000,
                       'candidate_budgets': [1, 4, 8], 'no_retry': True,
                       'use_existing_frozen_tasks': True, 'validation_used_for_gradients': False,
                       'separate_frozen_100k_outcome_test_for_mqe': True},
        'interpretation': 'Training-length and proposal-architecture comparison. MQE structure does not itself certify illegal generated states or current short-window control.',
    }
    write(root / 'protocol.json', protocol)
    temporary_root = Path(tempfile.mkdtemp(prefix='coghp-million-'))
    with zipfile.ZipFile(root / 'source.zip') as archive:
        archive.extractall(temporary_root)
    return temporary_root


def launch(args):
    gpu = gpu_inventory(args.gpu, min_free_mib=14000)
    with gpu_lock(gpu['uuid']):
        gpu = gpu_inventory(args.gpu, min_free_mib=14000)
        root = args.campaign_root.resolve()
        root.mkdir(parents=True, exist_ok=False)
        write(root / 'campaign.json', {'status': 'preparing', 'pid': os.getpid(), 'created_at': stamp()})
        data, pool, manifest = prepare(args.cache, 32768)
        write(root / 'data_manifest.json', manifest)
        del data, pool
        gc.collect()
        source = freeze(root, gpu, args.cache)
        script = source / 'scripts' / Path(__file__).name
        jobs = []
        try:
            for seed in (0, 1):
                gpu_inventory(args.gpu, [entry['identity'] for _, entry in jobs], min_free_mib=7000)
                target = root / f'seed_{seed:03d}'
                command = [sys.executable, '-u', str(script), '--campaign-root', str(root),
                           '--run-root', str(target), '--worker', str(seed), '--gpu', str(args.gpu), '--frozen']
                with (root / f'seed_{seed:03d}.log').open('xb') as stream:
                    process = subprocess.Popen(command, cwd=source,
                        env=training_environment(gpu, source, seed), stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                entry = {'seed': seed, 'pid': process.pid, 'run_root': str(target),
                         'identity': process_identity(process.pid, script, target)}
                jobs.append((process, entry))
            while True:
                for process, entry in jobs:
                    path = Path(entry['run_root']) / 'run.json'
                    entry['run'] = json.loads(path.read_text()) if path.exists() else {'status': 'starting'}
                    entry['exit_code'] = process.poll()
                done = all(process.poll() is not None for process, _ in jobs)
                status = ('completed' if done and all(process.returncode == 0 and entry['run'].get('status') == 'completed'
                           for process, entry in jobs) else 'failed' if done else 'running')
                write(root / 'campaign.json', {'status': status, 'pid': os.getpid(), 'gpu': gpu,
                      'updated_at': stamp(), 'target_total_steps': TARGET, 'temporary_source': str(source),
                      'workers': [entry for _, entry in jobs]})
                if done:
                    break
                time.sleep(5)
            if status != 'completed':
                raise RuntimeError('At least one training/evaluation worker failed; no automatic retry.')
            # A short top-level result page is also useful before the conversational analysis.
            sys.path.insert(0, str(source / 'scripts'))
            from evaluate_round1_million import merge_reports
            merge_reports(root)
            shutil.rmtree(source)
        except BaseException as error:
            for process, _ in jobs:
                if process.poll() is None:
                    process.terminate()
            deadline = time.monotonic() + 30
            for process, _ in jobs:
                try:
                    process.wait(timeout=max(.01, deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            write(root / 'campaign.json', {'status': 'failed', 'pid': os.getpid(), 'error': repr(error),
                  'failed_at': stamp(), 'workers': [entry for _, entry in jobs], 'temporary_source': str(source)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--worker', type=int, choices=(0, 1))
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--resume', type=Path, help='Explicit worker restart from its latest complete saved state.')
    parser.add_argument('--frozen', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    def stop(signum, frame):
        raise InterruptedError(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    if args.worker is None:
        launch(args)
    else:
        if not args.frozen or args.run_root is None:
            parser.error('Worker needs frozen source and a run directory.')
        try:
            worker(args)
        except BaseException as error:
            if args.run_root.exists():
                write(args.run_root / 'run.json', {'status': 'failed', 'error': repr(error),
                      'pid': os.getpid(), 'failed_at': stamp()})
            raise


if __name__ == '__main__':
    main()
