"""Matched-data training and executable contracts for actor/value interventions."""
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from impls.runtime.artifacts import read, write, status, policy_for, save_training, sha
from impls.legacy.utils.baseline_training import sampler_class
from impls.legacy.agents.baseline_actor_value import (
    arms_for, phase_for, config_for, mutable_modules, make_update, sample_with_goal_indices,
    add_segment_batch, recording_endpoints, module_differences, signal_diagnostics, TD_METHODS, HIERARCHICAL,
)


def datasets(policy):
    from impls.legacy.utils.datasets import Dataset
    from impls.legacy.utils.env_utils import make_env_and_datasets
    c = policy.config
    env, data, val = make_env_and_datasets(policy.record['env'], frame_stack=c['frame_stack'],
        seed=policy.reproducibility['environment_seed'], dataset_dir=policy.flags['dataset_dir'])
    env.close()
    cls = sampler_class(c['dataset_class'])
    return (cls(Dataset.create(seed=0, **data), c, rng=np.random.default_rng(0)),
            cls(Dataset.create(seed=0, **val), c, rng=np.random.default_rng(0)))


def _frozen_slot_error(jax, old, new, allowed):
    errors = []
    def check(path, a, b):
        names = [p.key for p in path if isinstance(getattr(p, 'key', None), str) and p.key.startswith('modules_')]
        if names and names[0] not in allowed:
            errors.append(float(np.max(np.abs(np.asarray(a)-np.asarray(b)))))
        return a
    jax.tree_util.tree_map_with_path(check, old, new)
    return max(errors, default=0.)


def preflight_batch(ds, config):
    """Use the restored native batch size, including config-sized MQE masks."""
    size = int(config['batch_size'])
    if size < 1:
        raise ValueError('Invalid native batch size')
    idx = ds.dataset.get_random_idxs(size, rng=np.random.default_rng(23))
    # Include rare last-valid transitions explicitly. Random batches can miss
    # these, although a long continuation will inevitably encounter them.
    if 'valids' in ds.dataset:
        boundary_starts = recording_endpoints(ds)-1
        boundary_starts = boundary_starts[(boundary_starts >= 0) & (ds.dataset['valids'][boundary_starts] > 0)]
        n = min(8, size, len(boundary_starts))
        idx[:n] = boundary_starts[:n]
    batch = ds.sample(size, idxs=idx, rng=np.random.default_rng(24))
    if len(batch['observations']) != size:
        raise ValueError('Preflight observations differ from configured batch size')
    return idx, batch


def preflight(root, job, output):
    """Real restored models, not synthetic success-rate experiments."""
    p = policy_for(root, job, platform='gpu')
    ds, _ = datasets(p)
    idx, b = preflight_batch(ds, p.config)
    size = int(p.config['batch_size'])
    checks = []
    original = p.agent
    native, _ = original.update(b)
    phases = ['actor_only', 'value_only'] if p.method != 'gcbc' else ['joint']
    if p.method in HIERARCHICAL:
        phases += ['joint_fixed_rep']
    if p.method in ('hiql', 'ota'):
        phases += ['high_actor_only']
    for phase in phases:
        after, info = make_update(p.method, phase)(original, b)
        diffs = module_differences(p.jax, original.network.params, after.network.params)
        allowed = mutable_modules(original.network.params, phase)
        if any(diffs[k] != 0. for k in diffs if k not in allowed):
            raise AssertionError(f'Frozen parameters moved: {phase}: {diffs}')
        slot_error = _frozen_slot_error(p.jax, original.network.opt_state, after.network.opt_state, allowed)
        if slot_error != 0.:
            raise AssertionError(f'Frozen Adam moments moved: {phase}')
        # Restoring a subset must not change another block's native update.
        if phase != 'value_only':
            parity = module_differences(p.jax, native.network.params, after.network.params)
            if any(parity[k] != 0. for k in allowed):
                raise AssertionError(f'Allowed-module update differs from native: {phase}: {parity}')
        if not all(np.isfinite(float(v)) for v in info.values()):
            raise FloatingPointError('Nonfinite preflight metrics')
        checks.append({'phase': phase, 'module_max_change': diffs, 'frozen_moment_error': slot_error})
    if p.method in TD_METHODS:
        captured, goals = sample_with_goal_indices(ds, size, idx, np.random.default_rng(24))
        if any(not np.array_equal(b[k], captured[k]) for k in b):
            raise AssertionError('Goal-index instrumentation changed native batch')
        from impls.legacy.agents.baseline_actor_value import segment_loss
        for horizon in (1, 5, 25):
            sb = add_segment_batch(ds, b, idx, goals, horizon, p.config['discount'])
            after, info = make_update(p.method, 'joint', True)(original, sb)
            if not all(np.isfinite(float(v)) for v in info.values()):
                raise FloatingPointError('Nonfinite multistep update')
            if horizon == 1:
                native_loss = original.critic_loss(b, original.network.params)[0] if p.method == 'gciql' else original.value_loss(b, original.network.params)[0]
                one_loss = segment_loss(original, p.method, sb, original.network.params)[0]
                if not np.allclose(float(native_loss), float(one_loss), atol=1e-4, rtol=1e-5):
                    raise AssertionError(f'n=1 loss differs: {native_loss} versus {one_loss}')
            checks.append({'horizon': horizon, 'loss': float(info['segment/loss'])})
    # Exercise every altered loss coefficient, also on the restored optimizer.
    from flax.core import FrozenDict
    for arm in arms_for(p.method):
        if arm not in ('actor_unweighted', 'actor_bc_tenth', 'actor_bc_tenfold'):
            continue
        a = original.replace(config=FrozenDict(config_for(p.config, arm)))
        after, info = make_update(p.method, 'actor_only')(a, b)
        if not all(np.isfinite(float(v)) for v in info.values()):
            raise FloatingPointError(arm)
        checks.append({'arm': arm, 'finite': True})
    write(Path(output)/'summary.json', {'job': job, 'passed': True, 'checks': checks, 'batch_size': size,
        'signal_diagnostics': signal_diagnostics(original, p.method, b),
        'explicit_last_valid_transitions': int(np.sum(np.isin(idx, recording_endpoints(ds)-1))),
        'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')})
    p.env.close()
    status(output, 'completed', stage='preflight', checks=len(checks))


def train(root, job, arm, output, steps, *, allowed_arms=None,
          configure=config_for, select_phase=phase_for):
    root, output = Path(root), Path(output)
    cfg = read(root/'config.json')
    p = policy_for(root, job, platform='gpu')
    if arm not in (allowed_arms if allowed_arms is not None else arms_for(p.method)):
        raise ValueError((p.method, arm))
    from flax.core import FrozenDict
    ds, vds = datasets(p)
    c = configure(p.config, arm)
    p.agent = p.agent.replace(config=FrozenDict(c))
    seed = cfg['sampling_seed'] + p.record['seed'] * 100003
    indices = np.random.default_rng(seed)
    goals = np.random.default_rng(seed+1)
    vb = vds.sample(c['batch_size'], rng=np.random.default_rng(seed+3), evaluation=True)
    native_config = FrozenDict(p.config)
    validation = p.jax.jit(lambda a, b: a.replace(config=native_config).total_loss(
        b, a.network.params, rng=p.jax.random.PRNGKey(123))[1])
    horizon = int(arm.removeprefix('joint_td')) if arm.startswith('joint_td') else 0
    updates = {phase: make_update(p.method, phase, bool(horizon)) for phase in
               set(select_phase(arm, s, steps) for s in (1, steps))}
    milestones = sorted(set([s for s in cfg['training_milestones'] if s <= steps] + [steps]))
    write(output/'protocol.json', {'job': job, 'arm': arm, 'steps': steps, 'milestones': milestones,
        'agent_config': c, 'original_config': p.config, 'from_scratch': False,
        'study_kind': cfg.get('study_kind','actor_value'),
        'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'devices': [str(x) for x in p.jax.devices()],
        'train_file_sha256': sha(Path(p.flags['dataset_dir'])/(p.record['env']+'.npz')),
        'ancestor_sha256': p.record['checkpoint_sha256'],
        'sampler': 'Unchanged native goal/action targets; separate identical state-index and goal RNG streams for every arm.',
        'freeze_contract': 'Frozen modules retain exact parameters and Adam mu/nu. Shared Adam global count advances once per minibatch; no optimizer reset. Actor-only also freezes phi and target networks.',
        'value_then_actor': 'First half critic losses only (including shared phi), second half actor modules only with the updated critic and phi frozen. 25k+25k, not 50k+50k.',
        'multistep': {'horizon': horizon, 'mix': .5 if horizon else 0.,
            'semantics': 'Half native one-step loss, half observed-behavior n-step loss. Exact original goal-index reward and current-state time convention. Stop rewards at first goal hit; shorten at recording boundary; bootstrap there without crossing episodes. No shortest-path, expert, online-rollout or map labels.'}})
    history = []; signals = [{'step': 0, 'diagnostics': signal_diagnostics(p.agent, p.method, vb)}]
    index_hash = hashlib.sha256(); start = time.monotonic(); phase_anchor = p.agent.network
    previous_phase = select_phase(arm, 1, steps); freeze_checks = []; fingerprints = {}
    for step in range(1, steps+1):
        phase = select_phase(arm, step, steps)
        if phase != previous_phase:
            phase_anchor = p.agent.network
            previous_phase = phase
        idx = ds.dataset.get_random_idxs(c['batch_size'], rng=indices)
        index_hash.update(idx.astype(np.int64).tobytes())
        if horizon:
            batch, goal_idxs = sample_with_goal_indices(ds, c['batch_size'], idx, goals)
        else:
            batch = ds.sample(c['batch_size'], idxs=idx, rng=goals)
        if step <= 4 or step in milestones:
            digest = hashlib.sha256()
            for k in sorted(batch):
                digest.update(k.encode()); digest.update(np.asarray(batch[k]).tobytes())
            fingerprints[str(step)] = digest.hexdigest()
        if horizon:
            batch = add_segment_batch(ds, batch, idx, goal_idxs, horizon, c['discount'])
        p.agent, info = updates[phase](p.agent, batch)
        if step == 1 or step % cfg['log_interval'] == 0 or step in milestones:
            metrics = {k: float(np.asarray(v)) for k, v in info.items()}
            vi = {k: float(np.asarray(v)) for k, v in validation(p.agent, vb).items()}
            if not all(np.isfinite(x) for x in [*metrics.values(), *vi.values()]):
                raise FloatingPointError(f'Nonfinite training or validation at {step}')
            history.append({'step': step, 'phase': phase, 'elapsed_seconds': time.monotonic()-start,
                'training': metrics, 'native_validation': vi})
            write(output/'history.json', history)
            status(output, 'running', stage='training', phase=phase, step=step, total=steps)
        if step in milestones:
            allowed = mutable_modules(p.agent.network.params, phase)
            changes = module_differences(p.jax, phase_anchor.params, p.agent.network.params)
            frozen = {k: v for k, v in changes.items() if k not in allowed}
            slot_error = _frozen_slot_error(p.jax, phase_anchor.opt_state, p.agent.network.opt_state, allowed)
            if any(frozen.values()) or slot_error != 0.:
                raise AssertionError(f'Freeze contract violated at {step}: {frozen}, slots={slot_error}')
            freeze_checks.append({'step': step, 'phase': phase, 'module_max_change': changes, 'frozen_moment_error': slot_error})
            signals.append({'step': step, 'phase': phase, 'diagnostics': signal_diagnostics(p.agent, p.method, vb)})
            write(output/'signals.json', signals)
            save_training(p, output, step, arm, c, {'indices': indices.bit_generator.state,
                'goals': goals.bit_generator.state}, history[-1])
    write(output/'summary.json', {'job': job, 'arm': arm, 'updates': steps, 'from_scratch': False,
        'seconds': time.monotonic()-start, 'common_state_indices_sha256': index_hash.hexdigest(),
        'native_batch_fingerprints': fingerprints, 'checkpoints': milestones, 'freeze_checks': freeze_checks,
        'final_training': history[-1]['training'], 'final_native_validation': history[-1]['native_validation']})
    p.env.close()
    status(output, 'completed', stage='training', step=steps)
