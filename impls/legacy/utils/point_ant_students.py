"""Matched complete-policy labels and direct-action students on Navigate bodies."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import pickle
import time
from types import SimpleNamespace

import numpy as np

from impls.runtime.artifacts import baseline_artifact, read, sha, stamp, use_local_diagnostics, write
from impls.legacy.utils.supervision_action_distillation import DirectActor, action_fit
from impls.legacy.utils.supervision_decomposition_training import construction, query_features


HISTORICAL = 'impls/exp/baseline/supervision_decomposition_20261118'
DIMS = {'point': (2, 2), 'ant': (29, 8)}
TEACHER_KEY_SEED = 38112026  # The original C_action row-key stream.
TOL = 1e-5


def _record(root, body, method, seed):
    identifier = f'{method}__{body}maze-giant-navigate-v0__s{seed}'
    records = read(Path(root) / 'inventory.json')['selected']
    matches = [r for r in records if r['id'] == identifier]
    if len(matches) != 1:
        raise ValueError(f'Expected one registered teacher: {identifier}')
    return matches[0]


def _reuse(body, method):
    return body == 'point' and method in ('coghp', 'gcivl')


def _out(root, body, stage, method, seed):
    return Path(root) / body / stage / f'{method}__s{seed}'


@contextmanager
def _stage(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _bank(root, body):
    folder = Path(root) / 'inputs' / body
    bank = folder / 'bank.npz'
    digest = read(folder / 'summary.json')['bank_sha256']
    if sha(bank) != digest:
        raise ValueError(f'Changed query bank: {bank}')
    return bank, digest


def load_teacher(root, body, method, seed):
    """Restore one original complete policy in its own CPU worker."""
    record = _record(root, body, method, seed)
    artifacts = Path(record['artifacts'])
    flags = read(artifacts / 'flags.json')
    facts = flags['env_name'], flags['agent']['agent_name'], flags['seed']
    if facts != (f'{body}maze-giant-navigate-v0', method, seed):
        raise ValueError(f'Wrong teacher flags: {facts}')
    if sha(artifacts / 'flags.json') != record['flags_sha256']:
        raise ValueError('Teacher flags differ from the inventory')
    # The adapter hashes the actual weight bytes and verifies all local source files.
    if read(artifacts / 'checkpoint_1000000.json')['sha256'] != record['checkpoint_sha256']:
        raise ValueError('Teacher weight sidecar differs from the inventory')
    use_local_diagnostics()
    from diagnostics.adapter import Policy
    return Policy(record, platform='cpu')


def student_checkpoint(root, body, method, seed, step=30000, *, condition=None):
    if condition is not None:
        folder = _out(root, body, 'students', method, seed)
        return folder.parent / condition / folder.name / f'checkpoint_{step}.pkl'
    if _reuse(body, method):
        name = _record(root, body, method, seed)['id']
        return baseline_artifact(HISTORICAL) / 'jobs' / f'action__{name}' / f'checkpoint_{step}.pkl'
    return _out(root, body, 'students', method, seed) / f'checkpoint_{step}.pkl'


def load_student(root, body, method, seed, *, step=30000, checkpoint=None, expected_sha256=None, condition=None):
    """Deployment-only actor. No graph, simulator, or teacher is constructed."""
    import jax

    cp = Path(checkpoint) if checkpoint is not None else student_checkpoint(root, body, method, seed, step, condition=condition)
    if expected_sha256 is not None and sha(cp) != expected_sha256:
        raise ValueError(f'Student differs from registered checkpoint: {cp}')
    actor = DirectActor(SimpleNamespace(jax=jax), cp)
    d = actor.data
    record = _record(root, body, method, seed)
    observation, action = DIMS[body]
    if (d['model'], d['seed'], d['steps'], len(d['offset']), d['outputs']) != (
        record['id'], seed, step, observation, action
    ):
        raise ValueError('Student identity or architecture differs from the registered condition')
    if record['checkpoint_sha256'] not in d['teacher_version'].split(':'):
        raise ValueError('Student learned from another teacher')
    if d.get('distillation_condition') != condition:
        raise ValueError('Student checkpoint belongs to a different distillation condition')
    return actor


def _key_function(jax, seed):
    base = jax.random.PRNGKey(TEACHER_KEY_SEED + seed)
    return jax.jit(jax.vmap(lambda row: jax.random.fold_in(base, row)))


def _check_actions(actions, n, space):
    if actions.shape != (n, *space.shape) or not np.isfinite(actions).all():
        raise ValueError(f'Unexpected teacher output shape or value: {actions.shape}')
    if np.any(actions < space.low - 1e-6) or np.any(actions > space.high + 1e-6):
        raise ValueError('Teacher action exceeds official bounds')


def _reuse_provenance(root, body, method, seed, rows, actions):
    old = baseline_artifact(HISTORICAL)
    record = _record(root, body, method, seed)
    folder = old / 'labels' / ('ACTION_G4__' + record['id'])
    meta = read(folder / 'metadata.json')
    cp = student_checkpoint(root, body, method, seed)
    protocol = read(cp.parent / 'protocol.json')
    checks = {
        'query_sha256': sha(old / 'inputs/queries.npz'),
        'G4_label_sha256': sha(old / 'labels/G4/labels.npz'),
        'label_sha256': sha(folder / 'actions.npz'),
        'original_executor_checkpoint_sha256': record['checkpoint_sha256'],
        'original_executor_source_signature': record['source_signature'],
    }
    if any(meta[key] != value for key, value in checks.items()):
        raise ValueError('Original Point label lineage changed')
    if protocol['teacher_version'] != meta['teacher_version'] or protocol['label_sha256'] != meta['label_sha256']:
        raise ValueError('Original Point student label source changed')
    actor = load_student(root, body, method, seed)
    if actor.data['teacher_version'] != meta['teacher_version']:
        raise ValueError('Original Point student payload differs from label source')
    with np.load(folder / 'actions.npz') as old_actions:
        expected = old_actions['actions'][rows]
    if not np.array_equal(actions, expected):
        raise ValueError('Fixed Point queries no longer reproduce historical CPU teacher actions')
    return {'original_student_sha256': sha(cp), 'original_labels': checks, 'probe_bitwise_equal': True}


def preflight(root, body, method, seed):
    from impls.legacy.utils.point_ant_routes import RouteGraph
    from impls.evaluation.physics import reset_identity

    out = _out(root, body, 'preflight', method, seed)
    with _stage(out):
        if (out / 'summary.json').is_file():
            return read(out / 'summary.json')
        bank, digest = _bank(root, body)
        graph = RouteGraph(root, body)
        rng = np.random.default_rng(20261119)
        rows = np.sort(rng.choice(520000, 32, replace=False))
        with np.load(bank) as z:
            states, goals, landmarks = (z[key][rows] for key in ('states', 'goals', 'landmarks'))
        online, _ = graph.commands(states, goals, 4.)
        if not np.array_equal(online, landmarks):
            raise ValueError('Offline and per-step route commands differ at fixed query rows')
        p = load_teacher(root, body, method, seed)
        try:
            env = p.env
            nobs, nact = DIMS[body]
            if landmarks.shape != (len(rows), nobs) or env.action_space.shape != (nact,):
                raise ValueError('Unexpected policy input/output dimensions')
            key_for = _key_function(p.jax, seed)
            keys = np.asarray(key_for(rows.astype(np.uint32)))
            batch = p.actions(states, landmarks, keys)
            _check_actions(batch, len(rows), env.action_space)
            scalar = np.concatenate([p.actions(s[None], u[None], k[None])
                                     for s, u, k in zip(states, landmarks, keys)])
            scalar_error = float(np.max(abs(scalar - batch)))
            if not np.allclose(scalar, batch, atol=TOL, rtol=0):
                raise ValueError(f'Scalar/batch teacher disagreement: {scalar_error}')
            changed = p.actions(states, landmarks, np.bitwise_not(keys))
            reused = _reuse_provenance(root, body, method, seed, rows, batch) if _reuse(body, method) else None

            # Use a fixed reset with a genuine intermediate command, distinct from the official goal.
            reset_seed = 2026111903
            for task in range(1, 6):
                s, info = env.reset(seed=reset_seed, options={'task_id': task})
                g = np.array(info['goal'], copy=True)
                u, _ = graph.commands(np.asarray(s)[None], g[None], 4.)
                if not np.array_equal(u[0], g):
                    break
            else:
                raise ValueError('No intermediate command at any preflight reset')
            if s.shape != g.shape or u.shape != (1, nobs) or s.size != nobs:
                raise ValueError('Physical state, goal or landmark has wrong shape')
            physical = reset_identity(env, s, info)
            a = p.actions(np.asarray(s)[None], u, keys[:1])
            _check_actions(a, 1, env.action_space)
            _, _, terminated, truncated, step_info = env.step(a[0])
            actual_goal = env.unwrapped.cur_goal_xy
            expected = np.linalg.norm(env.unwrapped.get_xy() - actual_goal) <= env.unwrapped._goal_tol
            if (not np.array_equal(actual_goal, physical['physical_goal'])
                or bool(step_info['success']) != expected or bool(terminated) != expected or truncated):
                raise ValueError('Environment goal or success rule changed')
            result = {
                'passed': True, 'completed_at': stamp(), 'teacher': p.record['id'],
                'checkpoint_sha256': p.record['checkpoint_sha256'], 'source_signature': p.record['source_signature'],
                'flags_sha256': p.record['flags_sha256'], 'bank_sha256': digest,
                'sample_rows': rows, 'scalar_batch_max_abs': scalar_error, 'absolute_tolerance': TOL,
                'changed_key_max_abs': float(np.max(abs(batch-changed))),
                'key_invariant_on_probe': np.array_equal(batch, changed),
                'action_low': env.action_space.low, 'action_high': env.action_space.high,
                'graph_query_match': True, 'temperature': 0., 'reused': reused,
                'snapshot': {**physical, 'seed': reset_seed, 'task': task, 'teacher_input_goal': u[0],
                             'actor_key': keys[0], 'action': a[0], 'success': expected, 'radius': env.unwrapped._goal_tol},
            }
            write(out / 'summary.json', result)
            return result
        finally:
            p.env.close()


def label(root, body, method, seed, *, inputs_root=None, goal_field='landmarks'):
    inputs_root = inputs_root or root
    if goal_field not in ('landmarks','goals'):
        raise ValueError(f'Unsupported teacher goal field {goal_field}')
    folder = _out(root, body, 'labels', method, seed)
    with _stage(folder):
        if (folder / 'summary.json').is_file():
            return read(folder / 'summary.json')
        checked = read(_out(inputs_root, body, 'preflight', method, seed) / 'summary.json')
        bank, digest = _bank(inputs_root, body)
        record = _record(root, body, method, seed)
        if (not checked['passed'] or checked['bank_sha256'] != digest
                or checked['checkpoint_sha256'] != record['checkpoint_sha256']):
            raise ValueError('Label preflight does not match inputs')
        if _reuse(body, method):
            if not checked['reused']:
                raise ValueError('Missing historical student provenance')
            result = {'reused': True, **checked['reused'], 'bank_sha256': digest, 'completed_at': stamp()}
            write(folder / 'summary.json', result)
            return result
        with np.load(bank) as z:
            s, u = z['states'], z[goal_field]
        p = load_teacher(root, body, method, seed)
        try:
            size = 512
            t0 = time.monotonic()
            actions = np.empty((len(s), DIMS[body][1]), np.float32)
            key_for = _key_function(p.jax, seed)
            for start in range(0, len(s), size):
                indices = np.minimum(np.arange(start, start+size), len(s)-1)
                pred = p.actions(s[indices], u[indices], key_for(indices.astype(np.uint32)))
                _check_actions(pred, size, p.env.action_space)
                n = min(size, len(s)-start)
                actions[start:start+n] = pred[:n]
                if start % (size * 100) == 0:
                    write(folder / 'progress.json', {'completed_rows': start+n, 'updated_at': stamp()})
            target = folder / 'actions.npy'
            tmp = folder / 'actions.tmp.npy'
            np.save(tmp, actions)
            tmp.replace(target)
            result = {'teacher': record['id'], 'checkpoint_sha256': record['checkpoint_sha256'],
                      'source_signature': record['source_signature'], 'bank_sha256': digest,
                      'actions_sha256': sha(target), 'teacher_key_seed': TEACHER_KEY_SEED + seed,
                      'row_count': len(s), 'padded_teacher_inputs': ((len(s)+size-1)//size)*size,
                      'temperature': 0., 'row_order': 'identical to bank.npz, key fold_in(row_index)',
                      'goal_field': goal_field,
                      'action_min': actions.min(0), 'action_max': actions.max(0),
                      'wall_seconds': time.monotonic()-t0, 'completed_at': stamp(), 'reused': False}
            write(folder / 'summary.json', result)
            return result
        finally:
            p.env.close()


def _fixed_probe(n_train, n_total, cfg):
    rng = np.random.default_rng(cfg['probe_seed'])
    count = cfg['probe_rows_per_split']
    train_rows = np.sort(rng.choice(n_train, count, replace=False))
    val_rows = n_train + np.sort(rng.choice(n_total - n_train, count, replace=False))
    return np.concatenate((train_rows, val_rows))


def _record_checkpoint_fit(folder, checkpoint, predict, x, y, n_train, probe, fits, curve):
    """Retain archived fit scalars and calculate the eight separate MSEs."""
    import jax
    side = read(checkpoint.with_suffix('.json'))
    if sha(checkpoint) != side['sha256']:
        raise ValueError(f'Checkpoint bytes differ from sidecar: {checkpoint}')
    with checkpoint.open('rb') as f:
        payload = pickle.load(f)
    step = str(payload['steps'])
    params = jax.device_put(payload['params'])
    computed, _ = action_fit(predict, params, x, y, n_train, per_dimension=True)
    for name, original in side['metrics'].items():
        if not np.allclose(computed[name], original, rtol=1e-6, atol=1e-7):
            raise ValueError(f'Cannot reproduce {name} at {checkpoint}')
    fits[step] = {**computed, **side['metrics'], 'checkpoint_sha256': side['sha256'],
                  'checkpoint': str(checkpoint)}
    curve[step], _ = action_fit(predict, params, x[probe], y[probe], len(probe)//2, per_dimension=True)
    write(folder/'curve.json', curve)
    write(folder/'fit.json', fits)


def train_continuation(root, seed):
    cfg = read(Path(root)/'config.json')
    return train(root, 'ant', 'coghp', seed, parent=Path(cfg['parent_root']))


def _restored_deployment(model, params, features, low, high):
    """Use the fixed-parameter deployment JIT signature for a TrainState."""
    import jax
    fixed = jax.device_get(params)
    apply = jax.jit(lambda x: model.apply({'params': fixed}, x))
    return np.clip(np.asarray(apply(features)), low, high)


def train(root, body, method, seed, *, parent=None, condition=None):
    import jax

    root = Path(root)
    cfg = read(root / 'config.json')
    if condition is not None and (parent is not None or (body,method) != ('ant','coghp') or condition not in ('L','B')):
        raise ValueError('Unexpected direct-action training condition')
    folder = student_checkpoint(root,body,method,seed,condition=condition).parent if condition else _out(
        root, body, 'students', method, seed)
    inputs_root = Path(cfg['parent_root']) if condition else (parent or root)
    labels_root = root if condition == 'B' else inputs_root
    goal_field = 'landmarks' if condition == 'L' else 'goals'
    with _stage(folder):
        if (folder / 'summary.json').is_file():
            return read(folder / 'summary.json')
        checked = read(_out(inputs_root, body, 'preflight', method, seed) / 'summary.json')
        if _reuse(body, method):
            cp = student_checkpoint(root, body, method, seed)
            if not checked['reused'] or sha(cp) != checked['reused']['original_student_sha256']:
                raise ValueError('Reused student differs from preflight')
            result = {'reused': True, 'checkpoint': cp, 'checkpoint_sha256': sha(cp),
                      'new_updates': 0, 'completed_at': stamp()}
            write(folder / 'summary.json', result)
            return result

        device = os.environ.get('CUDA_VISIBLE_DEVICES')
        if device not in (cfg['gpu_uuid'], str(cfg['gpu_index'])) or jax.default_backend() != 'gpu' or len(jax.devices()) != 1:
            raise RuntimeError('Training requires the registered GPU')
        record = _record(inputs_root, body, method, seed)
        bank, bank_digest = _bank(inputs_root, body)
        labels_dir = _out(labels_root, body, 'labels', method, seed)
        labels = read(labels_dir / 'summary.json')
        target_path = labels_dir / 'actions.npy'
        if (labels['bank_sha256'] != bank_digest or labels['checkpoint_sha256'] != record['checkpoint_sha256']
                or labels['actions_sha256'] != sha(target_path)):
            raise ValueError('Teacher labels differ from the verified condition')
        if condition == 'B' and labels.get('goal_field') != 'goals':
            raise ValueError('Native-action clone requires native-goal labels')
        if condition == 'L' and labels.get('goal_field','landmarks') != 'landmarks':
            raise ValueError('Waypoint-conditioned clone requires graph-teacher labels')
        teacher_version = ':'.join([bank_digest, record['checkpoint_sha256'], labels['actions_sha256']])
        with np.load(bank) as z:
            inputs = {k: z[k] for k in ('states', 'offset', 'scale')}
            inputs['goals'] = z[goal_field]
        offset, scale = inputs['offset'], inputs['scale']
        x = query_features(inputs)
        y = np.load(target_path, mmap_mode='r')
        n_train = cfg['training_queries']
        n_all = n_train + cfg['validation_queries']
        nobs, nact = DIMS[body]
        if x.shape != (n_all, 3*nobs) or y.shape != (n_all, nact):
            raise ValueError('Student features or targets have incorrect shape')
        model, state, update, predict, initial = construction(cfg, seed, input_dim=x.shape[-1], output_dim=y.shape[-1])
        if body == 'point':
            archive = baseline_artifact(cfg['point_archive'])
            old = archive / 'jobs' / f'action__gcivl__pointmaze-giant-navigate-v0__s{seed}'
            if read(old / 'protocol.json')['initial_parameter_sha256'] != initial:
                raise ValueError('New Point initial parameters differ from historical students')

        milestones = cfg['milestones']
        num_steps = cfg['training_updates']
        if milestones != ([100000, 300000] if parent or condition else [10000, 30000]) or num_steps != milestones[-1]:
            raise ValueError('Training milestones differ from experiment plan')
        if condition:
            reference = read(_out(Path(cfg['student_root']),body,'students',method,seed)/'summary.json')
            if initial != reference['initial_parameter_sha256']:
                raise ValueError('Initialization differs from the matched direct student')
        batch_size = cfg['batch_size']
        rng = np.random.default_rng(cfg['sampling_seed'] + seed)
        stream = hashlib.sha256()
        start_step = 0
        total_seconds = 0.
        sources = [(step, folder/f'checkpoint_{step}.pkl') for step in milestones]
        if parent:
            orig = _out(parent, body, 'students', method, seed)
            parent_checkpoint = orig/'checkpoint_30000.pkl'
            parent_sha = sha(parent_checkpoint)
            if parent_sha != read(orig/'summary.json')['checkpoint_sha256']:
                raise ValueError('Parent 30k checkpoint changed')
            base_cfg = read(parent/'config.json')
            for key in ('learning_rate', 'batch_size', 'hidden_dims', 'sampling_seed', 'training_queries',
                        'validation_queries', 'gpu_uuid'):
                if base_cfg[key] != cfg[key]:
                    raise ValueError(f'Continuation changed {key}')
            probe = _fixed_probe(n_train, n_all, cfg)
            np.save(folder/'probe_rows.npy', probe)
            fits = read(folder/'fit.json') if (folder/'fit.json').exists() else {}
            curve = read(folder/'curve.json') if (folder/'curve.json').exists() else {}
            for previous in (10000, 30000):
                _record_checkpoint_fit(folder, orig/f'checkpoint_{previous}.pkl', predict, x, y, n_train, probe, fits, curve)
            sources.insert(0, (30000, parent_checkpoint))
        for step, cp in reversed(sources):
            if not cp.with_suffix('.json').is_file():
                continue
            if sha(cp) != read(cp.with_suffix('.json'))['sha256']:
                raise ValueError('Resume checkpoint bytes changed')
            with cp.open('rb') as file:
                payload = pickle.load(file)
            if (payload['teacher_version'], payload['seed'], payload['model'], payload['steps']) != (
                teacher_version, seed, record['id'], step
            ):
                raise ValueError('Resume checkpoint has a different condition')
            if payload.get('distillation_condition') != condition:
                raise ValueError('Resume checkpoint has a different input/label condition')
            if not (np.array_equal(offset,payload['offset']) and np.array_equal(scale,payload['scale'])):
                raise ValueError('Checkpoint normalization differs from input bank')
            for _ in range(step):
                stream.update(rng.integers(n_train, size=batch_size, dtype=np.int64).tobytes())
            if stream.hexdigest() != payload['batch_index_sha256'] or rng.bit_generator.state != payload['rng_state']:
                raise ValueError('Cannot recover registered batch stream')
            state = state.replace(step=step, params=jax.device_put(payload['params']),
                                  opt_state=jax.device_put(payload['optimizer_state']))
            if int(state.opt_state[0].count) != step:
                raise ValueError('Adam and model step counters disagree')
            rng.bit_generator.state = payload['rng_state']
            if parent and step == 30000:
                reference = load_student(parent, body, method, seed)
                expected = reference.actions(inputs['states'][probe], inputs['goals'][probe])
                restored = _restored_deployment(model,state.params,x[probe],payload['action_low'],payload['action_high'])
                dynamic = np.clip(np.asarray(predict(state.params,x[probe])),payload['action_low'],payload['action_high'])
                if not np.array_equal(expected, restored):
                    raise ValueError('Parent deployment and restored TrainState outputs differ on the fixed sample')
                write(folder/'restore.json', {'step':step,'parent_sha256':parent_sha,
                      'verified_batch_stream_sha256':stream.hexdigest(),'bit_generator_state':rng.bit_generator.state,
                      'adam_count':int(state.opt_state[0].count),'max_abs_output_error':float(np.max(abs(restored-expected))),
                      'bitwise_equal':True,'output_sha256':hashlib.sha256(restored.tobytes()).hexdigest(),
                      'dynamic_fit_jit_vs_deployment_max_abs':float(np.max(abs(dynamic-expected))),
                      'probe_file_sha256':sha(folder/'probe_rows.npy'),'rows':len(probe)})
            elif parent:
                if read(folder/'restore.json')['parent_sha256'] != parent_sha:
                    raise ValueError('Resume lineage differs from parent verification')
                if str(step) not in fits:
                    _record_checkpoint_fit(folder, cp, predict, x, y, n_train, probe, fits, curve)
            start_step = step
            total_seconds = payload['training_wall_seconds']
            break

        t0 = time.monotonic()
        del inputs
        write(folder / 'training_config.json', {
            'teacher': record['id'], 'teacher_version': teacher_version, 'bank_sha256': bank_digest,
            'input_dim': x.shape[1], 'output_dim': y.shape[1], 'hidden_dims': cfg['hidden_dims'],
            'learning_rate': cfg['learning_rate'], 'batch_size': batch_size, 'training_updates': num_steps,
            'sampling_seed': cfg['sampling_seed'] + seed, 'initial_parameter_sha256': initial,
            'gpu_uuid': cfg['gpu_uuid'], 'parameter_count': sum(a.size for a in jax.tree_util.tree_leaves(state.params)),
            'distillation_condition': condition, 'input_goal_field': goal_field,
            'action_label_path': str(target_path), 'action_label_sha256': labels['actions_sha256'],
        })
        for step in range(start_step + 1, num_steps + 1):
            indices = rng.integers(n_train, size=batch_size, dtype=np.int64)
            stream.update(indices.tobytes())
            state, loss = update(state, x[indices], y[indices])
            if step == 1 or step % 1000 == 0:
                value = float(loss)
                if not np.isfinite(value):
                    raise FloatingPointError(f'Nonfinite training loss at step {step}')
                write(folder / 'progress.json', {'step': step, 'loss': value, 'updated_at': stamp()})
            if parent and step % cfg['probe_interval'] == 0:
                curve[str(step)], _ = action_fit(predict, state.params, x[probe], y[probe], len(probe)//2, per_dimension=True)
                write(folder/'curve.json', curve)
            if step in milestones:
                fit, _ = action_fit(predict, state.params, x, y, n_train, per_dimension=bool(parent))
                if not all(np.isfinite(value).all() for value in fit.values()):
                    raise FloatingPointError('Nonfinite student fit metrics')
                payload = {
                    'kind': 'direct_action', 'model': record['id'], 'params': jax.device_get(state.params),
                    'optimizer_state': jax.device_get(state.opt_state), 'hidden': cfg['hidden_dims'], 'outputs': nact,
                    'offset': offset, 'scale': scale, 'seed': seed, 'steps': step,
                    'action_low': np.asarray(checked['action_low'], dtype=np.float32),
                    'action_high': np.asarray(checked['action_high'], dtype=np.float32),
                    'teacher_version': teacher_version, 'rng_state': rng.bit_generator.state, 'metrics': fit,
                    'batch_index_sha256': stream.hexdigest(), 'training_wall_seconds': total_seconds + time.monotonic() - t0,
                }
                if condition:
                    payload['distillation_condition'] = condition
                cp = folder / f'checkpoint_{step}.pkl'
                tmp = cp.with_suffix('.tmp')
                with tmp.open('wb') as file:
                    pickle.dump(payload, file, pickle.HIGHEST_PROTOCOL)
                tmp.replace(cp)
                write(cp.with_suffix('.json'), {'sha256': sha(cp), 'kind': 'direct_action', 'model': record['id'],
                                                'steps': step, 'seed': seed, 'metrics': fit})
                if parent:
                    fits[str(step)] = {**fit, 'checkpoint': str(cp), 'checkpoint_sha256':sha(cp)}
                    write(folder/'fit.json', fits)
        # Direct deployment parity from raw states and true final goals only.
        cp = folder/f'checkpoint_{num_steps}.pkl'
        actor = DirectActor(SimpleNamespace(jax=jax), cp) if parent else load_student(
            root, body, method, seed, step=num_steps, condition=condition)
        if actor.data['steps'] != num_steps or actor.data['teacher_version'] != teacher_version:
            raise ValueError('Final student identity differs from training')
        with np.load(bank) as z:
            states, goals = z['states'][-16:], z[goal_field][-16:]
        action = actor.actions(states, goals)
        expected = np.clip(np.asarray(predict(state.params, x[-16:])), checked['action_low'], checked['action_high'])
        if parent or condition:
            expected = _restored_deployment(model,state.params,x[-16:],checked['action_low'],checked['action_high'])
        if action.shape != (16, nact) or not np.allclose(action, expected, atol=TOL, rtol=0):
            raise ValueError('Direct student standalone checkpoint preflight failed')
        if body == 'point' and read(old / 'summary.json')['common_query_indices_sha256'] != stream.hexdigest():
            raise ValueError('New Point batches differ from historical matched stream')
        if condition and reference['common_query_indices_sha256'] != stream.hexdigest():
            raise ValueError('Batch stream differs from the matched 300k direct student')
        result = {'reused': False, 'checkpoint': cp, 'checkpoint_sha256': sha(cp), 'new_updates': num_steps - (30000 if parent else 0),
                  'initial_parameter_sha256': initial, 'common_query_indices_sha256': stream.hexdigest(),
                  'standalone_student_max_absolute_error': float(np.max(abs(action - expected))),
                  'training_wall_seconds': actor.data['training_wall_seconds'], 'metrics': actor.data['metrics'],
                  'completed_at': stamp()}
        if condition:
            result.update(distillation_condition=condition, input_goal_field=goal_field,
                          action_label_sha256=labels['actions_sha256'])
        if parent:
            result.update(parent_checkpoint=str(parent_checkpoint), parent_sha256=parent_sha,
                          cumulative_steps=num_steps, new_training_wall_seconds=actor.data['training_wall_seconds']-
                          read(orig/'summary.json')['training_wall_seconds'])
        write(folder / 'summary.json', result)
        return result
