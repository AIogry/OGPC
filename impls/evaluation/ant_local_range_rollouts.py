"""Native batched Ant Giant evaluation from byte-registered paired states."""
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from impls.evaluation.giant_tasks import _archive_env
from impls.evaluation.stitch_action import reset_identity
from impls.utils.baseline_support import read, sha, stamp, use_local_diagnostics, write
from impls.utils.ant_local_range_bank import load_bank_shell, restore_start


def _array_sha(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


class _GoalCheckedEnv:
    """Keep the simulator's assigned physical goal under observation throughout a trial."""

    def __init__(self, env, radius):
        self.env = env
        self.radius = radius
        self.goal_xy = None

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def reset(self, **kwargs):
        self.goal_xy = None
        return self.env.reset(**kwargs)

    def close(self):
        self.env.close()

    def step(self, action):
        if self.goal_xy is None:
            raise RuntimeError('No registered physical target for this trial')
        result = self.env.step(action)
        state, _, terminated, truncated, info = result
        xy = self.unwrapped.get_xy()
        if (not np.array_equal(self.goal_xy, self.unwrapped.cur_goal_xy)
                or not np.array_equal(state[:2], xy) or not np.isfinite(state).all()):
            raise ValueError('Live physical target or Ant observation diverged')
        hit = np.linalg.norm(xy - self.goal_xy) <= self.radius
        if bool(info['success']) != hit or bool(terminated) != hit or truncated:
            raise ValueError('Native success or termination differs from the registered XY stop')
        return result


class RangeEvaluator:
    """Reuse a single trusted policy instance in an isolated range worker."""

    def __init__(self, cfg, record=None, *, batch_size=16):
        if cfg['dataset'] != 'antmaze-giant-navigate-v0' or cfg['temperature'] != 0:
            raise ValueError('Expected the frozen Ant Giant Navigate native policy protocol')
        if not 0 < batch_size <= 128:
            raise ValueError('Invalid native rollout batch size')
        self.cfg = cfg
        self.batch_size = batch_size
        self.model = record
        self.record = record if record is not None else dict(id='zero', env=cfg['dataset'], method='zero', seed=None)
        self.bank = None
        started = time.monotonic()
        use_local_diagnostics()
        if record is not None:
            from diagnostics.adapter import Policy

            cp = Path(record['checkpoint'])
            flags = Path(record['artifacts']) / 'flags.json'
            if (record['env'] != cfg['dataset'] or record['method'] not in cfg['methods']
                    or record['seed'] not in cfg['policy_seeds']
                    or cp.name != f"params_{cfg['checkpoint_step']}.pkl"
                    or sha(cp) != record['checkpoint_sha256'] or sha(flags) != record['flags_sha256']):
                raise ValueError(f"Unregistered Ant checkpoint: {record['id']}")
            self.policy = Policy(record, platform='cpu')
            self.jax = self.policy.jax
            self.env = self.policy.env
            loaded = self.policy.flags
            if (loaded['env_name'], loaded['agent']['agent_name'], loaded['seed']) != (
                    cfg['dataset'], record['method'], record['seed']):
                self.close()
                raise ValueError(f"Loaded policy identity changed: {record['id']}")
            self.env_factory = self.policy.make_env
        else:
            import jax

            self.policy = None
            self.jax = jax
            if jax.default_backend() != 'cpu':
                raise RuntimeError('Zero-torque evaluation requires the registered CPU platform')
            self.env = _archive_env('antmaze')
            # Environments for zero torque come from the same frozen factory as the bank.
            self.env_factory = self._control_env
        try:
            self._verify_env(self.env)
        except Exception:
            self.close()
            raise
        self.load_seconds = time.monotonic() - started

    def _control_env(self):
        return _archive_env('antmaze')

    def _verify_env(self, env):
        raw = env.unwrapped
        values = (env.spec.id, env.spec.max_episode_steps, raw.dt, raw._goal_tol,
                  raw._terminate_at_goal, raw.model.nq, raw.model.nv, env.observation_space.shape,
                  env.action_space.shape)
        expected = ('antmaze-giant-v0', 1000, self.cfg['step_seconds'], self.cfg['success_radius_m'],
                    True, 15, 14, (29,), (8,))
        if values != expected or not (np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)):
            raise ValueError('Unexpected Ant environment, state/action shape or clock')

    def close(self):
        self.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def make_env(self):
        env = self.env_factory()
        try:
            self._verify_env(env)
        except Exception:
            env.close()
            raise
        return _GoalCheckedEnv(env, self.cfg['success_radius_m'])

    def reset_diagnostic(self, jobs):
        indices = [job['case_index'] for job in jobs]
        indices.extend([indices[-1]] * (self.active_batch - len(indices)))
        self.batch_goals = self.bank['goal_observation'][indices]

    def actions(self, states, goals, keys, targets=None):
        if targets is not None or states.shape != goals.shape or states.shape[1:] != (29,):
            raise ValueError('Ant evaluator requires a full native state and target per slot')
        if not np.array_equal(goals, self.batch_goals):
            raise ValueError('Policy target differs from the same frozen 29-dimensional goal')
        if self.policy is None:
            return np.zeros((len(states), 8), dtype=np.float32)
        actions = self.policy.actions(states, goals, keys, targets=None)
        if actions.shape != (len(states), 8) or not np.isfinite(actions).all() or (np.abs(actions) > 1).any():
            raise ValueError('Invalid action from the complete native Ant strategy')
        return actions


def _checked_restore(env, bank, index, arm):
    goal = bank['goal_observation'][index]
    physical = bank['goal_xy'][index]
    state = np.asarray(restore_start(env, bank, index, arm))
    raw = env.unwrapped
    identity = reset_identity(env, state, {'goal': goal})
    if (goal.shape != (29,) or goal.dtype != np.float32 or not np.isfinite(goal).all()
            or not np.array_equal(goal[:2], physical) or _array_sha(goal) != str(bank['goal_sha256'][index])
            or not np.array_equal(state, bank['initial_observations'][index, arm])
            or not np.array_equal(raw.data.qpos, state[:15])
            or not np.array_equal(raw.data.qvel, state[15:])
            or not np.array_equal(raw.get_xy(), state[:2])
            or not np.array_equal(physical, raw.cur_goal_xy)
            or identity['integration_sha256'] != str(bank['integration_sha256'][index, arm])):
        raise ValueError(f"Frozen Ant start or full physical goal mismatch in case {bank['case_id'][index]}")
    return state, identity


def _compact(bank, jobs, native, arm, condition, phase, shell, cfg):
    originals = read(native / 'records.json')
    with np.load(native / 'trajectories.npz', allow_pickle=False) as trace:
        xy = trace['physical_xy']
        actions = trace['actions']
        offsets = trace['observation_offsets']
        action_offsets = trace['action_offsets']
    if len(originals) != len(jobs) or offsets.shape != action_offsets.shape:
        raise ValueError('Incomplete native rollout shard')
    rows = []
    for ordinal, (job, original) in enumerate(zip(jobs, originals, strict=True)):
        index = job['case_index']
        step_xy = xy[offsets[ordinal]:offsets[ordinal + 1]]
        step_actions = actions[action_offsets[ordinal]:action_offsets[ordinal + 1]]
        initial = bank['initial_observations'][index, arm]
        goal = bank['goal_observation'][index]
        physical = bank['goal_xy'][index]
        count = len(step_actions)
        hit = np.flatnonzero(np.linalg.norm(step_xy - physical, axis=1) <= cfg['success_radius_m'])
        first = int(hit[0]) if len(hit) else None
        if (len(step_xy) != count + 1 or count != original['steps'] or not 0 < count <= cfg['max_steps']
                or not np.isfinite(step_xy).all() or (np.abs(step_actions) > 1).any()
                or not np.array_equal(initial[:2], step_xy[0])
                or not np.array_equal(original['policy_goal'], goal)
                or original['case_index'] != index
                or original['physical_goal'] != physical.tolist()
                or original['environment_truncated']
                or bool(original['environment_terminated']) != (first is not None)
                or bool(original['success']) != (first is not None)
                or (first != count if first is not None else count != cfg['max_steps'])):
            raise ValueError(f"Physical XY/stop/action readback differs in case {bank['case_id'][index]}")
        rows.append(dict(case_id=int(bank['case_id'][index]), case_index=int(bank['slot'][index]), phase=phase,
                         shell=int(shell), condition=condition, anchor_row=int(bank['anchor_row'][index]),
                         goal_row=int(bank['goal_row'][index]), initial_xy=initial[:2].tolist(),
                         goal_xy=physical.tolist(), reset_seed=job['env_seed'], action_seed=job['actor_seed'],
                         initial_integration_sha256=original['integration_sha256'],
                         initial_qpos_sha256=_array_sha(initial[:15]), initial_qvel_sha256=_array_sha(initial[15:]),
                         goal_observation_sha256=str(bank['goal_sha256'][index]), native_goal_dimension=29,
                         goal_xy_unchanged=True, steps=count, hit_step=first,
                         termination='success' if first is not None else 'horizon'))
    return rows, dict(xy=xy, actions=actions, offsets=offsets, action_offsets=action_offsets)


def _preflight(evaluator, bank, rows, trace, arm):
    env = evaluator.make_env()
    evidence = []
    try:
        for ordinal, row in enumerate(rows):
            index = row['case_index']
            actions = trace['actions'][trace['action_offsets'][ordinal]:trace['action_offsets'][ordinal + 1]]
            xy = trace['xy'][trace['offsets'][ordinal]:trace['offsets'][ordinal + 1]]
            env.reset(seed=row['reset_seed'])
            state, identity = _checked_restore(env.env, bank, index, arm)
            env.goal_xy = bank['goal_xy'][index]
            goal = bank['goal_observation'][index]
            if evaluator.policy is None:
                if np.count_nonzero(actions):
                    raise ValueError('Zero-torque replay used a nonzero control')
            else:
                _, key = evaluator.jax.random.split(evaluator.jax.random.PRNGKey(row['action_seed']))
                scalar = evaluator.policy.agent.sample_actions(
                    state.astype(np.float32), goal, seed=key, temperature=0.)
                if not np.array_equal(actions[0], np.asarray(scalar)):
                    raise ValueError(f"Standalone scalar and batched native actions differ: {row['case_id']}")
            for step, action in enumerate(actions, start=1):
                env.step(action)
                if not np.array_equal(env.unwrapped.get_xy(), xy[step]):
                    raise ValueError(f"Fixed-action physical replay differs: {row['case_id']} step {step}")
            evidence.append(dict(case_id=row['case_id'], condition=row['condition'], qpos=state[:15],
                                 qvel=state[15:], full_policy_goal=goal, physical_goal=env.goal_xy,
                                 integration_sha256=identity['integration_sha256'], reset_seed=row['reset_seed'],
                                 action_seed=row['action_seed'], first_action=actions[0],
                                 replay_steps=len(actions), xy_bitwise_equal=True, native_first_action_equal=True))
    finally:
        env.close()
    return dict(passed=True, cases=len(rows), steps_replayed=sum(x['replay_steps'] for x in evidence),
                all_physical_goals_unchanged=True, all_native_goals_29=True, rows=evidence)


def _native_rollout(evaluator, bank, jobs, arm, native):
    from diagnostics import rollouts

    def initialize(env, _state, _info, job):
        index = job['case_index']
        state, identity = _checked_restore(env.env, bank, index, arm)
        env.goal_xy = bank['goal_xy'][index]
        if np.linalg.norm(state[:2] - env.goal_xy) <= evaluator.cfg['success_radius_m']:
            raise ValueError('A frozen counted case starts inside the success circle')
        return state, {'goal': bank['goal_observation'][index]}, {
            'physical_goal': identity['physical_goal'], 'integration_sha256': identity['integration_sha256'],
        }

    evaluator.active_batch = min(len(jobs), evaluator.batch_size)
    evaluator.bank = bank
    try:
        rollouts.run(evaluator, native, {'episodes_per_task': len(jobs),
                                       'rollout_batch_size': evaluator.active_batch},
                     variant='generalization', task_rows=jobs, initializer=initialize,
                     reset_options=lambda _: {}, step_limit=evaluator.cfg['max_steps'],
                     save_physical_xy=True)
    finally:
        evaluator.bank = None


def _verify_existing(output, identity):
    summary = read(output / 'summary.json')
    if (any(summary[key] != value for key, value in identity.items())
            or summary['records_sha256'] != sha(output / 'episodes.jsonl')
            or summary['trajectory_sha256'] != sha(output / 'trajectories.npz')
            or (identity['preflight'] and (not summary['passed']
                or summary['preflight_sha256'] != sha(output / 'preflight.json')))):
        raise ValueError(f'Existing shard is corrupt or has a different assigned identity: {output}')
    return summary


def run_shard(root, cfg, output, phase, shell, start, stop, condition, record=None, *,
              preflight=False, batch_size=16, evaluator=None):
    """Evaluate one immutable bank slice and write traces before publishing its receipt."""
    root, output = Path(root), Path(output)
    phase_len = (cfg['screen_cases_per_shell'] if phase == 'screen'
                 else cfg['borderline_total_cases'] if phase == 'confirm' else 0)
    if not (0 <= shell < len(cfg['distance_edges_m']) - 1 and 0 <= start < stop <= phase_len):
        raise ValueError('Invalid registered phase, shell or case slice')
    arm = cfg['start_conditions'].index(condition)
    bank_hash = sha(root / 'bank' / f'{phase}_shell_{shell:02d}.npz')
    record_path = output / 'episodes.jsonl'
    trace_path = output / 'trajectories.npz'
    source_receipt = root / 'evaluation_source.json'
    runner_digest = sha(Path(__file__))
    worker_digest = None
    if source_receipt.is_file():
        pinned = read(source_receipt)
        manifest = root / pinned['source'] / 'manifest.json'
        worker_digest = sha(manifest)
        if (worker_digest != pinned['manifest_sha256'] or
                read(manifest)['impls/evaluation/ant_local_range_rollouts.py'] != runner_digest):
            raise ValueError('Executing Ant range runner differs from the registered worker source')
    model_id = 'zero' if record is None else record['id']
    identity = dict(phase=phase, shell=int(shell), condition=condition, start=int(start), stop=int(stop),
                    dataset=cfg['dataset'], temperature=cfg['temperature'], model_id=model_id,
                    method='zero' if record is None else record['method'], seed=None if record is None else record['seed'],
                    checkpoint_sha256=None if record is None else record['checkpoint_sha256'],
                    checkpoint_step=None if record is None else cfg['checkpoint_step'],
                    flags_sha256=None if record is None else record['flags_sha256'],
                    source_signature=None if record is None else record['source_signature'],
                    protocol_sha256=sha(root / 'protocol.json'), bank_sha256=bank_hash, preflight=preflight,
                    validation_sha256=cfg['validation_sha256'], platform='cpu', batch_size=batch_size,
                    max_steps=cfg['max_steps'], success_radius_m=cfg['success_radius_m'],
                    step_seconds=cfg['step_seconds'], runner_sha256=runner_digest,
                    source_manifest_sha256=worker_digest,
                    evaluation_source_sha256=sha(source_receipt) if source_receipt.exists() else None)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / 'summary.json').exists():
            return _verify_existing(output, identity)
        started = time.monotonic()
        bank = load_bank_shell(root, phase, shell)
        jobs = [dict(task=int(shell), episode=int(bank['slot'][i]), case_index=i,
                     env_seed=int(bank['env_seed'][i]), actor_seed=int(bank['actor_seed'][i]))
                for i in range(start, stop) if bank['valid'][i]]
        if any(job['episode'] != job['case_index'] for job in jobs):
            raise ValueError('Frozen slice ordinal differs from its case index')
        owned = evaluator is None
        if owned:
            evaluator = RangeEvaluator(cfg, record, batch_size=batch_size)
        if evaluator.model != record or evaluator.cfg != cfg or evaluator.batch_size != batch_size:
            raise ValueError('Range evaluator is assigned to a different checkpoint or configuration')
        evaluate_start = time.monotonic()
        try:
            with TemporaryDirectory(dir=output, prefix='native_') as temp:
                if jobs:
                    native = Path(temp)
                    _native_rollout(evaluator, bank, jobs, arm, native)
                    rows, trace = _compact(bank, jobs, native, arm, condition, phase, shell, cfg)
                else:
                    rows = []
                    trace = dict(xy=np.empty((0, 2)), actions=np.empty((0, 8), np.float32),
                                 offsets=np.array([0]), action_offsets=np.array([0]))
            if preflight:
                if not rows:
                    raise ValueError(f'No valid pose in the selected preflight cases: {phase}/{shell}')
                write(output / 'preflight.json', _preflight(evaluator, bank, rows, trace, arm))
            devices = [str(device) for device in evaluator.jax.devices()]
            platform = evaluator.jax.default_backend()
        finally:
            if owned:
                evaluator.close()
        eval_seconds = time.monotonic() - evaluate_start
        temp_path = record_path.with_suffix('.tmp')
        with temp_path.open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
        temp_path.replace(record_path)
        temp_path = trace_path.with_suffix('.tmp')
        with temp_path.open('wb') as stream:
            np.savez_compressed(stream, **trace)
        temp_path.replace(trace_path)
        elapsed = time.monotonic() - started
        control_steps = int(len(trace['actions']))
        record_sha = sha(record_path)
        slots = min(len(rows), batch_size)
        setup_resets = ((len(rows) + slots - 1) // slots) * slots if slots else 0
        result = dict(**identity, at=stamp(), passed=True, episodes=len(rows), n=len(rows),
                      excluded_invalid=stop - start - len(rows), control_steps=control_steps,
                      slot_setup_resets=setup_resets, slot_stabilization_controls=5 * setup_resets,
                      preflight_replay_resets=len(rows) if preflight else 0,
                      preflight_replay_controls=control_steps if preflight else 0,
                      readout_successes={str(h):sum(r['hit_step'] is not None and r['hit_step'] <= h for r in rows)
                                         for h in cfg['readout_steps']}, elapsed_seconds=elapsed,
                      input_load_seconds=evaluator.load_seconds, evaluate_seconds=eval_seconds,
                      control_steps_per_second=control_steps / eval_seconds if eval_seconds else None,
                      output_bytes=record_path.stat().st_size + trace_path.stat().st_size,
                      record_sha256=record_sha, records_sha256=record_sha, trajectory_sha256=sha(trace_path),
                      preflight_sha256=sha(output / 'preflight.json') if preflight else None,
                      devices=devices, jax_platform=platform, affinity=sorted(os.sched_getaffinity(0)),
                      cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'), simulator='antmaze-giant-v0',
                      versions={name: importlib.metadata.version(name)
                                for name in ('jax', 'mujoco', 'gymnasium', 'numpy')})
        write(output / 'summary.json', result)
    return result
