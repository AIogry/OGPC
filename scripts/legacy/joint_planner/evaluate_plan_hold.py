#!/usr/bin/env python3
"""Paired frozen-checkpoint evaluation of literal latent-command holding.

The native arm calls sample_actions without changing its compiled computation.
ALL cached arms, including K=1 and refresh steps, use one identical executor
path. A same-key planner read caches the full far-to-near command chain; every
step feeds that chain to the executor with the CURRENT observation and unchanged
full final goal. Compare cached K against cached 1, with native versus cached 1
as a separate numerical control.
Because commands encode phi(s, target), this is not fixed-physical-waypoint
holding. No decoder, nearest-neighbor projection, or simulator-state oracle is
used. Additional plan reads are diagnostics, not a claimed compute saving.
"""

import argparse
from collections import defaultdict
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def parse_positive_ints(value):
    values = [int(part) for part in value.split(',')]
    if not values or min(values) < 1 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError('Use distinct positive comma-separated integers.')
    return values


class HeldCommandPolicy:
    """State machine with one externally supplied policy key per environment step."""

    def __init__(self, hold_steps, native, predict, execute, *, temperature=0.0, mode='cached'):
        if not isinstance(hold_steps, int) or hold_steps < 1:
            raise ValueError('hold_steps must be a positive integer.')
        self.hold_steps = hold_steps
        if mode not in ('native', 'cached') or (mode == 'native' and hold_steps != 1):
            raise ValueError('Use native with hold1, or cached with a positive hold period.')
        self.mode = mode
        self.native = native
        self.predict = predict
        self.execute = execute
        self.temperature = temperature
        self.reset()

    def reset(self):
        self.step = 0
        self.commands = None
        self.goal = None
        self.plan_refreshes = 0

    def __call__(self, observation, goal, key):
        goal = np.asarray(goal)
        if self.goal is None:
            self.goal = goal.copy()
        elif not np.array_equal(self.goal, goal):
            raise ValueError('Goal changed within an episode; reset the hold policy explicitly.')
        refresh = self.step % self.hold_steps == 0
        native_reference = None
        if refresh:
            # The native control preserves its original compiled call; the
            # auxiliary read consumes no RNG. Every cached arm instead uses
            # execute below, INCLUDING refresh steps and K=1.
            if self.mode == 'native':
                native_reference = np.asarray(self.native(observation, goal, key, self.temperature))
            self.commands = np.asarray(
                self.predict(observation, goal, key, self.temperature)
            ).copy()
            self.plan_refreshes += 1
        if self.mode == 'native':
            action = native_reference
        else:
            action = self.execute(observation, goal, self.commands, key, self.temperature)
            if self.hold_steps == 1:
                # Same-state numerical control only: never used for execution,
                # consumes no extra key, and does not change cached1's graph.
                native_reference = np.asarray(self.native(observation, goal, key, self.temperature))
        action = np.asarray(action)
        if not np.isfinite(action).all() or not np.isfinite(self.commands).all():
            raise FloatingPointError('Nonfinite predicted command or action.')
        record = dict(step=self.step, refresh=refresh, plan_index=self.plan_refreshes - 1,
                      plan_age=self.step % self.hold_steps, command=self.commands.copy(),
                      native_reference_action=native_reference)
        self.step += 1
        return action, record


def make_policy_functions(agent):
    """Bind three independently compiled paths without changing native inference."""
    import jax
    import jax.numpy as jnp

    def native(observation, goal, key, temperature):
        return agent.sample_actions(observation, goal, key, temperature)

    @jax.jit
    def predict(observation, goal, key, temperature):
        return agent.policy(observation[None], goal[None], key,
                            temperature=temperature, return_latents=True)[3][0]

    @jax.jit
    def execute(observation, goal, commands, key, temperature):
        # The action-only graph discards unused planner outputs. Sampling uses
        # policy's original split(seed, 3)[2], exactly as native sample_actions.
        action = agent.policy(observation[None], goal[None], key, commands=commands[None],
                              temperature=temperature, chain_source='teacher')[2][0]
        return jnp.clip(action, -1, 1)

    return native, predict, execute


def immutable_protocol(output, protocol):
    path = output / 'protocol.json'
    encoded = json_text(protocol)
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError('Existing job protocol differs; choose a new output directory.')
    else:
        with path.open('x') as stream:
            stream.write(encoded)
    return hashlib.sha256(encoded.encode()).hexdigest()


def read_completed_episode(directory, protocol_hash):
    if not directory.exists():
        return None
    record = json.loads((directory / 'episode.json').read_text())
    if record.get('protocol_sha256') != protocol_hash or not record.get('complete'):
        raise ValueError(f'Incomplete or incompatible episode: {directory}')
    if sha256(directory / 'trajectory.npz') != record['trajectory_sha256']:
        raise ValueError(f'Trajectory hash mismatch: {directory}')
    return record


def save_episode(directory, arrays, record):
    """Commit a complete directory atomically; never overwrite an existing episode."""
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pending_episode_', dir=directory.parent) as tmp:
        tmp = Path(tmp)
        with (tmp / 'trajectory.npz').open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        record['trajectory_sha256'] = sha256(tmp / 'trajectory.npz')
        record['complete'] = True
        (tmp / 'episode.json').write_text(json_text(record))
        # Under the exclusive job lock, no cooperating process can race this.
        tmp.rename(directory)


def collect_episode(env, policy, task_id, evaluation_seed, episode_index, geometry,
                    summarize_episode, derive_seed, *, eval_gaussian=None, max_steps=None):
    """Same reset/key/noise derivation as impls.legacy.utils.evaluation.evaluate."""
    import jax

    reset_seed = derive_seed(evaluation_seed, episode_index, 0)
    actor_seed = derive_seed(evaluation_seed, episode_index, 1)
    noise_seed = derive_seed(evaluation_seed, episode_index, 2)
    actor_rng = jax.random.PRNGKey(actor_seed)
    noise_rng = np.random.default_rng(noise_seed)
    observation, info = env.reset(seed=reset_seed, options=dict(task_id=task_id, render_goal=False))
    goal = np.asarray(info['goal']).copy()
    policy.reset()
    arrays = defaultdict(list)
    terminated = truncated = budget_censored = False
    start = time.monotonic()
    while not (terminated or truncated or budget_censored):
        actor_rng, key = jax.random.split(actor_rng)
        action, trace = policy(observation, goal, key)
        arrays['policy_action'].append(action.copy())
        if trace['native_reference_action'] is not None:
            arrays['native_reference_action'].append(trace['native_reference_action'].copy())
        if eval_gaussian is not None:
            action = noise_rng.normal(action, eval_gaussian)
        action = np.clip(action, -1, 1)
        following, reward, terminated, truncated, info = env.step(action)
        for name, value in dict(observation=observation, next_observation=following,
                                action=action, reward=reward, terminated=terminated,
                                truncated=truncated, policy_key=np.asarray(key),
                                command=trace['command'], refresh=trace['refresh'],
                                plan_index=trace['plan_index'], plan_age=trace['plan_age']).items():
            arrays[name].append(np.asarray(value).copy())
        observation = following
        budget_censored = max_steps is not None and policy.step >= max_steps and not (terminated or truncated)
    arrays = {name: np.asarray(values) for name, values in arrays.items()}
    arrays['goal'] = goal
    path = np.concatenate([arrays['observation'][:1], arrays['next_observation']], axis=0)
    behavior = summarize_episode(path, goal, geometry, success=bool(info.get('success', False)),
                                 terminated=bool(terminated), truncated=bool(truncated),
                                 episode_index=episode_index)
    difference = None
    if 'native_reference_action' in arrays:
        delta = np.abs(arrays['policy_action'] - arrays['native_reference_action'])
        difference = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                          exact_action_fraction=float(np.mean(np.all(delta == 0, axis=-1))))
    record = dict(task_id=task_id, episode_index=episode_index, hold_steps=policy.hold_steps,
                  execution_mode=policy.mode,
                  evaluation_seed=int(evaluation_seed), reset_seed=int(reset_seed),
                  actor_seed=int(actor_seed), noise_seed=int(noise_seed),
                  steps=policy.step, success=bool(info.get('success', False)),
                  terminated=bool(terminated), truncated=bool(truncated),
                  evaluation_budget_censored=bool(budget_censored),
                  plan_refreshes=policy.plan_refreshes,
                  auxiliary_plan_reads=policy.plan_refreshes if policy.mode == 'native' else 0,
                  diagnostic_native_action_calls=policy.step if policy.mode == 'cached' and policy.hold_steps == 1 else 0,
                  same_state_native_action_difference=difference,
                  wall_seconds=time.monotonic() - start, junction_behavior=behavior)
    return arrays, record


def aggregate(records):
    result = []
    for mode, hold, task in sorted({(r['execution_mode'], r['hold_steps'], r['task_id']) for r in records}):
        rows = [r for r in records if (r['execution_mode'], r['hold_steps'], r['task_id']) == (mode, hold, task)]
        first_exits = sum(r['junction_behavior']['first_known_exit_visits'] for r in rows)
        first_returns = sum(r['junction_behavior']['first_visit_returns'] for r in rows)
        differences = [r['same_state_native_action_difference'] for r in rows
                       if r['same_state_native_action_difference'] is not None]
        result.append(dict(execution_mode=mode, hold_steps=hold, task_id=task, episodes=len(rows),
                           successes=sum(r['success'] for r in rows),
                           success_rate=float(np.mean([r['success'] for r in rows])),
                           mean_steps=float(np.mean([r['steps'] for r in rows])),
                           mean_plan_refreshes=float(np.mean([r['plan_refreshes'] for r in rows])),
                           first_known_exit_visits=first_exits, first_visit_returns=first_returns,
                           first_visit_return_fraction=first_returns / first_exits if first_exits else None,
                           max_same_state_native_action_difference=(max(r['max_abs'] for r in differences)
                                                                   if differences else None),
                           mean_return_excursion_union_steps=float(np.mean([
                               r['junction_behavior']['union_return_excursion_steps'] for r in rows]))))
    return result


def compare_native_cached1(output, tasks, episodes):
    """Paired trajectory identity is distinct from same-state action agreement."""
    rows = []
    for task in tasks:
        for episode in range(episodes):
            native = output / 'native' / f'task_{task:02d}' / f'episode_{episode:04d}'
            cached = output / 'cached_hold_001' / f'task_{task:02d}' / f'episode_{episode:04d}'
            if not (native / 'episode.json').exists() or not (cached / 'episode.json').exists():
                continue
            left = json.loads((native / 'episode.json').read_text())
            right = json.loads((cached / 'episode.json').read_text())
            with np.load(native / 'trajectory.npz') as n, np.load(cached / 'trajectory.npz') as c:
                common = min(len(n['action']), len(c['action']))
                differences = {}
                exact = len(n['action']) == len(c['action'])
                for field in ('observation', 'next_observation', 'action', 'policy_key'):
                    a, b = n[field][:common], c[field][:common]
                    changed = np.flatnonzero(np.any(a != b, axis=tuple(range(1, a.ndim))))
                    differences[field] = dict(max_abs=float(np.max(np.abs(a.astype(np.float64) - b))),
                                              first_different_step=int(changed[0]) if len(changed) else None)
                    exact = exact and not len(changed)
            rows.append(dict(task_id=task, episode_index=episode,
                             native_steps=left['steps'], cached1_steps=right['steps'],
                             native_success=left['success'], cached1_success=right['success'],
                             common_prefix_steps=common, trajectory_bitwise_identical=bool(exact),
                             differences=differences,
                             cached1_same_state_native_action_difference=right['same_state_native_action_difference']))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=int, default=1000000)
    parser.add_argument('--holds', type=parse_positive_ints, default=[1, 5, 10, 12])
    parser.add_argument('--tasks', type=parse_positive_ints, default=[1, 2, 3, 4, 5])
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--eval-seed', type=int)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--platform', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--max-steps', type=int, help='Diagnostic censoring only; omit for official task budgets.')
    args = parser.parse_args()
    if args.episodes < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error('Episodes and any diagnostic step limit must be positive.')
    if 1 not in args.holds:
        parser.error('Include cached hold=1 as the same-executor-graph control; native is also always evaluated.')
    os.environ['JAX_PLATFORMS'] = args.platform
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    campaign = json.loads((args.campaign / 'campaign.json').read_text())
    source = Path(campaign['source_dir']).resolve()
    for relative, expected in campaign['source']['files'].items():
        if sha256(source / relative) != expected:
            raise ValueError(f'Frozen source hash mismatch: {relative}')
    flags = json.loads((args.artifacts / 'flags.json').read_text())
    metadata = json.loads((args.artifacts / 'checkpoint_metadata.json').read_text())
    repro = json.loads((args.artifacts / 'reproducibility.json').read_text())
    checkpoint = args.artifacts / f'params_{args.checkpoint}.pkl'
    config = {key: tuple(value) if isinstance(value, list) else value for key, value in flags['agent'].items()}
    if config['command_content'] != 'full_state' or config['discrete']:
        raise ValueError('This evaluator requires full-state latent commands and continuous actions.')
    geometry_path = args.geometry or args.artifacts / 'junction_geometry.json'
    geometry = json.loads(geometry_path.read_text())
    eval_seed = repro['eval_seed'] if args.eval_seed is None else args.eval_seed
    sys.path[:0] = [str(source / 'impls'), str(source)]
    import jax
    import ogbench
    from impls.legacy.agents.navigation import NavigationAgent
    from impls.legacy.utils.evaluation import derive_seed
    from impls.legacy.utils.flax_utils import restore_agent
    # This passive helper is evaluator-owned for compatibility with older
    # frozen sources; it never enters either the policy or the environment.
    import importlib.util
    script = Path(__file__).resolve()
    # The queue v1 snapshot stores the evaluator directly under scripts/.
    source_root = script.parents[1] if script.parent.name == 'scripts' else script.parents[3]
    helper_path = source_root / 'impls/legacy/utils/junction_behavior.py'
    spec = importlib.util.spec_from_file_location('plan_hold_passive_behavior', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    assert Path(inspect.getfile(NavigationAgent)).resolve().is_relative_to(source)
    if args.platform == 'cpu' and jax.default_backend() != 'cpu':
        raise RuntimeError('CPU evaluation requested but JAX uses another backend.')
    helper._geometry(geometry)
    protocol = dict(protocol='frozen-latent-command-hold-v2', campaign=str(args.campaign.resolve()),
                    artifacts=str(args.artifacts.resolve()), checkpoint_step=args.checkpoint,
                    checkpoint_sha256=sha256(checkpoint), flags_sha256=sha256(args.artifacts / 'flags.json'),
                    metadata_sha256=sha256(args.artifacts / 'checkpoint_metadata.json'),
                    source_signature=campaign['source']['code_signature'],
                    evaluator_sha256=sha256(Path(__file__)), behavior_helper_sha256=sha256(helper_path),
                    geometry_sha256=sha256(geometry_path), env_name=flags['env_name'],
                    config=flags['agent'], execution_modes=['native', 'cached'], holds=args.holds,
                    tasks=args.tasks, episodes=args.episodes,
                    eval_seed=eval_seed, eval_temperature=flags['eval_temperature'],
                    eval_gaussian=flags['eval_gaussian'], max_steps=args.max_steps,
                    backend=jax.default_backend(), jax_version=jax.__version__,
                    semantics='Cache full far-to-near latent chain; current state and fixed full goal each step.',
                    caveats=[
                        'Latent commands are state-conditioned; holding them does not fix a physical waypoint.',
                        'No simulator-state projection, target decoder, or oracle route is used.',
                        'Native executes unmodified sample_actions and records its chain with a same-key auxiliary read.',
                        'All cached arms execute the same teacher-command path, including K1 and refresh steps.',
                        'Compare cached K with cached1; native versus cached1 separately measures execution-path discrepancies.',
                        'Cached1 additionally probes native actions at its own states; reference actions are never executed.',
                        'All plan reads and native reference probes use the same existing step key; no extra RNG is consumed.',
                        'No wall-time or FLOP benefit is inferred from plan_refresh counts.',
                        'Returns are observed behavior, not proof of a wrong route.',
                        'Different hold arms may visit different junction contexts; pair episodes, not event rows.',
                    ])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_hash = immutable_protocol(args.output, protocol)
        env = ogbench.make_env_and_datasets(flags['env_name'], env_only=True)
        try:
            initial, _ = env.reset(seed=0)
            agent = NavigationAgent.create(flags['seed'], initial[None].astype(np.float32),
                                            np.zeros((1, *env.action_space.shape), np.float32), config)
            agent = restore_agent(agent, str(args.artifacts), args.checkpoint, metadata, True)
            native, predict, execute = make_policy_functions(agent)
            records = []
            for mode, hold in [('native', 1), *[('cached', h) for h in args.holds]]:
                policy = HeldCommandPolicy(hold, native, predict, execute,
                                           temperature=flags['eval_temperature'], mode=mode)
                for task in args.tasks:
                    task_seed = derive_seed(eval_seed, task)
                    for episode_index in range(args.episodes):
                        arm = 'native' if mode == 'native' else f'cached_hold_{hold:03d}'
                        directory = args.output / arm / f'task_{task:02d}' / f'episode_{episode_index:04d}'
                        record = read_completed_episode(directory, protocol_hash)
                        if record is None:
                            arrays, record = collect_episode(
                                env, policy, task, task_seed, episode_index, geometry,
                                helper.summarize_episode, derive_seed,
                                eval_gaussian=flags['eval_gaussian'], max_steps=args.max_steps)
                            record['protocol_sha256'] = protocol_hash
                            save_episode(directory, arrays, record)
                            print(json.dumps({key: record[key] for key in (
                                'execution_mode', 'hold_steps', 'task_id', 'episode_index', 'steps', 'success', 'plan_refreshes')}), flush=True)
                        records.append(record)
                    summary = dict(complete=False, protocol_sha256=protocol_hash, results=aggregate(records))
                    temp = args.output / '.summary.pending.json'
                    temp.write_text(json_text(summary))
                    temp.replace(args.output / 'summary.json')
            if sha256(checkpoint) != protocol['checkpoint_sha256']:
                raise RuntimeError('Checkpoint changed during frozen evaluation.')
            summary = dict(complete=True, checkpoint_unchanged=True,
                           protocol_sha256=protocol_hash, results=aggregate(records),
                           native_vs_cached1=compare_native_cached1(args.output, args.tasks, args.episodes))
            temp = args.output / '.summary.pending.json'
            temp.write_text(json_text(summary))
            temp.replace(args.output / 'summary.json')
        finally:
            env.close()


if __name__ == '__main__':
    main()
