"""Recorded-state interventions for native AntMaze-Giant policies."""
from dataclasses import dataclass, field
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np

from impls.utils.baseline_support import read, sha, use_local_diagnostics, write
from impls.utils.supervision_decomposition import episode_layout


@dataclass(frozen=True)
class Stage:
    kind: str
    goal_row: int
    seed: int
    cap: int
    radius: float
    hop: int | None = None


def plans(question, limits):
    """Yield each arm's initial row and fixed sequence of controller commands."""
    rng = question['rng']
    goal = question['goal_row']
    final = Stage('final', goal, rng.get('continuation', rng.get('direct')),
                  limits['follow_steps'], limits['success_radius'])
    if 'hops' not in question:
        entry = Stage('entry', question['target_row'], rng['approach'],
                      limits['entry_steps'], limits['entry_radius'], 1)
        yield 'stitch', question['source_row'], [entry, final]
        yield 'b_original', question['target_row'], [final]
        return
    hops = question['hops']
    if len(hops) not in (2, 4) or rng['direct'] != rng['continuations'][-1]:
        raise ValueError('Invalid route length or unmatched terminal random stream')
    composed = []
    for i, hop in enumerate(hops):
        composed.append(Stage('entry', hop['target_row'], rng['approaches'][i],
                              limits['entry_steps'], limits['entry_radius'], i + 1))
        if i + 1 < len(hops):
            composed.append(Stage('follow', hops[i + 1]['source_row'], rng['continuations'][i],
                                  limits['follow_steps'], limits['success_radius'], i + 1))
    composed.append(final)
    start = hops[0]['source_row']
    yield 'composed', start, composed
    yield 'direct', start, [Stage('final', goal, rng['direct'], sum(stage.cap for stage in composed),
                                  limits['success_radius'])]


def _load_data(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('observations', 'qpos', 'qvel', 'terminals')}
    counts = len(data['terminals'])
    for key, width in (('observations', 29), ('qpos', 15), ('qvel', 14)):
        values = data[key]
        if values.shape != (counts, width) or not np.isfinite(values).all():
            raise ValueError(f'Invalid Ant data field {key}: {values.shape}')
    data['starts'], data['ends'], data['episodes'] = episode_layout(data['terminals'])
    for key, start, stop in (('qpos', 0, 15), ('qvel', 15, 29)):
        if not np.array_equal(data['observations'][:, start:stop], data[key]):
            raise ValueError(f'Ant native observations disagree with {key}')
    return data


def _distance_squared(a, b):
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(delta[0] * delta[0] + delta[1] * delta[1])


def _digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def _physics(env):
    import mujoco
    raw = env.unwrapped
    data = raw.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(raw.model, spec))
    mujoco.mj_getState(raw.model, data, integration, spec)
    contacts = hashlib.sha256()
    for i in range(data.ncon):
        contact = data.contact[i]
        contacts.update(np.asarray(contact.geom, dtype=np.int32).tobytes())
        contacts.update(np.asarray(contact.dist, dtype=np.float64).tobytes())
        contacts.update(contact.pos.tobytes())
        contacts.update(contact.frame.tobytes())
    return dict(integration_sha256=_digest(integration), qpos_sha256=_digest(data.qpos),
                qvel_sha256=_digest(data.qvel), contacts_sha256=contacts.hexdigest(),
                contact_count=int(data.ncon), sim_time=float(data.time))


@dataclass
class Trial:
    env: object
    question: dict
    condition: str
    initial_row: int
    commands: list
    data: dict
    radii: dict
    state: np.ndarray = field(init=False)
    key: np.ndarray = field(init=False)
    goal: np.ndarray = field(init=False)
    initial_physics: dict = field(init=False)
    xy: list = field(default_factory=list, init=False)
    actions: list = field(default_factory=list, init=False)
    stages: list = field(default_factory=list, init=False)
    exit_reason: str | None = field(default=None, init=False)
    final_goal_hit_step: int | None = field(default=None, init=False)
    environment_terminated: bool = field(default=False, init=False)
    environment_truncated: bool = field(default=False, init=False)

    def __post_init__(self):
        from diagnostics.local_witness import initialize
        # The vendor helper resets exactly once, restores qpos/qvel and sets the final goal.
        if not 0 <= self.initial_row < len(self.data['qpos']):
            raise ValueError('Initial physical row falls outside the registered dataset')
        goal = self.data['qpos'][self.question['goal_row']].astype(np.float64)
        self.state = initialize(self.env, self.data, self.initial_row, self.question['rng']['reset'], goal)
        if not np.array_equal(self.state, self.data['observations'][self.initial_row]):
            raise ValueError('Physical restoration differs from the recorded native observation')
        self.initial_physics = _physics(self.env)
        if self.initial_physics['sim_time'] != 0. or not np.array_equal(self.env.unwrapped.cur_goal_xy, goal[:2]):
            raise ValueError('Physical reset or assignment of the final simulator goal failed')
        self.xy.append(self.env.unwrapped.get_xy())
        if self._final_hit():
            self.final_goal_hit_step = 0
        self._start_stage()
        self._finish_reached_stages()

    def _final_hit(self):
        goal = self.data['qpos'][self.question['goal_row'], :2]
        return _distance_squared(self.xy[-1], goal) <= self.commands[-1].radius ** 2

    def _start_stage(self):
        stage = self.commands[len(self.stages)]
        self.goal = self.data['observations'][stage.goal_row]
        self.key = np.asarray([0, stage.seed], dtype=np.uint32)
        row = dict(kind=stage.kind, hop=stage.hop, goal_row=stage.goal_row, actor_seed=stage.seed,
                   start_step=len(self.actions), cap=stage.cap, tolerance=stage.radius)
        if stage.kind == 'entry':
            distance_squared = _distance_squared(self.xy[-1], self.goal[:2])
            row.update(seam_distance_squared=distance_squared, seam_distance=distance_squared ** .5,
                       within_radius_ids=[r for r in self.question['radius_ids'] if distance_squared <= self.radii[r]])
        self.stages.append(row)

    def _finish_stage(self, reached, failed_reason):
        row = self.stages[-1]
        end = len(self.actions)
        row.update(end_step=end, hit_step=end if reached else None, status='reached' if reached else failed_reason)
        if reached and len(self.stages) == len(self.commands):
            self.exit_reason = 'success'
        elif failed_reason is not None:
            self.exit_reason = failed_reason
        else:
            row['physical_before_switch'] = _physics(self.env)
            self._start_stage()
            row['physical_after_switch'] = _physics(self.env)
            if row['physical_before_switch'] != row['physical_after_switch']:
                raise ValueError('Controller switch changed simulation integration or contacts')

    def _finish_reached_stages(self):
        while self.exit_reason is None:
            row = self.stages[-1]
            reached = _distance_squared(self.xy[-1], self.goal[:2]) <= row['tolerance'] ** 2
            failed_reason = ('environment_terminated' if self.environment_terminated else
                             'environment_truncated' if self.environment_truncated else None)
            if not reached and failed_reason is None and len(self.actions) - row['start_step'] == row['cap']:
                failed_reason = 'stage_timeout'
            if not reached and failed_reason is None:
                return
            self._finish_stage(reached, failed_reason)

    def step(self, action, key):
        self.state, _, terminated, truncated, info = self.env.step(action)
        self.key = key
        self.actions.append(action.copy())
        self.xy.append(self.env.unwrapped.get_xy())
        if not np.array_equal(self.xy[-1], self.state[:2]) or not np.isfinite(self.state).all():
            raise ValueError('Physical XY and observed state mismatch or nonfinite state')
        self.environment_terminated = bool(terminated)
        self.environment_truncated = bool(truncated)
        hit = self._final_hit()
        if hit != bool(info['success']):
            raise ValueError('Final-goal detector and actual Ant simulator disagree')
        if hit and self.final_goal_hit_step is None:
            self.final_goal_hit_step = len(self.actions)
        self._finish_reached_stages()

    def record(self):
        first_failure = None
        if self.exit_reason != 'success':
            stage = self.stages[-1]
            first_failure = dict(kind=stage['kind'], hop=stage['hop'], reason=self.exit_reason)
        return dict(question_id=self.question['question_id'], condition=self.condition,
                    radius_ids=self.question['radius_ids'], initial_row=self.initial_row,
                    goal_row=self.question['goal_row'], reset_seed=self.question['rng']['reset'], reset_count=1,
                    initial_physics=self.initial_physics, final_physics=_physics(self.env),
                    steps=len(self.actions), max_steps=sum(stage.cap for stage in self.commands), stages=self.stages,
                    success=self.exit_reason == 'success', final_goal_success=self.final_goal_hit_step is not None,
                    final_goal_hit_step=self.final_goal_hit_step, exit_reason=self.exit_reason,
                    first_failure=first_failure, environment_terminated=self.environment_terminated,
                    environment_truncated=self.environment_truncated)


def _verify_env(env, success_radius):
    raw = env.unwrapped
    if (env.spec.id, env.spec.max_episode_steps, raw._goal_tol, raw.dt,
        raw.model.nq, raw.model.nv, raw._terminate_at_goal) != (
            'antmaze-giant-v0', 1000, success_radius, .1, 15, 14, True):
        raise ValueError('Native Ant Giant environment, timestep, success radius or horizon changed')
    if env.observation_space.shape != (29,) or env.action_space.shape != (8,):
        raise ValueError('Unexpected Ant goal or action dimension')
    if not (np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)):
        raise ValueError('Unexpected Ant action limits')


def _evaluate(policy, data, questions, radii, limits, batch_size):
    """Recycle simulator slots independently and preserve scalar actor numerics."""
    jobs = [(q, condition, initial, commands) for q in questions
            for condition, initial, commands in plans(q, limits)]
    if not jobs or not 0 < batch_size <= 128 or len({q['question_id'] for q in questions}) != len(questions):
        raise ValueError('Invalid rollout shard, batch size or duplicate bank IDs')
    batch_size = min(batch_size, len(jobs))
    slots = [policy.env]
    jax = policy.jax

    @jax.jit
    def split(keys):
        keys = jax.vmap(jax.random.split)(keys)
        return keys[:, 0], keys[:, 1]

    records = [None] * len(jobs)
    xy_out = [None] * len(jobs)
    actions_out = [None] * len(jobs)
    waiting = iter(enumerate(jobs))
    actors = [None] * batch_size
    next_report = 256
    try:
        for _ in range(1, batch_size):
            slots.append(policy.make_env())
        for env in slots:
            _verify_env(env, limits['success_radius'])
        while True:
            for i, env in enumerate(slots):
                if actors[i] is not None:
                    index, trial = actors[i]
                    if trial.exit_reason is None:
                        continue
                    records[index] = trial.record()
                    xy_out[index] = np.asarray(trial.xy, dtype=np.float64)
                    actions_out[index] = np.asarray(trial.actions, dtype=np.float32).reshape(-1, 8)
                    actors[i] = None
                    next_report -= 1
                for index, (q, condition, initial, commands) in waiting:
                    if any(command.goal_row < 0 or command.goal_row >= len(data['qpos']) for command in commands):
                        raise ValueError('Policy goal row falls outside the registered dataset')
                    trial = Trial(env, q, condition, initial, commands, data, radii)
                    if trial.exit_reason is None:
                        actors[i] = index, trial
                        break
                    records[index] = trial.record()
                    xy_out[index] = np.asarray(trial.xy, dtype=np.float64)
                    actions_out[index] = np.empty((0, 8), dtype=np.float32)
                    next_report -= 1
            active = [(i, pair[1]) for i, pair in enumerate(actors) if pair is not None]
            if not active:
                break
            if next_report <= 0:
                print(f"{policy.record['id']} rollout {sum(row is not None for row in records)}/{len(records)}", flush=True)
                next_report = 256
            padding = active[0][1]
            inputs = [pair[1] if pair is not None else padding for pair in actors]
            keys, action_keys = split(np.stack([trial.key for trial in inputs]))
            actions = policy.actions(np.stack([trial.state for trial in inputs]),
                                     np.stack([trial.goal for trial in inputs]), np.asarray(action_keys))
            keys = np.asarray(keys)
            if (actions.shape != (batch_size, 8) or not np.isfinite(actions).all() or
                (actions < -1).any() or (actions > 1).any()):
                raise ValueError('Native temperature-zero action outside Ant action space')
            for i, trial in active:
                trial.step(actions[i], keys[i])
    finally:
        for env in slots[1:]:
            env.close()
    trace = dict(physical_xy=np.concatenate(xy_out), actions=np.concatenate(actions_out),
                 observation_offsets=np.r_[0, np.cumsum([len(x) for x in xy_out])],
                 action_offsets=np.r_[0, np.cumsum([len(a) for a in actions_out])])
    return records, trace


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_shard(output, record, dataset_path, questions, radius_squared, *, limits, batch_size,
              input_identity, platform='cpu', preflight=False,
              weight_training_dataset='antmaze-giant-stitch-v0'):
    """Write an atomic, independently retryable shard for a single method/weight."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / 'summary.json'
    records_path = output / 'records.json'
    trace_path = output / 'trajectories.npz'
    domains = ('antmaze-giant-stitch-v0', 'antmaze-giant-navigate-v0')
    if weight_training_dataset not in domains:
        raise ValueError('Unknown Ant Giant checkpoint training domain')
    allowed_envs = domains if preflight else (weight_training_dataset,)
    if record['env'] not in allowed_envs or record['seed'] != 0:
        raise ValueError('Invalid dataset domain or seed for this rollout')
    if not set(limits) >= {'entry_steps', 'entry_radius', 'follow_steps', 'success_radius'}:
        raise ValueError('Missing registered rollout budgets')
    if [limits[key] for key in ('entry_steps', 'entry_radius', 'follow_steps', 'success_radius')] != [20, .1, 50, .5]:
        raise ValueError('Rollout budgets differ from the frozen protocol')
    expected_hash = sha(dataset_path)
    identity = dict(input_identity=input_identity, question_sha256=_canonical_sha(questions),
                    dataset_sha256=expected_hash, dataset_path=str(Path(dataset_path).resolve()),
                    model_id=record['id'], method=record['method'], checkpoint_sha256=record['checkpoint_sha256'],
                    flags_sha256=record['flags_sha256'], source_signature=record['source_signature'],
                    checkpoint_step=1000000, checkpoint_path=record['checkpoint'], seed=record['seed'],
                    weight_training_dataset=record['env'], temperature=0., radius_squared=radius_squared,
                    limits=limits, batch_size=batch_size, platform=platform, preflight=preflight,
                    runner_sha256=sha(Path(__file__)))
    if input_identity.get('dataset_sha256', expected_hash) != expected_hash:
        raise ValueError('Actual dataset differs from frozen identity')
    key = _canonical_sha(identity)
    with (output / 'evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if summary_path.exists():
            prior = read(summary_path)
            if (prior['identity_sha256'] != key or prior['records_sha256'] != sha(records_path) or
                prior['trajectory_sha256'] != sha(trace_path)):
                raise ValueError(f'Completed shard identity drift: {output}')
            return prior
        data = _load_data(dataset_path)
        use_local_diagnostics()
        from diagnostics.adapter import Policy
        if (sha(record['checkpoint']) != record['checkpoint_sha256'] or
            sha(Path(record['artifacts']) / 'flags.json') != record['flags_sha256']):
            raise ValueError('Checkpoint or original training flags changed')
        load_started = time.monotonic()
        policy = Policy(record, platform=platform)
        try:
            if (policy.flags['env_name'], policy.flags['agent']['agent_name'], policy.flags['seed']) != (
                    record['env'], record['method'], record['seed']):
                raise ValueError('The loaded model does not implement the registered identity')
            loaded = time.monotonic()
            records, trace = _evaluate(policy, data, questions, radius_squared, limits, batch_size)
            elapsed = time.monotonic() - loaded
            devices = [str(device) for device in policy.jax.devices()]
            environment = dict(spec=policy.env.spec.id, dt=policy.env.unwrapped.dt,
                               max_steps=policy.env.spec.max_episode_steps, observation_dim=29, action_dim=8)
            versions = {pkg: importlib.metadata.version(pkg) for pkg in ('jax', 'jaxlib', 'mujoco', 'gymnasium', 'flax', 'numpy')}
        finally:
            policy.env.close()
        write(records_path, records)
        with (output / 'trajectories.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, **trace)
        (output / 'trajectories.npz.tmp').replace(trace_path)
        actions = trace['actions']
        summary = dict(**identity, identity_sha256=key, records_sha256=sha(records_path),
                       trajectory_sha256=sha(trace_path), episodes=len(records), control_steps=len(actions),
                       action_min=float(actions.min()) if len(actions) else None,
                       action_max=float(actions.max()) if len(actions) else None,
                       input_load_seconds=loaded - load_started, evaluate_seconds=elapsed,
                       control_steps_per_second=len(actions) / elapsed, rows_per_second=len(records) / elapsed,
                       ledger_bytes=records_path.stat().st_size, trajectory_bytes=trace_path.stat().st_size,
                       devices=devices, cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                       affinity=sorted(os.sched_getaffinity(0)), versions=versions,
                       local_teacher_source=str(policy.source), environment=environment)
        write(summary_path, summary)
        return summary


def _validation_cases(data, seed, limits):
    from scipy.spatial import cKDTree

    xy = data['qpos'][:, :2].astype(np.float64)
    episode = data['episodes']
    env_rng = np.random.default_rng(seed)
    selected = env_rng.permutation(len(xy))[:6000]
    nominal_radius = .35
    tree = cKDTree(xy)
    banks = {'zero': [], 'moving': []}
    by_episode = {}

    def goal_for(a, b):
        hi = min(int(data['ends'][episode[b]]), b + 40)
        candidates = xy[b + 1:hi + 1]
        from_b = np.linalg.norm(candidates - xy[b], axis=1)
        from_a = np.linalg.norm(candidates - xy[a], axis=1)
        valid = np.flatnonzero((1.6 <= from_b) & (from_b <= 2.2) & (from_a > limits['success_radius']))
        return b + 1 + int(valid[0]) if len(valid) else None

    def candidate(a, b, goal):
        return dict(source_row=int(a), target_row=int(b), goal_row=goal,
                    source_trajectory=int(episode[a]), target_trajectory=int(episode[b]),
                    distance_squared=_distance_squared(xy[a], xy[b]))

    for a, neighbors in zip(selected, tree.query_ball_point(xy[selected], nominal_radius)):
        for b in neighbors:
            if episode[b] == episode[a]:
                continue
            goal = goal_for(int(a), b)
            row = candidate(a, b, goal)
            by_episode.setdefault(int(episode[a]), []).append(row)
            if goal is None:
                continue
            delta = xy[b] - xy[a]
            distance = float(np.linalg.norm(delta))
            if distance <= limits['entry_radius'] and len(banks['zero']) < 16:
                banks['zero'].append(row)
            elif limits['entry_radius'] < distance <= .24:
                # Seeded geometry-only selection of moving starts near a crossing.
                velocity = data['qvel'][a, :2]
                projected = float(np.dot(delta, velocity) / distance)
                if projected > .5:
                    banks['moving'].append((projected, row))
    banks['moving'] = [row for _, row in banks['moving'][:40]]
    distant = []
    for a in np.argsort(xy[:, 0])[:8]:
        for b in np.argsort(-xy[:, 0])[:200]:
            goal = goal_for(int(a), int(b))
            if goal is not None and episode[a] != episode[b] and _distance_squared(xy[a], xy[b]) > 64.:
                distant.append(candidate(a, b, goal))
                break
        if len(distant) == 2:
            break
    banks['cap'] = distant
    cases = []

    def seeds(count):
        return list(map(int, env_rng.integers(0, 2**32, count, dtype=np.uint32)))

    for cohort, group in banks.items():
        if not group:
            raise ValueError(f'No validation geometry witness: {cohort}')
        for row in group:
            reset, approach, continuation = seeds(3)
            cases.append(dict(**row, question_id=f'val-{cohort}-{len(cases):03d}',
                              cohort=cohort, status='eligible', radius_ids=[0],
                              rng=dict(reset=reset, approach=approach, continuation=continuation)))

    def extend(route, depth):
        last = route[-1]
        if len(route) == depth:
            return route if last['goal_row'] is not None else None
        arrived = last['target_row']
        visited = {hop['source_trajectory'] for hop in route} | {last['target_trajectory']}
        for hop in by_episode.get(last['target_trajectory'], ()):
            depart = hop['source_row']
            if (hop['target_trajectory'] in visited or not 0 < depart - arrived <= 40 or
                _distance_squared(xy[arrived], xy[depart]) <= .6 ** 2):
                continue
            result = extend([*route, hop], depth)
            if result is not None:
                return result
        return None

    for depth in (2, 4):
        found = 0
        for start_episode in env_rng.permutation(sorted(by_episode)):
            for first in by_episode[int(start_episode)]:
                route = extend([first], depth)
                if route is not None and _distance_squared(xy[first['source_row']], xy[route[-1]['goal_row']]) > .5 ** 2:
                    reset, *keys = seeds(2 * depth + 1)
                    cases.append(dict(question_id=f'val-route{depth}-{len(cases):03d}', cohort=f'route{depth}',
                                      status='eligible', radius_ids=[0], hops=route, goal_row=route[-1]['goal_row'],
                                      rng=dict(reset=reset, approaches=keys[:depth], continuations=keys[depth:], direct=keys[-1])))
                    found += 1
                    break
            if found == 4:
                break
        if not found:
            raise ValueError(f'No heldout time-compatible route with {depth} seams')
    return cases, {0: nominal_radius ** 2}


def _engineering_branches(directory, record, validation_sha256, bank_sha256):
    method = record['method']
    source = directory / method
    index_path = directory / 'engineering_summary.json'
    index = read(index_path)
    audit_path, summary_path = source / 'audit.json', source / 'summary.json'
    summary, audit = read(summary_path), read(audit_path)
    proof = index['checkpoint_benchmarks'][method]
    summary_sha256, audit_sha256 = sha(summary_path), sha(audit_path)
    if (
        not index['all_nine_engineering_audits_passed']
        or (summary_sha256, audit_sha256) != (proof['summary_sha256'], proof['audit_sha256'])
        or summary['method'] != method
        or summary['source_signature'] != record['source_signature']
        or summary['weight_training_dataset'] != 'antmaze-giant-navigate-v0'
        or summary['platform'] != 'cpu'
        or not summary['preflight']
        or summary['dataset_sha256'] != validation_sha256
        or summary['input_identity']['validation_bank_sha256'] != bank_sha256
        or sha(source / 'validation_cases.json') != bank_sha256
        or summary['records_sha256'] != sha(source / 'records.json')
        or summary['trajectory_sha256'] != sha(source / 'trajectories.npz')
        or not audit['passed']
        or not audit['nonzero_step_switches']
        or not audit['exact_timeout_stages']
    ):
        raise ValueError(f'Engineering branch evidence differs for {method}')
    return dict(method=method, model_id=summary['model_id'], summary_sha256=summary_sha256,
                audit_sha256=audit_sha256, index_sha256=sha(index_path),
                validation_bank_sha256=bank_sha256, validation_dataset_sha256=validation_sha256)


def _validation_audit(output, questions, data, radii, limits, *, branch_evidence=None):
    records = read(output / 'records.json')
    with np.load(output / 'trajectories.npz', allow_pickle=False) as trace:
        xy, actions, oi, ai = (trace[key] for key in ('physical_xy', 'actions', 'observation_offsets', 'action_offsets'))
    if not np.isfinite(xy).all() or not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1.:
        raise ValueError('Heldout trajectory contains invalid positions or native actions')
    zero = moving = timeouts = switches = 0
    route_budgets = set()
    lookup = {(r['question_id'], r['condition']): i for i, r in enumerate(records)}
    for q in questions:
        initial_physics = []
        for condition, initially, commands in plans(q, limits):
            i = lookup[q['question_id'], condition]
            row = records[i]
            positions = xy[oi[i]:oi[i + 1]]
            acts = actions[ai[i]:ai[i + 1]]
            if (len(positions) != len(acts) + 1 or len(acts) != row['steps'] or row['reset_count'] != 1 or
                not np.array_equal(positions[0], data['qpos'][initially, :2]) or
                row['max_steps'] != sum(s.cap for s in commands) or row['steps'] > row['max_steps']):
                raise ValueError('Heldout trace has incorrect state restore, duration or offsets')
            goal = data['qpos'][q['goal_row'], :2].astype(np.float64)
            hits = np.flatnonzero(np.linalg.norm(positions - goal, axis=1) <= limits['success_radius'])
            if (int(hits[0]) if len(hits) else None) != row['final_goal_hit_step']:
                raise ValueError('Heldout physical positions fail final-goal replay')
            for stage, command in zip(row['stages'], commands, strict=False):
                start, end = stage['start_step'], stage['end_step']
                if stage['goal_row'] != command.goal_row or stage['actor_seed'] != command.seed:
                    raise ValueError('Heldout native goal or action stream differs')
                goal = data['qpos'][command.goal_row, :2].astype(np.float64)
                target_hits = np.flatnonzero(np.linalg.norm(positions[start:end + 1] - goal, axis=1) <= command.radius)
                if stage['hit_step'] != (start + int(target_hits[0]) if len(target_hits) else None):
                    raise ValueError('Heldout positions fail stage hit replay')
                if stage['status'] == 'stage_timeout':
                    if end - start != command.cap:
                        raise ValueError('Heldout stage timed out at the wrong step')
                    timeouts += 1
                if command.kind == 'entry':
                    distance = _distance_squared(positions[start], goal)
                    if (distance != stage['seam_distance_squared'] or
                        [key for key in q['radius_ids'] if distance <= radii[key]] != stage['within_radius_ids']):
                        raise ValueError('Heldout actual seam distance differs on readback')
                if 'physical_before_switch' in stage:
                    if stage['physical_before_switch'] != stage['physical_after_switch']:
                        raise ValueError('Heldout integration or contacts changed at switch')
                    if command.kind == 'entry' and stage['hit_step'] == start:
                        zero += 1
                    elif command.kind == 'entry':
                        moving += 1
                    switches += 1
            if condition in ('composed', 'direct'):
                initial_physics.append(row['initial_physics'])
                route_budgets.add(row['max_steps'])
        if initial_physics and initial_physics[0] != initial_physics[1]:
            raise ValueError('Heldout paired route arms have unequal initial integration state')
    missing_branches = [name for name, count in [('nonzero_step_switch', moving), ('stage_timeout', timeouts)]
                        if not count]
    reference = branch_evidence() if missing_branches and branch_evidence is not None else None
    result = dict(questions=len(questions), readback_records=len(records), all_actions_in_bounds=True,
                  all_native_goals_dim=29, zero_step_switches=zero, nonzero_step_switches=moving,
                  integration_continuous_switches=switches, exact_timeout_stages=timeouts,
                  matched_route_budgets=sorted(route_budgets),
                  exercised_by_engineering=missing_branches if reference else [],
                  engineering_branch_evidence=reference,
                  passed=bool(zero and route_budgets == {140, 280} and (not missing_branches or reference)))
    write(output / 'audit.json', result)
    if not result['passed']:
        raise ValueError(f'Missing required heldout branch evidence: {result}')
    return result


def run_preflight(output, record, dataset_path, *, limits, batch_size, seed=2026112307,
                  dataset_sha256=None, platform='cpu', engineering_branch_root=None):
    """Certify actual native policy and Ant integration on an independent validation bank."""
    output = Path(output)
    dataset_path = Path(dataset_path)
    if dataset_path.name != 'antmaze-giant-stitch-v0-val.npz':
        raise ValueError('Preflight must use the registered Ant Giant Stitch validation split')
    observed_sha = sha(dataset_path)
    if dataset_sha256 is not None and observed_sha != dataset_sha256:
        raise ValueError('Preflight validation archive identity differs')
    data = _load_data(dataset_path)
    questions, radii = _validation_cases(data, seed, limits)
    bank = output / 'validation_cases.json'
    if bank.exists() and read(bank) != questions:
        raise ValueError('Frozen preflight bank changed')
    if not bank.exists():
        write(bank, questions)
    bank_sha256 = sha(bank)
    summary = run_shard(output, record, dataset_path, questions, radii, limits=limits, batch_size=batch_size,
                        input_identity=dict(validation_bank_sha256=bank_sha256, validation_seed=seed,
                                            **({'dataset_sha256': dataset_sha256} if dataset_sha256 is not None else {})),
                        platform=platform, preflight=True)
    evidence = None
    if engineering_branch_root is not None and record['env'] == 'antmaze-giant-stitch-v0':
        def evidence():
            return _engineering_branches(Path(engineering_branch_root), record, observed_sha, bank_sha256)

    audit = _validation_audit(output, questions, data, radii, limits, branch_evidence=evidence)
    return dict(**summary, validation_audit=audit)
