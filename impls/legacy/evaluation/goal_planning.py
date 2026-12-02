"""Frozen-model inference and full-state closed-loop evaluation.

No learning, candidate retries, refills, or implicit final-goal fallbacks occur
here.  Timeouts replan from the *actual* state.  Returned traces are packed in
arrays, rather than one file per rollout.  Checkpoints are trusted local pickle
artifacts and their digest and frozen training source are verified before use.
"""
import hashlib
import json
from pathlib import Path
import pickle
import time

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from impls.legacy.utils.goal_checkpoints import MODEL_KEYS, _training_file, _verify_source, _verify_tree
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.source_layout import verify_files
from impls.legacy.utils.goal_spec import GoalSpec, StateTransform, errors, reached
from impls.legacy.agents.goal_planning import candidate_outputs, create_models
from impls.legacy.networks.goal_planning import mrn


REJECTION_BITS = {
    'physical_invalid': 1, 'nonfinite': 2, 'already_reached': 4,
    'outside_envelope': 8, 'below_rho_min': 16,
}


class FrozenPolicy:
    """Padded fixed-batch JIT inference from one validated 100,000-step model."""

    def __init__(self, checkpoint, batch_size=32, current_root=None):
        self.checkpoint = Path(checkpoint).resolve()
        current_root = Path(current_root or Path(__file__).resolve().parents[3])
        sidecar = json.loads(self.checkpoint.with_suffix('.json').read_text())
        payload = self.checkpoint.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != sidecar.get('sha256'):
            raise ValueError('Evaluation checkpoint SHA256 mismatch.')
        saved = pickle.loads(payload)
        if saved.get('step') != 100000 or sidecar.get('step') != 100000:
            raise ValueError('This evaluation requires an exact 100,000-step checkpoint.')
        self.config = saved['config']
        if self.config.get('steps') != 100000:
            raise ValueError('Checkpoint target step differs from evaluation registration.')
        # New evaluation-only source files are allowed.  Every original training
        # file must still match both the frozen snapshot and current checkout.
        source = _verify_source(self.checkpoint.parent, self.checkpoint.parent / 'source')
        manifest = json.loads((self.checkpoint.parent / 'source_manifest.json').read_text())
        source.update(verify_files(current_root, {name: value for name, value in manifest['files'].items()
                                                 if _training_file(name)}))
        if set(saved.get('models', {})) != MODEL_KEYS:
            raise ValueError('Evaluation requires all three model states.')
        templates = create_models(self.config, self.config['seed'])
        self.states = {}
        for name, template in templates.items():
            state = flax.serialization.from_state_dict(template, saved['models'][name])
            _verify_tree(template, state, name)
            if int(state.step) != 100001:
                raise ValueError(f'Invalid evaluation model counter: {name}')
            for value in jax.tree_util.tree_leaves(flax.serialization.to_state_dict(state)):
                if not np.isfinite(np.asarray(value)).all():
                    raise ValueError(f'Nonfinite checkpoint state: {name}')
            self.states[name] = state
        self.transform = StateTransform.from_dict(self.config['normalization'])
        self.spec = GoalSpec(**self.config['goal_spec'])
        self.seed = int(self.config['seed'])
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError('Inference batch size must be positive.')
        self.provenance = {'checkpoint': str(self.checkpoint), 'sha256': digest,
                           'step': 100000, **source}
        self._action_fn = jax.jit(lambda s, u: self.states['low'](s, u, method='policy'))
        self._proposal_fns = {}
        self._value_fns = {}

    def _batches(self, *arrays):
        size = len(arrays[0])
        if any(len(x) != size for x in arrays):
            raise ValueError('Inference inputs have different batch lengths.')
        for start in range(0, size, self.batch_size):
            count = min(self.batch_size, size - start)
            padded = []
            for array in arrays:
                part = np.asarray(array)[start:start + count]
                if count < self.batch_size:
                    part = np.concatenate([part, np.repeat(part[-1:], self.batch_size-count, axis=0)])
                padded.append(part)
            yield count, padded

    def actions(self, s, u):
        s, u = self.transform.encode(s), self.transform.encode(u)
        result = [np.asarray(self._action_fn(*batch))[:n] for n, batch in self._batches(s, u)]
        return np.clip(np.concatenate(result), -1., 1.) if result else np.empty((0, 8), np.float32)

    def proposals(self, s, g, keys, temperature=.1, k=8):
        """Return physical candidates [N,K,29], legal [N,K], and diagnostics.

        Exactly K candidates are generated; K=1/4/8 use the same keyed prefix.
        Mean is candidate zero.  Temperature is in normalized state coordinates.
        """
        if k not in (1, 4, 8) or not np.isfinite(temperature) or temperature < 0:
            raise ValueError('Expected K in {1,4,8} and a finite nonnegative temperature.')
        if k not in self._proposal_fns:
            def generate(s, g, keys, temperature):
                means = self.states['proposal'](s, g)
                return jax.vmap(lambda mean, key: candidate_outputs(mean, key, k, temperature))(means, keys)
            self._proposal_fns[k] = jax.jit(generate)
        s, g = self.transform.encode(s), self.transform.encode(g)
        keys = np.asarray(keys, np.uint32)
        if keys.shape != (len(s), 2):
            raise ValueError('Proposal keys must have shape [N,2].')
        outputs = [np.asarray(self._proposal_fns[k](*batch, np.float32(temperature)))[:n]
                   for n, batch in self._batches(s, g, keys)]
        normalized = np.concatenate(outputs) if outputs else np.empty((0, k, 29), np.float32)
        raw, legal, qnorm = self.transform.decode(normalized)
        return raw, legal, {'quaternion_norm_before_projection': qnorm,
                            'normalized_outputs': normalized, 'generated_per_query': k}

    def values(self, s, u, g):
        """Twin-mean V_L(s,u), twin-mean d_H(u,g), and d_H(s,g)."""
        s, u, g = np.asarray(s), np.asarray(u), np.asarray(g)
        if u.ndim != 3 or u.shape[-1] != 29:
            raise ValueError('Candidates must have shape [N,K,29].')
        k = u.shape[1]
        if k not in self._value_fns:
            def evaluate(s, u, g):
                n = s.shape[0]
                flat_u = u.reshape(n*k, 29)
                repeated_s = jnp.repeat(s, k, axis=0)
                low = self.states['low'](repeated_s, flat_u, method='value').mean(0).reshape(n, k)
                critic = self.states['mqe']
                zs = critic(s, method='state')
                zu = critic(flat_u, method='state').reshape(2, n, k, -1)
                zg = critic(g, method='state')
                remaining = mrn(zu, zg[:, :, None], critic.model_def.components).mean(0)
                baseline = mrn(zs, zg, critic.model_def.components).mean(0)
                return low, remaining, baseline
            self._value_fns[k] = jax.jit(evaluate)
        encoded = [self.transform.encode(x) for x in (s, u, g)]
        chunks = [[], [], []]
        for n, batch in self._batches(*encoded):
            for output, value in zip(chunks, self._value_fns[k](*batch)):
                output.append(np.asarray(value)[:n])
        if not len(s):
            return np.empty((0, k)), np.empty((0, k)), np.empty(0)
        return tuple(np.concatenate(values) for values in chunks)


def candidate_admissibility(s, candidates, legal, low, remaining, baseline,
                            envelope, rho_min, spec=GoalSpec(), eta=2.,
                            success_mode='full', g2_form='power'):
    """Common domain and all three scorers, with overlapping reason bitmasks."""
    if not 0 < rho_min <= 1:
        raise ValueError('rho_min must be strictly positive and at most one.')
    envelope = np.asarray(envelope)
    if envelope.shape != (7,) or not np.isfinite(envelope).all() or np.any(envelope <= 0):
        raise ValueError('Expected seven finite, positive local envelope bounds.')
    e = errors(np.asarray(s)[:, None], candidates)
    rho_raw = 1. + .01 * np.asarray(low)
    rho = np.clip(rho_raw, 0., 1.)
    finite = (np.isfinite(candidates).all(-1) & np.isfinite(low) & np.isfinite(remaining)
              & np.isfinite(baseline)[:, None] & np.isfinite(e).all(-1))
    already = _hit(np.broadcast_to(np.asarray(s)[:, None], candidates.shape), candidates, spec, success_mode)
    outside = np.any(e > envelope, axis=-1)
    below = rho < rho_min
    reasons = ((~np.asarray(legal, bool)).astype(np.uint8) * REJECTION_BITS['physical_invalid']
               | (~finite).astype(np.uint8) * REJECTION_BITS['nonfinite']
               | already.astype(np.uint8) * REJECTION_BITS['already_reached']
               | outside.astype(np.uint8) * REJECTION_BITS['outside_envelope']
               | below.astype(np.uint8) * REJECTION_BITS['below_rho_min'])
    allowed = reasons == 0
    safe_rho = np.where(allowed, rho, 1.)
    progress = np.asarray(baseline)[:, None] - remaining
    if g2_form == 'power':
        q2 = rho**eta*progress
    elif g2_form == 'signed_power':
        # Monotone in both rho and signed progress on rho>0. This is a
        # structural repair, not a Bellman-optimality guarantee.
        q2 = np.where(progress >= 0, safe_rho**eta*progress, progress/safe_rho**eta)
    else:
        raise ValueError('Unknown G2 form.')
    raw_scores = np.stack([-remaining,
                           np.log(.995)/np.log(.99)*np.log(safe_rho) - remaining,
                           q2], axis=1)
    scores = np.where(allowed[:, None], raw_scores, -np.inf)
    return {'allowed': allowed, 'reason_bits': reasons, 'errors': e, 'rho': rho,
            'rho_raw': rho_raw, 'progress': progress, 'scores': scores}


def _hit(s, goal, spec, mode):
    if mode == 'full':
        return reached(s, goal, spec)
    if mode == 'xy':
        return (np.isfinite(s).all(axis=-1) & np.isfinite(goal).all(axis=-1)
                & (np.linalg.norm(np.asarray(s)[..., :2]-np.asarray(goal)[..., :2], axis=-1) <= spec.xy))
    raise ValueError('success_mode must be full or xy.')


def proposal_keys(seed, task_ids, decision_indices):
    """Task/decision keyed stream independent of condition, batch layout, or K."""
    base = jax.random.PRNGKey(int(seed) + 20261111)
    return np.asarray([jax.random.fold_in(jax.random.fold_in(base, int(task)), int(decision))
                       for task, decision in zip(task_ids, decision_indices)], np.uint32)


def make_env():
    import ogbench
    return ogbench.make_env_and_datasets('antmaze-giant-navigate-v0', env_only=True,
                                        terminate_at_goal=False, max_episode_steps=2000)


def restore_env(env, initial, reset_seed, goal=None):
    """Restore all 15 qpos and 14 qvel fields, and reset the TimeLimit wrapper."""
    initial = np.asarray(initial, np.float32)
    env.reset(seed=int(reset_seed))
    env.unwrapped.set_state(initial[:15].astype(float), initial[15:].astype(float))
    if goal is not None:
        env.unwrapped.set_goal(goal_xy=np.asarray(goal)[:2])
    observed = np.asarray(env.unwrapped.get_ob(), np.float32)
    np.testing.assert_allclose(observed, initial, rtol=0, atol=1e-6)
    return observed


def _pack_traces(observations, actions, decision_traces):
    result = {
        'observation_offsets': np.cumsum([0] + [len(x) for x in observations], dtype=np.int64),
        'action_offsets': np.cumsum([0] + [len(x) for x in actions], dtype=np.int64),
        'observations': np.concatenate(observations).astype(np.float32) if observations else np.empty((0, 29), np.float32),
        'actions': np.concatenate([np.asarray(x, np.float32).reshape(-1, 8) for x in actions]) if actions else np.empty((0, 8), np.float32),
    }
    shapes = {'candidates': (8, 29), 'errors': (8, 7), 'scores': (3, 8),
              'allowed': (8,), 'reason_bits': (8,), 'rho': (8,), 'rho_raw': (8,),
              'progress': (8,), 'low': (8,), 'remaining': (8,), 'qnorm': (8,)}
    for name, shape in shapes.items():
        dtype = bool if name == 'allowed' else np.uint8 if name == 'reason_bits' else np.float32
        result['decision_' + name] = (np.asarray([row[name] for row in decision_traces], dtype=dtype)
                                     if decision_traces else np.empty((0, *shape), dtype))
    result['decision_task_index'] = np.asarray([row['task_index'] for row in decision_traces], np.int32)
    result['decision_env_step'] = np.asarray([row['env_step'] for row in decision_traces], np.int32)
    result['decision_k'] = np.asarray([row['k'] for row in decision_traces], np.int8)
    return result


def rollout_batch(policy, tasks, condition, envelope, rho_min, temperature=.1,
                  local_budget=100, global_budget=2000, batch_size=32, env_factory=None,
                  progress_callback=None, success_mode='full', replan_interval=None):
    """Run complete tasks, returning JSON-compatible records and packed arrays.

    ``condition`` is {mode:'g_only'} or {mode:'planning', k:1|4|8,
    scorer:0|1|2, eta:2.}.  The three K=1 scorers are evaluated together at
    every decision and their equal argmax is asserted; callers may reuse this
    trajectory for all three K=1 conditions.  XY success is diagnostic only.
    Optional ``env_factory`` is a testing seam; production uses OGBench.
    """
    mode = condition['mode']
    if mode not in ('g_only', 'planning'):
        raise ValueError('Unknown evaluation mode.')
    k = int(condition.get('k', 1))
    scorer = int(condition.get('scorer', 0))
    if k not in (1, 4, 8) or scorer not in (0, 1, 2):
        raise ValueError('Invalid candidate count or scorer.')
    if min(local_budget, global_budget, batch_size) < 1 or global_budget > 2000:
        raise ValueError('Invalid controller budgets.')
    if success_mode not in ('full','xy'):
        raise ValueError('Unknown success mode.')
    if replan_interval is not None and (not isinstance(replan_interval,int) or replan_interval < 1):
        raise ValueError('Replan interval must be a positive integer.')
    spec = getattr(policy, 'spec', GoalSpec())
    env_factory = env_factory or make_env
    records, all_observations, all_actions, decision_traces = [], [], [], []
    started = time.monotonic()
    for offset in range(0, len(tasks), batch_size):
        chunk = tasks[offset:offset+batch_size]
        envs = []
        try:
            for _ in chunk:
                envs.append(env_factory())
            goals = np.asarray([task['goal'] for task in chunk], np.float32)
            states = np.asarray([restore_env(env, task['initial'], task['reset_seed'], goal=task['goal'])
                                 for env, task in zip(envs, chunk)], np.float32)
            commands = goals.copy()
            done = np.zeros(len(chunk), bool)
            need_plan = np.full(len(chunk), mode == 'planning', bool)
            steps = np.zeros(len(chunk), np.int32)
            local_steps = np.zeros(len(chunk), np.int32)
            decisions = np.zeros(len(chunk), np.int32)
            trajectories = [[state.copy()] for state in states]
            actions = [[] for _ in chunk]
            rows = []
            for i, task in enumerate(chunk):
                row = {key: value for key, value in task.items() if key not in ('initial', 'goal')}
                row.update(condition=dict(condition), seed=int(getattr(policy, 'seed', 0)),
                           band=task.get('band', task.get('distance_band')), success=False, reason=None, steps=0,
                           first_full_step=None, first_xy_step=None, decision_count=0,
                           generated_candidates=0, valid_candidates=0, subgoal_hits=0,
                           local_timeouts=0, proposal_calls=0, critic_calls=0,
                           low_action_calls=0, k1_identity_checked=0, decisions=[],
                           rejection_counts={name: 0 for name in REJECTION_BITS},
                           all_negative_progress_decisions=0, rho_clipped_candidates=0,
                           success_mode=success_mode,replan_interval=replan_interval,scheduled_replans=0,
                           trace_index=offset+i)
                if errors(states[i], goals[i])[0] <= spec.xy:
                    row['first_xy_step'] = 0
                if _hit(states[i], goals[i], spec, success_mode):
                    row.update(success=True, reason='full_state_success' if success_mode=='full' else 'xy_goal_success',
                               first_success_step=0,first_full_step=0 if reached(states[i],goals[i],spec) else None)
                    done[i] = True
                rows.append(row)
            while not done.all():
                planning = np.flatnonzero(~done & need_plan)
                if len(planning):
                    keys = proposal_keys(getattr(policy, 'seed', 0),
                                         [chunk[i]['task_id'] for i in planning], decisions[planning])
                    candidates, legal, metadata = policy.proposals(states[planning], goals[planning], keys,
                                                                   temperature=temperature, k=k)
                    low, remaining, baseline = policy.values(states[planning], candidates, goals[planning])
                    admissibility = candidate_admissibility(states[planning], candidates, legal, low,
                        remaining, baseline, envelope, rho_min, spec, float(condition.get('eta', 2.)),
                        success_mode,condition.get('g2_form','power'))
                    for position, i in enumerate(planning):
                        row = rows[i]
                        allowed = admissibility['allowed'][position]
                        q = admissibility['scores'][position]
                        choices = np.argmax(q, axis=-1)
                        if k == 1:
                            if not np.all(choices == choices[0]):
                                raise AssertionError('K=1 scorer choices differ.')
                            row['k1_identity_checked'] += 1
                        count = int(allowed.sum())
                        row['decision_count'] += 1
                        row['generated_candidates'] += k
                        row['valid_candidates'] += count
                        row['proposal_calls'] += 1
                        row['critic_calls'] += 1
                        row['rho_clipped_candidates'] += int(np.count_nonzero(
                            (admissibility['rho_raw'][position] < 0) | (admissibility['rho_raw'][position] > 1)))
                        for name, bit in REJECTION_BITS.items():
                            row['rejection_counts'][name] += int(np.count_nonzero(admissibility['reason_bits'][position] & bit))
                        negative = bool(count and np.all(admissibility['progress'][position][allowed] < 0))
                        row['all_negative_progress_decisions'] += int(negative)
                        decision = {'env_step': int(steps[i]), 'decision_index': int(decisions[i]),
                                    'trace_index': len(decision_traces), 'k': k, 'valid_count': count,
                                    'all_negative_progress': negative,
                                    'argmax_all_scorers': choices.tolist() if count else [None]*3,
                                    'selected': int(choices[scorer]) if count else None}
                        trace = {'task_index': offset+int(i), 'env_step': int(steps[i]), 'k': k}
                        values = dict(candidates=candidates[position], low=low[position],
                                      remaining=remaining[position], qnorm=metadata['quaternion_norm_before_projection'][position])
                        values.update({name: value[position] for name, value in admissibility.items()})
                        for name, value in values.items():
                            axis = 1 if name == 'scores' else 0
                            shape = list(value.shape); shape[axis] = 8
                            fill = False if value.dtype.kind == 'b' else 0 if name == 'reason_bits' else np.nan
                            padded = np.full(shape, fill, dtype=value.dtype)
                            selection = [slice(None)] * value.ndim; selection[axis] = slice(0, k)
                            padded[tuple(selection)] = value
                            trace[name] = padded
                        decision_traces.append(trace)
                        row['decisions'].append(decision)
                        decisions[i] += 1
                        if not count:
                            row['reason'] = 'no_valid_candidate'
                            done[i] = True
                            continue
                        chosen = int(choices[scorer])
                        commands[i] = candidates[position, chosen]
                        local_steps[i] = 0
                        decision.update(selected_rho=float(admissibility['rho'][position, chosen]),
                                        selected_progress=float(admissibility['progress'][position, chosen]),
                                        baseline=float(baseline[position]), local_steps=0,
                                        subgoal_hit=False, local_timeout=False,periodic_replan=False)
                        need_plan[i] = False
                active = np.flatnonzero(~done)
                if not len(active):
                    break
                action_batch = policy.actions(states[active], commands[active])
                if not np.isfinite(action_batch).all():
                    raise FloatingPointError('Nonfinite low-level action.')
                for position, i in enumerate(active):
                    action = np.clip(np.asarray(action_batch[position], np.float32), -1., 1.)
                    observed, _, terminated, truncated, _ = envs[i].step(action)
                    states[i] = np.asarray(observed, np.float32)
                    if not np.isfinite(states[i]).all():
                        raise FloatingPointError('Nonfinite simulator state.')
                    steps[i] += 1
                    local_steps[i] += 1
                    actions[i].append(action)
                    trajectories[i].append(states[i].copy())
                    row = rows[i]
                    row['low_action_calls'] += 1
                    if row['first_xy_step'] is None and errors(states[i], goals[i])[0] <= spec.xy:
                        row['first_xy_step'] = int(steps[i])
                    # Global success has priority, including the last budgeted step.
                    full_hit = bool(reached(states[i], goals[i], spec))
                    global_hit = bool(_hit(states[i], goals[i], spec, success_mode))
                    sub_hit = bool(_hit(states[i], commands[i], spec, success_mode)) if mode == 'planning' else False
                    if mode == 'planning':
                        decision = row['decisions'][-1]
                        decision['local_steps'] = int(local_steps[i])
                        decision['subgoal_hit'] = sub_hit
                        decision['subgoal_full_hit'] = bool(reached(states[i],commands[i],spec))
                        if sub_hit:
                            row['subgoal_hits'] += 1
                        if not global_hit and not sub_hit and local_steps[i] >= local_budget:
                            row['local_timeouts'] += 1
                            decision['local_timeout'] = True
                    if global_hit:
                        row.update(success=True, reason='full_state_success' if success_mode=='full' else 'xy_goal_success',
                                   first_success_step=int(steps[i]),first_full_step=int(steps[i]) if full_hit else None)
                        done[i] = True
                    elif steps[i] >= global_budget:
                        row['reason'] = 'global_budget_censored'
                        done[i] = True
                    elif terminated or truncated:
                        raise RuntimeError('Unexpected legacy environment termination before global budget.')
                    elif mode == 'planning':
                        if sub_hit:
                            need_plan[i] = True
                        elif local_steps[i] >= local_budget:
                            need_plan[i] = True
                        elif replan_interval is not None and local_steps[i] >= replan_interval:
                            need_plan[i] = True
                            row['scheduled_replans'] += 1
                            row['decisions'][-1]['periodic_replan'] = True
            for i, row in enumerate(rows):
                trajectory = np.asarray(trajectories[i], np.float32)
                xy = trajectory[:, :2]
                cells = np.floor((xy + 6.) / 4.).astype(np.int32)
                # Match the data pool's 1.6-radius core visits; raw cell-border
                # jitter is not a genuine backtracking event.
                raw_changed = np.r_[True, np.any(cells[1:] != cells[:-1], axis=1)]
                core = np.max(np.abs(xy-(-4.+4.*cells)), axis=1) <= 1.6
                core_cells = cells[core]
                changed = (np.r_[True, np.any(core_cells[1:] != core_cells[:-1], axis=1)]
                           if len(core_cells) else np.empty(0, bool))
                visits = core_cells[changed]
                visited = set(); revisits = 0
                for cell in visits:
                    key = tuple(map(int, cell))
                    revisits += int(key in visited)
                    visited.add(key)
                final_error = errors(states[i], goals[i])
                row.update(steps=int(steps[i]), restricted_time=int(steps[i]) if row['success'] else int(global_budget),
                           xy_success=row['first_xy_step'] is not None, final_errors=final_error.tolist(),
                           minimum_xy_error=float(np.linalg.norm(xy-goals[i, :2], axis=-1).min()),
                           path_length_xy=float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum()),
                           cell_transitions=max(0, len(visits)-1), cell_revisits=revisits,
                           raw_cell_transitions=int(raw_changed.sum())-1,
                           unique_cells=len(visited), final_state=states[i].tolist(),
                           global_budget=int(global_budget), local_budget=int(local_budget),
                           g_only_local_gate_applied=False if mode == 'g_only' else None)
                row.update(restricted_steps=row['restricted_time'], path_length=row['path_length_xy'],
                           crossings=row['cell_transitions'], revisits=row['cell_revisits'],
                           subgoal_successes=row['subgoal_hits'],
                           planning_failures=int(row['reason'] == 'no_valid_candidate'),
                           candidates_generated=row['generated_candidates'],
                           candidates_accepted=row['valid_candidates'])
                records.append(row)
                all_observations.append(trajectory)
                all_actions.append(actions[i])
        finally:
            for env in envs:
                env.close()
        if progress_callback is not None:
            progress_callback(len(records), len(tasks), rows)
    traces = _pack_traces(all_observations, all_actions, decision_traces)
    traces['wall_seconds'] = np.asarray(time.monotonic()-started)
    return records, traces
