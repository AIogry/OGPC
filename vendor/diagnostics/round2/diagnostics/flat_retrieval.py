"""Training-transition retrieval controls for frozen PointMaze GCIVL.

The candidate successor is an observed successor of a *nearby training state*,
not a prediction or a transition from the current evaluation state.  XY-only
retrieval can ignore velocity and can retrieve states on opposite sides of an
obstacle.  These controls therefore test a data-supported action decoder, not a
certified reachability model.  No validation data, map, or simulator is queried.
"""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .common import sha256


class _DistanceSummary:
    """Exact streaming moments and fixed-bin counts; no retained query history."""

    def __init__(self):
        self.edges = np.asarray([0., .01, .025, .05, .1, .2, .5, 1., 2., 5., np.inf])
        self.count = 0
        self.total = 0.
        self.squared_total = 0.
        self.minimum = np.inf
        self.maximum = -np.inf
        self.histogram = np.zeros(len(self.edges) - 1, np.int64)

    def add(self, values):
        values = np.asarray(values, np.float64).reshape(-1)
        if not values.size:
            return
        if not np.isfinite(values).all() or np.any(values < 0):
            raise FloatingPointError('Invalid retrieval distance.')
        self.count += int(values.size)
        self.total += float(values.sum())
        self.squared_total += float(np.square(values).sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))
        self.histogram += np.histogram(values, bins=self.edges)[0]

    def result(self):
        result = {
            'count': self.count,
            'histogram_edges': [float(x) for x in self.edges[:-1]] + [None],
            'histogram_counts': self.histogram.tolist(),
            'histogram_note': 'Left-closed bins; the final null edge means positive infinity.',
        }
        if self.count:
            mean = self.total / self.count
            result.update(mean=mean, minimum=self.minimum, maximum=self.maximum,
                          standard_deviation=float(np.sqrt(max(
                              0., self.squared_total / self.count - mean * mean))))
        return result


class Retrieval:
    """Replace the actor with a choice among 32 nearby training actions.

    ``metadata`` is a JSON-serializable property and contains cumulative query
    diagnostics.  The calling batched rollout may include inactive padding;
    this class cannot distinguish it and records that limitation explicitly.
    """

    KINDS = ('retrieval_adv', 'retrieval_random', 'retrieval_mean')
    CANDIDATES = 32

    def __init__(self, policy, kind):
        if kind not in self.KINDS:
            raise ValueError(f'Unsupported retrieval control: {kind}')
        if policy.method != 'gcivl' or not policy.record['env'].startswith('pointmaze'):
            raise ValueError('Training-transition retrieval is PointMaze GCIVL only.')
        if policy.jax.default_backend() != 'cpu':
            raise ValueError('This retrieval experiment requires CPU inference.')
        self.policy, self.kind = policy, kind
        self.path = Path(policy.flags['dataset_dir']) / (policy.record['env'] + '.npz')
        if self.path.name.endswith('-val.npz'):
            raise ValueError('Validation transitions must never enter the retrieval index.')
        with np.load(self.path, allow_pickle=False) as source:
            self.observations = np.asarray(source['observations'], np.float32)
            self.recorded_actions = np.asarray(source['actions'], np.float32)
            terminals = np.asarray(source['terminals'], bool)
        if (self.observations.ndim != 2 or self.recorded_actions.ndim != 2
                or self.recorded_actions.shape[1] != 2
                or len(self.observations) != len(self.recorded_actions)
                or terminals.shape != (len(self.observations),)):
            raise ValueError('Unexpected raw PointMaze training dataset layout.')
        # Raw OGBench stores each actual successor at the following array index.
        # Terminal rows mark trajectory endpoints and are never candidates.
        if not len(terminals) or not terminals[-1]:
            raise ValueError('Training dataset has an incomplete final trajectory.')
        self.original_indices = np.flatnonzero(~terminals)
        if len(self.original_indices) < self.CANDIDATES:
            raise ValueError('Not enough nonterminal observed training transitions.')
        if (not np.isfinite(self.observations).all()
                or not np.isfinite(self.recorded_actions[self.original_indices]).all()):
            raise FloatingPointError('Nonfinite observed training transition.')
        if np.any(np.abs(self.recorded_actions[self.original_indices]) > 1. + 1e-6):
            raise ValueError('Recorded actions exceed the normalized environment action bounds.')
        self.tree = cKDTree(self.observations[self.original_indices, :2])
        self.training_data_sha256 = sha256(self.path)
        self.query_count = 0
        self.calls = 0
        self.clip_components = 0
        self.tie_queries = 0
        self.candidate_seen = np.zeros(len(self.observations), bool)
        self.selected_seen = np.zeros(len(self.observations), bool)
        self.index_examples = []
        self.selected_index_examples = []
        self.distances = {name: _DistanceSummary() for name in (
            'all_candidate_xy', 'nearest_candidate_xy', 'farthest_candidate_xy',
            'selected_candidate_xy', 'all_candidate_non_xy_observation_l2',
            'selected_candidate_non_xy_observation_l2')}
        self.advantage_count = 0
        self.advantage_sum = 0.
        self.advantage_minimum = np.inf
        self.advantage_maximum = -np.inf
        self.selected_advantage_sum = 0.
        jax = policy.jax

        def advantages(agent, states, next_states, goals):
            def one(state, next_state, goal):
                value = agent.network.select('value')(state, goal).mean()
                next_value = agent.network.select('value')(next_state, goal).mean()
                return next_value - value
            return jax.vmap(one)(states, next_states, goals)

        # The complete frozen agent remains a dynamic PyTree argument.
        self._advantages = jax.jit(advantages)
        self._random_choices = jax.jit(jax.vmap(lambda key: jax.random.randint(
            jax.random.fold_in(key, 173328), (), 0, self.CANDIDATES)))

    def reset(self, jobs):
        """No temporally persistent retrieval state; cumulative diagnostics remain."""

    def actions(self, states, goals, keys, targets=None):
        if targets is not None:
            raise ValueError('Retrieval controls do not accept route-scaffold targets.')
        states = np.asarray(states, np.float32)
        goals = np.asarray(goals, np.float32)
        keys = np.asarray(keys, np.uint32)
        if (states.ndim != 2 or goals.shape != states.shape
                or states.shape[1] != self.observations.shape[1]
                or keys.shape != (len(states), 2) or len(states) == 0):
            raise ValueError('Unexpected batched state, goal, or key layout.')
        if not np.isfinite(states).all() or not np.isfinite(goals).all():
            raise FloatingPointError('Nonfinite retrieval query.')
        distances, tree_indices = self.tree.query(
            states[:, :2], k=self.CANDIDATES, workers=1)
        indices = self.original_indices[tree_indices]
        candidate_states = self.observations[indices]
        candidate_next_states = self.observations[indices + 1]
        candidate_actions = self.recorded_actions[indices]
        non_xy_distance = np.linalg.norm(candidate_states[:, :, 2:] - states[:, None, 2:], axis=-1)
        self.candidate_seen[indices] = True
        self.distances['all_candidate_xy'].add(distances)
        self.distances['nearest_candidate_xy'].add(distances[:, 0])
        self.distances['farthest_candidate_xy'].add(distances[:, -1])
        self.distances['all_candidate_non_xy_observation_l2'].add(non_xy_distance)
        remaining = max(0, 4 - len(self.index_examples))
        self.index_examples.extend(indices[:remaining].tolist())

        if self.kind == 'retrieval_mean':
            result = candidate_actions.mean(axis=1)
        else:
            if self.kind == 'retrieval_random':
                selected = np.asarray(self._random_choices(keys), np.int64)
            else:
                flat_goals = np.broadcast_to(goals[:, None, :], candidate_states.shape).reshape(
                    -1, goals.shape[-1])
                scores = np.asarray(self._advantages(
                    self.policy.agent,
                    candidate_states.reshape(-1, states.shape[-1]),
                    candidate_next_states.reshape(-1, states.shape[-1]),
                    flat_goals)).reshape(len(states), self.CANDIDATES)
                if not np.isfinite(scores).all():
                    raise FloatingPointError('Nonfinite GCIVL retrieval advantages.')
                selected = np.argmax(scores, axis=1)
                best = scores[np.arange(len(states)), selected]
                self.tie_queries += int(np.sum(np.sum(scores == best[:, None], axis=1) > 1))
                self.advantage_count += int(scores.size)
                self.advantage_sum += float(scores.astype(np.float64).sum())
                self.advantage_minimum = min(self.advantage_minimum, float(scores.min()))
                self.advantage_maximum = max(self.advantage_maximum, float(scores.max()))
                self.selected_advantage_sum += float(best.astype(np.float64).sum())
            rows = np.arange(len(states))
            result = candidate_actions[rows, selected]
            selected_indices = indices[rows, selected]
            self.selected_seen[selected_indices] = True
            remaining = max(0, 64 - len(self.selected_index_examples))
            self.selected_index_examples.extend(selected_indices[:remaining].tolist())
            self.distances['selected_candidate_xy'].add(distances[rows, selected])
            self.distances['selected_candidate_non_xy_observation_l2'].add(non_xy_distance[rows, selected])

        self.query_count += len(states)
        self.calls += 1
        self.clip_components += int(np.sum(np.abs(result) > 1.))
        return np.clip(result, -1., 1.).astype(np.float32)

    @property
    def metadata(self):
        candidate_ids = np.flatnonzero(self.candidate_seen)
        selected_ids = np.flatnonzero(self.selected_seen)
        result = {
            'decoder': self.kind,
            'training_data_path': str(self.path),
            'training_data_sha256': self.training_data_sha256,
            'training_rows': len(self.observations),
            'training_nonterminal_transitions': len(self.original_indices),
            'candidate_count': self.CANDIDATES,
            'retrieval_metric': 'Euclidean observation[:2] (XY), scipy cKDTree exact query, workers=1',
            'candidate_provenance': 'Only nonterminal rows of the training npz; successor is observations[index+1].',
            'ranking': 'Online twin-mean V(recorded_next_state, goal) minus V(recorded_state, goal). No reward or discount inserted.',
            'random_control': 'Uniform over the same 32 nearest transition entries; duplicate actions remain separate entries.',
            'mean_control': 'Arithmetic mean of the same 32 recorded actions; this mean need not be a recorded action.',
            'native_action_in_candidates': False,
            'queries_including_possible_inactive_batch_padding': self.query_count,
            'action_calls': self.calls,
            'action_components_clipped': self.clip_components,
            'candidate_original_index_summary': {
                'unique_count': int(len(candidate_ids)),
                'minimum': int(candidate_ids[0]) if len(candidate_ids) else None,
                'maximum': int(candidate_ids[-1]) if len(candidate_ids) else None,
                'first_four_neighbor_index_lists': self.index_examples,
            },
            'selected_original_index_summary': {
                'unique_count': int(len(selected_ids)),
                'minimum': int(selected_ids[0]) if len(selected_ids) else None,
                'maximum': int(selected_ids[-1]) if len(selected_ids) else None,
                'first_64_indices': self.selected_index_examples,
                'note': 'Not applicable to retrieval_mean, which uses all candidate actions.',
            },
            'distances': {name: summary.result() for name, summary in self.distances.items()},
            'scope': [
                'Pure retrieval replacement of the policy action; no native-action candidate or native fallback.',
                'No validation transitions, environment map, simulated future transitions, or optimizer updates.',
                'Observed neighbor transitions are approximate proxies, not current-state action outcomes.',
                'XY retrieval ignores velocity and may cross obstacles; distance and non-XY mismatch are reported.',
                'Value-ranked, random, and mean controls share the candidate construction at a given query state.',
                'Candidate support, action magnitude, state mismatch, and sparse-data coverage can affect outcomes.',
                'Advantage ties select the first neighbor returned by cKDTree; nearest-neighbor ties can have arbitrary order.',
                'Cumulative diagnostics can include inactive batch padding; physical rollout metrics must use executed trajectories.',
            ],
        }
        if self.advantage_count:
            result['advantage_statistics'] = {
                'count': self.advantage_count,
                'mean': self.advantage_sum / self.advantage_count,
                'minimum': self.advantage_minimum,
                'maximum': self.advantage_maximum,
                'selected_mean': self.selected_advantage_sum / self.query_count,
                'exact_argmax_tie_fraction': self.tie_queries / self.query_count,
            }
        return result
