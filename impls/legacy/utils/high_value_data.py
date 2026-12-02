"""Host-side alignment of one-step high-critic queries with actor sampling."""
import numpy as np


def attach_high_value_fields(batch, observations, config, *, high_indices=None,
                             high_goal_indices=None, valids=None):
    """Keep the low/value batch intact; derive real transitions after replacement.

    No random draw or resampling occurs here. Self-goal anchors are evaluated
    deterministically inside the critic loss using these same full goals.
    """
    if not config.get('high_value_enabled', False):
        return batch
    observations = np.asarray(observations)
    if observations.ndim != 2:
        raise ValueError('High value requires flat full-state observations.')
    if (high_indices is None) != (high_goal_indices is None):
        raise ValueError('Supply both selected high start and goal indices.')
    if high_indices is None:
        if 'high_only_observations' in batch:
            raise ValueError('A separate high payload requires its real selected indices.')
        high_indices = batch['indices']
        high_goal_indices = batch['high_actor_goal_idxs']
    starts = np.asarray(high_indices)
    goals = np.asarray(high_goal_indices)
    if starts.ndim != 1 or goals.shape != starts.shape or starts.shape != np.asarray(batch['indices']).shape:
        raise ValueError('Selected indices must match the original batch length.')
    if not np.issubdtype(starts.dtype, np.integer) or not np.issubdtype(goals.dtype, np.integer):
        raise ValueError('High start/goal indices must be integers.')
    if np.any(starts < 0) or np.any(starts + 1 >= len(observations)) or np.any(goals < 0) or np.any(goals >= len(observations)):
        raise ValueError('High transition or goal lies outside the dataset.')
    if valids is not None and np.any(np.asarray(valids)[starts] <= 0):
        raise ValueError('High query cannot start at a raw terminal observation.')
    actor_obs = np.asarray(batch.get('high_only_observations', batch['observations']))
    actor_goals = np.asarray(batch.get('high_only_goals', batch['high_actor_goals']))
    if not np.array_equal(actor_obs, observations[starts]) or not np.array_equal(actor_goals, observations[goals]):
        raise ValueError('High critic indices do not reconstruct the actor full-state query.')
    source = config.get('high_value_actor_source', 'low')
    if source not in ('low', 'high'):
        raise ValueError('high_value_actor_source must be low or high.')
    success = (starts == goals).astype(np.float32)
    result = dict(batch)
    result.update(
        high_value_observations=actor_obs,
        high_value_next_observations=observations[starts + 1],
        high_value_goals=actor_goals,
        high_value_rewards=success - (1.0 if config['gc_negative'] else 0.0),
        high_value_masks=1.0 - success,
        high_value_actor_gate=np.asarray(source == 'high', dtype=np.float32),
    )
    return result
