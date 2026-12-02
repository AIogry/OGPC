"""Ported from https://github.com/wlsdn9350/CoGHP, commit 8f362e9f86bf97fdbc9ce36d1b7b73b024e18b36.

Upstream file: impls/utils/datasets.py. See tests/reference for unmodified comparison sources.
"""

import dataclasses

import numpy as np

from impls.data.datasets import GCDataset


@dataclasses.dataclass
class MultiHGCDataset(GCDataset):
    """Official CoGHP sampler with an explicit independent RNG stream.

    The future-goal branch emits subgoals from far to near, clipped at the goal.
    The upstream random-goal branch instead emits near-to-far targets clipped at
    the randomly chosen dataset index, and can cross an episode boundary. This
    port deliberately preserves that behavior for reproducibility. The navigation
    baseline campaign uses actor_p_randomgoal=0, so that branch is inactive.
    """

    def sample_goals(self, idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample, rng=None):
        """Sample goals for the given indices."""
        rng = self.rng if rng is None else rng
        batch_size = len(idxs)

        # Random goals.
        random_goal_idxs = self.dataset.get_random_idxs(batch_size, rng=rng)

        # Goals from the same trajectory (excluding the current state, unless it is the final state).
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        if geom_sample:
            # Geometric sampling.
            offsets = rng.geometric(p=1 - self.config['discount'], size=batch_size)  # in [1, inf)
            traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            # Uniform sampling.
            distances = rng.random(batch_size)  # in [0, 1)
            traj_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
            ).astype(int)
        goal_idxs = np.where(
            rng.random(batch_size) < p_trajgoal / (1.0 - p_curgoal + 1e-6), traj_goal_idxs, random_goal_idxs
        )

        # Goals at the current state.
        goal_idxs = np.where(rng.random(batch_size) < p_curgoal, idxs, goal_idxs)

        return goal_idxs

    def sample(self, batch_size, idxs=None, evaluation=False, rng=None):
        """Sample a batch of transitions with goals.
        Args:
            batch_size: Batch size.
            idxs: Indices of the transitions to sample. If None, random indices are sampled.
            evaluation: Whether to sample for evaluation. If True, image augmentation is not applied.
        """
        rng = self.rng if rng is None else rng
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size, rng=rng)

        batch = self.dataset.sample(batch_size, idxs, rng=rng)
        if self.config['frame_stack'] is not None:
            batch['observations'] = self.get_observations(idxs)
            batch['next_observations'] = self.get_observations(idxs + 1)

        # Sample value goals.
        value_goal_idxs = self.sample_goals(
            idxs,
            self.config['value_p_curgoal'],
            self.config['value_p_trajgoal'],
            self.config['value_p_randomgoal'],
            self.config['value_geom_sample'],
            rng,
        )
        batch['value_goals'] = self.get_observations(value_goal_idxs)

        successes = (idxs == value_goal_idxs).astype(float)
        batch['masks'] = 1.0 - successes
        batch['rewards'] = successes - (1.0 if self.config['gc_negative'] else 0.0)

        # Set low-level actor goals.
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        low_goal_idxs = np.minimum(idxs + self.config['subgoal_steps'], final_state_idxs)
        batch['low_actor_goals'] = self.get_observations(low_goal_idxs)

        # Sample high-level actor goals and set prediction targets.
        # High-level future goals.
        if self.config['actor_geom_sample']:
            offsets = rng.geometric(p=1 - self.config['discount'], size=batch_size)
            high_traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            distances = rng.random(batch_size)
            high_traj_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances
                + final_state_idxs * (1 - distances))
            ).astype(int)

        high_traj_target_idxs = np.minimum(
            idxs[:, None] + (np.arange(self.config['num_subgoals'], 0, -1)*self.config['subgoal_steps']),
            high_traj_goal_idxs[:, None]
        )

        # Process random goals (generate a single goal before computing the target)
        high_random_goal_idxs = self.dataset.get_random_idxs(batch_size, rng=rng)
        high_random_target_idxs = np.minimum(
            idxs[:, None] + (np.arange(1, self.config['num_subgoals'] + 1) * self.config['subgoal_steps']),
            high_random_goal_idxs[:, None]
        )

        pick_random = rng.random(batch_size) < self.config['actor_p_randomgoal']
        high_goal_idxs = np.where(pick_random, high_random_goal_idxs, high_traj_goal_idxs)
        high_target_idxs = np.where(pick_random[:, None],
                                    high_random_target_idxs,
                                    high_traj_target_idxs)

        batch['high_actor_goals'] = self.get_observations(high_goal_idxs)  # (B, feature)
        batch['high_actor_targets'] = self.get_observations(high_target_idxs)  # (B, num_subgoals, feature)

        if self.config['p_aug'] is not None and not evaluation:
            if rng.random() < self.config['p_aug']:
                self.augment(
                    batch,
                    [
                        'observations',
                        'next_observations',
                        'value_goals',
                        'low_actor_goals',
                        'high_actor_goals',
                        'high_actor_targets',
                    ],
                    rng,
                )

        return batch
