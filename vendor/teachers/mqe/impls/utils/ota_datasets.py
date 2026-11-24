"""Ported from https://github.com/ota-v/ota-v, commit 38bc596c7bff21e4d2dbf05f2f197f03622ab544.

Upstream file: utils/datasets.py. See tests/reference for unmodified comparison sources.
"""

import dataclasses

import numpy as np

from utils.datasets import GCDataset


@dataclasses.dataclass
class OTAHGCDataset(GCDataset):
    """Dataset class for hierarchical goal-conditioned RL.

    This class extends GCDataset to support high-level actor goals and prediction targets. It reads the following
    additional key from the config:
    - subgoal_steps: Subgoal steps (i.e., the number of steps to reach the low-level goal).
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
        if p_curgoal == 1.0:
            goal_idxs = idxs
        else:
            goal_idxs = np.where(
                rng.random(batch_size) < p_trajgoal / (1.0 - p_curgoal), traj_goal_idxs, random_goal_idxs
            )

            # Goals at the current state.
            goal_idxs = np.where(rng.random(batch_size) < p_curgoal, idxs, goal_idxs)

        return goal_idxs

    def sample_high_goals(self, idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample, rng=None):
        """Sample high-level goals for the given indices."""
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

        # whether to sample from trajectory
        traj_masks = rng.random(batch_size) < p_trajgoal / (1.0 - p_curgoal + 1e-6)
        
        original_subgoal_idxs = np.minimum(idxs + self.config['abstraction_factor'], final_state_idxs) # timeout-based termination
        option_subgoal_idxs = np.minimum(idxs + self.config['abstraction_factor'], traj_goal_idxs) # reaching goal-based termination
        high_value_option_idxs = np.where(traj_masks, option_subgoal_idxs, original_subgoal_idxs) # s^\Omega

        # choose traj_goal_idxs with probability p_trajgoal, and random_goal_idxs with probability p_randomgoal
        goal_idxs = np.where(traj_masks, traj_goal_idxs, random_goal_idxs)
        cur_masks = rng.random(batch_size) < p_curgoal
        high_value_goal_idxs = np.where(cur_masks, high_value_option_idxs, goal_idxs)

        return high_value_goal_idxs, high_value_option_idxs


    def sample(self, batch_size, idxs=None, evaluation=False, rng=None):
        """Sample a batch of transitions with goals.

        This method samples a batch of transitions with goals from the dataset. The goals are stored in the keys
        'value_goals', 'low_actor_goals', 'high_actor_goals', and 'high_actor_targets'. It also computes the 'rewards'
        and 'masks' based on the indices of the goals.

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

        # Sample high-level goals for value function.
        if self.config['agent_name'] == 'ota':
            high_value_goal_idxs, high_value_option_idxs = self.sample_high_goals(
                idxs,
                self.config['value_p_curgoal'], 
                self.config['value_p_trajgoal'],
                self.config['value_p_randomgoal'],
                self.config['value_geom_sample'],
                rng,
            )
            batch['high_value_goals'] = self.get_observations(high_value_goal_idxs)
            batch['high_value_option_observations'] = self.get_observations(high_value_option_idxs)
            high_value_success = (high_value_option_idxs == high_value_goal_idxs).astype(float)
            batch['high_value_masks'] = 1.0 - high_value_success
            batch['high_value_rewards'] = high_value_success - (1.0 if self.config['gc_negative'] else 0.0)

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
            # Geometric sampling.
            offsets = rng.geometric(p=1 - self.config['discount'], size=batch_size)  # in [1, inf)
            high_traj_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            # Uniform sampling.
            distances = rng.random(batch_size)  # in [0, 1)
            high_traj_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
            ).astype(int)
        high_traj_target_idxs = np.minimum(idxs + self.config['subgoal_steps'], high_traj_goal_idxs)

        # High-level random goals.
        high_random_goal_idxs = self.dataset.get_random_idxs(batch_size, rng=rng)
        high_random_target_idxs = np.minimum(idxs + self.config['subgoal_steps'], final_state_idxs)

        # Pick between high-level future goals and random goals.
        pick_random = rng.random(batch_size) < self.config['actor_p_randomgoal']
        high_goal_idxs = np.where(pick_random, high_random_goal_idxs, high_traj_goal_idxs)
        high_target_idxs = np.where(pick_random, high_random_target_idxs, high_traj_target_idxs)

        batch['high_actor_goals'] = self.get_observations(high_goal_idxs)
        batch['high_actor_targets'] = self.get_observations(high_target_idxs)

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
