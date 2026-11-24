"""Ported from https://github.com/WJ2003B/mqe-release, commit 04c2697405233e4313fab43e05bd4d95f1b3e111.

Upstream file: impls/utils/datasets.py. See tests/reference/mqe_manifest.json for source hashes.
"""

import dataclasses

import numpy as np

from utils.datasets import GCDataset


@dataclasses.dataclass
class MQEGCDataset(GCDataset):
    """Official MQE goals/offsets with independent, checkpointable RNG state.

    The upstream sampler's trajectory-mixture denominator includes +1e-6.
    Consequently even p_trajgoal=1 may rarely select a random dataset index;
    return_offset still describes the same-trajectory candidate in that branch.
    The port preserves that published behavior, including possible cross-episode
    goals and mismatched offsets, instead of silently changing the algorithm.
    State-based navigation uses p_aug=0 and no frame stacking.
    """

    def sample(self, batch_size: int, idxs=None, evaluation=False, rng=None):
        """Sample a batch of transitions with goals.

        This method samples a batch of transitions with goals (value_goals and actor_goals) from the dataset. They are
        stored in the keys 'value_goals' and 'actor_goals', respectively. It also computes the 'rewards' and 'masks'
        based on the indices of the goals.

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
        try:
            lambda_ = self.config['lambda_']
        except:
            lambda_ = 0.0
        # print(lambda_)
        try: 
            intermediate_value_geom_sample = self.config['intermediate_value_geom_sample']
        except:
            intermediate_value_geom_sample = True # defaults to true

        value_goal_idxs_preprocessed, value_goal_offsets_preprocessed = self.sample_goals(
            idxs,
            self.config['value_p_curgoal'],
            self.config['value_p_trajgoal'],
            self.config['value_p_randomgoal'],
            self.config['value_geom_sample'],
            discount=None,
            return_offset=True,
            rng=rng,
        )

        intermediate_value_goal_idxs_preprocessed, goal_idxs_offset = self.sample_goals(
            idxs,
            self.config['value_p_curgoal'],
            self.config['value_p_trajgoal'],
            self.config['value_p_randomgoal'],
            intermediate_value_geom_sample,
            discount=lambda_,
            return_offset=True,
            rng=rng,
        )

        value_goal_idxs = value_goal_idxs_preprocessed
        intermediate_value_goal_idxs = np.where(intermediate_value_goal_idxs_preprocessed < value_goal_idxs_preprocessed, intermediate_value_goal_idxs_preprocessed, value_goal_idxs_preprocessed)

        goal_idxs_offset = np.where(value_goal_offsets_preprocessed < goal_idxs_offset, value_goal_offsets_preprocessed, goal_idxs_offset)
        
        actor_goal_idxs = self.sample_goals(
            idxs,
            self.config['actor_p_curgoal'],
            self.config['actor_p_trajgoal'],
            self.config['actor_p_randomgoal'],
            self.config['actor_geom_sample'],
            rng=rng,
        )

        batch['value_goals'] = self.get_observations(value_goal_idxs)
        batch['intermediate_value_goals'] = self.get_observations(intermediate_value_goal_idxs)
        batch['intermediate_value_goals_offsets'] = goal_idxs_offset
        batch['value_goals_offsets'] = value_goal_offsets_preprocessed
        batch['actor_goals'] = self.get_observations(actor_goal_idxs)
        successes = (idxs == value_goal_idxs).astype(float)
        batch['masks'] = 1.0 - successes
        batch['rewards'] = successes - (1.0 if self.config['gc_negative'] else 0.0)

        if self.config['p_aug'] is not None and not evaluation:
            if rng.random() < self.config['p_aug']:
                self.augment(batch, ['observations', 'next_observations', 'value_goals', 'actor_goals'], rng)

        return batch

    def sample_goals(self, idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample, discount=None, return_offset=False, value_offsets=None, rng=None):
        rng = self.rng if rng is None else rng
        if discount is None:
            discount = self.config['discount']
        # hack: we define batch["intermediate value goals"] to be sampled with self.config['discount'] - (1 - self.config['discount'])
        # only p_trajgoal==1 is supported
        batch_size = len(idxs)

        # Random goals.
        random_goal_idxs = self.dataset.get_random_idxs(batch_size, rng=rng)

        # Goals from the same trajectory (excluding the current state, unless it is the final state).
        final_state_idxs = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        if return_offset:
            if geom_sample:
                if value_offsets is not None:
                    offsets = rng.binomial(n=value_offsets, p=0.2)
                else:
                    offsets = rng.geometric(p=1 - discount, size=batch_size)  # in [1, inf)
                middle_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
                offsets = np.minimum(offsets, final_state_idxs - idxs)
            else:
                distances = rng.random(batch_size)  # in [0, 1)
                middle_goal_idxs = np.round(
                    (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
                    ).astype(int)

                offsets = middle_goal_idxs - idxs
        elif geom_sample:
            offsets = rng.geometric(p=1 - discount, size=batch_size)  # in [1, inf)
            middle_goal_idxs = np.minimum(idxs + offsets, final_state_idxs)
        else:
            distances = rng.random(batch_size)  # in [0, 1)
            middle_goal_idxs = np.round(
                (np.minimum(idxs + 1, final_state_idxs) * distances + final_state_idxs * (1 - distances))
            ).astype(int)

        goal_idxs = np.where(
            rng.random(batch_size) < p_trajgoal / (1.0 - p_curgoal + 1e-6), middle_goal_idxs, random_goal_idxs
        )

        # Goals at the current state.
        cur_goal_mask = rng.random(batch_size) < p_curgoal
        goal_idxs = np.where(cur_goal_mask, idxs, goal_idxs)

        if return_offset:
            offsets = np.where(cur_goal_mask, 0, offsets)
            return goal_idxs, offsets
        else:
            return goal_idxs

