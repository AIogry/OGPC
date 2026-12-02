"""Ported from https://github.com/WJ2003B/mqe-release, commit 04c2697405233e4313fab43e05bd4d95f1b3e111.

Upstream file: impls/utils/networks.py. See tests/reference/mqe_manifest.json for source hashes.
"""

from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp

from impls.networks.baseline import MLP, ensemblize


class StateRepresentation(nn.Module):
    """State representation module.
    Attributes:
        hidden_dims: Hidden layer dimensions.
        latent_dim: Latent dimension.
        layer_norm: Whether to apply layer normalization.
        ensemble: Whether to ensemble the value function.
        value_exp: Whether to exponentiate the value. Useful for contrastive learning.
        state_encoder: Optional state encoder.
    """

    hidden_dims: Sequence[int]
    latent_dim: int
    layer_norm: bool = True
    ensemble: bool = True
    value_exp: bool = False
    state_encoder: nn.Module = None

    def setup(self) -> None:
        mlp_module = MLP
        if self.ensemble:
            mlp_module = ensemblize(mlp_module, 2)
        self.phi = mlp_module((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=self.layer_norm)

    def __call__(self, observations, actions=None, info=False):
        """Return the value/critic function.

        Args:
            observations: Observations.
            goals: Goals.
            actions: Actions (optional).
        """
        if self.state_encoder is not None:
            observations = self.state_encoder(observations)

        if actions is None:
            phi_inputs = observations
        else:
            phi_inputs = jnp.concatenate([observations, actions], axis=-1)

        phi = self.phi(phi_inputs)

        return phi


class DiscreteStateActionRepresentation(StateRepresentation):
    """State representation module for discrete actions."""

    action_dim: int = None

    def __call__(self, observations, actions=None, info=False):
        if self.encoder is not None:
            observations = self.encoder(observations)

        if actions is not None:
            actions = jnp.eye(self.action_dim)[actions]

        return super().__call__(observations, actions, info)
