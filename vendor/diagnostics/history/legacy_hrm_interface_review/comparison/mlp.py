"""Parameter-matched MLP proposal control with the original BC interface."""

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from round1.models import NormalizedEncoder
from utils.flax_utils import TrainState
from utils.networks import MLP


class MLPProposal(nn.Module):
    """Replace HRM reasoning with two feedforward layers; retain encoders/head.

    With the original hidden=(512, 512, 512) and width=128, this model has
    1,938,589 trainable parameters versus HRM's 1,941,533 (0.152% fewer).
    This matches model capacity and training examples, not computation: HRM
    repeatedly evaluates shared blocks while this core runs only once.
    """

    hidden: tuple = (512, 512, 512)
    width: int = 128
    core_width: int = 256

    @nn.compact
    def __call__(self, s, g):
        state = NormalizedEncoder(self.hidden, self.width, name='state_encoder')(s)
        goal = NormalizedEncoder(self.hidden, self.width, name='goal_encoder')(
            jnp.concatenate([s, g], axis=-1)
        )
        joined = jnp.concatenate([state, goal], axis=-1)
        out = MLP((self.core_width, self.width), activate_final=True, name='core')(joined)
        hidden = MLP(self.hidden, activate_final=True, name='head_mlp')(out)
        return nn.Dense(
            29,
            kernel_init=nn.initializers.variance_scaling(.01, 'fan_avg', 'uniform'),
            name='head',
        )(hidden)


def create_mlp(config, seed=0):
    """Create an independent proposal TrainState with the original proposal key.

    ``round1.learning.update_proposal`` and ``proposal_mean`` work unchanged.
    Matching names and PRNG key preserve the initial encoder/head parameters;
    neither these parameters nor optimizer state are shared during training.
    """
    model = MLPProposal(
        hidden=tuple(config.get('hidden_dims', (512, 512, 512))),
        width=config['feature_dim'],
        core_width=config.get('mlp_core_width', 256),
    )
    s = jnp.zeros((2, 29))
    variables = model.init(jax.random.fold_in(jax.random.PRNGKey(seed), 1), s, s)
    return TrainState.create(
        model,
        flax.core.unfreeze(variables['params']),
        tx=optax.adam(config.get('learning_rate', 3e-4)),
        model_state={key: value for key, value in variables.items() if key != 'params'},
    )
