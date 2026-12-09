"""Two directed SimpleIQE heads for learned state distances."""
from flax import linen as nn
import jax
import jax.numpy as jnp


class SimpleIQEHead(nn.Module):
    width: int

    @nn.compact
    def __call__(self, observations):
        kernel = nn.initializers.variance_scaling(0.1, 'fan_in', 'truncated_normal')
        x = observations
        for _ in range(3):
            x = nn.gelu(nn.LayerNorm()(nn.Dense(self.width, kernel_init=kernel)(x)))
        embeddings = nn.Dense(self.width, kernel_init=kernel)(x)
        logit = self.param('max_mean_logit', nn.initializers.zeros, ())
        return embeddings, jax.nn.sigmoid(logit)


class SimpleIQE(nn.Module):
    width: int

    @nn.compact
    def __call__(self, observations):
        a, alpha_a = SimpleIQEHead(self.width)(observations)
        b, alpha_b = SimpleIQEHead(self.width)(observations)
        return jnp.stack((a, b), axis=-2), jnp.stack((alpha_a, alpha_b))


def directed(source, target, alpha):
    positive = jax.nn.relu(source - target)
    return alpha * positive.max(axis=-1) + (1 - alpha) * positive.mean(axis=-1)
