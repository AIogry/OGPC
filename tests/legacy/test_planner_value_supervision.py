"""Unit-weight parity protects the matched planner control interpretation."""
import unittest
import numpy as np


class PlannerWeightContracts(unittest.TestCase):
    def test_unit_weights_reproduce_original_mse_and_cross_entropy_gradients(self):
        import jax
        import jax.numpy as jnp
        import optax
        from impls.legacy.networks.baseline_planner import model_class,planner_loss
        x=jnp.asarray(np.random.default_rng(4).normal(size=(16,6)),dtype=jnp.float32)
        for classification in (False,True):
            model=model_class()((32,32),19 if classification else 2)
            params=model.init(jax.random.PRNGKey(3),jnp.zeros((1,6)))['params']
            y=jnp.arange(16,dtype=jnp.int32) if classification else x[:,:2]
            def original(p):
                out=model.apply({'params':p},x)
                return optax.softmax_cross_entropy_with_integer_labels(out,y).mean() if classification else jnp.mean((out-y)**2)
            a,ga=jax.value_and_grad(original)(params)
            b,gb=jax.value_and_grad(lambda p:planner_loss(model,p,x,y,classification,jnp.ones(16)))(params)
            np.testing.assert_array_equal(a,b)
            for u,v in zip(jax.tree_util.tree_leaves(ga),jax.tree_util.tree_leaves(gb)):
                np.testing.assert_array_equal(u,v)


if __name__=='__main__':unittest.main()
