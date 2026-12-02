"""Independent critic heads, matching query semantics, and dynamic AWR arms.

Set HIGH_VALUE_FULL_GPU_TEST=1 to additionally check the production-size
H4/L2/M3 gradient on the selected GPU, with both gates in one compiled graph.
"""
import copy
import os
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "impls"))

import flax
import jax
import jax.numpy as jnp
import numpy as np

from impls.legacy.agents.navigation import NavigationAgent, get_config
from impls.legacy.utils.flax_utils import build_checkpoint_metadata, validate_checkpoint_metadata


def config(**overrides):
    result = get_config("joint_planner").to_dict()
    result.update(actor_hidden_dims=(16,), value_hidden_dims=(16,), enc_hidden_dims=(16,),
                  feature_dim=8, subgoal_steps=2, planner_h_cycles=2,
                  planner_l_cycles=1, num_subgoals=3)
    result.update(overrides)
    return result


def fixture(size=3, obs_dim=5, action_dim=2):
    rng = np.random.default_rng(51006)
    normal = lambda shape: jnp.asarray(rng.normal(size=shape), dtype=jnp.float32)
    batch = dict(
        observations=normal((size, obs_dim)), next_observations=normal((size, obs_dim)),
        actions=normal((size, action_dim)), value_goals=normal((size, obs_dim)),
        high_actor_goals=normal((size, obs_dim)), high_actor_targets=normal((size, 3, obs_dim)),
        rewards=-jnp.ones(size), masks=jnp.ones(size),
    )
    # A real selected query may differ from the original value/executor query.
    # Index construction is tested separately in the dataflow tests.
    batch.update(
        high_only_observations=batch["observations"][::-1] + 0.2,
        high_only_goals=batch["high_actor_goals"][::-1] - 0.3,
        high_only_targets=batch["high_actor_targets"][::-1] + 0.1,
    )
    batch.update(
        high_value_observations=batch["high_only_observations"],
        high_value_next_observations=normal((size, obs_dim)),
        high_value_goals=batch["high_only_goals"],
        high_value_rewards=-jnp.ones(size), high_value_masks=jnp.ones(size),
        high_value_actor_gate=jnp.asarray(0.0),
    )
    return batch


def tree_equal(test, left, right, exact=True):
    test.assertEqual(jax.tree_util.tree_structure(left), jax.tree_util.tree_structure(right))
    for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-6)


def norm(tree):
    return sum(float(jnp.sum(x ** 2)) for x in jax.tree_util.tree_leaves(tree)) ** 0.5


class HighValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = fixture()
        args = (37, cls.batch["observations"][:1], cls.batch["actions"][:1])
        cls.old = NavigationAgent.create(*args, config())
        cls.agent = NavigationAgent.create(*args, config(high_value_enabled=True))
        cls.key = jax.random.PRNGKey(106)

    def test_disabled_preserves_legacy_loss_gradients_and_rng(self):
        old_config = config()
        for name in ("high_value_enabled", "high_value_actor_source",
                     "high_value_anchor_fraction", "high_value_loss_coef"):
            old_config.pop(name)
        legacy = NavigationAgent.create(37, self.batch["observations"][:1],
                                        self.batch["actions"][:1], old_config)
        tree_equal(self, legacy.network.params, self.old.network.params)
        tree_equal(self, legacy.network.model_state, self.old.network.model_state)
        tree_equal(self, legacy.rng, self.old.rng)
        actual = self.old.total_loss(self.batch, self.old.network.params, self.key)
        expected = legacy.total_loss(self.batch, legacy.network.params, self.key)
        tree_equal(self, actual, expected)
        self.assertFalse(any(name.startswith("high_value/") for name in actual[1]))
        grad = lambda a: jax.grad(lambda p: a.total_loss(self.batch, p, self.key)[0])(a.network.params)
        tree_equal(self, grad(self.old), grad(legacy))

    def test_new_heads_preserve_all_old_parameters_constants_and_rng(self):
        old_subset = {name: self.agent.network.params[name] for name in self.old.network.params}
        tree_equal(self, old_subset, self.old.network.params)
        tree_equal(self, self.agent.network.model_state, self.old.network.model_state)
        tree_equal(self, self.agent.rng, self.old.rng)
        for source, target in (("value", "high_value"), ("target_value", "target_high_value")):
            tree_equal(self, self.agent.network.params["modules_" + source],
                       self.agent.network.params["modules_" + target])
            x, g = self.batch["observations"], self.batch["high_actor_goals"]
            tree_equal(self, self.agent.network.select(source)(x, g),
                       self.agent.network.select(target)(x, g))
        # Shared goal_rep occurs only once, outside every value-head subtree.
        self.assertEqual(set(self.agent.network.params) - set(self.old.network.params),
                         {"modules_high_value", "modules_target_high_value"})

    def test_real_td_reproduces_original_ivl_and_anchor_is_explicit(self):
        b = dict(self.batch, high_value_observations=self.batch["observations"],
                 high_value_next_observations=self.batch["next_observations"],
                 high_value_goals=self.batch["value_goals"],
                 high_value_rewards=self.batch["rewards"], high_value_masks=self.batch["masks"])
        loss, info = self.agent.high_value_loss(b, self.agent.network.params)
        original, _ = self.agent.value_loss(b, self.agent.network.params)
        np.testing.assert_array_equal(info["td_loss"], original)
        goals = b["high_value_goals"]
        target = self.agent.network.select("target_high_value")(goals, goals)
        current = self.agent.network.select("high_value")(goals, goals)
        advantage = -sum(target) / 2
        expected_anchor = sum(
            self.agent.expectile_loss(advantage, -v, self.agent.config["expectile"]).mean()
            for v in current
        )
        np.testing.assert_array_equal(info["anchor_loss"], expected_anchor)
        np.testing.assert_allclose(loss, .8 * original + .2 * expected_anchor, rtol=1e-6)
        for fraction in (0.0, 1.0):
            cfg = self.agent.config.copy({"high_value_anchor_fraction": fraction})
            actual, _ = self.agent.replace(config=cfg).high_value_loss(b, self.agent.network.params)
            np.testing.assert_array_equal(actual, original if fraction == 0 else expected_anchor)

    def test_positive_rewards_keep_original_self_goal_convention(self):
        agent = self.agent.replace(config=self.agent.config.copy(
            {"gc_negative": False, "high_value_anchor_fraction": 1.0}))
        goals = self.batch["high_value_goals"]
        v = agent.network.select("high_value")(goals, goals)
        vt = agent.network.select("target_high_value")(goals, goals)
        expected = sum(agent.expectile_loss(1 - sum(vt) / 2, 1 - head,
                                           agent.config["expectile"]).mean() for head in v)
        loss, _ = agent.high_value_loss(self.batch, agent.network.params)
        np.testing.assert_array_equal(loss, expected)

    def test_high_transition_is_independent_of_low_value_batch(self):
        changed = dict(self.batch, observations=self.batch["observations"] * 7,
                       next_observations=self.batch["next_observations"] - 100,
                       value_goals=self.batch["value_goals"] * 3,
                       rewards=jnp.zeros(3), masks=jnp.zeros(3))
        tree_equal(self, self.agent.high_value_loss(changed, self.agent.network.params),
                   self.agent.high_value_loss(self.batch, self.agent.network.params))
        changed = dict(self.batch, high_value_next_observations=self.batch["high_value_next_observations"] + 10)
        self.assertGreater(abs(float(self.agent.high_value_loss(changed, self.agent.network.params)[0]
                                     - self.agent.high_value_loss(self.batch, self.agent.network.params)[0])), 1e-5)
        missing = dict(self.batch)
        del missing["high_value_next_observations"]
        with self.assertRaisesRegex(ValueError, "real relabeled transitions"):
            self.agent.high_value_loss(missing, self.agent.network.params)

    def test_auxiliary_gradient_updates_only_high_head_and_shared_encoder(self):
        grads = jax.grad(lambda p: self.agent.high_value_loss(self.batch, p)[0])(self.agent.network.params)
        for name, values in grads.items():
            if name in ("modules_high_value", "modules_goal_rep"):
                self.assertGreater(norm(values), 1e-6, name)
            else:
                self.assertEqual(norm(values), 0.0, name)

    def test_actor_gradients_do_not_update_either_critic_head(self):
        batch = dict(self.batch, high_value_actor_gate=jnp.asarray(1.0))
        grads = jax.grad(lambda p: self.agent.actor_loss(batch, p, self.key)[0])(self.agent.network.params)
        for name in ("value", "high_value", "target_value", "target_high_value"):
            self.assertEqual(norm(grads["modules_" + name]), 0.0, name)
        self.assertGreater(norm(grads["modules_actor_mixer"]), 1e-6)

    def test_dynamic_gate_selects_critic_and_config_is_only_probe_fallback(self):
        params = copy.deepcopy(self.agent.network.params)
        params["modules_high_value"] = jax.tree_util.tree_map(lambda p: p * 1.3, params["modules_high_value"])
        agent = self.agent.replace(network=self.agent.network.replace(params=params))
        base = dict(self.batch)
        base.pop("high_value_actor_gate")
        low = agent.high_advantages(dict(base, high_value_actor_gate=jnp.asarray(0.0)))
        high = agent.high_advantages(dict(base, high_value_actor_gate=jnp.asarray(1.0)))
        tree_equal(self, low, self.old.high_advantages(base))
        self.assertGreater(float(jnp.max(jnp.abs(high - low))), 1e-5)
        tree_equal(self, agent.high_advantages(base), low)
        high_agent = agent.replace(config=agent.config.copy({"high_value_actor_source": "high"}))
        tree_equal(self, high_agent.high_advantages(base), high)
        # Explicit dynamic gate takes precedence over standalone fallback.
        tree_equal(self, high_agent.high_advantages(dict(base, high_value_actor_gate=jnp.asarray(0.0))), low)
        self.assertTrue(np.isnan(agent.high_advantages(dict(base, high_value_actor_gate=jnp.asarray(2.0)))).all())
        with self.assertRaisesRegex(ValueError, "scalar"):
            agent.high_advantages(dict(base, high_value_actor_gate=jnp.zeros(3)))

    def test_both_source_arms_have_identical_initial_loss_and_gradient(self):
        agent = self.agent
        evaluate = jax.jit(jax.value_and_grad(lambda p, gate: agent.total_loss(
            dict(self.batch, high_value_actor_gate=gate), p, self.key)[0]))
        low = evaluate(agent.network.params, jnp.asarray(0.0))
        high = evaluate(agent.network.params, jnp.asarray(1.0))
        tree_equal(self, low, high)
        parts, _ = agent.loss_components(self.batch, agent.network.params, self.key)
        total, _ = agent.total_loss(self.batch, agent.network.params, self.key)
        np.testing.assert_allclose(total, parts["value"] + parts["actor"] + parts["high_value"], rtol=1e-6)

    def test_target_update_preserves_v0_preupdate_ema_convention(self):
        params = copy.deepcopy(self.agent.network.params)
        params["modules_high_value"] = jax.tree_util.tree_map(lambda x: x + .2, params["modules_high_value"])
        before = self.agent.replace(network=self.agent.network.replace(params=params))
        updated, _ = before.update(self.batch)
        expected = jax.tree_util.tree_map(
            lambda p, t: before.config["tau"] * p + (1 - before.config["tau"]) * t,
            before.network.params["modules_high_value"],
            before.network.params["modules_target_high_value"],
        )
        tree_equal(self, updated.network.params["modules_target_high_value"], expected, exact=False)
        self.assertGreater(norm(jax.tree_util.tree_map(lambda a, b: a - b,
            updated.network.params["modules_high_value"], before.network.params["modules_high_value"])), 0)

    def test_invalid_configs_rejected(self):
        bad = (
            dict(high_value_enabled="yes"), dict(high_value_actor_source="unknown"),
            dict(high_value_actor_source="high", high_value_enabled=False),
            dict(high_value_anchor_fraction=-.1), dict(high_value_anchor_fraction=1.1),
            dict(high_value_anchor_fraction=float("nan")), dict(high_value_loss_coef=-1),
            dict(high_value_enabled=True, high_weight_source="global_ota"),
        )
        for overrides in bad:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                NavigationAgent.create(0, self.batch["observations"][:1], self.batch["actions"][:1], config(**overrides))


class HighValueMetadataTests(unittest.TestCase):
    @staticmethod
    def metadata(cfg):
        return build_checkpoint_metadata(
            cfg, environment="antmaze-giant-navigate-v0", seed=0,
            git_commit="frozen-fixture", code_signature="same-source",
        )

    def test_disabled_defaults_preserve_historical_signature(self):
        explicit = config()
        historical = dict(explicit)
        for name in ("high_value_enabled", "high_value_actor_source",
                     "high_value_anchor_fraction", "high_value_loss_coef"):
            historical.pop(name)
        old, current = self.metadata(historical), self.metadata(explicit)
        self.assertEqual(old, current)
        self.assertFalse(any(name.startswith("high_value_") for name in current["signature"]))
        validate_checkpoint_metadata(old, current, require_metadata=True)
        validate_checkpoint_metadata(current, old, require_metadata=True)

    def test_enabled_protocol_and_semantics_are_explicit(self):
        metadata = self.metadata(config(high_value_enabled=True))
        signature = metadata["signature"]
        self.assertEqual(signature["high_value_protocol"], "matched-high-query-single-step-ivl-v1")
        for name, expected in (("high_value_enabled", True), ("high_value_actor_source", "low"),
                               ("high_value_anchor_fraction", .2), ("high_value_loss_coef", 1.0)):
            self.assertEqual(signature[name], expected)
        defaults = config(high_value_enabled=True)
        for name in ("high_value_actor_source", "high_value_anchor_fraction", "high_value_loss_coef"):
            defaults.pop(name)
        self.assertEqual(self.metadata(defaults), metadata)

    def test_changes_in_enabled_source_anchor_or_scale_reject_restore(self):
        original = self.metadata(config(high_value_enabled=True))
        for change in (
            dict(high_value_enabled=False), dict(high_value_actor_source="high"),
            dict(high_value_anchor_fraction=0.0), dict(high_value_loss_coef=.5),
        ):
            candidate = config(high_value_enabled=True)
            candidate.update(change)
            changed = self.metadata(candidate)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "signature mismatch"):
                validate_checkpoint_metadata(original, changed, require_metadata=True)
            with self.subTest(reverse_change=change), self.assertRaisesRegex(ValueError, "signature mismatch"):
                validate_checkpoint_metadata(changed, original, require_metadata=True)
        missing_protocol = copy.deepcopy(original)
        del missing_protocol["signature"]["high_value_protocol"]
        with self.assertRaisesRegex(ValueError, "high_value_protocol"):
            validate_checkpoint_metadata(missing_protocol, original, require_metadata=True)

    def test_m2_and_sampling_semantics_remain_in_signature(self):
        cfg = config(high_value_enabled=True, num_subgoals=2, high_sampling_probability=.5,
                     high_sampling_index_signature="training-visits-A")
        metadata = self.metadata(cfg)
        self.assertEqual(metadata["signature"]["num_subgoals"], 2)
        self.assertEqual(metadata["signature"]["high_sampling_probability"], .5)
        self.assertEqual(metadata["signature"]["high_sampling_index_signature"], "training-visits-A")
        for name, value in (("num_subgoals", 3), ("high_sampling_index_signature", "training-visits-B")):
            changed = self.metadata(dict(cfg, **{name: value}))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "signature mismatch"):
                validate_checkpoint_metadata(metadata, changed, require_metadata=True)


@unittest.skipUnless(os.environ.get("HIGH_VALUE_FULL_GPU_TEST") == "1", "Optional production GPU parity check")
class HighValueProductionGateParityTests(unittest.TestCase):
    def test_full_h4l2m3_dynamic_gate_gradient_parity(self):
        self.assertEqual(jax.default_backend(), "gpu")
        cfg = get_config("joint_planner").to_dict()
        cfg.update(high_value_enabled=True, planner_h_cycles=4, planner_l_cycles=2,
                   num_subgoals=3, subgoal_steps=50, high_sampling_probability=.5,
                   feature_dim=128, actor_hidden_dims=(512,512,512),
                   value_hidden_dims=(512,512,512), enc_hidden_dims=(512,512,512),
                   mixer_hidden=32, planner_mixer_intermediate_size=32)
        batch = fixture(256, 29, 8)
        agent = NavigationAgent.create(0, batch["observations"][:1], batch["actions"][:1], cfg)
        fn = jax.jit(jax.value_and_grad(lambda params, gate: agent.total_loss(
            dict(batch, high_value_actor_gate=gate), params, agent.rng)[0]))
        low_loss, low_grad = fn(agent.network.params, jnp.asarray(0.0))
        high_loss, high_grad = fn(agent.network.params, jnp.asarray(1.0))
        difference = jax.tree_util.tree_map(lambda a, b: a - b, low_grad, high_grad)
        relative = norm(difference) / max(norm(low_grad), 1e-30)
        maximum = max(float(jnp.max(jnp.abs(x))) for x in jax.tree_util.tree_leaves(difference))
        print(dict(backend=jax.default_backend(), low_loss=float(low_loss), high_loss=float(high_loss),
                   relative_gradient_difference=relative, maximum_gradient_difference=maximum))
        np.testing.assert_allclose(low_loss, high_loss, rtol=1e-6, atol=1e-6)
        self.assertLessEqual(relative, 1e-6)
        # Actual study arms also carry different frozen source-config labels.
        # Verify their separately traced executables, not only two gates of one.
        other = agent.replace(config=agent.config.copy({"high_value_actor_source": "high"}))
        separate = jax.jit(lambda model, b: jax.value_and_grad(
            lambda p: model.total_loss(b,p,model.rng)[0])(model.network.params))
        a = separate(agent,dict(batch,high_value_actor_gate=jnp.asarray(0.0)))
        b = separate(other,dict(batch,high_value_actor_gate=jnp.asarray(1.0)))
        separate_diff=jax.tree_util.tree_map(lambda x,y:x-y,a[1],b[1])
        separate_relative=norm(separate_diff)/max(norm(a[1]),1e-30)
        print(dict(separate_arm_relative_gradient_difference=separate_relative,
                   feature_dim=128, batch_size=256))
        np.testing.assert_allclose(a[0],b[0],rtol=1e-6,atol=1e-6)
        self.assertLessEqual(separate_relative,1e-6)


if __name__ == "__main__":
    unittest.main()
