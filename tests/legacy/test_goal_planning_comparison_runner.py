"""Small CPU fixtures for complete mixed-stage continuation checkpoints."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT / 'scripts'), str(ROOT)]

import flax.serialization
import jax
import numpy as np

from impls.legacy.utils.trajectory_data import Samplers
from impls.legacy.agents.goal_planning import create_models, update_low, update_mqe, update_proposal
from impls.legacy.networks.goal_planning import create_mlp
from impls.legacy.experiments.compare import (
    atomic_pickle, check_counts, checkpoint_payload, module_steps, restore_comparison,
)
from tests.legacy.test_goal_planning_resume import configuration, fake_data


class ComparisonRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.pool = fake_data()
        cls.config = configuration()
        cls.config['steps'] = 1_000_000
        cls.initial = create_models(cls.config, 11)
        cls.initial_mlp = create_mlp(cls.config, 11)
        cls.samplers = Samplers(cls.data, cls.pool, 11)
        cls.warmup = Samplers(cls.data, cls.pool, 11)
        cls.states = {}
        for name, update in [('low', update_low), ('mqe', update_mqe),
                             ('proposal', update_proposal)]:
            cls.states[name], _ = update(
                cls.initial[name], getattr(cls.samplers, name)(3))
        cls.mlp, _ = update_proposal(cls.initial_mlp, cls.warmup.proposal(3))
        # These are deliberately synthetic counters: the numerical models need
        # only one tiny update to exercise complete Adam/model serialization.
        cls.states = {name: state.replace(step=(200_001 if name == 'mqe' else 100_001))
                      for name, state in cls.states.items()}
        cls.mlp = cls.mlp.replace(step=50_001)
        cls.protocol = {'source_archive_sha256': 'fixture-frozen-source-sha'}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / 'latest.pkl'
        self.payload = checkpoint_payload(
            self.states, self.mlp, self.samplers, self.config, self.protocol,
            {'fixture': True, 'synchronized': False}, self.directory,
            'mlp_replay_first_100k', self.warmup)
        self.save(self.payload)

    def save(self, payload):
        atomic_pickle(self.path, payload, step=payload['step'],
                      module_steps=payload['module_steps'])

    def restore(self, *, config=None, protocol=None, samplers=None, warmup=None):
        sampler = samplers or Samplers(self.data, self.pool, 999)
        warm = warmup or Samplers(self.data, self.pool, 888)
        result = restore_comparison(
            self.path, self.initial, self.initial_mlp, sampler, warm,
            config or self.config, protocol or self.protocol)
        return result, sampler, warm

    def assert_tree_exact(self, a, b):
        aa, a_structure = jax.tree_util.tree_flatten(a)
        bb, b_structure = jax.tree_util.tree_flatten(b)
        self.assertEqual(a_structure, b_structure)
        for x, y in zip(aa, bb):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_counter_convention_and_mixed_stage_metadata(self):
        fake = {name: SimpleNamespace(step=value + 1)
                for name, value in [('low', 100_000), ('proposal', 100_000),
                                    ('mqe', 200_000)]}
        expected = {'low': 100_000, 'proposal': 100_000, 'mqe': 200_000, 'mlp': 50_000}
        self.assertEqual(module_steps(fake, SimpleNamespace(step=50_001)), expected)
        check_counts(self.states, self.mlp, expected)
        with self.assertRaises(ValueError):
            check_counts(self.states, self.mlp, {name: 200_000 for name in expected})
        self.assertEqual(self.payload['module_steps'], expected)
        self.assertEqual(self.payload['step'], 50_000)
        self.assertNotEqual(len(set(expected.values())), 1)
        self.assertIsNotNone(self.payload['mlp_warmup_rng'])

    def test_restore_model_optimizer_all_rng_and_next_updates_exact(self):
        (states, mlp, lineage), samplers, warmup = self.restore()
        self.assertEqual(lineage, self.payload['lineage'])
        self.assertEqual(samplers.get_state(), self.samplers.get_state())
        self.assertEqual(warmup.get_state()['proposal'], self.warmup.get_state()['proposal'])
        expected_sampler = Samplers(self.data, self.pool, 0)
        expected_sampler.set_state(copy.deepcopy(self.samplers.get_state()))
        for name, update in [('low', update_low), ('mqe', update_mqe),
                             ('proposal', update_proposal)]:
            self.assert_tree_exact(flax.serialization.to_state_dict(states[name]),
                                   flax.serialization.to_state_dict(self.states[name]))
            before = getattr(expected_sampler, name)(3)
            after = getattr(samplers, name)(3)
            self.assert_tree_exact(before, after)
            continuous, cm = update(self.states[name], before)
            resumed, rm = update(states[name], after)
            self.assert_tree_exact(flax.serialization.to_state_dict(continuous),
                                   flax.serialization.to_state_dict(resumed))
            self.assert_tree_exact(cm, rm)
        expected_warmup = Samplers(self.data, self.pool, 0)
        expected_warmup.rngs['proposal'].bit_generator.state = copy.deepcopy(
            self.warmup.get_state()['proposal'])
        a, b = expected_warmup.proposal(3), warmup.proposal(3)
        self.assert_tree_exact(a, b)
        continuous, cm = update_proposal(self.mlp, a)
        resumed, rm = update_proposal(mlp, b)
        self.assert_tree_exact(flax.serialization.to_state_dict(continuous),
                               flax.serialization.to_state_dict(resumed))
        self.assert_tree_exact(cm, rm)

    def test_reject_digest_sidecar_source_and_config_mismatches(self):
        with self.path.open('ab') as stream:
            stream.write(b'corruption')
        with self.assertRaises(ValueError):
            self.restore()
        self.save(self.payload)
        sidecar = json.loads(self.path.with_suffix('.json').read_text())
        sidecar['module_steps']['mlp'] += 1
        self.path.with_suffix('.json').write_text(json.dumps(sidecar))
        with self.assertRaises(ValueError):
            self.restore()
        self.save(self.payload)
        with self.assertRaises(ValueError):
            self.restore(protocol={'source_archive_sha256': 'different-source'})
        config = copy.deepcopy(self.config)
        config['batch_size'] += 1
        with self.assertRaises(ValueError):
            self.restore(config=config)

    def test_reject_mixed_stage_presented_as_synchronized_step(self):
        payload = copy.deepcopy(self.payload)
        payload['step'] = 200_000
        self.save(payload)
        with self.assertRaises(ValueError):
            self.restore()

    def test_aligned_checkpoint_without_warmup_rng_and_invalid_phase(self):
        states = {name: state.replace(step=200_001)
                  for name, state in self.states.items()}
        mlp = self.mlp.replace(step=200_001)
        payload = checkpoint_payload(
            states, mlp, self.samplers, self.config, self.protocol,
            {'fixture': True}, self.directory, 'training_to_1m')
        self.assertIsNone(payload['mlp_warmup_rng'])
        self.save(payload)
        (restored, restored_mlp, _), _, _ = self.restore()
        self.assertEqual(module_steps(restored, restored_mlp),
                         {name: 200_000 for name in ('low', 'mqe', 'proposal', 'mlp')})
        for phase in ('unknown_stage', 'mlp_replay_first_100k'):
            wrong = copy.deepcopy(payload)
            wrong['phase'] = phase
            self.save(wrong)
            with self.subTest(phase=phase), self.assertRaises(ValueError):
                self.restore()

    def test_reject_missing_rng_without_mutating_callers(self):
        for problem in ('main_stream', 'warmup_stream', 'bad_warmup_stream'):
            payload = copy.deepcopy(self.payload)
            if problem == 'main_stream':
                payload['samplers'].pop('mqe')
            elif problem == 'warmup_stream':
                payload['mlp_warmup_rng'] = None
            else:
                payload['mlp_warmup_rng'] = {'bit_generator': 'invalid'}
            self.save(payload)
            sampler = Samplers(self.data, self.pool, 999)
            warmup = Samplers(self.data, self.pool, 888)
            before = copy.deepcopy(sampler.get_state())
            warm_before = copy.deepcopy(warmup.get_state())
            with self.subTest(problem=problem):
                with self.assertRaises(ValueError):
                    self.restore(samplers=sampler, warmup=warmup)
                self.assertEqual(sampler.get_state(), before)
                self.assertEqual(warmup.get_state(), warm_before)


if __name__ == '__main__':
    unittest.main()
