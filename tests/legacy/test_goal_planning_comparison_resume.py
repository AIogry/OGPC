"""Provenance and independent-clock tests without model training or GPU use."""
import copy
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'impls'))
import flax.serialization
import flax.struct
import numpy as np
from impls.legacy.utils.goal_checkpoints import CONFIG_KEYS
from impls.legacy.utils.trajectory_data import sha256
from impls.legacy.utils.goal_resume import load_sources


@flax.struct.dataclass
class TinyState:
    step: int
    params: object
    opt_state: object


class TinySamplers:
    def __init__(self, seed):
        self.rngs = {name: np.random.default_rng(seed + i)
                     for i, name in enumerate(('value', 'low_actor', 'mqe', 'proposal'))}

    def get_state(self):
        return {name: copy.deepcopy(rng.bit_generator.state) for name, rng in self.rngs.items()}

    def set_state(self, states):
        for name, state in states.items():
            self.rngs[name].bit_generator.state = copy.deepcopy(state)


class ComparisonResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.current = self.root / 'current'
        self.base_path = self.root / 'original' / 'seed_000' / 'checkpoint_0000002.pkl'
        self.critic_path = self.root / 'validation' / 'seed_000' / 'critic_0000004.pkl'
        self.base_path.parent.mkdir(parents=True)
        self.critic_path.parent.mkdir(parents=True)
        names = ['impls/legacy/utils/trajectory_data.py', 'impls/legacy/utils/goal_spec.py',
                 'impls/legacy/agents/goal_planning.py', 'impls/legacy/networks/goal_planning.py',
                 'impls/legacy/utils/flax_utils.py', 'impls/legacy/networks/backbones.py']
        self.files = {}
        for name in names:
            for root in (self.current, self.base_path.parent / 'source'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f'# immutable fixture: {name}\n')
            self.files[name] = sha256(self.current / name)
        (self.current / 'impls/legacy/evaluation').mkdir()
        (self.current / 'impls/legacy/evaluation/goal_planning.py').write_text('# later evaluation\n')
        (self.base_path.parent / 'source_manifest.json').write_text(json.dumps({'files': self.files}))
        self.config = {key: None for key in CONFIG_KEYS}
        self.config.update(seed=0, steps=2, batch_size=3, pool_manifest={
            'contract': {'dataset_sha256': 'training-data'}, 'pool_sha256': 'pool',
            'unique_labels': 4, 'pool_summary': {'fixture': 4}})
        self.templates = {name: TinyState(1, {'weight': np.zeros(2, np.float32)},
                          {'momentum': np.zeros(2, np.float32)})
                          for name in ('low', 'proposal', 'mqe')}
        base_rng = TinySamplers(10)
        for rng in base_rng.rngs.values():
            rng.random(6)
        self.base = {'step': 2, 'config': copy.deepcopy(self.config),
                     'samplers': base_rng.get_state(), 'models': {}}
        for i, (name, model) in enumerate(self.templates.items()):
            trained = model.replace(step=3, params={'weight': np.full(2, i + 1, np.float32)},
                                    opt_state={'momentum': np.full(2, i + .5, np.float32)})
            self.base['models'][name] = flax.serialization.to_state_dict(trained)
        self.write_checkpoint(self.base_path, self.base)
        base_rng.rngs['mqe'].random(6)
        mqe = self.templates['mqe'].replace(step=5, params={'weight': np.full(2, 8, np.float32)},
                                          opt_state={'momentum': np.full(2, 9, np.float32)})
        self.critic = {'step': 4, 'critic': flax.serialization.to_state_dict(mqe),
                       'sampler_mqe': base_rng.get_state()['mqe'],
                       'source_checkpoint': str(self.base_path), 'source_sha256': sha256(self.base_path),
                       'config': copy.deepcopy(self.config), 'scope': 'MQE-only continuation'}
        self.write_checkpoint(self.critic_path, self.critic)
        self.protocol = {'checkpoints': {'0': str(self.base_path)},
                         'checkpoint_sha256': {'0': sha256(self.base_path)},
                         'train_only': 'mqe', 'new_steps': [4], 'target_steps': 4,
                         'batch_size': 3, 'data_sha256': 'training-data', 'source_files': self.files.copy()}
        self.write_protocol()
        self.write_archive()
        self.target = dict(self.config, steps=10)

    @staticmethod
    def write_checkpoint(path, payload):
        path.write_bytes(pickle.dumps(payload, pickle.HIGHEST_PROTOCOL))
        path.with_suffix('.json').write_text(json.dumps({'step': payload['step'], 'sha256': sha256(path)}))

    def write_protocol(self):
        (self.critic_path.parent.parent / 'protocol.json').write_text(json.dumps(self.protocol))

    def write_archive(self):
        with zipfile.ZipFile(self.critic_path.parent.parent / 'source.zip', 'w') as archive:
            for name in self.files:
                archive.write(self.current / name, name)

    def restore(self, sampler=None):
        sampler = sampler or TinySamplers(99)
        return load_sources(self.base_path, self.critic_path, self.target,
                            self.templates, sampler, self.current), sampler

    def test_exact_states_optimizer_rng_and_independent_counts(self):
        (states, counts, provenance), samplers = self.restore()
        self.assertEqual(counts, {'low': 2, 'proposal': 2, 'mqe': 4})
        self.assertFalse(provenance['synchronized'])
        self.assertEqual(provenance['allowed_evaluation_additions'], ['impls/legacy/evaluation/goal_planning.py'])
        for name in ('low', 'proposal', 'mqe'):
            expected = self.critic['critic'] if name == 'mqe' else self.base['models'][name]
            self.assertEqual(states[name].step, counts[name] + 1)
            np.testing.assert_array_equal(states[name].params['weight'], expected['params']['weight'])
            np.testing.assert_array_equal(states[name].opt_state['momentum'], expected['opt_state']['momentum'])
            self.assertEqual(self.templates[name].step, 1)
        expected_rng = copy.deepcopy(self.base['samplers'])
        expected_rng['mqe'] = self.critic['sampler_mqe']
        self.assertEqual(samplers.get_state(), expected_rng)
        continuous = TinySamplers(99)
        continuous.set_state(expected_rng)
        for name in samplers.rngs:
            np.testing.assert_array_equal(samplers.rngs[name].random(5), continuous.rngs[name].random(5))

    def test_legacy_base_can_join_canonical_critic_continuation(self):
        from impls.legacy.utils.source_layout import training_inventory
        pairs = {
            'impls/round1/data.py': 'impls/legacy/utils/trajectory_data.py',
            'impls/round1/goals.py': 'impls/legacy/utils/goal_spec.py',
            'impls/round1/learning.py': 'impls/legacy/agents/goal_planning.py',
            'impls/round1/models.py': 'impls/legacy/networks/goal_planning.py',
        }
        frozen = self.base_path.parent / 'source'
        previous = self.files.copy()
        mappings = {}
        for old, new in pairs.items():
            target = frozen / old
            target.parent.mkdir(parents=True, exist_ok=True)
            (frozen / new).rename(target)
            previous[old] = previous.pop(new)
            mappings[old] = {'path': new, 'previous_sha256': [previous[old]],
                             'sha256': sha256(self.current / new)}
        (self.base_path.parent / 'source_manifest.json').write_text(json.dumps({'files': previous}))
        directory = self.current / 'experiment_records'
        directory.mkdir()
        (directory / 'source_layout.json').write_text(json.dumps({
            'mappings': mappings,
            'training_files': {name: sha256(path) for name, path in training_inventory(self.current).items()},
        }))
        (states, counts, provenance), _ = self.restore()
        self.assertEqual(counts, {'low': 2, 'proposal': 2, 'mqe': 4})
        self.assertEqual(set(provenance['source_layout_migrations']), set(pairs))
        np.testing.assert_array_equal(states['mqe'].params['weight'], self.critic['critic']['params']['weight'])

    def test_reject_wrong_source_path_and_digest(self):
        for field, value, message in [('source_checkpoint', '/wrong/checkpoint.pkl', 'path mismatch'),
                                      ('source_sha256', '0' * 64, 'SHA256 mismatch')]:
            payload = copy.deepcopy(self.critic)
            payload[field] = value
            self.write_checkpoint(self.critic_path, payload)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.restore()

    def test_reject_counter_and_step_mismatch_without_mutating_rng(self):
        sampler = TinySamplers(99)
        before = sampler.get_state()
        payload = copy.deepcopy(self.critic)
        payload['critic']['step'] = 4
        self.write_checkpoint(self.critic_path, payload)
        with self.assertRaisesRegex(ValueError, 'counter mismatch'):
            self.restore(sampler)
        self.assertEqual(before, sampler.get_state())
        payload['step'] = 3
        self.write_checkpoint(self.critic_path, payload)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            self.restore(sampler)
        self.assertEqual(before, sampler.get_state())

    def test_reject_current_numerical_source_change(self):
        (self.current / 'impls/legacy/agents/goal_planning.py').write_text('# changed numeric training\n')
        with self.assertRaisesRegex(ValueError, 'Executing source mismatch'):
            self.restore()

    def test_reject_changed_frozen_snapshot(self):
        (self.base_path.parent / 'source/impls/legacy/agents/goal_planning.py').write_text('# altered original\n')
        with self.assertRaisesRegex(ValueError, 'Original frozen source hash differs'):
            self.restore()

    def test_reject_unregistered_new_training_source(self):
        (self.current / 'impls/legacy/agents/new_training.py').write_text('# unexpected\n')
        with self.assertRaisesRegex(ValueError, 'source file set differs'):
            self.restore()

    def test_reject_critic_protocol_numerical_drift(self):
        self.protocol['source_files']['impls/legacy/agents/goal_planning.py'] = '0' * 64
        self.write_protocol()
        with self.assertRaisesRegex(ValueError, 'protocol training source hash differs'):
            self.restore()

    def test_reject_archive_corruption(self):
        with zipfile.ZipFile(self.critic_path.parent.parent / 'source.zip', 'w') as archive:
            for name in self.files:
                archive.writestr(name, '# changed archive\n')
        with self.assertRaisesRegex(ValueError, 'source archive hash differs'):
            self.restore()

    def test_reject_checkpoint_corruption_and_config_change(self):
        self.critic_path.write_bytes(self.critic_path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'MQE checkpoint SHA256 mismatch'):
            self.restore()
        self.write_checkpoint(self.critic_path, self.critic)
        self.target['unregistered_change'] = True
        with self.assertRaisesRegex(ValueError, 'only the total steps'):
            self.restore()


if __name__ == '__main__':
    unittest.main()
