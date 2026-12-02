"""Exact next-update continuation and fail-closed checkpoint provenance tests."""
import copy
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'impls'))
import flax.serialization
import jax
import numpy as np
from impls.legacy.utils.goal_checkpoints import CONFIG_KEYS, SOURCE_FOLDERS, _training_file, load_resume
from impls.legacy.utils.trajectory_data import LabelPool, Samplers, sha256
from impls.legacy.utils.goal_spec import StateTransform
from impls.legacy.agents.goal_planning import create_models, update_low, update_mqe, update_proposal

ROOT = Path(__file__).resolve().parents[2]
UPDATES = {'low': update_low, 'mqe': update_mqe, 'proposal': update_proposal}


def fake_data():
    n = 160
    obs = np.zeros((n, 29), np.float32)
    obs[:, 0] = np.tile(np.arange(80), 2) * .6
    obs[:, 2] = .55
    obs[:, 3] = 1
    rng = np.random.default_rng(9)
    obs[:, 7:] = rng.normal(0, .1, (n, 22))
    valid = np.setdiff1d(np.arange(n), [79, 159])
    data = SimpleNamespace(obs=obs, normalized=StateTransform.fit(obs).encode(obs),
        ends=np.array([79, 159]), frame_episode=np.repeat(np.arange(2), 80),
        valid_fit=valid, fit_frames=np.arange(n), visit=np.arange(n),
        actions=rng.normal(0, .1, (n, 8)).astype(np.float32))
    rows = []
    for ep in range(2):
        for kind, band in [(0, 0), (0, 1), (0, 2), (1, -1)]:
            for visit in range(3):
                s = ep * 80 + 5 * visit
                rows.append((s, s + 5, s + 30, s + 5, kind, band))
    return data, LabelPool(rows, data)


def configuration():
    config = {key: None for key in CONFIG_KEYS}
    config.update(seed=11, steps=5, batch_size=3, hidden_dims=[8, 8], feature_dim=8,
        mixer_width=8, h_cycles=2, l_cycles=1, mqe_latent=16, mqe_components=2,
        learning_rate=3e-4, high_objective='bc', gaussian_std=1., no_retry=True,
        runtime_environment={'JAX_PLATFORMS': 'cpu'}, versions={'fixture': '1'},
        pool_manifest={'contract': {'sha': 'dataset', 'split': [0, 1]},
                       'pool_sha256': 'pool', 'unique_labels': 24, 'pool_summary': {'fixture': 24}})
    return config


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.pool = fake_data()
        cls.config = configuration()
        cls.initial = create_models(cls.config, 11)
        cls.samplers = Samplers(cls.data, cls.pool, 11)
        cls.trained = {}
        for name, update in UPDATES.items():
            cls.trained[name], _ = update(cls.initial[name], getattr(cls.samplers, name)(3))
        cls.saved = {'step': 1, 'config': copy.deepcopy(cls.config),
            'samplers': copy.deepcopy(cls.samplers.get_state()),
            'models': {name: jax.device_get(flax.serialization.to_state_dict(state))
                       for name, state in cls.trained.items()}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.path = self.directory / 'checkpoint_0000001.pkl'
        self.write_checkpoint(copy.deepcopy(self.saved))
        files = {str(p.relative_to(ROOT)): sha256(p)
                 for folder in SOURCE_FOLDERS for p in (ROOT / folder).rglob('*')
                 if p.is_file() and _training_file(str(p.relative_to(ROOT)))}
        (self.directory / 'source_manifest.json').write_text(json.dumps({'files': files}))

    def write_checkpoint(self, saved):
        self.path.write_bytes(pickle.dumps(saved, pickle.HIGHEST_PROTOCOL))
        self.path.with_suffix('.json').write_text(json.dumps({'step': saved['step'], 'sha256': sha256(self.path)}))

    def restore(self, config=None):
        sampler = Samplers(self.data, self.pool, 999)
        return load_resume(self.path, config or self.config, self.initial, sampler, ROOT), sampler

    def assert_tree_exact(self, a, b):
        aa, at = jax.tree_util.tree_flatten(a)
        bb, bt = jax.tree_util.tree_flatten(b)
        self.assertEqual(at, bt)
        for x, y in zip(aa, bb):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_next_batches_and_three_updates_are_exact(self):
        (restored, step, lineage), resumed_sampler = self.restore()
        self.assertEqual(step, 1)
        self.assertEqual(lineage['next_step'], 2)
        continuous_sampler = Samplers(self.data, self.pool, 11)
        continuous_sampler.set_state(copy.deepcopy(self.saved['samplers']))
        for name, update in UPDATES.items():
            continuous_batch = getattr(continuous_sampler, name)(3)
            resumed_batch = getattr(resumed_sampler, name)(3)
            self.assert_tree_exact(continuous_batch, resumed_batch)
            continuous, metrics = update(self.trained[name], continuous_batch)
            resumed, resumed_metrics = update(restored[name], resumed_batch)
            self.assert_tree_exact(metrics, resumed_metrics)
            self.assert_tree_exact(flax.serialization.to_state_dict(continuous),
                                   flax.serialization.to_state_dict(resumed))
        self.assertEqual(continuous_sampler.get_state(), resumed_sampler.get_state())

    def test_reject_corruption_and_sidecar_step(self):
        with self.path.open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            self.restore()
        self.write_checkpoint(self.saved)
        sidecar = json.loads(self.path.with_suffix('.json').read_text())
        sidecar['step'] = 2
        self.path.with_suffix('.json').write_text(json.dumps(sidecar))
        with self.assertRaisesRegex(ValueError, 'step/sidecar'):
            self.restore()

    def test_reject_incompatible_config_and_target(self):
        for key, value in [('batch_size', 4), ('seed', 12), ('h_cycles', 4),
                           ('versions', {'fixture': '2'}), ('runtime_environment', {}),
                           ('normalization', {'changed': True}), ('steps', 1)]:
            config = copy.deepcopy(self.config)
            config[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.restore(config)
        config = copy.deepcopy(self.config)
        config['pool_manifest']['pool_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'pool mismatch'):
            self.restore(config)

    def test_reject_missing_rng_counter_and_shape(self):
        for problem in ('rng', 'counter', 'shape'):
            saved = copy.deepcopy(self.saved)
            if problem == 'rng':
                saved['samplers'].pop('mqe')
            elif problem == 'counter':
                saved['models']['proposal']['step'] = 1
            else:
                saved['models']['proposal']['params']['head']['bias'] = np.zeros(30, np.float32)
            self.write_checkpoint(saved)
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                self.restore()

    def test_reject_changed_training_source_manifest(self):
        manifest_path = self.directory / 'source_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['files']['impls/legacy/agents/goal_planning.py'] = '0' * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'Executing source mismatch'):
            self.restore()


if __name__ == '__main__':
    unittest.main()
