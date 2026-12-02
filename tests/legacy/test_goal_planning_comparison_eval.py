"""Reject mixed-budget checkpoints and verify the paired evaluation contract."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT / 'scripts')]
import flax.serialization
import jax
import numpy as np
import impls.legacy.experiments.evaluate_comparison as evaluation
from impls.legacy.evaluation.goal_planning import rollout_batch, proposal_keys
from impls.legacy.utils.goal_spec import GoalSpec, StateTransform
from tests.legacy.test_goal_planning_evaluation import MockEnv, MockPolicy, task, state


class ComparisonEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = dict(hidden_dims=(8, 8), feature_dim=8, mixer_width=8,
                      h_cycles=2, l_cycles=1, mqe_latent=16, mqe_components=2,
                      mlp_core_width=16, seed=0, steps=1_000_000,
                      normalization=StateTransform.fit(np.stack([state(), state(2)])).to_dict(),
                      goal_spec=asdict(GoalSpec()))
        models = evaluation.create_models(config, 0)
        models = {k: flax.serialization.to_state_dict(v.replace(step=1_000_001)) for k, v in models.items()}
        mlp = evaluation.create_mlp(config, 0).replace(step=1_000_001)
        cls.payload = dict(step=1_000_000, config=config, models=models,
                           mlp=flax.serialization.to_state_dict(mlp),
                           module_steps={k: 1_000_000 for k in ('low', 'mqe', 'proposal', 'mlp')},
                           source_archive_sha256='registered')

    def load(self, directory, saved=None, bad_digest=False):
        p = Path(directory) / 'checkpoint_1000000.pkl'
        saved = self.payload if saved is None else saved
        p.write_bytes(pickle.dumps(saved))
        sidecar = dict(step=1_000_000, module_steps=saved['module_steps'],
                       sha256='bad' if bad_digest else hashlib.sha256(p.read_bytes()).hexdigest())
        p.with_suffix('.json').write_text(json.dumps(sidecar))
        with patch.object(evaluation, 'verify_source', return_value={'source_archive_sha256': 'registered'}):
            return evaluation.ComparisonPolicy(p, directory, batch_size=2)

    def test_checkpoint_sha_counter_and_finite_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                self.load(tmp, bad_digest=True)
            for mutation, message in [('budget', 'four modules'), ('counter', 'counter'), ('finite', 'Nonfinite')]:
                saved = copy.deepcopy(self.payload)
                if mutation == 'budget':
                    saved['module_steps']['mlp'] = 100000
                elif mutation == 'counter':
                    saved['mlp']['step'] = 100001
                else:
                    saved['mlp']['params']['head']['bias'] = np.full(29, np.nan, np.float32)
                with self.assertRaisesRegex(ValueError, message):
                    self.load(tmp, saved)

    def test_paired_architectures_share_controller_and_keyed_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            hrm = self.load(tmp)
            mlp = hrm.with_architecture('mlp')
            self.assertIs(hrm.states['low'], mlp.states['low'])
            self.assertIs(hrm.states['mqe'], mlp.states['mqe'])
            self.assertIsNot(hrm.states['proposal'], mlp.states['proposal'])
            s, g = np.stack([state()]), np.stack([state(2)])
            keys = proposal_keys(0, [17], [0])
            for policy in (hrm, mlp):
                _, _, four = policy.proposals(s, g, keys, k=4)
                _, _, eight = policy.proposals(s, g, keys, k=8)
                np.testing.assert_array_equal(four['normalized_outputs'], eight['normalized_outputs'][:, :4])
            _, _, a = hrm.proposals(s, g, keys, k=8)
            _, _, b = mlp.proposals(s, g, keys, k=8)
            za, zb = a['normalized_outputs'], b['normalized_outputs']
            np.testing.assert_allclose(za - za[:, :1], zb - zb[:, :1], rtol=0, atol=3e-8)
            np.testing.assert_array_equal(hrm.actions(s, g), mlp.actions(s, g))

    def test_packed_trace_audit_catches_fabricated_success(self):
        tasks = [task(goal_x=2)]
        records, packed = rollout_batch(MockPolicy(), tasks,
            dict(mode='planning', k=4, scorer=1), np.full(7, 100.), .1,
            success_mode='xy', replan_interval=3, env_factory=MockEnv)
        checked = evaluation.verify_trace(records, packed, tasks, 'xy')
        self.assertEqual(checked['rollouts_checked'], 1)
        records[0]['success'] = False
        with self.assertRaisesRegex(ValueError, 'success mismatch'):
            evaluation.verify_trace(records, packed, tasks, 'xy')

    def test_trace_archive_roundtrip_and_registered_condition_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'traces.npz'
            arrays = {'observations': np.arange(58, dtype=np.float32).reshape(2, 29), 'offsets': np.array([0, 2])}
            with zipfile.ZipFile(p, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                evaluation.pack_into(archive, 'hrm_main', arrays)
                evaluation.pack_into(archive, 'mlp_main', arrays)
            with np.load(p) as z:
                np.testing.assert_array_equal(z['mlp_main__observations'], arrays['observations'])
                self.assertEqual(len(z.files), 4)
        self.assertEqual(len(evaluation.MAIN_CONDITIONS), 7)
        self.assertEqual(len(evaluation.EXTRA_CONDITIONS), 4)
        self.assertEqual((1 + 2 * (7 + 4)) * 167 + 10 * 200, 5841)

    def test_source_archive_and_executing_files_must_both_match(self):
        names = ['impls/legacy/agents/goal_planning.py', 'impls/legacy/networks/goal_planning.py',
                 'impls/legacy/utils/trajectory_data.py', 'impls/legacy/utils/goal_spec.py',
                 'impls/legacy/evaluation/goal_planning.py',
                 'impls/legacy/experiments/evaluate_comparison.py']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); current = root / 'source'; current.mkdir()
            hashes = {}
            with zipfile.ZipFile(root / 'source.zip', 'w') as archive:
                for name in names:
                    data = (name + '\n').encode()
                    p = current / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
                    archive.writestr(name, data)
                    hashes[name] = hashlib.sha256(data).hexdigest()
            (root / 'protocol.json').write_text(json.dumps({'source_files': hashes,
                'source_archive_sha256': hashlib.sha256((root / 'source.zip').read_bytes()).hexdigest()}))
            evaluation.verify_source(root, current)
            (current / names[0]).write_text('changed after registration')
            with self.assertRaisesRegex(ValueError, 'Executing source mismatch'):
                evaluation.verify_source(root, current)


if __name__ == '__main__':
    unittest.main()
