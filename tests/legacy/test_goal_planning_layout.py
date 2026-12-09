"""Integration guards for the permanent layout and its frozen predecessors."""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'impls'), str(ROOT)]

from impls.legacy.experiments.common import extract_snapshot, snapshot
from impls.legacy.experiments.settings import load_config, resolved_config
from impls.legacy.utils.source_layout import digest, equivalent_data_contract, verify_files


class LayoutTests(unittest.TestCase):
    def frozen_layout(self, root):
        """A registered source tree is a fixed input, independent of the evolving checkout."""
        pairs={'impls/round1/learning.py':'impls/agents/goal_planning.py',
               'impls/round1/data.py':'impls/utils/trajectory_data.py',
               'impls/round1/goals.py':'impls/utils/goal_spec.py'}
        mappings={};files={}
        for old,new in pairs.items():
            path=root/new;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('# registered replacement for '+old+'\n')
            previous=hashlib.sha256(('original '+old).encode()).hexdigest()
            mappings[old]=dict(path=new,sha256=digest(path),previous_sha256=[previous])
            files[new]=digest(path)
        layout=dict(mappings=mappings,training_files=files)
        path=root/'experiment_records/source_layout.json';path.parent.mkdir()
        path.write_text(json.dumps(layout))
        return layout

    def test_cli_configuration_is_available_without_importing_jax(self):
        # A blocker on PYTHONPATH makes accidental numerical imports visible.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'jax.py').write_text("raise RuntimeError('JAX imported by metadata command')\n")
            env = dict(os.environ, PYTHONPATH=tmp)
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/legacy/navigation/navigation.py'), '--show-config'],
                                    cwd=tmp, env=env, capture_output=True, text=True, check=True)
            config = json.loads(result.stdout)
            self.assertTrue(Path(config['paths']['data']).is_absolute())
            self.assertTrue(Path(config['inputs']['base_training']['path']).is_absolute())

    def test_snapshot_contains_executable_layout_and_resolved_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom = resolved_config()
            custom['training']['steps'] = 1234
            custom['paths']['cache'] = str(root / 'custom-cache')
            with patch('impls.legacy.experiments.common.resolved_config', return_value=custom):
                files = snapshot(root, archive_name='source.zip')
            source = extract_snapshot(root / 'source.zip', root / 'source')
            self.assertEqual(set(files), {str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()})
            for name, sha in files.items():
                self.assertEqual(digest(source / name), sha)
            for name in ('scripts/legacy/navigation/navigation.py', 'impls/legacy/experiments/train.py',
                         'impls/legacy/agents/goal_planning.py', 'impls/legacy/networks/goal_planning.py',
                         'experiment_records/source_layout.json', 'configs/resolved.json'):
                self.assertIn(name, files)
            config = load_config(source / 'configs/resolved.json')
            self.assertEqual(config['training']['steps'], 1234)
            self.assertEqual(config['paths']['cache'], str(root / 'custom-cache'))
            env = dict(os.environ, COGHP_CONFIG=str(source / 'configs/resolved.json'),
                       PYTHONPATH=str(source / 'impls'))
            result = subprocess.run([sys.executable, '-c',
                'from impls.legacy.experiments.settings import CONFIG; print(CONFIG["training"]["steps"])'],
                cwd=source, env=env, text=True, capture_output=True, check=True)
            self.assertEqual(result.stdout.strip(), '1234')

    def test_config_rejects_uncheckpointed_target_and_worker_freezes_selection(self):
        from impls.runtime.execution import training_environment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = resolved_config()
            config['comparison']['target_steps'] += 1
            p = root / 'config.json'
            p.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Milestones'):
                load_config(p)
            (root / 'configs').mkdir()
            (root / 'configs/resolved.json').write_text('{}')
            env = training_environment({'uuid': 'GPU-fixture', 'physical_index': 1}, root, 0)
            self.assertEqual(env['COGHP_CONFIG'], str(root / 'configs/resolved.json'))

    def test_registered_migration_rejects_changes_and_unknown_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            layout=self.frozen_layout(root)
            old='impls/round1/learning.py'
            expected={old:layout['mappings'][old]['previous_sha256'][0]}
            result=verify_files(root,expected)
            self.assertEqual(result['source_layout_migrations'],[old])
            with self.assertRaisesRegex(ValueError,'unregistered revision'):
                verify_files(root,{old:'unknown'})
            target = root / layout['mappings'][old]['path']
            target.write_text(target.read_text() + '\n# changed\n')
            with self.assertRaisesRegex(ValueError, 'mismatch after migration'):
                verify_files(root, expected)

    def test_legacy_cache_requires_same_noncode_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);layout=self.frozen_layout(root)
            old_code={name:layout['mappings']['impls/round1/'+name]['previous_sha256'][0] for name in ('data.py','goals.py')}
            new_code={name:digest(root/'impls/utils'/name) for name in ('trajectory_data.py','goal_spec.py')}
            old=dict(queries=32,dataset_sha256='fixed',code=old_code)
            new=dict(old,code=new_code)
            self.assertTrue(equivalent_data_contract(old,new,root))
            self.assertFalse(equivalent_data_contract(old,dict(new,queries=33),root))
            self.assertFalse(equivalent_data_contract(dict(old,code={'data.py':'unknown'}),new,root))
            (root/'impls/agents/unregistered.py').write_text('# unregistered dependency\n')
            self.assertFalse(equivalent_data_contract(old,new,root))

    def test_original_files_cannot_bypass_cross_layout_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old_code={};new_code={}
            for original,current in [('data.py','trajectory_data.py'),('goals.py','goal_spec.py')]:
                old=root/'impls/round1'/original;old.parent.mkdir(parents=True,exist_ok=True);old.write_text('# original\n')
                new=root/'impls/utils'/current;new.parent.mkdir(parents=True,exist_ok=True);new.write_text('# different behavior\n')
                old_code[original]=digest(old);new_code[current]=digest(new)
            old=dict(dataset_sha256='same',code=old_code);new=dict(dataset_sha256='same',code=new_code)
            self.assertFalse(equivalent_data_contract(old,new,root))

    def test_archive_paths_cannot_escape_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / 'bad.zip', 'w') as archive:
                archive.writestr('../escape.py', 'invalid')
            with self.assertRaisesRegex(ValueError, 'Unsafe archive member'):
                extract_snapshot(root / 'bad.zip', root / 'source')


class NumericalMigrationTests(unittest.TestCase):
    def test_original_and_integrated_models_have_identical_next_updates(self):
        import flax.serialization
        import jax
        import numpy as np
        from impls.legacy.agents import goal_planning as current
        from impls.legacy.networks.goal_planning import create_mlp
        from impls.legacy.utils.trajectory_data import Samplers
        from tests.legacy.test_goal_planning_resume import configuration, fake_data

        layout = json.loads((ROOT / 'experiment_records/source_layout.json').read_text())
        backup = ROOT / layout['archive']
        # Frozen experiment snapshots need not include this development backup.
        if not backup.is_file():
            self.skipTest('Pre-integration archive is only stored in the development repository.')
        self.assertEqual(digest(backup), layout['archive_sha256'])
        with tempfile.TemporaryDirectory() as tmp:
            source = extract_snapshot(backup, Path(tmp) / 'original')
            sys.path.insert(0, str(source / 'impls'))
            try:
                original = importlib.import_module('round1.learning')
                original_mlp = importlib.import_module('round1_million.mlp')
                data, pool = fake_data()
                config = configuration()
                a, b = original.create_models(config, 11), current.create_models(config, 11)
                old_mlp, new_mlp = original_mlp.create_mlp(config, 11), create_mlp(config, 11)
                sampler = Samplers(data, pool, 11)

                def exact(left, right):
                    x, xt = jax.tree_util.tree_flatten(left)
                    y, yt = jax.tree_util.tree_flatten(right)
                    self.assertEqual(xt, yt)
                    for xx, yy in zip(x, y):
                        np.testing.assert_array_equal(np.asarray(xx), np.asarray(yy))

                for name in ('low', 'mqe', 'proposal', 'mlp'):
                    before, after = (old_mlp, new_mlp) if name == 'mlp' else (a[name], b[name])
                    exact(flax.serialization.to_state_dict(before), flax.serialization.to_state_dict(after))
                    learner = 'proposal' if name == 'mlp' else name
                    batch = getattr(sampler, learner)(3)
                    old_state, old_metrics = getattr(original, 'update_' + learner)(before, batch)
                    new_state, new_metrics = getattr(current, 'update_' + learner)(after, batch)
                    exact(flax.serialization.to_state_dict(old_state), flax.serialization.to_state_dict(new_state))
                    exact(old_metrics, new_metrics)
            finally:
                sys.path.remove(str(source / 'impls'))
                for name in list(sys.modules):
                    if name in ('round1', 'round1_million') or name.startswith(('round1.', 'round1_million.')):
                        del sys.modules[name]


if __name__ == '__main__':
    unittest.main()
