"""Scientific campaign contracts for MQE; stdlib-only and no training launched."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('mqe_config_runner', ROOT / 'scripts/run_baselines.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

COMMIT = '04c2697405233e4313fab43e05bd4d95f1b3e111'
AGENT_SHA = 'ca7b63d89673427b7c8b75166bea6697d3b8ead6f93efa6d4165b4302b7c7fcf'
ALPHA = {'pointmaze': 0.03, 'antmaze': 0.1, 'humanoidmaze': 0.01}


def source_defaults(path):
    """Inspect literal defaults without importing JAX or allocating a GPU."""
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'get_config')
    call = next(node for node in ast.walk(function)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict')
    defaults = {}
    for item in call.keywords:
        if isinstance(item.value, ast.Call) and isinstance(item.value.func, ast.Attribute) and item.value.func.attr == 'placeholder':
            defaults[item.arg] = None
        else:
            defaults[item.arg] = ast.literal_eval(item.value)
    return defaults


class MQEConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.study = runner.load_study(ROOT / 'configs/navigation_mqe_v1.json')
        self.original = runner.load_study(ROOT / 'configs/navigation_baselines_v1.json')
        self.jobs = runner.plan(self.study, Path(self.study['output_root']))

    def test_nine_navigation_datasets_three_seeds_and_only_mqe(self):
        expected_environments = {f'{family}-{size}-navigate-v0'
                                 for family in ALPHA for size in ('medium', 'large', 'giant')}
        self.assertEqual(set(self.study['environments']), expected_environments)
        self.assertEqual(set(self.study['methods']), {'mqe'})
        self.assertEqual(len(self.jobs), 27)
        self.assertEqual(len({(job['environment'], job['seed']) for job in self.jobs}), 27)
        self.assertEqual({job['seed'] for job in self.jobs}, {0, 1, 2})
        self.assertEqual({job['agent_name'] for job in self.jobs}, {'mqe'})
        self.assertEqual(self.study['hardware'], {'physical_gpus': ['0'], 'workers_per_gpu': 2})
        self.assertEqual(self.study['output_root'], '/data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_mqe_v1_20261110_s012')
        self.assertNotEqual(self.study['output_root'], self.original['output_root'])

    def test_protocol_and_statistics_match_original_campaign(self):
        self.assertEqual(self.study['protocol'], self.original['protocol'])
        self.assertEqual(self.study['metric'], self.original['metric'])
        self.assertEqual(self.study['environment_order'], self.original['environment_order'])
        self.assertEqual(self.study['protocol']['save_steps'], [800000, 900000, 1000000])
        self.assertEqual(self.study['protocol']['eval_episodes'], 50)
        self.assertEqual(self.study['protocol']['eval_temperature'], 0)
        self.assertEqual(self.study['protocol']['eval_on_cpu'], 1)
        self.assertIn('sample SD', self.study['interpretation'])
        self.assertIn('eight', self.study['interpretation'])

    def test_dependency_pins_the_original_216_successful_runs(self):
        self.assertEqual(self.study['dependency'], {
            'campaign': '/data/qijunrong/06-RL/offline-rl/exp/baseline/navigation_v1_20261030_s012',
            'manifest_sha256': 'f95d32d68ce313c5d152d2d00a98ee73f84bbf3ea9954d599d1fd1707d1e6635',
            'source_signature': '6e329b7ce3d2439d064f3f5e18d00122df7a71914639e21cf5288d828b77c2ce',
            'expected_runs': 216,
            'require_success': True,
        })

    def test_only_paper_table_three_alpha_is_overridden(self):
        self.assertFalse(self.study.get('common_agent'))
        self.assertEqual(self.study['methods']['mqe']['overrides'], {})
        for job in self.jobs:
            family = job['environment'].split('-')[0]
            self.assertEqual(job['agent'], {'alpha': ALPHA[family]})
            self.assertEqual(job['recipe_provenance']['paper_hyperparameters'], job['agent'])

    def test_agent_defaults_match_pinned_upstream_except_sampler_route(self):
        reference = ROOT / 'tests/reference/mqe_agent.py'
        self.assertEqual(hashlib.sha256(reference.read_bytes()).hexdigest(), AGENT_SHA)
        upstream = source_defaults(reference)
        ported = source_defaults(ROOT / 'impls/agents/mqe.py')
        self.assertEqual(upstream['dataset_class'], 'GCDataset')
        self.assertEqual(ported['dataset_class'], 'MQEGCDataset')
        self.assertEqual({**ported, 'dataset_class': upstream['dataset_class']}, upstream)
        expected = dict(batch_size=256, components=8, latent_dim=512,
                        actor_hidden_dims=(512, 512, 512), value_hidden_dims=(512, 512, 512),
                        discount=0.995, lambda_=0.95, next_state_sample=0.2,
                        lr=3e-4, t=5.0, diag_backup=0.5,
                        value_p_trajgoal=1.0, actor_p_trajgoal=1.0)
        for key, value in expected.items():
            self.assertEqual(ported[key], value, key)

    def test_provenance_distinguishes_paper_recipe_and_code_default(self):
        reference = json.loads((ROOT / 'tests/reference/mqe_manifest.json').read_text())['mqe_agent.py']
        self.assertEqual(reference['commit'], COMMIT)
        self.assertEqual(reference['sha256'], AGENT_SHA)
        for recipe in self.study['methods']['mqe']['recipe_provenance'].values():
            self.assertEqual(recipe['kind'], 'paper_table_3_plus_official_code_defaults')
            self.assertEqual(recipe['source_url'], 'https://arxiv.org/html/2511.07730v3#A4.SS3')
            self.assertEqual(recipe['paper_tables'], [2, 3])
            self.assertEqual(recipe['commit'], COMMIT)
            self.assertEqual(recipe['file_sha256'], AGENT_SHA)
            self.assertEqual(recipe['code_entrypoint_line'], 311)
            self.assertIn('diag_backup=0.5', recipe['notes'])
        note = self.study['source_audit']['unapplied_recommendation']
        self.assertEqual(note['suggested_locomotion_range'], [0.2, 0.4])
        self.assertEqual(note['retained_code_default'], 0.5)

    def test_commands_keep_full_checkpoints_and_do_not_override_batch(self):
        for job in self.jobs:
            args = runner.command(job, self.study, Path('/frozen/source'),
                                  {'git_commit': 'source-commit', 'code_signature': 'source-sha'},
                                  'offline', Path('/existing/data'))
            self.assertIn('/frozen/source/impls/main.py', args)
            self.assertIn('--agent=agents/mqe.py', args)
            self.assertIn('--save_steps=800000,900000,1000000', args)
            self.assertIn('--checkpoint_signature_required=True', args)
            self.assertIn('--dataset_dir=/existing/data', args)
            self.assertFalse(any(arg.startswith('--agent.batch_size=') for arg in args))


if __name__ == '__main__':
    unittest.main()
