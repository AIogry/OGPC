"""Configuration changes affect actual task seeds, counts, and scale decisions."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import csv
import unittest
from unittest.mock import patch

import numpy as np

from impls.evaluation.giant_tasks import prepare_configured_bank
from impls.evaluation.baseline_campaign_report import choose_scales
from impls.runtime.artifacts import read,write
from impls.evaluation.statistics import write_csv


class ConfiguredEvaluation(unittest.TestCase):
    def test_report_keeps_optional_condition_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'conditions.csv'
            write_csv(path,[dict(condition='native'),dict(condition='graph',lookahead_m=2.,graph_bin_m=1.)])
            with path.open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(rows[0]['lookahead_m'],'')
            self.assertEqual(rows[1]['lookahead_m'],'2.0')
            write_csv(path,[])
    def environment(self):
        raw=SimpleNamespace(maze_map=np.zeros((3,3)),_maze_unit=4.,_offset_x=0.,_offset_y=0.,
                            task_infos=[dict(init_ij=(0,0),goal_ij=(2,2)),dict(init_ij=(2,0),goal_ij=(0,2))])
        return SimpleNamespace(unwrapped=raw,close=lambda:None)

    def test_task_count_and_seed_are_used_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch('impls.evaluation.giant_tasks._archive_env',side_effect=lambda body:self.environment()), \
             patch('impls.evaluation.giant_tasks._registered_cohorts',return_value={}):
            config=dict(bodies=['point'],max_steps=dict(point=10),episodes_per_task=2,episode_start=700,task_seed=10)
            first=prepare_configured_bank(Path(tmp)/'first',config)
            same=prepare_configured_bank(Path(tmp)/'same',config)
            changed=prepare_configured_bank(Path(tmp)/'changed',{**config,'task_seed':11,'episodes_per_task':3})
            self.assertEqual(first['banks']['official'],same['banks']['official'])
            self.assertEqual(len(first['banks']['official']),4)
            self.assertEqual(len(changed['banks']['official']),6)
            self.assertEqual(changed['task_seed'],11)
            self.assertNotEqual(first['banks']['official'][0]['env_seed'],changed['banks']['official'][0]['env_seed'])
            self.assertNotEqual(first['banks']['official'][0]['actor_seed'],changed['banks']['official'][0]['actor_seed'])
            with self.assertRaises(ValueError):prepare_configured_bank(Path(tmp)/'first',{**config,'task_seed':12})

    def test_promotion_uses_both_configured_thresholds(self):
        models=[dict(id=str(seed)) for seed in range(3)]
        evaluations=[SimpleNamespace(rows=list(range(100)),result=dict(successes=85,records_sha256='fixture')) for _ in models]
        with tempfile.TemporaryDirectory() as tmp, \
             patch('impls.evaluation.baseline_campaign_report.navigate_models',return_value={('point','gcbc'):models}), \
             patch('impls.evaluation.baseline_campaign_report.verify_context'), \
             patch('impls.evaluation.baseline_campaign_report.check_pairing'):
            for i,(average,minimum,expected) in enumerate([(.9,.8,'half_medium'),(.8,.8,'large'),(.8,.86,'half_medium')]):
                root=Path(tmp)/str(i);root.mkdir()
                write(root/'config.json',dict(promotion_average=average,promotion_min_seed=minimum))
                with patch('impls.evaluation.baseline_campaign_report.load_evaluation',side_effect=evaluations):
                    decision=choose_scales(root)
                self.assertEqual(set(decision.values()),{expected})
                self.assertEqual(read(root/'scale_decision.json')['completed_medium_episodes'],300)


if __name__ == '__main__':
    unittest.main()
