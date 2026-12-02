"""Contracts specific to single-head attribution, not a second broad study."""
import unittest
from impls.legacy.utils.baseline_weight_isolation import configure,phase,ARMS
from impls.legacy.agents.baseline_actor_value import mutable_modules


class IsolationContracts(unittest.TestCase):
    def test_unit_weight_changes_only_selected_layer_coefficient(self):
        original={'agent_name':'hiql','high_alpha':3.,'low_alpha':3.,'discount':.995,'subgoal_steps':25}
        for arm in ARMS:
            c=configure(original,arm)
            changed={k for k in c if c[k]!=original[k]}
            expected={('high_alpha' if arm.startswith('high') else 'low_alpha')} if arm.endswith('_unit') else set()
            self.assertEqual(changed,expected)
        self.assertEqual(original['high_alpha'],3.)
        self.assertEqual(original['low_alpha'],3.)

    def test_single_head_never_unfreezes_other_actor_or_value_representation(self):
        modules={k:None for k in ['modules_high_actor','modules_low_actor','modules_goal_rep','modules_value','modules_target_value']}
        for arm in ARMS:
            chosen={'modules_high_actor'} if arm.startswith('high') else {'modules_low_actor'}
            for step in (1,25000,25001,50000):
                self.assertEqual(mutable_modules(modules,phase(arm,step,50000)),chosen)


if __name__=='__main__':unittest.main()
